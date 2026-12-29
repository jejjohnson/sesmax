"""The Poisson solve ∇²ψ = q on a band of the sphere that wraps in longitude.

The metric varies with latitude only, so a Fourier transform in longitude splits
the Laplacian into one tridiagonal system in latitude per zonal wavenumber. That
solves a band without land; beside land it preconditions conjugate gradients.
"""

from __future__ import annotations

from collections.abc import Callable

import einx
import equinox as eqx
import gaussx_linalg
import jax
import jax.numpy as jnp
from gridax import SphericalCGrid2D, area_weights, interior
from gridax.solvers import fft_eigenvalues
from jaxtyping import Array, Bool, Float


_Field = Float[Array, "inner_y inner_x"]


def solve_band_poisson(
    vorticity: Float[Array, "inner_y inner_x"], grid: SphericalCGrid2D
) -> Float[Array, "inner_y inner_x"]:
    """Solve ∇²ψ = q on a band without land, with ψ = 0 on both walls.

    The direct inverse of gridax's five-point spherical Laplacian on the cells
    inside the ghost ring. ψ wraps in longitude and is zero on the faces at the
    southern and northern edge, halfway between a ghost and its neighbour.

    Algorithm:
        1. Transform in longitude: q̂_j,k = ∑ᵢ q_j,i exp(−2πi k i / Nₓ).
        2. For each zonal wavenumber k, solve the tridiagonal system
           S_j ψ̂_j−1 + (Λ_k / Δx_j² − S_j − N_j) ψ̂_j + N_j ψ̂_j+1 = q̂_j,
           with Λ_k = −4 sin²(π k / Nₓ), and N_j = Δx_j+½ / (Δx_j Δy²) and
           S_j = Δx_j−½ / (Δx_j Δy²) the couplings to the north and the south.
        3. Transform back.

    Args:
        vorticity: The right-hand side q on the cells inside the ghost ring.
        grid: A grid that spans all longitudes and stops short of the poles.

    Returns:
        The solution ψ on the same cells, NaN everywhere if q is not finite.

    Examples:
        The solution of a uniform vorticity has no zonal structure:

        >>> import jax.numpy as jnp
        >>> from gridax import SphericalCGrid2D
        >>> from sesmax_ocean._src.spherical._poisson import solve_band_poisson
        >>> grid = SphericalCGrid2D.from_interior(8, 4, (0.0, 360.0), (-60.0, 60.0))
        >>> psi = solve_band_poisson(jnp.full((4, 8), 1e-5), grid)
        >>> psi.shape, bool(jnp.allclose(psi[:, 0], psi[:, 3]))
        ((4, 8), True)

        No vorticity, no streamfunction:

        >>> float(jnp.abs(solve_band_poisson(jnp.zeros((4, 8)), grid)).max())
        0.0
    """
    _, num_lon = vorticity.shape
    dtype = vorticity.dtype

    # --- couplings between the rows ---
    # Δx_j = R cos φ_j Δλ at the cells, Δx_j+½ at the faces, and Δy = R Δφ
    cell_width = jnp.asarray(grid.spacing("x", at="T"), dtype)[1:-1, 1]
    face_width = jnp.asarray(grid.spacing("x", at="V"), dtype)[:-1, 1]
    height = jnp.asarray(grid.spacing("y"), dtype)
    # N_j = Δx_j+½ / (Δx_j Δy²)
    north = face_width[1:] / (cell_width * height**2)
    # S_j = Δx_j−½ / (Δx_j Δy²)
    south = face_width[:-1] / (cell_width * height**2)
    # −(N_j + S_j)
    centre = -(north + south)
    # ψ₀ = −ψ₁ in the ghosts, so that ψ = 0 on the face between them
    centre = centre.at[0].add(-south[0])
    centre = centre.at[-1].add(-north[-1])

    # --- one system per zonal wavenumber ---
    # Λ_k = −4 sin²(π k / Nₓ), for the wavenumbers of a real transform
    symbol = fft_eigenvalues(num_lon, 1.0)[: num_lon // 2 + 1]
    symbol = symbol.astype(dtype)
    # Λ_k / Δx_j²
    zonal = einx.divide("wave, y -> wave y", symbol, cell_width**2)
    # Λ_k / Δx_j² − S_j − N_j
    diagonal = einx.add("wave y, y -> wave y", zonal, centre)
    # T_k is real, so the real and the imaginary part of ψ̂_k are two solves with it
    repeats = {"part": 2, "wave": symbol.shape[0]}
    diagonal = einx.id("wave y -> part wave y", diagonal, part=2)
    upper = einx.id("y -> part wave y", north[:-1], **repeats)
    lower = einx.id("y -> part wave y", south[1:], **repeats)

    # --- solve ---
    # the tridiagonal solve raises on NaN, and a run that blew up has to reach the
    # monitors that report it
    is_finite = jnp.isfinite(vorticity).all()
    vorticity = jnp.where(is_finite, vorticity, 0.0)
    # q̂ = FFT(q)
    transformed = einx.id("y wave -> wave y", jnp.fft.rfft(vorticity))
    parts = jnp.stack([transformed.real, transformed.imag])
    # T_k ψ̂_k = q̂_k
    real, imaginary = gaussx_linalg.tridiagonal_solve_batched(
        lower, diagonal, upper, parts
    )
    solution = einx.id("wave y -> y wave", real + 1j * imaginary)
    # ψ = FFT⁻¹(ψ̂)
    streamfunction = jnp.fft.irfft(solution, n=num_lon)
    return jnp.where(is_finite, streamfunction, jnp.nan)


def solve_coastal_poisson(
    vorticity: Float[Array, "inner_y inner_x"],
    laplacian: Callable[[_Field], _Field],
    wet: Bool[Array, "inner_y inner_x"],
    grid: SphericalCGrid2D,
    *,
    tol: float,
    max_steps: int,
) -> Float[Array, "inner_y inner_x"]:
    """Solve ∇²ψ = q on a band with land, by preconditioned conjugate gradients.

    The spherical Laplacian is self-adjoint with the cell areas A as weights, not
    in the plain inner product of conjugate gradients, so it solves
    A ∇²ψ = A q, whose operator is symmetric and negative definite. The direct
    solve without land is the preconditioner, and about ten steps are enough at
    any resolution.

    The residual allowed is s = tol ‖A q‖ + 16 eps max |diag(A ∇²) ψ₀|, with ψ₀
    the solution without land. The second part is the rounding error of the
    Laplacian of ψ, with a margin: in float32 it is the larger one for a smooth
    field on a fine grid, and no iteration gets below it.

    Gradients solve the same system for their own right-hand side, with its own s,
    and are NaN if that solve fails.

    Args:
        vorticity: The right-hand side q on the cells inside the ghost ring; its
            values on land are not read.
        laplacian: ∇² on those cells, zero on land and with ψ = 0 on both walls.
        wet: True on water.
        grid: A grid that spans all longitudes and stops short of the poles.
        tol: The residual allowed, relative to the right-hand side.
        max_steps: The most steps to take.

    Returns:
        The solution ψ, NaN if q is not finite.

    Raises:
        equinox.EquinoxRuntimeError: If the residual is above s after
            ``max_steps`` steps, also under ``jit``. Water that land closes off
            from both walls has no solution, as ψ is free there up to a constant.

    Examples:
        Where all is water, it is the direct solve:

        >>> import jax.numpy as jnp
        >>> from sesmax_ocean.spherical import SphericalQG
        >>> from sesmax_ocean._src.spherical import _poisson
        >>> model = SphericalQG.create(nx=8, ny=4)
        >>> def laplacian(psi):
        ...     return model.laplacian(model._expand(psi))[1:-1, 1:-1]
        >>> q, wet = jnp.full((4, 8), 1e-5), jnp.ones((4, 8), bool)
        >>> psi = _poisson.solve_coastal_poisson(
        ...     q, laplacian, wet, model.grid, tol=1e-6, max_steps=20
        ... )
        >>> direct = _poisson.solve_band_poisson(q, model.grid)
        >>> bool(jnp.allclose(psi, direct, rtol=1e-4))
        True
    """
    dtype = vorticity.dtype
    # A, the cell areas
    weights = jnp.asarray(interior(area_weights(grid), grid), dtype)
    zonal = jnp.asarray(interior(grid.spacing("x"), grid), dtype)
    meridional = jnp.asarray(grid.spacing("y"), dtype)
    # A (2 / Δx² + 2 / Δy²), the diagonal of −A ∇²
    diagonal = weights * (2.0 / zonal**2 + 2.0 / meridional**2)

    def weighted_laplacian(psi: _Field) -> _Field:
        # A ∇²ψ
        return weights * laplacian(psi)

    def solve_without_land(rhs: _Field) -> _Field:
        # (∇²)⁻¹ A⁻¹ b, zero on land
        return jnp.where(wet, solve_band_poisson(rhs / weights, grid), 0.0)

    def preconditioner(residual: _Field) -> _Field:
        # The operator that CG sees is −A ∇². The factor changes no iterate; without
        # it lineax's test for a breakdown, |pᵀ A p| ≤ 100 eps N |rᵀ M r|, fails
        # healthy steps in float32 (100 eps N is 0.4 for 256 × 128 cells).
        return -1e4 * solve_without_land(residual)

    def solve(
        matvec: Callable[[_Field], _Field], rhs: _Field
    ) -> tuple[_Field, Bool[Array, ""]]:
        # the operator is zero on land, so no solution has a right-hand side there
        rhs = jnp.where(wet, rhs, 0.0)
        # eps max |diag(A ∇²) ψ₀|
        guess = solve_without_land(rhs)
        rounding = jnp.finfo(dtype).eps * jnp.abs(diagonal * guess).max()
        # s = tol ‖b‖ + 16 eps max |diag(A ∇²) ψ₀|
        allowed = tol * jnp.linalg.norm(rhs) + 16.0 * rounding
        # one for b = 0, where b / s would be 0 / 0
        scale = jnp.where(allowed == 0.0, 1.0, allowed)
        operator = gaussx_linalg.as_linear_operator(
            matvec,
            in_structure=jax.ShapeDtypeStruct(rhs.shape, dtype),
            negative_definite=True,
        )
        solver = gaussx_linalg.CGSolver(rtol=tol, atol=1.0, max_steps=max_steps)
        # A ∇² (ψ / s) = b / s
        solution, info = gaussx_linalg.linear_solve_with_info(
            operator, rhs / scale, solver=solver, preconditioner=preconditioner
        )
        has_failed = jnp.isfinite(rhs).all() & jnp.logical_not(info.converged)
        # a gradient drops the flag, and NaN is what shows that its solve failed
        return jnp.where(has_failed, jnp.nan, solution * scale), has_failed

    # A ∇²ψ = A q
    streamfunction, has_failed = jax.lax.custom_linear_solve(
        weighted_laplacian, weights * vorticity, solve, symmetric=True, has_aux=True
    )
    return eqx.error_if(
        streamfunction,
        has_failed,
        "The inversion of the vorticity did not converge. Raise cg_max_steps, or "
        "look for water that land closes off from both walls: the streamfunction "
        "has no solution there.",
    )
