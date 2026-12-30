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
from jaxtyping import Array, Bool, Float, Int


_Field = Float[Array, "inner_y inner_x"]

#: The conjugate gradient steps between two looks at the error.
_STEPS_PER_PASS = 50


class _Refinement(eqx.Module):
    """The state of `solve_coastal_poisson` between two passes.

    Attributes:
        solution: The iterate ψ.
        residual: r = b − A ∇²ψ.
        passes: The passes done.
        steps: The conjugate gradient steps done.
        is_accurate: Whether ψ is accepted.
    """

    solution: _Field
    residual: _Field
    passes: Int[Array, ""]
    steps: Int[Array, ""]
    is_accurate: Bool[Array, ""]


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
    solve without land, M, is the preconditioner. Around compact land about ten
    steps are enough at any resolution; thin barriers and straits take more.

    Algorithm:
        1. ψ₀ = M b with b = A q, the solution without land, for its size.
        2. Up to 50 steps of conjugate gradients on A ∇²δ = r, with r = b at first,
           to a residual of tol ‖b‖ + 16 eps max |diag(A ∇²) ψ|. The second part is
           the rounding error of the Laplacian of ψ, and no iteration gets below it.
        3. ψ ← ψ + δ and r = b − A ∇²ψ.
        4. M r estimates the error of ψ. Stop when it is at most
           (tol + 64 eps) min(max |ψ|, 30 max |ψ₀|), else repeat from step 2 with a
           tenth of the tolerance.

    The residual itself is no test in float32: for a smooth ψ on a fine grid its
    rounding error is as large as b, and M averages that out. Where there is no
    solution the iteration grows ψ without limit, so step 4 bounds the size by ψ₀,
    and refuses a ψ above 1000 max |ψ₀|. Behind a strait of two cells it is 26.

    Gradients solve the same system for their own right-hand side, to its own size,
    and are NaN if that solve fails.

    Args:
        vorticity: The right-hand side q on the cells inside the ghost ring; its
            values on land are not read.
        laplacian: ∇² on those cells, zero on land and with ψ = 0 on both walls.
        wet: True on water.
        grid: A grid that spans all longitudes and stops short of the poles.
        tol: The error allowed, relative to the solution.
        max_steps: The most steps to take.

    Returns:
        The solution ψ, NaN if q is not finite.

    Raises:
        equinox.EquinoxRuntimeError: If ψ is not accepted within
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
    eps = jnp.finfo(dtype).eps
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
        # one for b = 0, where b / max |b| would be 0 / 0
        largest = jnp.abs(rhs).max()
        unit = jnp.where(largest == 0.0, 1.0, largest)
        rhs = rhs / unit
        operator = gaussx_linalg.as_linear_operator(
            matvec,
            in_structure=jax.ShapeDtypeStruct(rhs.shape, dtype),
            negative_definite=True,
        )
        solver = gaussx_linalg.CGSolver(
            rtol=0.0, atol=1.0, max_steps=min(_STEPS_PER_PASS, max_steps)
        )
        # max |ψ₀|
        size_without_land = jnp.abs(solve_without_land(rhs)).max()

        def refine(state: _Refinement) -> _Refinement:
            size = jnp.maximum(size_without_land, jnp.abs(state.solution).max())
            # s = tol ‖b‖ / 10ⁿ + 16 eps max |diag(A ∇²)| max |ψ|, in pass n
            rounding = eps * diagonal.max() * size
            allowed = tol * 0.1**state.passes * jnp.linalg.norm(rhs) + 16.0 * rounding
            scale = jnp.where(allowed == 0.0, 1.0, allowed)
            # A ∇² (δ / s) = r / s
            correction, info = gaussx_linalg.linear_solve_with_info(
                operator,
                state.residual / scale,
                solver=solver,
                preconditioner=preconditioner,
            )
            # ψ ← ψ + δ
            solution = state.solution + correction * scale
            # r = b − A ∇²ψ
            residual = rhs - matvec(solution)
            # max |M r| ≤ (tol + 64 eps) min(max |ψ|, 30 max |ψ₀|)
            error = jnp.abs(solve_without_land(residual)).max()
            size = jnp.abs(solution).max()
            bounded = jnp.minimum(size, 30.0 * size_without_land)
            is_close = error <= (tol + 64.0 * eps) * bounded
            is_bounded = size <= 1e3 * size_without_land
            # asked apart, as a jitted maximum on the CPU can skip NaN
            is_finite = jnp.isfinite(solution).all()
            return _Refinement(
                solution=solution,
                residual=residual,
                passes=state.passes + 1,
                steps=state.steps + info.iterations,
                is_accurate=is_finite & is_close & is_bounded,
            )

        def goes_on(state: _Refinement) -> Bool[Array, ""]:
            is_finite = jnp.isfinite(state.solution).all()
            # a pass can take no step, so the passes are bounded too
            has_budget = (state.steps < max_steps) & (state.passes < max_steps)
            return is_finite & has_budget & jnp.logical_not(state.is_accurate)

        start = _Refinement(
            solution=jnp.zeros_like(rhs),
            residual=rhs,
            passes=jnp.asarray(0),
            steps=jnp.asarray(0),
            is_accurate=jnp.asarray(False),
        )
        end = jax.lax.while_loop(goes_on, refine, start)
        has_failed = jnp.isfinite(rhs).all() & jnp.logical_not(end.is_accurate)
        # a gradient drops the flag, and NaN is what shows that its solve failed
        return jnp.where(has_failed, jnp.nan, end.solution * unit), has_failed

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
