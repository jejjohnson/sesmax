"""Rayleigh relaxation, harmonic and biharmonic diffusion, and hyperviscosity."""

from __future__ import annotations

import equinox as eqx
import gridax
from gridax import CartesianCGrid2D, CartesianCGrid3D, Mask2D, Mask3D
from jaxtyping import Array, Float, PyTree

from sesmax_core import as_parameter
from sesmax_core.fields import tendency_of, values
from sesmax_param._src.parameterizations._base import Parameterization
from sesmax_param._src.parameterizations._stencils import rayleigh_2d, rayleigh_3d


class RayleighRelaxation(Parameterization):
    """Rayleigh relaxation ``dq/dt = -r (q - q_ref)`` of each named field.

    The one linear-restoring term behind sponge layers, nudging toward a
    boundary value and tracer restoring: a sponge is a field of rates that
    is zero in the interior. With no reference it damps toward zero.
    Without a grid it is pointwise. On a C-grid the fields are at T, the
    tendency has a zero ghost ring (and zero z-ghost levels on a 3-D grid),
    and a mask zeroes dry cells; on a 3-D grid ``r`` and ``q_ref`` may be a
    number, a profile ``[Nz]``, a horizontal field or a full field.

    It replaces ``RayleighDamping2D``, ``RayleighDamping3D``,
    ``rayleigh_relaxation`` and ``rayleigh_tendency`` of sesmax-core, with
    the same numbers.

    Attributes:
        coefficient: The rate ``r`` [1/s], a leaf (a number is stored as
            an array).
        fields: The names of the fields it acts on.
        reference: The reference ``q_ref``, or ``None`` to damp toward zero.
        grid: A 2-D or 3-D C-grid, or ``None`` for a pointwise relaxation.
        mask: The wet points of ``grid``, or ``None``.

    Examples:
        >>> import equinox as eqx
        >>> import jax.numpy as jnp
        >>> from sesmax_param.parameterizations import RayleighRelaxation
        >>> class Tracer(eqx.Module):
        ...     q: jnp.ndarray
        >>> sponge = RayleighRelaxation(0.5, fields=("q",), reference=1.0)
        >>> sponge(0.0, Tracer(q=jnp.array([3.0]))).q.tolist()
        [-1.0]
    """

    coefficient: Float[Array, "*field"] = eqx.field(converter=as_parameter)
    fields: tuple[str, ...] = eqx.field(static=True)
    reference: float | Float[Array, "*field"] | None = None
    grid: CartesianCGrid2D | CartesianCGrid3D | None = None
    mask: Mask2D | Mask3D | None = None

    def __call__(self, t: float, state: PyTree, args: PyTree | None = None) -> PyTree:
        """The relaxation tendency, zero in the fields it does not name."""
        r, q_ref = self.coefficient, values(self.reference)
        out = {}
        for name in self.fields:
            q = values(getattr(state, name))
            if self.grid is None:
                # dq/dt = -r q, or -r (q - q_ref)
                out[name] = -r * q if q_ref is None else -r * (q - q_ref)
            elif isinstance(self.grid, CartesianCGrid3D):
                out[name] = rayleigh_3d(q, r, q_ref, self.grid, self.mask)
            else:
                out[name] = rayleigh_2d(q, r, q_ref, self.grid, self.mask)
        return tendency_of(state, out)


class HarmonicDiffusion(Parameterization):
    """Harmonic diffusion ``dq/dt = ∇·(κ ∇q)`` of each named field, at T.

    `gridax.diffuse` on each field: ``κ``, a number or a field at T, is
    averaged onto the faces, the walls are no-flux, and a mask stops the
    flux through dry faces. Forward Euler on a uniform grid of spacing
    ``Δ`` is stable for ``Δt ≤ Δ² / (4 κ)``; a term whose bound is below the
    step a model wants goes in ``implicit(...)``.

    Attributes:
        coefficient: The diffusivity ``κ`` [m²/s], a leaf (a number is
            stored as an array).
        fields: The names of the fields it acts on, at T.
        grid: A 2-D or 3-D C-grid.
        mask: The wet points of ``grid``, or ``None``.

    Examples:
        >>> import equinox as eqx
        >>> import gridax
        >>> import numpy as np
        >>> from sesmax_param.parameterizations import HarmonicDiffusion
        >>> class Tracer(eqx.Module):
        ...     q: np.ndarray
        >>> grid = gridax.CartesianCGrid2D.from_interior(4, 4, 4.0, 4.0)
        >>> x = np.broadcast_to(grid.coords("x"), grid.shape).astype(np.float32)
        >>> term = HarmonicDiffusion(0.5, fields=("q",), grid=grid)
        >>> term(0.0, Tracer(q=x**2)).q[2].tolist()
        [0.0, 1.5, 1.0, 1.0, -3.5, 0.0]
    """

    coefficient: Float[Array, "*field"] = eqx.field(converter=as_parameter)
    fields: tuple[str, ...] = eqx.field(static=True)
    grid: CartesianCGrid2D | CartesianCGrid3D
    mask: Mask2D | Mask3D | None = None

    def __call__(self, t: float, state: PyTree, args: PyTree | None = None) -> PyTree:
        """The diffusion tendency, zero in the fields it does not name."""
        return tendency_of(
            state,
            {
                name: gridax.diffuse(
                    getattr(state, name),
                    self.grid,
                    kappa=self.coefficient,
                    mask=self.mask,
                )
                for name in self.fields
            },
        )


class BiharmonicDiffusion(Parameterization):
    """Biharmonic diffusion ``dq/dt = -κ₄ ∇⁴q`` of each named field, at T.

    `gridax.biharmonic` on each field: two passes of the harmonic operator
    with a unit diffusivity, so the walls and the coast are no-flux for
    ``q`` and for ``∇²q``. It damps a wave of wavenumber ``k`` at the rate
    ``κ₄ k⁴``. Forward Euler on a uniform grid of spacing ``Δ`` is stable for
    ``Δt ≤ Δ⁴ / (32 κ₄)``, the bound that `sesmax_core.solvers.stable_step`
    gives for ``hyperdiffusivity=κ₄``.

    Attributes:
        coefficient: The biharmonic diffusivity ``κ₄`` [m⁴/s], a leaf
            (a number is stored as an array).
        fields: The names of the fields it acts on, at T.
        grid: A 2-D or 3-D C-grid.
        mask: The wet points of ``grid``, or ``None``.

    Examples:
        >>> import equinox as eqx
        >>> import gridax
        >>> import numpy as np
        >>> from sesmax_param.parameterizations import BiharmonicDiffusion
        >>> class Tracer(eqx.Module):
        ...     q: np.ndarray
        >>> grid = gridax.CartesianCGrid2D.from_interior(4, 4, 4.0, 4.0)
        >>> term = BiharmonicDiffusion(1.0, fields=("q",), grid=grid)
        >>> float(abs(term(0.0, Tracer(q=np.ones(grid.shape))).q).max())
        0.0
    """

    coefficient: Float[Array, "*field"] = eqx.field(converter=as_parameter)
    fields: tuple[str, ...] = eqx.field(static=True)
    grid: CartesianCGrid2D | CartesianCGrid3D
    mask: Mask2D | Mask3D | None = None

    def __call__(self, t: float, state: PyTree, args: PyTree | None = None) -> PyTree:
        """The diffusion tendency, zero in the fields it does not name."""
        return tendency_of(
            state,
            {
                name: gridax.biharmonic(
                    getattr(state, name),
                    self.grid,
                    kappa4=self.coefficient,
                    mask=self.mask,
                )
                for name in self.fields
            },
        )


class Hyperviscosity(Parameterization):
    """Hyperviscosity ``dq/dt = (-1)ⁿ⁺¹ νₙ ∇²ⁿq`` of order ``n`` of each named field.

    The scale-selective stabilisation of a grid-point model: ``n`` passes of
    `gridax.diffuse` with a unit diffusivity, so the walls and the coast are
    no-flux for ``q`` and for every ``∇²ᵐq``, and the sign makes it damp at
    every order. Order 2 is `BiharmonicDiffusion`. Order 1 is
    `HarmonicDiffusion` only with a constant coefficient: that term puts a
    field of coefficients inside the divergence, ``∇·(κ ∇q)``, and this one
    outside, ``ν₁ ∇²q``.

    A wave of wavenumber ``k`` decays at the rate ``νₙ k²ⁿ``, so a higher
    order leaves the large scales closer to untouched for the same damping
    at the grid scale. On the grid the rate is ``νₙ λⁿ``, with ``λ`` the
    eigenvalue of the discrete Laplacian; it is largest at the grid scale,
    ``λ_max = 4/Δx² + 4/Δy²``, and a wave ``m`` grid cells long has
    ``λ = (4/Δ²) sin²(π/m)`` along each axis. The setting fixes the length
    scale a run resolves: over a time ``T``, the waves shorter than
    ``2π (νₙ T)^(1/2n)`` lose more than a factor ``e``. `from_timescale`
    sets ``νₙ`` from the e-folding time at the grid scale, so the setting
    reads the same on every grid. Forward Euler is stable for
    ``Δt ≤ 2 / (νₙ λ_maxⁿ)``.

    Attributes:
        coefficient: The hyperviscosity ``νₙ`` [m²ⁿ/s], a leaf (a number is
            stored as an array).
        fields: The names of the fields it acts on, at T.
        grid: A 2-D or 3-D C-grid; on a 3-D grid it acts on each level.
        order: The order ``n ≥ 1``, the number of Laplacians.
        mask: The wet points of ``grid``, or ``None``.

    Examples:
        >>> import equinox as eqx
        >>> import gridax
        >>> import numpy as np
        >>> from sesmax_param.parameterizations import Hyperviscosity
        >>> class Tracer(eqx.Module):
        ...     q: np.ndarray
        >>> grid = gridax.CartesianCGrid2D.from_interior(8, 8, 8.0, 8.0)
        >>> term = Hyperviscosity.from_timescale(
        ...     1.0, fields=("q",), grid=grid, order=3
        ... )
        >>> float(term.coefficient) == 1.0 / 8.0**3
        True
        >>> float(abs(term(0.0, Tracer(q=np.ones(grid.shape))).q).max())
        0.0
    """

    coefficient: Float[Array, "*field"] = eqx.field(converter=as_parameter)
    fields: tuple[str, ...] = eqx.field(static=True)
    grid: CartesianCGrid2D | CartesianCGrid3D
    order: int = eqx.field(static=True, default=2)
    mask: Mask2D | Mask3D | None = None

    def __check_init__(self) -> None:
        """Reject an order below 1."""
        if not isinstance(self.order, int) or self.order < 1:
            msg = (
                f"Hyperviscosity order must be an integer >= 1, got {self.order!r}; "
                "use order=2 for biharmonic and order=3 or 4 for a sharper cut."
            )
            raise ValueError(msg)

    @classmethod
    def from_timescale(
        cls,
        timescale: float,
        *,
        fields: tuple[str, ...],
        grid: CartesianCGrid2D | CartesianCGrid3D,
        order: int = 2,
        mask: Mask2D | Mask3D | None = None,
    ) -> Hyperviscosity:
        """The hyperviscosity that damps the grid scale with an e-folding time ``τ``.

        ``νₙ = 1 / (τ λ_maxⁿ)``, with ``λ_max = 4/Δx² + 4/Δy²`` the largest
        eigenvalue of the discrete Laplacian, so the shortest wave the grid
        holds decays as about ``exp(-t/τ)`` whatever the spacing and the
        order. It is about, not exact, because with no-flux walls the
        shortest wave of ``N`` cells along an axis has ``λ = (4/Δ²)
        sin²(π(N-1)/2N)``, a little below ``4/Δ²``, so its rate is
        ``(sin²(π(N-1)/2N))ⁿ/τ``: ``0.89/τ`` for ``N = 8`` and ``n = 3``,
        closer to ``1/τ`` on a larger grid.
        Forward Euler is then stable for ``Δt ≤ 2τ``.

        Args:
            timescale: The e-folding time ``τ > 0`` of the grid-scale wave [s].
            fields: The names of the fields it acts on, at T.
            grid: A 2-D or 3-D C-grid.
            order: The order ``n ≥ 1``.
            mask: The wet points of ``grid``, or ``None``.

        Returns:
            The term, with its coefficient a leaf.

        Raises:
            ValueError: If ``timescale`` is not positive.
        """
        if not timescale > 0:
            msg = (
                f"timescale must be positive, got {timescale!r}; "
                "it is the e-folding time of the grid-scale wave, in seconds."
            )
            raise ValueError(msg)
        dx = float(grid.spacing("x"))
        dy = float(grid.spacing("y"))
        lambda_max = 4.0 / dx**2 + 4.0 / dy**2
        return cls(
            1.0 / (timescale * lambda_max**order),
            fields=fields,
            grid=grid,
            order=order,
            mask=mask,
        )

    def __call__(self, t: float, state: PyTree, args: PyTree | None = None) -> PyTree:
        """The hyperviscous tendency, zero in the fields it does not name."""
        sign = 1.0 if self.order % 2 == 1 else -1.0
        out = {}
        for name in self.fields:
            q = values(getattr(state, name))
            # ∇²ⁿq as n no-flux Laplacians with a unit diffusivity
            for _ in range(self.order):
                q = gridax.diffuse(q, self.grid, kappa=1.0, mask=self.mask)
            # dq/dt = (-1)ⁿ⁺¹ νₙ ∇²ⁿq
            out[name] = sign * self.coefficient * q
        return tendency_of(state, out)
