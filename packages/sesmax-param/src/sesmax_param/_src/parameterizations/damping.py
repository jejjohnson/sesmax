"""Rayleigh relaxation toward a reference, and harmonic and biharmonic diffusion."""

from __future__ import annotations

import equinox as eqx
import gridax
from gridax import CartesianCGrid2D, CartesianCGrid3D, Mask2D, Mask3D
from jaxtyping import Array, Float, PyTree

from sesmax_core import as_parameter
from sesmax_param._src.parameterizations._base import Parameterization, tendency_of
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
        r, q_ref = self.coefficient, self.reference
        values = {}
        for name in self.fields:
            q = getattr(state, name)
            if self.grid is None:
                # dq/dt = -r q, or -r (q - q_ref)
                values[name] = -r * q if q_ref is None else -r * (q - q_ref)
            elif isinstance(self.grid, CartesianCGrid3D):
                values[name] = rayleigh_3d(q, r, q_ref, self.grid, self.mask)
            else:
                values[name] = rayleigh_2d(q, r, q_ref, self.grid, self.mask)
        return tendency_of(state, values)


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
    ``Δt ≤ Δ⁴ / (32 κ₄)``, a bound integrix's ``stable_step`` does not have
    yet (jejjohnson/integrix#113).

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
