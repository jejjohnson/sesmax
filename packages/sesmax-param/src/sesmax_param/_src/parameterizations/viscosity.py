"""Eddy viscosities for momentum: Smagorinsky and a learned one (sesmax#265).

Each term is a formula for a viscosity ``nu ≥ 0`` at T, and its tendency is
`gridax.stress_divergence`, the divergence ``∇·(2 nu E)`` of the stress of that
viscosity on the strain-rate tensor ``E`` with its trace removed. The stress is
a difference of fluxes on the faces of each velocity cell, so the term moves
momentum and makes none, and since ``nu ≥ 0`` the kinetic energy of the
resolved flow never rises:

    ∑_U u ∂ₜu + ∑_V v ∂ₜv = -∑_T nu D_T² - ∑_X nu_bar D_S² ≤ 0,

with ``D_T = δₓu - δ_y v`` the tension at T and ``D_S = δₓv + δ_y u`` the
shear at X. The two terms share everything but the formula for ``nu``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import equinox as eqx
import gridax
import jax
import jax.numpy as jnp
import numpy as np
from gridax import CartesianCGrid2D, Mask2D
from gridax.stencils import interior
from jaxtyping import Array, Float, PyTree

from sesmax_core import as_parameter
from sesmax_core.fields import tendency_of, values
from sesmax_param._src.parameterizations._base import Parameterization


Wall = Literal["closed", "periodic"]
_PERIODIC = gridax.BC.periodic()


def _check(fields: tuple[str, ...], wall: str, mask: Mask2D | None, name: str) -> None:
    """Reject a field list that is not ``(u, v)``, an unknown wall, a periodic mask."""
    if len(fields) != 2:
        raise ValueError(
            f"{name} needs the names of the two velocity fields, (u at U, v at V); "
            f"got fields={fields!r}."
        )
    if wall not in ("closed", "periodic"):
        raise ValueError(
            f"{name} wall must be 'closed' or 'periodic', got {wall!r}; 'closed' "
            "is a box with free-slip walls, 'periodic' a doubly periodic box."
        )
    if wall == "periodic" and mask is not None:
        raise ValueError(
            f"{name} with wall='periodic' takes no mask: a coast would close the "
            "periodic faces. Use wall='closed' with the mask."
        )


def _velocity(
    state: PyTree,
    fields: tuple[str, ...],
    grid: CartesianCGrid2D,
    wall: Wall,
    mask: Mask2D | None = None,
) -> tuple[Float[Array, "Ny Nx"], Float[Array, "Ny Nx"]]:
    """``(u, v)`` from the state, as `gridax.stress_divergence` reads them.

    Periodic: the ghost rings are filled. Closed: the velocity on the wall faces
    and on the dry faces is zero, with ``jnp.where`` so that a NaN on land never
    reaches a strain or a gradient.
    """
    u, v = (jnp.asarray(values(getattr(state, name))) for name in fields)
    if wall == "periodic":
        u = gridax.fill_ghosts(u, grid, _PERIODIC, stagger="U")
        v = gridax.fill_ghosts(v, grid, _PERIODIC, stagger="V")
        return u, v
    # the faces strictly inside the walls, as in gridax.stress_divergence
    at_u = np.zeros(u.shape[-2:], dtype=bool)
    at_v = np.zeros(v.shape[-2:], dtype=bool)
    at_u[1:-1, 1:-2] = True
    at_v[1:-2, 1:-1] = True
    if mask is None:
        wet_u, wet_v = jnp.asarray(at_u), jnp.asarray(at_v)
    else:
        wet_u = mask.wet(at="U") & at_u
        wet_v = mask.wet(at="V") & at_v
    return jnp.where(wet_u, u, 0.0), jnp.where(wet_v, v, 0.0)


def _stress(
    state: PyTree,
    nu: Float[Array, "Ny Nx"],
    fields: tuple[str, ...],
    grid: CartesianCGrid2D,
    wall: Wall,
    mask: Mask2D | None,
) -> PyTree:
    """The tendency ``∇·(2 nu E)`` of the named ``(u, v)``, zero in the others."""
    u, v = _velocity(state, fields, grid, wall, mask)
    if wall == "periodic":
        # a nu computed from the flow has a zero ghost ring: wrap it
        nu = gridax.fill_ghosts(nu, grid, _PERIODIC)
    # ∂ₜu = δₓ(nu D_T) + δ_y(nu_bar D_S),  ∂ₜv = δₓ(nu_bar D_S) - δ_y(nu D_T)   (Ny, Nx)
    du, dv = gridax.stress_divergence(
        u, v, nu, grid, mask=mask, wall="open" if wall == "periodic" else "closed"
    )
    name_u, name_v = fields
    return tendency_of(state, {name_u: du, name_v: dv})


class Smagorinsky(Parameterization):
    """The Smagorinsky closure ``∇·(2 nu_S E)``, ``nu_S = (C_S Δ)² ‖S‖``.

    The viscosity grows with the strain of the resolved flow (Smagorinsky,
    1963), so it acts where the flow cascades to the grid scale and vanishes
    where the flow is at rest. With the tension ``D_T`` at T
    (`gridax.tensor_strain`) and the shear ``D_S`` at X
    (`gridax.shear_strain`), whose square is averaged over the four corners of
    each cell (`gridax.interpolate`),

        ‖S‖ = √(D_T² + ⟨D_S²⟩ + ε²),   nu_S = (C_S Δ)² ‖S‖   at T,

    with ``Δ = √(Δx Δy)``. ``ε`` (``floor``) keeps the gradient finite at rest,
    where ``√·`` has none; it raises ``nu`` by at most ``(C_S Δ)² ε``, so it is
    meant to sit far below the strains of interest. The tendency is
    `gridax.stress_divergence` of ``nu_S``: it conserves momentum in a periodic
    box and never adds kinetic energy, whatever ``C_S``.

    Forward Euler is stable for ``Δt ≤ Δ² / (4 max nu_S)``; ``nu_S`` changes with
    the flow, so the bound does too.

    The grid is a leaf, like the grids of the other terms, so ``eqx.filter_grad``
    gives its spacing arrays non-zero gradients and an optimiser over every
    inexact array would move the grid. Train only the coefficient: select them with
    ``eqx.partition`` and a filter that is true on those leaves
    (`sesmax_core.trainable_mask` leaves out only leaves under ``NonTrainable``,
    so it does not exclude the grid on its own).

    Attributes:
        coefficient: The Smagorinsky constant ``C_S`` (about 0.1 to 0.2), a
            leaf (a number is stored as an array).
        grid: A 2-D Cartesian C-grid.
        fields: The names of the velocities, ``u`` at U and ``v`` at V.
        wall: ``"closed"`` for a box with free-slip walls (the default), or
            ``"periodic"`` for a doubly periodic box, whose ghost rings the
            term fills itself.
        floor: The guard ``ε`` [1/s] under the square root.
        mask: The wet cells of ``grid``, or ``None``; closed walls only.

    Examples:
        >>> import equinox as eqx
        >>> import gridax
        >>> import jax.numpy as jnp
        >>> from sesmax_param.parameterizations import Smagorinsky
        >>> class Flow(eqx.Module):
        ...     u: jnp.ndarray
        ...     v: jnp.ndarray
        >>> grid = gridax.CartesianCGrid2D.from_interior(4, 4, 4.0, 4.0)
        >>> x = jnp.broadcast_to(jnp.asarray(grid.coords("x", at="U")), grid.shape)
        >>> closure = Smagorinsky(0.2, grid=grid, wall="periodic")
        >>> float(abs(closure(0.0, Flow(u=jnp.ones(grid.shape), v=0 * x)).u).max())
        0.0
        >>> float(closure.viscosity(Flow(u=0 * x, v=0 * x)).max()) < 1e-11
        True
    """

    coefficient: Float[Array, ""] = eqx.field(converter=as_parameter)
    grid: CartesianCGrid2D
    fields: tuple[str, ...] = eqx.field(static=True, default=("u", "v"))
    wall: Wall = eqx.field(static=True, default="closed")
    floor: float = eqx.field(static=True, default=1e-10)
    mask: Mask2D | None = None

    def __check_init__(self) -> None:
        """Reject bad fields, an unknown wall, a periodic mask, a negative floor."""
        _check(self.fields, self.wall, self.mask, "Smagorinsky")
        if not self.floor >= 0:
            raise ValueError(
                f"Smagorinsky floor must be >= 0, got {self.floor!r}; it is the "
                "guard ε [1/s] in √(‖S‖² + ε²), far below the strains of interest."
            )

    def viscosity(self, state: PyTree) -> Float[Array, "Ny Nx"]:
        """The Smagorinsky viscosity ``nu_S = (C_S Δ)² ‖S‖`` at T, zero ghost ring."""
        u, v = _velocity(state, self.fields, self.grid, self.wall, self.mask)
        grid = self.grid
        # D_T = δₓu - δ_y v   at T   (Ny, Nx)
        tension = gridax.tensor_strain(u, v, grid, mask=self.mask)
        # D_S = δₓv + δ_y u   at X   (Ny, Nx)
        shear = gridax.shear_strain(u, v, grid, mask=self.mask)
        if self.wall == "periodic":
            # the corners on the south and west edges are in the ghost ring
            shear = gridax.fill_ghosts(shear, grid, _PERIODIC, stagger="X")
        # ⟨D_S²⟩, the mean over the four corners of each cell   at T   (Ny, Nx)
        shear2 = gridax.interpolate(shear**2, grid, src="X", dst="T", mask=self.mask)
        # ‖S‖ = √(D_T² + ⟨D_S²⟩ + ε²)   at T   (Ny, Nx)
        norm = jnp.sqrt(tension**2 + shear2 + self.floor**2)
        delta2 = grid.spacing("x") * grid.spacing("y")
        # nu_S = (C_S Δ)² ‖S‖, zero in the ghost ring   (Ny, Nx)
        nu = self.coefficient**2 * delta2 * norm
        return interior(gridax.interior(nu, grid), nu)

    def __call__(self, t: float, state: PyTree, args: PyTree | None = None) -> PyTree:
        """The tendency ``∇·(2 nu_S E)`` of ``(u, v)``, zero in every other field."""
        nu = self.viscosity(state)
        return _stress(state, nu, self.fields, self.grid, self.wall, self.mask)


class LearnedViscosity(Parameterization):
    """A learned eddy viscosity: ``∇·(2 nu E)`` with ``nu = softplus(g(u, v; θ))``.

    The network sees the velocities stacked into channels, ``x = [u, v]`` of
    shape ``(2, Ny, Nx)`` with their ghost rings (filled first in a periodic
    box), and gives one value per cell, ``(Ny, Nx)``; ``softplus`` makes it a
    viscosity ``nu ≥ 0`` at T. Since the stress is built from ``nu`` and not
    learned itself, the closure has the two properties of a formula such as
    `Smagorinsky` by construction: it conserves momentum in a periodic box and
    never adds kinetic energy, whatever the weights. A network that should
    learn backscatter needs another term.

    The network is any callable (no networks library is a dependency); an
    Equinox module keeps its weights as leaves of the term, so
    ``eqx.filter_grad`` reaches them, and ``with_prior`` puts a prior on one.

    The grid is a leaf, like the grids of the other terms, so ``eqx.filter_grad``
    gives its spacing arrays non-zero gradients and an optimiser over every
    inexact array would move the grid. Train only the network: select them with
    ``eqx.partition`` and a filter that is true on those leaves
    (`sesmax_core.trainable_mask` leaves out only leaves under ``NonTrainable``,
    so it does not exclude the grid on its own).

    Attributes:
        network: The map ``(2, Ny, Nx) → (Ny, Nx)`` before the softplus.
        grid: A 2-D Cartesian C-grid.
        fields: The names of the velocities, ``u`` at U and ``v`` at V.
        wall: ``"closed"`` (the default) or ``"periodic"``, as in `Smagorinsky`.
        mask: The wet cells of ``grid``, or ``None``; closed walls only.

    Examples:
        >>> import equinox as eqx
        >>> import gridax
        >>> import jax
        >>> import jax.numpy as jnp
        >>> from sesmax_param.parameterizations import LearnedViscosity
        >>> class Flow(eqx.Module):
        ...     u: jnp.ndarray
        ...     v: jnp.ndarray
        >>> grid = gridax.CartesianCGrid2D.from_interior(4, 4, 4.0, 4.0)
        >>> net = eqx.nn.Conv2d(2, 1, 3, padding=1, key=jax.random.key(0))
        >>> closure = LearnedViscosity(lambda x: net(x)[0], grid=grid)
        >>> u, v = jax.random.normal(jax.random.key(1), (2, *grid.shape))
        >>> bool(closure.viscosity(Flow(u=u, v=v)).min() >= 0.0)
        True
    """

    network: Callable[..., Array]
    grid: CartesianCGrid2D
    fields: tuple[str, ...] = eqx.field(static=True, default=("u", "v"))
    wall: Wall = eqx.field(static=True, default="closed")
    mask: Mask2D | None = None

    def __check_init__(self) -> None:
        """Reject bad fields, an unknown wall, a periodic mask."""
        _check(self.fields, self.wall, self.mask, "LearnedViscosity")

    def viscosity(self, state: PyTree) -> Float[Array, "Ny Nx"]:
        """The viscosity ``nu = softplus(g([u, v]))`` at T, zero ghost ring."""
        u, v = _velocity(state, self.fields, self.grid, self.wall, self.mask)
        # x = [u, v]   (2, Ny, Nx)
        x = jnp.stack([u, v])
        y = self.network(x)
        if y.shape != u.shape:
            raise ValueError(
                f"LearnedViscosity's network returned shape {y.shape}; it must be "
                f"{u.shape}, one viscosity per cell of the grid, ghost ring included."
            )
        # nu = softplus(y) ≥ 0, zero in the ghost ring   (Ny, Nx)
        nu = jax.nn.softplus(y)
        return interior(gridax.interior(nu, self.grid), nu)

    def __call__(self, t: float, state: PyTree, args: PyTree | None = None) -> PyTree:
        """The tendency ``∇·(2 nu E)`` of ``(u, v)``, zero in every other field."""
        nu = self.viscosity(state)
        return _stress(state, nu, self.fields, self.grid, self.wall, self.mask)
