"""What the drag and the viscosity take out of the shallow-water models.

The drag takes kinetic energy. The viscosity lowers ∑ (u² + v²), which is not the
energy where the thickness varies. On 3 x 3 cells of a periodic box for the
viscosity and 2 x 2 for the drag, with 1 or 2 layers.
"""

from __future__ import annotations

from typing import Any

import pytest


pytest.importorskip("noether")

import jax
import jax.numpy as jnp

from ._models import ONE_LAYER, TWO_LAYERS, inside, state_of, total_energy, with_leaves
from ._scalars import claim


CELLS = ("dx", "dy")
FLOW = {"u": (3, 3), "v": (3, 3)}


def _energy_rate(model: Any, term: str, h: Any, u: Any, v: Any) -> Any:
    """dE/dt of the reported energy, from one term of the tendency."""
    push = getattr(model, term)(0.0, state_of(model, h, u, v))
    rates = inside(push.zonal_velocity), inside(push.meridional_velocity)
    return jax.jvp(
        lambda u, v: total_energy(model, state_of(model, h, u, v)), (u, v), rates
    )[1]


def _kinetic(model: Any, h: Any, u: Any, v: Any) -> Any:
    """What the flow adds to the reported energy."""
    moving = total_energy(model, state_of(model, h, u, v))
    return moving - total_energy(model, state_of(model, h))


DRAGGED = {"h": (2, 2), "u": (2, 2), "v": (2, 2)}


@claim(*CELLS, "g", "kappa", shapes=DRAGGED, positive=CELLS)
def drag_takes_twice_the_kinetic_energy(dx, dy, g, kappa, h, u, v):
    """dE/dt = −2 κ ∫ h K dA, which is ≤ 0 for κ ≥ 0 and h ≥ 0."""
    model = with_leaves(ONE_LAYER[2, 2], dx, dy, g=g, kappa=kappa)
    rate = _energy_rate(model, "drag", h, u, v)
    return rate + 2.0 * kappa * _kinetic(model, h, u, v)


LAYERS = {"h": (2, 2, 2), "u": (2, 2, 2), "v": (2, 2, 2), "g": (2,)}


@claim(*CELLS, "kappa", shapes=LAYERS, positive=CELLS)
def layered_drag_acts_on_the_bottom(dx, dy, kappa, h, u, v, g):
    """dE/dt = −2 κ ∫ h K dA of the bottom layer, whatever the top one does."""
    model = with_leaves(TWO_LAYERS[2, 2], dx, dy, g=g, kappa=kappa)
    rate = _energy_rate(model, "drag", h, u, v)
    bottom = jnp.array([0.0, 1.0])[:, None, None]
    return rate + 2.0 * kappa * _kinetic(model, h, bottom * u, bottom * v)


def _work(model: Any, h: Any, u: Any, v: Any) -> Any:
    """∑ (u ∂ₜu + v ∂ₜv) of the viscosity."""
    push = model.viscosity(0.0, state_of(model, h, u, v))
    along = jnp.sum(u * inside(push.zonal_velocity))
    return along + jnp.sum(v * inside(push.meridional_velocity))


@claim(*CELLS, "nu", shapes=FLOW, positive=CELLS)
def viscosity_takes_the_squared_shear(dx, dy, nu, u, v):
    """∑ (u ∂ₜu + v ∂ₜv) = −ν ∑ (|∇u|² + |∇v|²), which is ≤ 0 for ν ≥ 0."""
    model = with_leaves(ONE_LAYER[3, 3], dx, dy, nu=nu)
    slopes = [
        (jnp.roll(field, -1, axis=axis) - field) / step
        for field in (u, v)
        for axis, step in ((1, dx), (0, dy))
    ]
    squares = sum(jnp.sum(slope**2) for slope in slopes)
    return _work(model, jnp.ones((3, 3)), u, v) + nu * squares


@claim(*CELLS, "nu", shapes={"u": (2, 3, 3), "v": (2, 3, 3)}, positive=CELLS)
def layered_viscosity_is_that_of_one_layer(dx, dy, nu, u, v):
    """ν ∇²u of each layer is what the one-layer model gives it, at one point."""
    layered = with_leaves(TWO_LAYERS[3, 3], dx, dy, nu=nu)
    single = with_leaves(ONE_LAYER[3, 3], dx, dy, nu=nu)
    both = layered.viscosity(0.0, state_of(layered, jnp.ones((2, 3, 3)), u, v))
    residual = 0.0
    for layer in range(2):
        flow = u[layer], v[layer]
        one = single.viscosity(0.0, state_of(single, jnp.ones((3, 3)), *flow))
        for name in ("zonal_velocity", "meridional_velocity"):
            apart = getattr(both, name)[layer, 1, 1] - getattr(one, name)[1, 1]
            residual += apart
    return residual


@claim("h", "u", positive=("h",), never_positive=True, false=True)
def viscosity_never_raises_the_energy(h, u):
    """False: ν ∇²u leaves the thickness out.

    A jet over thin water speeds up the slow flow of the deep water beside it, and
    ∫ h K dA grows once that is more than 14 times as deep.
    """
    model = with_leaves(ONE_LAYER[3, 3], nu=1.0)
    depth = jnp.ones((3, 3)).at[1].set(1.0 + h)
    jet = jnp.zeros((3, 3)).at[0].set(u).at[1].set(0.25 * u)
    return _energy_rate(model, "viscosity", depth, jet, 0.0 * jet)
