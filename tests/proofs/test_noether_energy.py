"""The momentum equation and the energy of the shallow-water models agree.

With the thickness as its variable, the energy that ``diagnose`` reports has the
slope ∂E/∂hₖ = Kₖ + pₖ, the Bernoulli potential whose gradient drives the flow.
A pressure or an energy that is wrong on its own breaks this. The boxes are
periodic, with a line of 3 cells along the gradient, over any seabed and with 1 or
2 layers. The flow there has no vorticity and no rotation, so only that gradient
acts. The rotation, which does no work, and the mass flux join it in the budget of
the whole dynamics of one layer.
"""

from __future__ import annotations

from typing import Any

import pytest


pytest.importorskip("noether")

import jax
import jax.numpy as jnp

from ._models import ONE_LAYER, TWO_LAYERS, inside, state_of, total_energy, with_leaves
from ._scalars import claim


def _mismatch(
    model: Any, axis: str, h: Any, flow: Any, weight: Any, energy: Any = total_energy
) -> Any:
    """Σₖ wₖ (∂ₜuₖ + ∂ₓ(∂E/∂hₖ)/(Δx Δy)) at a face, or the same along y.

    It is zero for every w only if it is zero in each layer.
    """
    # a line along x is one row, and a line along y one column
    row = (slice(None), None) if axis == "x" else (..., None)
    h, flow = (jnp.atleast_2d(field) for field in (h, flow))
    layered = model is not None and hasattr(model, "strat")
    fields = [field[row] if layered else field[row][0] for field in (h, flow)]
    velocity = {"u" if axis == "x" else "v": fields[1]}
    state = state_of(model, fields[0], **velocity)
    tendency = model.dynamics(0.0, state)
    push = tendency.zonal_velocity if axis == "x" else tendency.meridional_velocity
    first = (..., 0, 0)
    after = (..., 0, 1) if axis == "x" else (..., 1, 0)
    # E in the direction w at the cell after the face, and −w at the one before
    bump = jnp.zeros_like(fields[0]).at[after].set(weight).at[first].set(-weight)
    _, slope = jax.jvp(
        lambda thickness: energy(model, state_of(model, thickness, **velocity)),
        (fields[0],),
        (bump,),
    )
    dx, dy = model.grid.spacing("x"), model.grid.spacing("y")
    along = dx if axis == "x" else dy
    return jnp.sum(weight * inside(push)[first]) + slope / (dx * dy * along)


ONE = {"h": (3,), "u": (3,), "b": (3,)}
TWO = {"h": (2, 3), "u": (2, 3), "b": (3,), "g": (2,), "H": (2,), "w": (2,)}
CELLS = ("dx", "dy")


@claim("dx", "dy", "g", shapes=ONE, positive=(*CELLS, "h"))
def one_layer_bernoulli_along_x(dx, dy, g, h, u, b):
    """∂ₜu = −∂ₓ(∂E/∂h)"""
    model = with_leaves(ONE_LAYER[1, 3], dx, dy, g=g, f=0.0, beta=0.0, seabed=b[None])
    return _mismatch(model, "x", h, u, 1.0)


@claim("dx", "dy", "g", shapes=ONE, positive=(*CELLS, "h"))
def one_layer_bernoulli_along_y(dx, dy, g, h, u, b):
    """∂ₜv = −∂ᵧ(∂E/∂h)"""
    seabed = b[:, None]
    model = with_leaves(ONE_LAYER[3, 1], dx, dy, g=g, f=0.0, beta=0.0, seabed=seabed)
    return _mismatch(model, "y", h, u, 1.0)


@claim("dx", "dy", shapes=TWO, positive=(*CELLS, "h"))
def layered_bernoulli_along_x(dx, dy, h, u, b, g, H, w):
    """∂ₜuₖ = −∂ₓ(∂E/∂hₖ) in both layers"""
    model = with_leaves(
        TWO_LAYERS[1, 3], dx, dy, g=g, H=H, f=0.0, beta=0.0, seabed=b[None]
    )
    return _mismatch(model, "x", h, u, w)


@claim("dx", "dy", shapes=TWO, positive=(*CELLS, "h"))
def layered_bernoulli_along_y(dx, dy, h, u, b, g, H, w):
    """∂ₜvₖ = −∂ᵧ(∂E/∂hₖ) in both layers"""
    model = with_leaves(
        TWO_LAYERS[3, 1], dx, dy, g=g, H=H, f=0.0, beta=0.0, seabed=b[:, None]
    )
    return _mismatch(model, "y", h, u, w)


def _drift(model: Any, h: Any, u: Any, v: Any) -> Any:
    """dE/dt from the mass flux, the rotation and the pressure together."""
    push = model.dynamics(0.0, state_of(model, h, u, v))
    rates = push.thickness, push.zonal_velocity, push.meridional_velocity
    _, drift = jax.jvp(
        lambda *fields: total_energy(model, state_of(model, *fields)),
        (h, u, v),
        tuple(inside(rate) for rate in rates),
    )
    return drift


ROTATING = {"h": (1, 3), "u": (1, 3), "v": (1, 3), "b": (1, 3)}


@claim(*CELLS, "g", "f", shapes=ROTATING, positive=(*CELLS, "h"))
def dynamics_along_x_conserve_the_energy(dx, dy, g, f, h, u, v, b):
    """dE/dt = 0 over a seabed, with rotation, for a flow that varies along x."""
    model = with_leaves(ONE_LAYER[1, 3], dx, dy, g=g, f=f, beta=0.0, seabed=b)
    return _drift(model, h, u, v)


@claim(*CELLS, "g", "f", shapes=ROTATING, positive=(*CELLS, "h"))
def dynamics_along_y_conserve_the_energy(dx, dy, g, f, h, u, v, b):
    """dE/dt = 0 over a seabed, with rotation, for a flow that varies along y."""
    model = with_leaves(ONE_LAYER[3, 1], dx, dy, g=g, f=f, beta=0.0, seabed=b.T)
    return _drift(model, h.T, u.T, v.T)


@claim("bump", false=True)
def pressure_of_a_layer_alone(bump):
    """False: the bottom layer's own energy misses the weight of the one above."""
    model = with_leaves(TWO_LAYERS[1, 3], f=0.0, beta=0.0)
    h = 1.0 + bump * jnp.array([[0.0, 1.0, 0.0], [0.0, 0.0, 0.0]])

    def own(model: Any, state: Any) -> Any:
        return model.diagnose(state).energy[1]

    return _mismatch(model, "x", h, 0.0 * h, jnp.array([0.0, 1.0]), own)
