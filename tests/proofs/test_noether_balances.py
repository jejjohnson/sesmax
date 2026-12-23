"""Balances that hold at a point of the shallow-water models.

A uniform flow over a flat bottom turns with the rotation and does nothing else, and
each layer of the layered model carries its mass as the one-layer model does. In
periodic boxes of 2 x 2 cells, with 1 or 2 layers.
"""

from __future__ import annotations

from typing import Any

import pytest


pytest.importorskip("noether")

import jax.numpy as jnp

from ._models import ONE_LAYER, TWO_LAYERS, state_of, with_leaves
from ._scalars import claim


def _turning(model: Any, h: Any, u: Any, v: Any) -> tuple[Any, Any]:
    """∂ₜu and ∂ₜv of a uniform flow, at one point of each layer."""
    ones = jnp.ones((2, 2))
    fields = [jnp.multiply.outer(value, ones) for value in (h, u, v)]
    tendency = model.dynamics(0.0, state_of(model, *fields))
    points = tendency.zonal_velocity, tendency.meridional_velocity
    return points[0][..., 1, 1], points[1][..., 1, 1]


@claim("f", "g", "h", "u", "v", "a", "b", positive=("h",))
def uniform_flow_turns(f, g, h, u, v, a, b):
    """∂ₜu = f v and ∂ₜv = −f u, with free weights a and b."""
    model = with_leaves(ONE_LAYER[2, 2], g=g, f=f, beta=0.0)
    along_x, along_y = _turning(model, h, u, v)
    return a * (along_x - f * v) + b * (along_y + f * u)


LAYERS = {name: (2,) for name in ("g", "H", "h", "u", "v", "a", "b")}


@claim("f", shapes=LAYERS, positive=("h",))
def uniform_layers_turn(f, g, H, h, u, v, a, b):
    """∂ₜuₖ = f vₖ and ∂ₜvₖ = −f uₖ, whatever the other layer does (by hand)."""
    model = with_leaves(TWO_LAYERS[2, 2], g=g, H=H, f=f, beta=0.0)
    along_x, along_y = _turning(model, h, u, v)
    return jnp.sum(a * (along_x - f * v) + b * (along_y + f * u))


@claim("f", "u", false=True)
def uniform_flow_goes_straight(f, u):
    """False: with rotation, a flow along x turns to −y."""
    model = with_leaves(ONE_LAYER[2, 2], f=f, beta=0.0)
    return _turning(model, jnp.ones(()), u, 0.0 * u)[1]


FLOW = {"h": (2, 2, 2), "u": (2, 2, 2), "v": (2, 2, 2), "w": (2,)}


@claim("dx", "dy", shapes=FLOW, positive=("dx", "dy", "h"))
def each_layer_carries_its_mass(dx, dy, h, u, v, w):
    """∂ₜhₖ = −∇·(hₖ uₖ) at a cell, with the flux of the one-layer model."""
    layered = with_leaves(TWO_LAYERS[2, 2], dx, dy)
    single = with_leaves(ONE_LAYER[2, 2], dx, dy)
    both = layered.dynamics(0.0, state_of(layered, h, u, v)).thickness[:, 1, 1]
    ones = [
        single.dynamics(0.0, state_of(single, h[k], u[k], v[k])).thickness[1, 1]
        for k in range(2)
    ]
    return jnp.sum(w * (both - jnp.stack(ones)))
