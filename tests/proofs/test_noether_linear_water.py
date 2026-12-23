"""The energy and the turning of the shallow-water testing models.

On an interval of 3 cells and in a box of 3 x 3 cells.
"""

from __future__ import annotations

from typing import Any

import pytest


pytest.importorskip("noether")

import jax.numpy as jnp

from sesmax_testing import LinearSWM2DTermModel

from . import _toys as toys
from ._scalars import claim
from ._toys import filled, inside, rate_of, squared_slopes, with_leaves


LINE = {"h": (3,), "u": (3,), "v": (3,)}
BOX = {"h": (3, 3), "u": (3, 3), "v": (3, 3)}
WAVES = ("g", "H", "f")
FRICTION = ("nu", "kappa")


@claim("dx", *WAVES, *FRICTION, shapes=LINE, positive=("dx",))
def linear_water_on_a_line_loses_to_friction(dx, g, H, f, nu, kappa, h, u, v):
    """dE/dt = −H ∑ (κ |u|² + ν |∂ₓu|²) Δx: waves and rotation keep the energy."""
    model = with_leaves(toys.LINEAR_WATER_1D, dx, g=g, H=H, f=f, nu=nu, kappa=kappa)
    state = filled(model, h=h, u=u, v=v)
    drag = kappa * jnp.sum(u**2 + v**2)
    viscous = nu * (squared_slopes(state.u, dx) + squared_slopes(state.v, dx))
    return rate_of(model, state, "energy") + H * (drag + viscous) * dx


@claim("dx", "dy", *WAVES, shapes=BOX, positive=("dx", "dy"))
def linear_water_in_a_box_keeps_its_energy(dx, dy, g, H, f, h, u, v):
    """dE/dt = 0 without friction; f + β y would jump at the periodic edge."""
    model = with_leaves(toys.LINEAR_WATER_2D, dx, dy, g=g, H=H, f=f, beta=0.0)
    return rate_of(model, filled(model, h=h, u=u, v=v), "energy")


@claim("dx", "dy", *WAVES, "beta", shapes=BOX, positive=("dx", "dy"))
def linear_water_between_walls_keeps_its_energy(dx, dy, g, H, f, beta, h, u, v):
    """dE/dt = 0 in a closed basin on a β-plane."""
    model = with_leaves(toys.LINEAR_WATER_2D_WALLS, dx, dy, g=g, H=H, f=f, beta=beta)
    return rate_of(model, filled(model, h=h, u=u, v=v), "energy")


@claim(
    "dx", "dy", *FRICTION, "H", shapes={"u": (3, 3), "v": (3, 3)}, positive=("dx", "dy")
)
def linear_water_in_a_box_loses_to_friction(dx, dy, nu, kappa, H, u, v):
    """dE/dt = −H ∑ (κ |u|² + ν |∇u|²) ΔA, over a flat surface."""
    model = with_leaves(toys.LINEAR_WATER_2D, dx, dy, H=H, nu=nu, kappa=kappa)
    state = filled(model, h=0.0 * u, u=u, v=v)
    drag = kappa * jnp.sum(u**2 + v**2)
    slopes = squared_slopes(state.u, dx, dy) + squared_slopes(state.v, dx, dy)
    return rate_of(model, state, "energy") + H * (drag + nu * slopes) * dx * dy


@claim("dx", shapes=LINE, positive=("dx",))
def water_on_a_line_keeps_its_mass(dx, h, u, v):
    """d(mass)/dt = 0 in the nonlinear model."""
    model = with_leaves(toys.WATER_1D, dx)
    return rate_of(model, filled(model, h=h, u=u, v=v), "mass")


def _turning(model: Any, h: Any, u: Any, v: Any) -> tuple[Any, Any]:
    """∂ₜu and ∂ₜv of a uniform flow, at one point."""
    ones = jnp.ones([n - 2 for n in model.grid.shape])
    tendency = model.vector_field(
        0.0, filled(model, h=h * ones, u=u * ones, v=v * ones)
    )
    point = (1,) * ones.ndim
    return tendency.u[point], tendency.v[point]


@claim("g", "H", "f", "h", "u", "v", shapes={"a": (3,), "b": (3,)})
def uniform_test_flows_turn(g, H, f, h, u, v, a, b):
    """∂ₜu = f v and ∂ₜv = −f u in the three models, with free weights."""
    leaves = {"g": g, "f": f}
    models = [
        with_leaves(toys.LINEAR_WATER_1D, H=H, **leaves),
        with_leaves(toys.WATER_1D, **leaves),
        with_leaves(toys.LINEAR_WATER_2D, H=H, beta=0.0, **leaves),
    ]
    turning = [_turning(model, h, u, v) for model in models]
    return sum(
        a[i] * (along_x - f * v) + b[i] * (along_y + f * u)
        for i, (along_x, along_y) in enumerate(turning)
    )


LEAVES = (*WAVES, "beta", *FRICTION)
WEIGHTS = {"a": (3, 3), "b": (3, 3), "c": (3, 3)}


@claim("dx", "dy", *LEAVES, shapes=BOX | WEIGHTS, positive=("dx", "dy"))
def linear_water_from_terms_is_linear_water(
    dx, dy, g, H, f, beta, nu, kappa, h, u, v, a, b, c
):
    """The sum of the terms gives the tendency of the model written in one piece."""
    leaves = {"g": g, "H": H, "f": f, "beta": beta, "nu": nu, "kappa": kappa}
    model = with_leaves(toys.LINEAR_WATER_2D, dx, dy, **leaves)
    terms = LinearSWM2DTermModel.from_model(model)
    state = filled(model, h=h, u=u, v=v)
    one, sums = model.vector_field(0.0, state), terms.vector_field(0.0, state)
    off = a * inside(one.h - sums.h) + b * inside(one.u - sums.u)
    return jnp.sum(off + c * inside(one.v - sums.v))


@claim("v", false=True)
def speed_across_the_line_adds_no_energy(v):
    """False: the nonlinear model does not carry v, so v² h changes where h does."""
    model = with_leaves(toys.WATER_1D, f=0.0)
    flow = {"h": jnp.ones(3), "u": jnp.asarray([0.0, 1.0, 0.0])}
    across = v * jnp.asarray([0.0, 1.0, 0.0])
    with_v = rate_of(model, filled(model, v=across, **flow), "energy")
    return with_v - rate_of(model, filled(model, v=0.0 * across, **flow), "energy")
