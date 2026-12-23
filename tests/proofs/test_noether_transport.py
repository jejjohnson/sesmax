"""What the convection, diffusion and Burgers models keep, lose and never change.

The energies are those that ``diagnose`` reports. On an interval of 3 cells and in a
box of 3 x 3 cells.
"""

from __future__ import annotations

from typing import Any

import pytest


pytest.importorskip("noether")

import jax.numpy as jnp

from sesmax_testing import Burgers2DTermModel

from . import _toys as toys
from ._scalars import claim
from ._toys import filled, inside, rate_of, squared_slopes, with_leaves


LINE = {"u": (3,)}
BOX = {"u": (3, 3)}
FLOW = {"u": (3, 3), "v": (3, 3)}


def _total(model: Any, name: str = "u", **fields: Any) -> Any:
    """The tendency of a field, summed over the cells inside."""
    tendency = getattr(model.vector_field(0.0, filled(model, **fields)), name)
    return jnp.sum(tendency[(slice(1, -1),) * tendency.ndim])


@claim("dx", "nu", "c", shapes=LINE, positive=("dx",))
def line_keeps_its_total(dx, nu, c, u):
    """∑ ∂ₜu = 0 in diffusion, both convections and Burgers."""
    diffusion = with_leaves(toys.DIFFUSION_1D, dx, nu=nu)
    linear = with_leaves(toys.LINEAR_CONVECTION_1D, dx, c=c)
    convection = with_leaves(toys.CONVECTION_1D, dx)
    burgers = with_leaves(toys.BURGERS_1D, dx, nu=nu)
    return (
        _total(diffusion, u=u)
        + 2.0 * _total(linear, u=u)
        + 3.0 * _total(convection, u=u)
        + 5.0 * _total(burgers, u=u)
    )


@claim("dx", "dy", "nu", "cx", "cy", shapes=BOX, positive=("dx", "dy"))
def box_keeps_its_total(dx, dy, nu, cx, cy, u):
    """∑ ∂ₜu = 0 in diffusion and in linear convection."""
    diffusion = with_leaves(toys.DIFFUSION_2D, dx, dy, nu=nu)
    linear = with_leaves(toys.LINEAR_CONVECTION_2D, dx, dy, cx=cx, cy=cy)
    return _total(diffusion, u=u) + 2.0 * _total(linear, u=u)


@claim("dx", "nu", shapes=LINE, positive=("dx",))
def diffusion_on_a_line_smooths(dx, nu, u):
    """dE/dt = −ν ∑ (∂ₓu)² Δx."""
    model = with_leaves(toys.DIFFUSION_1D, dx, nu=nu)
    state = filled(model, u=u)
    return rate_of(model, state, "energy") + nu * squared_slopes(state.u, dx) * dx


@claim("dx", "nu", shapes=LINE, positive=("dx",))
def diffusion_loses_through_the_walls(dx, nu, u):
    """dE/dt between walls held at 0, half a cell away from the outer cells."""
    model = with_leaves(toys.DIFFUSION_1D_WALLS, dx, nu=nu)
    inner = jnp.sum((u[1:] - u[:-1]) ** 2)
    walls = 2.0 * (u[0] ** 2 + u[-1] ** 2)
    return rate_of(model, filled(model, u=u), "energy") + nu * (inner + walls) / dx


@claim("dx", "dy", "nu", shapes=BOX, positive=("dx", "dy"))
def diffusion_in_a_box_smooths(dx, dy, nu, u):
    """dE/dt = −ν ∑ |∇u|² ΔA."""
    model = with_leaves(toys.DIFFUSION_2D, dx, dy, nu=nu)
    state = filled(model, u=u)
    loss = nu * squared_slopes(state.u, dx, dy) * dx * dy
    return rate_of(model, state, "energy") + loss


@claim("dx", "c", shapes=LINE, positive=("dx",))
def linear_convection_on_a_line_keeps_its_energy(dx, c, u):
    """dE/dt = 0."""
    model = with_leaves(toys.LINEAR_CONVECTION_1D, dx, c=c)
    return rate_of(model, filled(model, u=u), "energy")


@claim("dx", "dy", "cx", "cy", shapes=BOX, positive=("dx", "dy"))
def linear_convection_in_a_box_keeps_its_energy(dx, dy, cx, cy, u):
    """dE/dt = 0."""
    model = with_leaves(toys.LINEAR_CONVECTION_2D, dx, dy, cx=cx, cy=cy)
    return rate_of(model, filled(model, u=u), "energy")


@claim("dx", shapes=LINE, positive=("dx", "u"), never_positive=True)
def upwind_convection_never_gains_energy(dx, u):
    """dE/dt ≤ 0 with the default upwind flux, when the flow is all to the right."""
    model = with_leaves(toys.CONVECTION_1D_UPWIND, dx)
    return rate_of(model, filled(model, u=u), "energy")


@claim("dx", "nu", shapes=LINE | {"w": (3,)}, positive=("dx",))
def burgers_on_a_line_is_convection_and_diffusion(dx, nu, u, w):
    """∂ₜu = −∂ₓ(u²/2) + ν ∂ₓₓu, at every cell."""
    parts = (
        with_leaves(toys.CONVECTION_1D, dx),
        with_leaves(toys.DIFFUSION_1D, dx, nu=nu),
    )
    whole = with_leaves(toys.BURGERS_1D, dx, nu=nu)
    both = sum(m.vector_field(0.0, filled(m, u=u)).u for m in parts)
    one = whole.vector_field(0.0, filled(whole, u=u)).u
    return jnp.sum(w * (one - both)[1:-1])


WEIGHTS = {"a": (3, 3), "b": (3, 3)}


@claim("dx", "dy", "nu", shapes=FLOW | WEIGHTS, positive=("dx", "dy"))
def burgers_from_terms_is_burgers(dx, dy, nu, u, v, a, b):
    """The sum of the terms gives ∂ₜu and ∂ₜv of the model written in one piece."""
    model = with_leaves(toys.BURGERS_2D, dx, dy, nu=nu)
    terms = Burgers2DTermModel.from_model(model)
    state = filled(model, u=u, v=v)
    one, sums = model.vector_field(0.0, state), terms.vector_field(0.0, state)
    return jnp.sum(a * inside(one.u - sums.u) + b * inside(one.v - sums.v))


@claim("dx", "dy", "c", shapes={"v": (3, 3)}, positive=("dx", "dy"))
def flow_carries_a_uniform_field_unchanged(dx, dy, c, v):
    """∂ₜu = 0 where u = c everywhere, though the flow (c, v) diverges."""
    model = with_leaves(toys.CONVECTION_2D, dx, dy)
    state = filled(model, u=c * jnp.ones((3, 3)), v=v)
    return model.vector_field(0.0, state).u[1, 1]


@claim("a", "b", false=True)
def centred_convection_keeps_its_energy(a, b):
    """False: the flux ū²/2 does not conserve the energy, for any order of cells."""
    model = with_leaves(toys.CONVECTION_1D)
    return rate_of(model, filled(model, u=jnp.stack([a, b, 0.0 * a])), "energy")
