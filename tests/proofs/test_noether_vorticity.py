"""The vorticity model, with its streamfunction given rather than solved for.

noether cannot read a Fourier transform, so the solve of ∇²ψ = −ω is replaced by a
free ψ. In a periodic box of 3 x 3 cells, and in a channel with 3 rows between its
walls.
"""

from __future__ import annotations

from typing import Any

import pytest


pytest.importorskip("noether")

import jax.numpy as jnp
from gridax import BC, fill_ghosts

from . import _toys as toys
from ._scalars import claim
from ._toys import carried_by, with_leaves


def _channel(push: Any, dy: Any, nu: Any) -> Any:
    """The channel, driven by the pressure gradient ``push``."""
    model = with_leaves(toys.CHANNEL, 1.0, dy, nu=nu)
    # a static field, which equinox warns about when it is given a free number
    object.__setattr__(model, "pressure_gradient", push)
    return model


def _around(model: Any, field: Any) -> Any:
    """A field on the cells inside, with its periodic ghosts."""
    return fill_ghosts(jnp.pad(field, 1), model.grid, BC.periodic())


BOX = {"psi": (3, 3), "omega": (3, 3)}


@claim("dx", "dy", shapes={"psi": (3, 3)}, positive=("dx", "dy"))
def velocity_has_the_vorticity_of_the_solve(dx, dy, psi):
    """∂ₓv − ∂ᵧu = −∇²ψ, the ω of the equation that the solve inverts."""
    model = with_leaves(toys.VORTICITY, dx, dy)
    psi = _around(model, psi)
    u, v = model._velocity_from_psi(psi)
    curl = (v[2, 2] - v[2, 1]) / dx - (u[2, 2] - u[1, 2]) / dy
    return curl + model.ops.laplacian(psi)[2, 2]


@claim("dx", "dy", "nu", shapes=BOX, positive=("dx", "dy"))
def periodic_vorticity_keeps_its_total(dx, dy, nu, psi, omega):
    """∑ ∂ₜω = 0, whatever flow carries it."""
    model = with_leaves(toys.VORTICITY, dx, dy, nu=nu)
    rate = carried_by(model, _around(model, psi), _around(model, omega))
    return jnp.sum(rate.omega[1:-1, 1:-1])


@claim("dx", "dy", "nu", "c", shapes={"psi": (3, 3)}, positive=("dx", "dy"))
def flow_carries_uniform_vorticity_unchanged(dx, dy, nu, c, psi):
    """∂ₜω = 0 where ω = c everywhere: the flow from ψ has no divergence."""
    model = with_leaves(toys.VORTICITY, dx, dy, nu=nu)
    omega = _around(model, c * jnp.ones((3, 3)))
    return carried_by(model, _around(model, psi), omega).omega[1, 1]


@claim("dy", "nu", "push", "b", shapes={"a": (3,), "psi": (6,)}, positive=("dy", "nu"))
def poiseuille_flow_is_steady(dy, nu, push, a, b, psi):
    """∂ₜω = 0 and ∂ₜQ = 0 at ω = G (y − Ly/2) / ν, for any ψ(y), with free weights.

    Row 0 and row 4 are the walls, and row 5 is a ghost.
    """
    model = _channel(push, dy, nu)
    across = jnp.ones((1, 5))
    omega = push / nu * (jnp.arange(6.0) - 2.0)[:, None] * dy * across
    rate = carried_by(model, psi[:, None] * across, omega)
    return jnp.sum(a * rate.omega[1:4, 1]) + b * rate.flux


@claim("nu", "push", false=True, positive=("nu",))
def channel_at_rest_stays_at_rest(nu, push):
    """False: the pressure gradient sets a channel at rest in motion."""
    model = _channel(push, 1.0, nu)
    still = jnp.zeros((6, 5))
    return carried_by(model, still, still).flux
