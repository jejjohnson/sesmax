"""A change of units of depth, length and time rescales each term as its unit says.

This is what makes the models free to run in any scales. A lost factor (a depth, a
Coriolis parameter, a cell size) breaks it, but a wrong sign or a wrong field of
the same unit does not: the balances and the energy see those. Depth has a unit of
its own, since the models are hydrostatic. In periodic boxes with a flat bottom but
for the energy, and with 1 or 2 layers.
"""

from __future__ import annotations

from typing import Any

import pytest


pytest.importorskip("noether")

import jax.numpy as jnp

from ._models import ONE_LAYER, TWO_LAYERS, inside, state_of, total_energy, with_leaves
from ._scalars import claim


UNITS = ("depth", "length", "time")


def _rescaled(
    units: tuple[Any, Any, Any], model: Any, fields: dict[str, Any], leaves: Any
) -> tuple[Any, Any, Any, Any]:
    """The model and its state in units of one, and the same flow in other units."""
    depth, length, time = units
    speed = length / time
    layered = hasattr(model, "strat")
    unit = {
        "dx": length,
        "dy": length,
        "g": speed**2 / depth,
        "H": depth,
        "f": 1.0 / time,
        "beta": 1.0 / (length * time),
        "nu": length**2 / time,
        "kappa": 1.0 / time,
        # the layered model divides its stress by the depth of the top layer
        "tau": speed / time * (depth if layered else 1.0),
        "pattern": 1.0,
        "seabed": depth,
        "h": depth,
        "u": speed,
        "v": speed,
    }
    other = with_leaves(model, **{name: unit[name] * leaves[name] for name in leaves})
    model = with_leaves(model, **leaves)
    scaled = {name: unit[name] * fields[name] for name in fields}
    return model, state_of(model, **fields), other, state_of(other, **scaled)


def _acceleration(
    term: str,
    units: Any,
    model: Any,
    fields: Any,
    leaves: Any,
    axes: str = "xy",
    weight: Any = 1.0,
) -> Any:
    """What a term gives the flow at one point in other units, less a unit of it.

    Summed over the ``axes``, and over the layers with a ``weight`` each.
    """
    _, length, time = units
    model, state, other, rescaled = _rescaled(units, model, fields, leaves)
    ones, others = getattr(model, term)(0.0, state), getattr(other, term)(0.0, rescaled)

    def total(tendency: Any) -> Any:
        pushes = {"x": tendency.zonal_velocity, "y": tendency.meridional_velocity}
        return sum(jnp.sum(weight * inside(pushes[axis])[..., 0, 0]) for axis in axes)

    return total(others) - length / time**2 * total(ones)


GRID = ("dx", "dy")
FLOW = {"h": (2, 2), "u": (2, 2), "v": (2, 2)}
PRESSED = {"h": (2, 1, 3), "u": (2, 1, 3), "g": (2,), "H": (2,)}
LAYERS = {**PRESSED, "b": (1, 3)}


@claim(*UNITS, *GRID, "g", "f", "beta", shapes=FLOW, positive=(*UNITS, *GRID, "h"))
def units_of_the_dynamics_along_x(depth, length, time, dx, dy, g, f, beta, h, u, v):
    """∂ₜu = q̄ (h̄ v)‾ − ∂ₓ(K + g h) is an acceleration."""
    leaves = {"dx": dx, "dy": dy, "g": g, "f": f, "beta": beta}
    fields = {"h": h, "u": u, "v": v}
    units = depth, length, time
    return _acceleration("dynamics", units, ONE_LAYER[2, 2], fields, leaves, "x")


@claim(*UNITS, *GRID, "g", "f", "beta", shapes=FLOW, positive=(*UNITS, *GRID, "h"))
def units_of_the_dynamics_along_y(depth, length, time, dx, dy, g, f, beta, h, u, v):
    """∂ₜv = −q̄ (h̄ u)‾ − ∂ᵧ(K + g h) is an acceleration (by hand)."""
    leaves = {"dx": dx, "dy": dy, "g": g, "f": f, "beta": beta}
    fields = {"h": h, "u": u, "v": v}
    units = depth, length, time
    return _acceleration("dynamics", units, ONE_LAYER[2, 2], fields, leaves, "y")


@claim(*UNITS, *GRID, shapes={**PRESSED, "w": (2,)}, positive=(*UNITS, *GRID, "h"))
def units_of_the_layered_pressure(depth, length, time, dx, dy, h, u, g, H, w):
    """So is the pressure that couples the layers, in a flow along x."""
    leaves = {"dx": dx, "dy": dy, "g": g, "H": H, "f": 0.0, "beta": 0.0}
    units = depth, length, time
    fields = {"h": h, "u": u}
    return _acceleration("dynamics", units, TWO_LAYERS[1, 3], fields, leaves, "x", w)


@claim(*UNITS, *GRID, "g", shapes=FLOW, positive=(*UNITS, *GRID))
def units_of_the_mass_flux(depth, length, time, dx, dy, g, h, u, v):
    """∂ₜh = −∇·(h u) is a depth per time."""
    fields = {"h": h, "u": u, "v": v}
    leaves = {"dx": dx, "dy": dy, "g": g}
    model, state, other, rescaled = _rescaled(
        (depth, length, time), ONE_LAYER[2, 2], fields, leaves
    )
    ones, others = (
        inside(m._mass_tendency(s.thickness, s.zonal_velocity, s.meridional_velocity))
        for m, s in ((model, state), (other, rescaled))
    )
    return others[0, 0] - depth / time * ones[0, 0]


@claim(*UNITS, "tau", "pattern", positive=UNITS)
def units_of_the_wind(depth, length, time, tau, pattern):
    """The wind of one layer is an acceleration."""
    fields = {"h": jnp.ones((2, 2))}
    leaves = {"tau": tau, "pattern": pattern}
    units = depth, length, time
    return _acceleration("wind", units, ONE_LAYER[2, 2], fields, leaves)


@claim(*UNITS, "tau", "pattern", shapes={"H": (2,)}, positive=(*UNITS, "H"))
def units_of_the_layered_wind(depth, length, time, tau, pattern, H):
    """The layered model divides its stress by the depth of the top layer."""
    fields = {"h": jnp.ones((2, 2, 2))}
    leaves = {"tau": tau, "pattern": pattern, "H": H}
    units = depth, length, time
    return _acceleration("wind", units, TWO_LAYERS[2, 2], fields, leaves)


@claim("depth", "tau", positive=("depth",), false=True)
def units_of_a_wind_per_layer(depth, tau):
    """False: the stress of one layer is not that of the layered model."""
    layered, single = (
        with_leaves(models[2, 2], tau=tau, pattern=1.0, **rest)
        for models, rest in (
            (TWO_LAYERS, {"H": depth * jnp.ones(2)}),
            (ONE_LAYER, {}),
        )
    )
    ones = jnp.ones((2, 2))
    push = layered.wind(0.0, state_of(layered, jnp.stack([ones, ones])))
    one = single.wind(0.0, state_of(single, ones))
    return push.zonal_velocity[0, 1, 1] - one.zonal_velocity[1, 1]


FRICTION = {"u": (3, 3), "v": (3, 3)}


@claim(*UNITS, *GRID, "nu", shapes=FRICTION, positive=(*UNITS, *GRID))
def units_of_the_viscosity(depth, length, time, dx, dy, nu, u, v):
    """ν ∇²u is an acceleration."""
    fields = {"h": jnp.ones((3, 3)), "u": u, "v": v}
    leaves = {"dx": dx, "dy": dy, "nu": nu}
    units = depth, length, time
    return _acceleration("viscosity", units, ONE_LAYER[3, 3], fields, leaves)


@claim(*UNITS, "kappa", shapes={"u": (2, 2, 2), "v": (2, 2, 2)}, positive=UNITS)
def units_of_the_layered_drag(depth, length, time, kappa, u, v):
    """−κ u is an acceleration."""
    fields = {"h": jnp.ones((2, 2, 2)), "u": u, "v": v}
    units = depth, length, time
    return _acceleration("drag", units, TWO_LAYERS[2, 2], fields, {"kappa": kappa})


def _energy(units: Any, model: Any, fields: Any, leaves: Any) -> Any:
    """The energy in other units, less a unit of the energy."""
    depth, length, time = units
    model, state, other, rescaled = _rescaled(units, model, fields, leaves)
    unit = depth * length**4 / time**2
    return total_energy(other, rescaled) - unit * total_energy(model, state)


@claim(*UNITS, *GRID, "g", shapes={**FLOW, "b": (2, 2)}, positive=(*UNITS, *GRID))
def units_of_the_energy(depth, length, time, dx, dy, g, h, u, v, b):
    """∫ (h K + ½ g h² + g h b) dA is a volume times a speed squared."""
    fields = {"h": h, "u": u, "v": v}
    leaves = {"dx": dx, "dy": dy, "g": g, "seabed": b}
    return _energy((depth, length, time), ONE_LAYER[2, 2], fields, leaves)


@claim(*UNITS, *GRID, shapes=LAYERS, positive=(*UNITS, *GRID))
def units_of_the_layered_energy(depth, length, time, dx, dy, h, u, g, H, b):
    """So is the energy of the layered model."""
    leaves = {"dx": dx, "dy": dy, "g": g, "H": H, "seabed": b}
    units = depth, length, time
    return _energy(units, TWO_LAYERS[1, 3], {"h": h, "u": u}, leaves)
