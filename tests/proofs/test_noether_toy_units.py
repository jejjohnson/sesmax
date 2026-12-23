"""A change of units of the testing models rescales each tendency as its unit says.

This is what ``from_nondimensional`` relies on: a model in units of one is the same
model. A convected or diffused quantity has a unit of its own, and so has the depth
of the hydrostatic models. At one point of an interval of 3 cells, or of a box of
3 x 3. The flux of the channel is left out.
"""

from __future__ import annotations

from typing import Any

import pytest


pytest.importorskip("noether")

import jax.numpy as jnp

from . import _toys as toys
from ._scalars import claim
from ._toys import carried_by, filled, with_leaves


def _off_by(
    model: Any, time: Any, units: dict[str, Any], leaves: Any, fields: Any
) -> Any:
    """What each tendency at a point lacks to rescale as its field does over time.

    Summed over the fields with the primes as weights: each tendency has its own
    parameters and unit, so no two of them cancel.
    """
    model, other = (
        with_leaves(model, **leaves),
        with_leaves(model, **{name: units[name] * leaves[name] for name in leaves}),
    )
    scaled = {name: units[name] * fields[name] for name in fields}
    ones = model.vector_field(0.0, filled(model, **fields))
    others = other.vector_field(0.0, filled(other, **scaled))
    total = 0.0
    for prime, name in zip((2.0, 3.0, 5.0), fields, strict=False):
        one, rescaled = getattr(ones, name), getattr(others, name)
        point = (1,) * one.ndim
        total = total + prime * (rescaled[point] - units[name] / time * one[point])
    return total


UNITS = ("length", "time")
LINE = {"u": (3,)}
BOX = {"u": (3, 3)}


@claim(
    "amount", *UNITS, "dx", "nu", "c", shapes=LINE, positive=("amount", *UNITS, "dx")
)
def units_of_transport_on_a_line(amount, length, time, dx, nu, c, u):
    """Diffusion and linear convection, of a quantity in any unit."""
    units = {"dx": length, "u": amount, "nu": length**2 / time, "c": length / time}
    fields = {"u": u}
    diffusion = _off_by(toys.DIFFUSION_1D, time, units, {"dx": dx, "nu": nu}, fields)
    convection = {"dx": dx, "c": c}
    return diffusion + 7.0 * _off_by(
        toys.LINEAR_CONVECTION_1D, time, units, convection, fields
    )


GRID = ("dx", "dy")


@claim(
    *("amount", *UNITS, *GRID, "nu", "cx", "cy"),
    shapes=BOX,
    positive=("amount", *UNITS, *GRID),
)
def units_of_transport_in_a_box(amount, length, time, dx, dy, nu, cx, cy, u):
    """Diffusion and linear convection, of a quantity in any unit."""
    speed = length / time
    units = {"dx": length, "dy": length, "u": amount, "nu": length * speed}
    units |= {"cx": speed, "cy": speed}
    fields, grid = {"u": u}, {"dx": dx, "dy": dy}
    diffusion = _off_by(toys.DIFFUSION_2D, time, units, {**grid, "nu": nu}, fields)
    convection = {**grid, "cx": cx, "cy": cy}
    return diffusion + 7.0 * _off_by(
        toys.LINEAR_CONVECTION_2D, time, units, convection, fields
    )


@claim(*UNITS, "dx", "nu", shapes=LINE, positive=(*UNITS, "dx"))
def units_of_burgers_on_a_line(length, time, dx, nu, u):
    """∂ₜu is an acceleration, with viscosity and without: the flow carries itself."""
    units = {"dx": length, "u": length / time, "nu": length**2 / time}
    burgers = _off_by(toys.BURGERS_1D, time, units, {"dx": dx, "nu": nu}, {"u": u})
    return burgers + 7.0 * _off_by(
        toys.CONVECTION_1D, time, units, {"dx": dx}, {"u": u}
    )


FLOW = {"u": (3, 3), "v": (3, 3)}


@claim(*UNITS, *GRID, "nu", shapes=FLOW, positive=(*UNITS, *GRID))
def units_of_burgers_in_a_box(length, time, dx, dy, nu, u, v):
    """∂ₜu and ∂ₜv are accelerations, with viscosity and without."""
    units = {"dx": length, "dy": length, "nu": length**2 / time}
    units |= {"u": length / time, "v": length / time}
    leaves = {"dx": dx, "dy": dy, "nu": nu}
    burgers = _off_by(toys.BURGERS_2D, time, units, leaves, {"u": u, "v": v})
    grid = {"dx": dx, "dy": dy}
    return burgers + 7.0 * _off_by(
        toys.CONVECTION_2D, time, units, grid, {"u": u, "v": v}
    )


def _of_water(depth: Any, length: Any, time: Any) -> dict[str, Any]:
    """The unit of each number of a shallow-water model."""
    speed = length / time
    units = {"dx": length, "dy": length, "h": depth, "u": speed, "v": speed}
    units |= {"g": speed**2 / depth, "H": depth, "f": 1.0 / time, "kappa": 1.0 / time}
    return units | {"nu": length * speed, "beta": 1.0 / (length * time)}


WATER = ("g", "H", "f", "nu", "kappa")
WATER_LINE = {"h": (3,), "u": (3,), "v": (3,)}


@claim(
    *("depth", *UNITS, "dx", *WATER),
    shapes=WATER_LINE,
    positive=("depth", *UNITS, "dx"),
)
def units_of_linear_water_on_a_line(
    depth, length, time, dx, g, H, f, nu, kappa, h, u, v
):
    """∂ₜh is a depth over time, ∂ₜu and ∂ₜv are accelerations."""
    leaves = {"dx": dx, "g": g, "H": H, "f": f, "nu": nu, "kappa": kappa}
    fields = {"h": h, "u": u, "v": v}
    units = _of_water(depth, length, time)
    return _off_by(toys.LINEAR_WATER_1D, time, units, leaves, fields)


@claim(
    *("depth", *UNITS, "dx", "g", "f", "nu", "kappa"),
    shapes=WATER_LINE,
    positive=("depth", *UNITS, "dx"),
)
def units_of_water_on_a_line(depth, length, time, dx, g, f, nu, kappa, h, u, v):
    """The same in the nonlinear model."""
    leaves = {"dx": dx, "g": g, "f": f, "nu": nu, "kappa": kappa}
    fields = {"h": h, "u": u, "v": v}
    units = _of_water(depth, length, time)
    return _off_by(toys.WATER_1D, time, units, leaves, fields)


@claim(
    *("depth", *UNITS, *GRID, *WATER, "beta"),
    shapes={"h": (3, 3), **FLOW},
    positive=("depth", *UNITS, *GRID),
)
def units_of_linear_water_in_a_box(
    depth, length, time, dx, dy, g, H, f, nu, kappa, beta, h, u, v
):
    """The same in the linear model on a β-plane."""
    leaves = {"dx": dx, "dy": dy, "g": g, "H": H, "f": f, "nu": nu, "kappa": kappa}
    fields = {"h": h, "u": u, "v": v}
    units = _of_water(depth, length, time)
    return _off_by(toys.LINEAR_WATER_2D, time, units, leaves | {"beta": beta}, fields)


@claim(
    *(*UNITS, *GRID, "nu"),
    shapes={"psi": (5, 5), "omega": (3, 3)},
    positive=(*UNITS, *GRID),
)
def units_of_the_vorticity(length, time, dx, dy, nu, psi, omega):
    """∂ₜω is 1 / T², with a ψ in L² / T given in place of the solve."""

    def rate(length: Any, time: Any) -> Any:
        spread = length**2 / time
        model = with_leaves(toys.VORTICITY, length * dx, length * dy, nu=spread * nu)
        state = filled(model, omega=omega / time)
        return carried_by(model, spread * psi, state.omega).omega[1, 1]

    return rate(length, time) - rate(1.0, 1.0) / time**2


@claim("length", "u", false=True, positive=("length",))
def convection_without_a_unit_of_length(length, u):
    """False: a longer cell changes ∂ₜu, unless the flow changes with it."""
    fields = {"u": jnp.stack([u, 0.0 * u, 2.0 * u])}
    units = {"dx": length, "u": 1.0}
    return _off_by(toys.CONVECTION_1D, 1.0, units, {"dx": 1.0}, fields)
