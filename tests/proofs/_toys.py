"""The testing models on a few points, with free numbers for leaves."""

from __future__ import annotations

from typing import Any
from unittest import mock

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from gridax import CartesianCGrid1D, CartesianCGrid2D, GridOps
from gridax.schemes import Centred

import sesmax_testing as toys


CENTRED = {"scheme": Centred(2)}


def _built(factory: Any, *size: int, **kwargs: Any) -> Any:
    """A model of ``size`` (ny, nx) cells, built with numbers and NumPy leaves.

    The factories compute with their arguments, and a trace folds NumPy's arrays.
    """
    cells = dict(zip(("nx", "ny"), reversed(size), strict=False))
    with jax.enable_x64(True):
        model = factory.create(**cells, **kwargs)
    return jax.tree.map(lambda x: np.asarray(x) if eqx.is_array(x) else x, model)


#: the models on an interval of 3 cells, periodic unless they say otherwise
DIFFUSION_1D = _built(toys.Diffusion1D, 3)
DIFFUSION_1D_WALLS = _built(toys.Diffusion1D, 3, periodic=False)
LINEAR_CONVECTION_1D = _built(toys.LinearConvection1D, 3)
CONVECTION_1D = _built(toys.NonlinearConvection1D, 3, **CENTRED)
CONVECTION_1D_UPWIND = _built(toys.NonlinearConvection1D, 3)
BURGERS_1D = _built(toys.Burgers1D, 3, **CENTRED)
LINEAR_WATER_1D = _built(toys.LinearShallowWater1D, 3)
WATER_1D = _built(toys.NonlinearShallowWater1D, 3, **CENTRED)

#: the models in a box of 3 x 3 cells, periodic unless they say otherwise
DIFFUSION_2D = _built(toys.Diffusion2D, 3, 3)
LINEAR_CONVECTION_2D = _built(toys.LinearConvection2D, 3, 3)
CONVECTION_2D = _built(toys.NonlinearConvection2D, 3, 3, **CENTRED)
BURGERS_2D = _built(toys.Burgers2D, 3, 3, **CENTRED)
LINEAR_WATER_2D = _built(toys.LinearShallowWater2D, 3, 3)
LINEAR_WATER_2D_WALLS = _built(toys.LinearShallowWater2D, 3, 3, bc="wall")
VORTICITY = _built(toys.IncompressibleNS2D, 3, 3, problem="periodic", **CENTRED)
CHANNEL = _built(toys.IncompressibleNS2D, 4, 3, problem="channel", **CENTRED)

#: where a leaf is, when it is not in the parameters under its own name
_WHERE = {
    "g": lambda m: m.consts.gravity,
    "H": lambda m: m.consts.H0,
    "f": lambda m: m.consts.f0,
    "beta": lambda m: m.consts.beta,
    "kappa": lambda m: m.params.bottom_drag,
}

#: the state of each model
STATES = {
    toys.Diffusion1D: toys.Diffusion1DState,
    toys.LinearConvection1D: toys.LinearConvection1DState,
    toys.NonlinearConvection1D: toys.NonlinearConvection1DState,
    toys.Burgers1D: toys.Burgers1DState,
    toys.LinearShallowWater1D: toys.LinearSW1DState,
    toys.NonlinearShallowWater1D: toys.NonlinearSW1DState,
    toys.Diffusion2D: toys.Diffusion2DState,
    toys.LinearConvection2D: toys.LinearConvection2DState,
    toys.NonlinearConvection2D: toys.NonlinearConvection2DState,
    toys.Burgers2D: toys.Burgers2DState,
    toys.LinearShallowWater2D: toys.LinearSW2DState,
    toys.IncompressibleNS2D: toys.NSVorticityState,
}


def with_leaves(model: Any, dx: Any = 1.0, dy: Any = 1.0, **leaves: Any) -> Any:
    """``model`` with cells of ``dx`` by ``dy`` and with ``leaves`` in place.

    The names of the leaves are those of the equations: ``c``, ``cx``, ``cy``,
    ``nu``, ``g``, ``H``, ``f``, ``beta`` and ``kappa``.
    """
    nx = model.grid.Nx
    if isinstance(model.grid, CartesianCGrid1D):
        grid = CartesianCGrid1D(Nx=nx, Lx=(nx - 2) * dx)
    else:
        ny = model.grid.Ny
        grid = CartesianCGrid2D(Nx=nx, Ny=ny, Lx=(nx - 2) * dx, Ly=(ny - 2) * dy)
    model = eqx.tree_at(lambda m: (m.grid, m.ops), model, (grid, GridOps(grid, None)))
    if hasattr(model, "y_offset"):
        y = (jnp.arange(ny) - (ny - 2) / 2.0)[:, None] * jnp.ones((1, nx)) * dy
        model = eqx.tree_at(lambda m: m.y_offset, model, y)
    for name, value in leaves.items():
        if name == "nu" and not hasattr(model.params, "nu"):
            name = "lateral_viscosity"
        where = _WHERE.get(name, lambda m, name=name: getattr(m.params, name))
        model = eqx.tree_at(where, model, value)
    return model


def filled(model: Any, **fields: Any) -> Any:
    """The state with these fields on the cells inside, and the model's own ghosts."""
    state = STATES[type(model)](**{name: jnp.pad(x, 1) for name, x in fields.items()})
    return model.apply_boundary_conditions(state)


def rate_of(model: Any, state: Any, name: str) -> Any:
    """The rate of change of a number that ``diagnose`` reports, from the dynamics."""
    tendency = model.apply_boundary_conditions(model.vector_field(0.0, state))

    def reported(state: Any) -> Any:
        return getattr(model.diagnose(state), name)

    return jax.jvp(reported, (state,), (tendency,))[1]


def squared_slopes(field: Any, dx: Any, dy: Any = None) -> Any:
    """∑ |∇q|² of a field with its ghosts, over the faces of a periodic box.

    Or of a basin, for a field that is 0 on its walls.

    Written out, to be independent of the operators that the models use.
    """
    if field.ndim == 1:
        return jnp.sum((field[1:-1] - field[:-2]) ** 2) / dx**2
    here = field[1:-1, 1:-1]
    along_x = jnp.sum((here - field[1:-1, :-2]) ** 2) / dx**2
    return along_x + jnp.sum((here - field[:-2, 1:-1]) ** 2) / dy**2


def inside(field: Any) -> Any:
    """The cells of a field in a box without its ghost ring."""
    return field[1:-1, 1:-1]


def carried_by(model: Any, psi: Any, omega: Any) -> Any:
    """The tendency of the vorticity model where its solve gives ``psi``."""
    state = toys.NSVorticityState(omega=omega, flux=jnp.zeros(()))
    with mock.patch.object(toys.IncompressibleNS2D, "_solve_psi", lambda *_: psi):
        return model.vector_field(0.0, state)
