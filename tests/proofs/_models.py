"""The shallow-water models in a small periodic box, with free numbers for leaves."""

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from gridax import CartesianCGrid2D, GridOps
from gridax.schemes import Centred

from sesmax_ocean.swm import (
    MultilayerShallowWater2D,
    MultilayerSW2DState,
    NonlinearShallowWater2D,
    NonlinearSW2DState,
)


#: the state of each model
STATES = {
    NonlinearShallowWater2D: NonlinearSW2DState,
    MultilayerShallowWater2D: MultilayerSW2DState,
}


def _built(factory: Any, nx: int, ny: int, **kwargs: Any) -> Any:
    """A model built with numbers, since its factory computes with them.

    The mass flux is centred, because the default upwind one depends on the
    sign of the flow. Its arrays are NumPy's, which a trace folds.
    """
    with jax.enable_x64(True):
        model = factory.create(nx=nx, ny=ny, scheme=Centred(2), **kwargs)
    return jax.tree.map(lambda x: np.asarray(x) if eqx.is_array(x) else x, model)


#: one-layer and two-layer models by interior size (ny, nx)
ONE_LAYER = {
    size: _built(NonlinearShallowWater2D, size[1], size[0])
    for size in [(1, 3), (3, 1), (2, 2), (3, 3)]
}
TWO_LAYERS = {
    size: _built(
        MultilayerShallowWater2D,
        size[1],
        size[0],
        num_layers=2,
        H=(1.0, 1.0),
        g_prime=(1.0, 1.0),
    )
    for size in [(1, 3), (3, 1), (2, 2), (3, 3)]
}


def with_leaves(model: Any, dx: Any = 1.0, dy: Any = 1.0, **leaves: Any) -> Any:
    """``model`` with cells of ``dx`` by ``dy`` and with ``leaves`` in place.

    The names of the leaves are those of the equations: ``g`` (the reduced
    gravities of a layered model), ``H`` (its rest depths), ``f``, ``beta``,
    ``nu``, ``kappa``, ``tau`` and ``pattern`` (of the wind along x, uniform),
    and ``seabed``, on the cells inside.
    """
    ny, nx = model.grid.Ny, model.grid.Nx
    grid = CartesianCGrid2D(Nx=nx, Ny=ny, Lx=(nx - 2) * dx, Ly=(ny - 2) * dy)
    y = (jnp.arange(ny) - (ny - 2) / 2.0)[:, None] * jnp.ones((1, nx)) * dy
    layered = isinstance(model, MultilayerShallowWater2D)
    where = {
        "g": lambda m: m.strat.g_prime if layered else m.consts.gravity,
        "H": lambda m: m.strat.H,
        "f": lambda m: m.consts.coriolis_parameter,
        "beta": lambda m: m.consts.coriolis_gradient,
        "nu": lambda m: m.params.lateral_viscosity,
        "kappa": lambda m: m.params.bottom_drag,
        "tau": lambda m: m.params.wind_amplitude,
        "pattern": lambda m: m.wind_stress_x,
        "seabed": lambda m: m.seabed,
    }
    if "pattern" in leaves:
        leaves["pattern"] = leaves["pattern"] * jnp.ones((ny, nx))
    if "seabed" in leaves:
        leaves["seabed"] = _periodic(leaves["seabed"])
    model = eqx.tree_at(
        lambda m: (m.grid, m.ops, m.y_offset), model, (grid, GridOps(grid, None), y)
    )
    for name, value in leaves.items():
        model = eqx.tree_at(
            where[name], model, value, is_leaf=lambda leaf: leaf is None
        )
    return model


def _periodic(field: Any) -> Any:
    """A field on the cells inside, with its periodic ghost ring.

    ``gridax.fill_ghosts`` averages two fills at the corners, which only makes the
    statements longer.
    """
    pad = [(0, 0)] * (field.ndim - 2) + [(1, 1), (1, 1)]
    return jnp.pad(field, pad, mode="wrap")


def state_of(model: Any, h: Any, u: Any = None, v: Any = None) -> Any:
    """The state with these fields on the cells inside; no velocity is no flow."""
    still = jnp.zeros_like(h)
    return STATES[type(model)](
        thickness=_periodic(h),
        zonal_velocity=_periodic(still if u is None else u),
        meridional_velocity=_periodic(still if v is None else v),
    )


def total_energy(model: Any, state: Any) -> Any:
    """The energy that the monitors watch."""
    return model.diagnose(state).invariants()["total_energy"]


def inside(field: Any) -> Any:
    """The cells of a field without its ghost ring."""
    return field[..., 1:-1, 1:-1]
