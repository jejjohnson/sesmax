"""The states a run between walls returns have no flow through them."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from gridax import CField

import sesmax_testing as sxt
from sesmax_ocean.swm import (
    MultilayerShallowWater2D,
    MultilayerSW2DState,
    NonlinearShallowWater2D,
    NonlinearSW2DState,
)


MODELS = {
    "nonlinear": (NonlinearShallowWater2D, NonlinearSW2DState, ()),
    "multilayer": (MultilayerShallowWater2D, MultilayerSW2DState, (3,)),
}


@pytest.mark.parametrize("located", [False, True], ids=["arrays", "cfields"])
@pytest.mark.parametrize("name", list(MODELS))
def test_no_flow_through_the_walls(name: str, located: bool) -> None:
    model_class, state_class, layers = MODELS[name]
    model = model_class.create(
        nx=16, ny=12, Lx=1e6, Ly=8e5, bc="wall", wind_amplitude=1e-3
    )
    shape = (*layers, 14, 18)
    depth = 100.0 if name == "nonlinear" else model.strat.H[:, None, None]
    fields = {
        "thickness": depth + jnp.zeros(shape),
        "zonal_velocity": jnp.zeros(shape),
        "meridional_velocity": jnp.zeros(shape),
    }
    if located:
        dims = ("layer", "y", "x")[-len(shape) :]
        fields = {
            k: CField(x, dims, loc=at)
            for (k, x), at in zip(fields.items(), "TUV", strict=True)
        }
    end = model.integrate(state_class(**fields), t0=0.0, t1=3600.0, dt=60.0).ys
    u, v = (
        np.asarray(x.data if located else x)[-1]
        for x in (end.zonal_velocity, end.meridional_velocity)
    )
    assert np.abs(u).max() > 0.0
    for face in (0, -2):
        np.testing.assert_array_equal(u[..., face], 0.0)
        np.testing.assert_array_equal(v[..., face, :], 0.0)
    # The face beyond the wall is a ghost, the odd image of the one inside.
    np.testing.assert_array_equal(u[..., -1], -u[..., -3])
    np.testing.assert_array_equal(v[..., -1, :], -v[..., -3, :])


@pytest.mark.slow
@pytest.mark.parametrize("name", list(MODELS))
def test_a_run_between_walls_keeps_its_boundary_conditions(name: str) -> None:
    """20 steps from a random state: the wall faces and the ghosts hold (#183, #185)."""
    model_class, state_class, layers = MODELS[name]
    shape = (*layers, 26, 34)
    rng = np.random.default_rng(0)
    with jax.enable_x64(True):
        model = model_class.create(nx=32, ny=24, Lx=1e6, Ly=8e5, bc="wall")
        depth = 500.0 if name == "nonlinear" else model.strat.H[:, None, None]
        state = state_class(
            thickness=depth + jnp.asarray(rng.normal(size=shape)),
            zonal_velocity=0.1 * jnp.asarray(rng.normal(size=shape)),
            meridional_velocity=0.1 * jnp.asarray(rng.normal(size=shape)),
        )
    case = sxt.Case(name=name, model=model, state=state, dt=60.0, n_steps=20)
    for report in sxt.boundary(case):
        report.raise_if_failed()
