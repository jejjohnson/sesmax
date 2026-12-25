"""The energy budget of the eddies in the layered model (sesmax#447)."""

from __future__ import annotations

import dataclasses
import warnings

import equinox as eqx
import gridax
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from integrix.march import RK3SSP
from reference import float64

from sesmax_core import Scales, StateAffine
from sesmax_ocean.errors import ConfigurationError
from sesmax_ocean.regrid import regrid_state
from sesmax_ocean.swm import (
    MultilayerShallowWater2D,
    MultilayerSW2DEddyState,
    ThinLayers,
)


#: Reduced gravities with a soft surface, so that a long step is stable.
SETTINGS = {"Lx": 1.6e6, "Ly": 1.6e6, "g_prime": (0.25, 0.025, 0.0125)}


def _model(n: int = 16, **kwargs) -> MultilayerShallowWater2D:
    return MultilayerShallowWater2D.create(
        nx=n, ny=n, **SETTINGS, **({"bc": "wall"} | kwargs)
    )


def _tilted(model: MultilayerShallowWater2D) -> MultilayerSW2DEddyState:
    """The layers at rest with the thermocline 100 m deeper in the middle."""
    y, x = np.indices(model.grid.shape) - 0.5
    n = model.grid.Nx - 2
    bowl = 100.0 * np.sin(np.pi * x / n) * np.sin(np.pi * y / n)
    state = model.at_rest()
    thickness = state.thickness.at[0].add(bowl).at[1].add(-bowl)
    return model.apply_boundary_conditions(
        dataclasses.replace(state, thickness=thickness)
    )


def test_the_state_carries_the_energy_only_with_the_closure():
    model = _model()
    assert not hasattr(model.at_rest(), "eddy_energy")
    state = model.with_eddies().at_rest()
    assert isinstance(state, MultilayerSW2DEddyState)
    assert float(state.eddy_energy.max()) == 0.0


@float64()
@pytest.mark.parametrize("bc", ["wall", "periodic"])
def test_it_adds_the_closure_and_changes_nothing_else(bc):
    """The tendency is that of the model without it plus that of the term."""
    model = _model(bc=bc, wind_amplitude=1e-4, bottom_drag=1e-7)
    eddying = model.with_eddies(biharmonic_viscosity=1e12, dt=600.0)
    state = _tilted(eddying)
    alone, both, added = (
        eqx.filter_jit(tendency)(0.0, state)
        for tendency in (model.vector_field, eddying.vector_field, eddying.eddies)
    )
    assert float(jnp.abs(added.thickness).max()) > 0.0
    for name in ("thickness", "zonal_velocity", "meridional_velocity", "eddy_energy"):
        np.testing.assert_allclose(
            getattr(both, name),
            getattr(alone, name) + getattr(added, name),
            rtol=1e-10,
            atol=1e-22,
        )


@float64()
def test_the_potential_energy_of_the_model_pays_for_the_eddies():
    """``diagnose`` sees the energy that the budget says was released."""
    model = _model().with_eddies()
    state = _tilted(model)
    tendency = model.eddies(0.0, state)

    def energy(thickness):
        now = dataclasses.replace(state, thickness=thickness)
        return model.diagnose(now).total_energy

    _, change = jax.jvp(energy, (state.thickness,), (tendency.thickness,))
    release = model.eddies.budget(state)["release"]
    depth = model.strat.H.sum()
    np.testing.assert_allclose(
        change, -depth * gridax.area_sum(release, model.grid), rtol=1e-10
    )


@float64()
def test_the_gradient_of_the_coriolis_parameter_over_a_slope():
    """``|β ŷ - f ∇H / H|`` for a seabed that rises to the north."""
    model = _model(coriolis_parameter=1e-4, coriolis_gradient=0.0)
    slope = 5e-4
    y = np.broadcast_to(model.grid.coords("y"), model.grid.shape)
    model = _model(
        coriolis_parameter=1e-4, coriolis_gradient=0.0, seabed=jnp.asarray(slope * y)
    )
    eddies = model.with_eddies().eddies
    # H falls to the north by `slope`, so -f ∂_y H / H = f slope / H
    inside = (slice(2, -2), slice(2, -2))
    np.testing.assert_allclose(
        eddies.beta[inside], (1e-4 * slope / eddies.depth)[inside], rtol=1e-6
    )
    # flat interfaces over it feed nothing
    rest = model.with_eddies().at_rest()
    assert float(eddies.budget(rest)["release"].max()) < 1e-30


def test_the_gradient_of_beta_is_finite_on_an_f_plane():
    def total(beta):
        flat = jnp.zeros((6, 6))
        model = _model(4, coriolis_gradient=beta, seabed=flat)
        return model.with_eddies().eddies.beta.sum()

    assert np.isfinite(jax.grad(total)(0.0))


def test_the_eddies_flatten_the_layers_of_a_run():
    model = _model().with_eddies(dt=1200.0)
    state = _tilted(model)

    @eqx.filter_jit
    def run(model, state):
        sol = model.integrate(state, t0=0.0, t1=5 * 86400.0, dt=1200.0, solver=RK3SSP())
        return jax.tree.map(lambda x: x[-1], sol.ys)

    last = run(model, state)
    assert float(last.eddy_energy[1:-1, 1:-1].min()) >= 0.0
    assert float(last.eddy_energy.max()) > 0.0
    before, after = (gridax.area_sum(s.thickness, model.grid) for s in (state, last))
    np.testing.assert_allclose(after, before, rtol=1e-5)


def test_it_scales_and_regrids_with_the_state():
    coarse, fine = _model(8).with_eddies(), _model(16).with_eddies()
    state = _tilted(coarse)
    state = dataclasses.replace(state, eddy_energy=state.eddy_energy + 0.02)
    assert regrid_state(coarse, state, fine).eddy_energy[5, 5] == pytest.approx(0.02)

    scales = Scales.advective(L=1e5, U=0.1, H=400.0, f0=1e-4)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        affine = StateAffine.from_scales(MultilayerSW2DEddyState, scales)
    # e / U²
    scaled = affine.forward(state).eddy_energy
    back = affine.inverse(affine.forward(state)).eddy_energy
    np.testing.assert_allclose(back, state.eddy_energy, rtol=1e-6)
    assert float(scaled[5, 5]) == pytest.approx(2.0)


def test_models_it_cannot_close():
    with pytest.raises(ConfigurationError, match="two layers or more"):
        MultilayerShallowWater2D.create(
            nx=4, ny=4, num_layers=1, H=(500.0,), g_prime=(9.81,)
        ).with_eddies()
    with pytest.raises(ConfigurationError, match="periodic box"):
        model = _model(8)
        land = gridax.Mask2D.from_grid(model.grid, np.ones(model.grid.shape, bool))
        _model(8, bc="periodic", mask=land).with_eddies()
    plain = _model(4)
    with pytest.raises(ValueError, match="or neither"):
        regrid_state(plain, plain.at_rest(), _model(8).with_eddies())
    with pytest.raises(ConfigurationError, match="thin_layers"):
        _model(thin_layers=ThinLayers()).with_eddies()
