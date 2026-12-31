"""The layered QG model under a mixed layer: its stress, its temperature, its heat."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import equinox as eqx
import gridax
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from gauss_flows_maps.reparam import Reparametrised
from gridax.schemes import Upwind

from sesmax_core.forcing import ConstantForcing, InterpolatedForcing
from sesmax_ocean._src.qg.geostrophic import geostrophic_velocity
from sesmax_ocean.errors import ConfigurationError
from sesmax_ocean.qg import (
    BackscatterQG,
    BaroclinicQG,
    BaroclinicQGState,
    MixedLayerQG,
    MixedLayerQGState,
    spectral_energy_budget,
)
from sesmax_ocean.regrid import regrid_state


NX, NY, SIDE = 24, 20, 2e4
SHAPE = (NY + 2, NX + 2)
INSIDE = (slice(6, -6), slice(6, -6))


@pytest.fixture(autouse=True)
def _double() -> Iterator[None]:
    with jax.enable_x64(True):
        yield


def _land() -> gridax.Mask2D:
    """A box with an island and a peninsula with a corner."""
    ocean = np.pad(np.ones((NY, NX), bool), 1)
    ocean[8:12, 10:14] = False
    ocean[1:6, 1:5] = False
    return gridax.Mask2D.from_mask(ocean)


def _basin(land: bool = False, **settings: Any) -> BaroclinicQG:
    """A small basin, with a scheme that compiles faster than the default."""
    return BaroclinicQG.create(
        nx=NX,
        ny=NY,
        Lx=NX * SIDE,
        Ly=NY * SIDE,
        mask=_land() if land else None,
        **{"scheme": Upwind(3), "bottom_drag": 0.0, **settings},
    )


def _blowing(east: Any = 0.0, north: Any = 0.0) -> jax.Array:
    return jnp.stack([jnp.broadcast_to(jnp.asarray(c), SHAPE) for c in (east, north)])


def _wind(east: Any = 0.0, north: Any = 0.0) -> ConstantForcing:
    return ConstantForcing(_blowing(east, north).astype(float))


def _under(
    basin: BaroclinicQG, wind: Any = None, air: float = 285.0, **settings: Any
) -> MixedLayerQG:
    still = _wind() if wind is None else wind
    return MixedLayerQG.around(
        basin, still, ConstantForcing(jnp.full(SHAPE, air)), **settings
    )


def _noise(seed: int = 0) -> jax.Array:
    return 1e-5 * jax.random.normal(jax.random.key(seed), (3, *SHAPE), float)


def _uneven() -> jax.Array:
    return 285.0 + jax.random.normal(jax.random.key(1), SHAPE, float)


def _rate(model: MixedLayerQG, state: MixedLayerQGState) -> MixedLayerQGState:
    return eqx.filter_jit(model.vector_field)(0.0, state)


@pytest.mark.parametrize("land", [False, True])
def test_still_air_takes_energy_from_the_current(land: bool) -> None:
    model = _under(_basin(land, slip=0.6), heat_exchange=0.0)
    state = model.state_of(_noise(), 285.0)

    @jax.jit
    def works(q: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        """−∫ ψ ∇ × τ dA and ∫ τ · u dA (W/m² per cell), and the curl itself."""
        state = model.state_of(q, 285.0)
        psi = model._invert_pv(state.potential_vorticity)
        top = (psi - model.waters.on_the_shore(psi))[0]
        driven = model.wind(0.0, state).potential_vorticity
        weight = model.water_density * model.strat.H[0]
        zonal, meridional = model.wind_stress(0.0, state)
        east, north = geostrophic_velocity(top, model.ops)
        along = (zonal * east + meridional * north).sum()
        return -weight * (top * driven[0]).sum(), along, driven

    work, expected, driven = works(state.potential_vorticity)
    assert float(work) < 0.0
    np.testing.assert_allclose(work, expected, rtol=1e-10)
    np.testing.assert_array_equal(driven[1:], 0.0)
    blind = eqx.tree_at(lambda m: m.current_feedback, model, jnp.asarray(0.0))
    driven = eqx.filter_jit(blind.surface)(0.0, state).potential_vorticity
    np.testing.assert_array_equal(driven, 0.0)


def test_a_wind_that_does_not_see_the_current_has_the_curl_of_its_stress() -> None:
    y = np.arange(NY + 2)[:, None] * SIDE
    speed = 10.0 * np.sin(np.pi * y / (NY * SIDE))
    model = _under(_basin(), _wind(east=speed), current_feedback=0.0)
    driven = model.wind(0.0, model.state_of(_noise(), 285.0)).potential_vorticity[0]
    # −∂ᵧ (ρₐ C U²) / (ρ₀ H₁)
    slope = 20.0 * speed * np.cos(np.pi * y / (NY * SIDE)) * np.pi / (NY * SIDE)
    curl = -1.2 * 1.3e-3 * slope / (model.water_density * model.strat.H[0])
    expected = np.broadcast_to(curl, SHAPE)
    np.testing.assert_allclose(
        driven[INSIDE], expected[INSIDE], atol=0.02 * np.abs(curl).max()
    )


def test_more_stress_on_water_that_is_warmer_than_the_air() -> None:
    wind = _wind(east=6.0, north=8.0)
    model = _under(_basin(land=True), wind, temperature_feedback=0.05)

    stresses = eqx.filter_jit(model.wind_stress)

    def stress(temperature: float) -> list[jax.Array]:
        return [c[14, 18] for c in stresses(0.0, model.at_rest(temperature))]

    neutral = [1.2 * 1.3e-3 * 10.0 * c for c in (6.0, 8.0)]
    np.testing.assert_allclose(stress(285.0), neutral, rtol=1e-12)
    np.testing.assert_allclose(stress(287.0), np.multiply(1.1, neutral), rtol=1e-12)
    # no less than a tenth, over water far too cold
    np.testing.assert_allclose(stress(200.0), np.multiply(0.1, neutral), rtol=1e-12)
    # a face at the coast has the water's temperature, and not the zero of the land
    water = np.asarray(model.waters.free)
    at_the_coast = (water ^ np.roll(water, -1, 0))[1:-2, 1:-1]
    warm = stresses(0.0, model.at_rest(287.0))[0][1:-2, 1:-1]
    np.testing.assert_allclose(warm[at_the_coast], 1.1 * neutral[0], rtol=1e-12)


def test_the_air_and_the_flux_warm_the_slab() -> None:
    flux = ConstantForcing(jnp.full(SHAPE, 100.0))
    model = _under(_basin(land=True), air=280.0, heat_flux=flux, mixed_layer_depth=25.0)
    state = model.at_rest(282.0)
    water = np.asarray(model.waters.free)
    # (100 − 35 · 2) W/m²
    expected = np.where(water, 30.0 / (model.water_density * 3990.0 * 25.0), 0.0)
    np.testing.assert_allclose(_rate(model, state).temperature, expected, rtol=1e-12)
    # over ρ₀ c h / λ the slab comes to T with no net flux
    held = model.at_rest(280.0 + 100.0 / 35.0)
    assert float(jnp.abs(_rate(model, held).temperature).max()) < 1e-18


@pytest.mark.parametrize("maps", [False, True])
def test_a_uniform_temperature_is_carried_without_a_change(maps: bool) -> None:
    basin = _basin(land=not maps)
    if maps:
        speed = 2.0 + jnp.linspace(0.0, 1.0, SHAPE[1]) * jnp.ones(SHAPE)
        basin = basin.with_maps(wave_speed=speed)
    model = _under(basin, _wind(10.0, 5.0), heat_exchange=0.0)
    even = _rate(model, model.state_of(_noise(), 285.0)).temperature
    uneven = _rate(model, model.state_of(_noise(), _uneven())).temperature
    assert float(jnp.abs(even).max()) < 1e-9 * float(jnp.abs(uneven).max())


def test_the_current_and_the_mixing_keep_the_heat_of_a_basin() -> None:
    model = _under(
        _basin(land=True),
        heat_exchange=0.0,
        current_feedback=0.0,
        temperature_diffusivity=500.0,
    )
    moved = _rate(model, model.state_of(_noise(), _uneven())).temperature
    assert float(jnp.abs(moved.sum())) < 1e-10 * float(jnp.abs(moved).sum())


@pytest.mark.parametrize("maps", [None, "number", "rows"])
def test_the_drift_is_to_the_right_of_the_wind(maps: str | None) -> None:
    y, x = np.indices(SHAPE) * SIDE
    basin = _basin()
    coriolis = float(basin.consts.coriolis_parameter) + np.asarray(basin.beta_y)
    if maps == "number":
        doubled = 2.0 * float(basin.consts.coriolis_parameter)
        basin, coriolis = (
            basin.with_maps(coriolis_parameter=doubled),
            coriolis + 0.5 * doubled,
        )
    elif maps == "rows":
        coriolis = 1e-4 + 2e-11 * y
        basin = basin.with_maps(coriolis_parameter=coriolis[:, 0])
    model = _under(basin, _wind(east=10.0), heat_exchange=0.0)
    southward = 1.2 * 1.3e-3 * 100.0 / (model.water_density * coriolis * 50.0)
    warm_north = model.state_of(jnp.zeros((3, *SHAPE)), 285.0 + 1e-5 * y)
    # −v ∂ᵧT, with v = −τ / (ρ₀ f h)
    expected = np.broadcast_to(southward * 1e-5, SHAPE)[INSIDE]
    moved = _rate(model, warm_north).temperature[INSIDE]
    np.testing.assert_allclose(moved, expected, rtol=2e-3)
    warm_east = model.state_of(jnp.zeros((3, *SHAPE)), 285.0 + 1e-5 * x)
    still = _rate(model, warm_east).temperature[INSIDE]
    assert float(jnp.abs(still).max()) < 1e-6 * float(expected.max())


def test_a_run_follows_a_wind_that_changes() -> None:
    fields = jnp.stack([_blowing(east=u) for u in (0.0, 10.0)])
    wind = InterpolatedForcing.from_data(jnp.array([0.0, 86400.0]), fields)
    model = _under(_basin(), wind)
    rest = model.at_rest(285.0)
    early, late = (model.wind_stress(t, rest)[0][10, 10] for t in (43200.0, 86400.0))
    np.testing.assert_allclose(late / early, 4.0, rtol=1e-6)
    end = model.step(rest, 1800.0)
    assert bool(jnp.isfinite(end.temperature).all())


def test_the_layers_move_as_those_of_the_model_below() -> None:
    plain = _basin(land=True, slip=0.6, bottom_drag=1e-7, wind_amplitude=0.0)
    model = _under(plain, current_feedback=0.0)
    state = model.state_of(_noise(), _uneven())
    below = BaroclinicQGState(potential_vorticity=state.potential_vorticity)
    np.testing.assert_allclose(
        _rate(model, state).potential_vorticity,
        eqx.filter_jit(plain.vector_field)(0.0, below).potential_vorticity,
        rtol=1e-14,
    )


def test_grad_is_finite_at_rest_and_reaches_the_settings() -> None:
    model = _under(_basin(land=True), temperature_feedback=0.05)
    state = model.state_of(_noise(), 286.0)

    def cost(drag: jax.Array, scale: jax.Array) -> jax.Array:
        changed = eqx.tree_at(lambda m: m.drag_coefficient, model, drag)
        start = eqx.tree_at(
            lambda s: s.potential_vorticity, state, scale * state.potential_vorticity
        )
        rate = changed.wind(0.0, start)
        return 1e24 * (rate.potential_vorticity**2).sum()

    slopes = jax.jit(jax.grad(cost, argnums=(0, 1)))
    at_rest = slopes(jnp.asarray(1.3e-3), jnp.asarray(0.0))
    assert all(bool(jnp.isfinite(slope)) for slope in at_rest)
    drag, scale = slopes(jnp.asarray(1.3e-3), jnp.asarray(1.0))
    size = cost(jnp.asarray(1.3e-3), jnp.asarray(1.0))
    # the stress grows with C, and with the square of the current
    np.testing.assert_allclose(drag * 1.3e-3, 2.0 * size, rtol=1e-8)
    np.testing.assert_allclose(scale, 4.0 * size, rtol=1e-8)


def test_a_reanalysis_may_be_missing_on_land() -> None:
    water = np.asarray(_basin(land=True).waters.free)
    flux = ConstantForcing(jnp.where(water, 50.0, jnp.nan))
    model = _under(_basin(land=True), heat_flux=flux, temperature_feedback=0.05)
    state = model.state_of(_noise(), jnp.where(water, 286.0, jnp.nan))
    assert bool(jnp.isfinite(state.temperature).all())

    def cost(depth: jax.Array, exchange: jax.Array) -> jax.Array:
        where = lambda m: (m.mixed_layer_depth, m.heat_exchange)
        changed = eqx.tree_at(where, model, (depth, exchange))
        return (changed.surface(0.0, state).temperature ** 2).sum()

    slopes = jax.jit(jax.grad(cost, argnums=(0, 1)))(
        jnp.asarray(50.0), jnp.asarray(35.0)
    )
    assert all(bool(jnp.isfinite(slope)) for slope in slopes)


def test_a_constrained_drag_gives_the_same_stress() -> None:
    plain = _under(_basin(), _wind(east=8.0))
    bound = eqx.tree_at(
        lambda m: m.drag_coefficient,
        plain,
        Reparametrised("softplus").parameter(1.3e-3),
    )
    state = plain.at_rest(285.0)
    ours, theirs = (m.wind_stress(0.0, state)[0] for m in (bound, plain))
    np.testing.assert_allclose(ours, theirs, rtol=1e-10)


def test_a_slab_goes_to_a_finer_grid_and_shows_its_temperature() -> None:
    problem = pytest.importorskip("sesmax_experiment.problem")
    coarse, fine = (
        MixedLayerQG.around(
            BaroclinicQG.create(nx=n, ny=n, scheme=Upwind(3)),
            ConstantForcing(jnp.zeros((2, n + 2, n + 2))),
            ConstantForcing(jnp.zeros((n + 2, n + 2))),
        )
        for n in (12, 24)
    )
    q = 1e-6 * jax.random.normal(jax.random.key(0), (3, 14, 14))
    moved = regrid_state(coarse, coarse.state_of(q, 15.0), fine)
    np.testing.assert_allclose(moved.temperature, fine.at_rest(15.0).temperature)
    # beside a wall too, where there is no water to read
    images = problem.PointObservations(
        values=jnp.zeros(2),
        std=1.0,
        coords=jnp.array([[0.2, 5.3], [7.2, 9.0]]) * float(fine.grid.spacing("x")),
        times=jnp.full(2, 1.5),
        valid=jnp.ones(2, bool),
        observable="sst",
    )
    window = problem.TimeWindow(dt=1.0, n_steps=2)
    read = problem.observation_operator(images, fine, window)
    stacked = jax.tree.map(lambda a: jnp.stack([a, a]), moved)
    np.testing.assert_allclose(read(stacked), 15.0)


def test_what_it_cannot_hold_is_refused() -> None:
    with pytest.raises(ConfigurationError, match="not a BackscatterQG"):
        _under(BackscatterQG.around(_basin()))
    with pytest.raises(ConfigurationError, match="one sign"):
        _under(_basin(coriolis_parameter=1e-6))
    model = _under(_basin())
    with pytest.raises(ConfigurationError, match="steady wind"):
        spectral_energy_budget(model, model.at_rest(285.0))
