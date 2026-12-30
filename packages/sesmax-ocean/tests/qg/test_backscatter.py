"""The store of eddy energy of the layered QG model, and what it gives back."""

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
from gridax.schemes import WENO, Upwind

from sesmax_ocean.errors import ConfigurationError
from sesmax_ocean.qg import (
    BackscatterQG,
    BackscatterQGState,
    BaroclinicQG,
    BaroclinicQGState,
    OpenBaroclinicQG,
    spectral_energy_budget,
)
from sesmax_ocean.regrid import regrid_state


NX, NY, SIDE = 24, 20, 2e4
WENOZ9 = WENO(9, variant="z")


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


def _model(land: bool = False, **settings: Any) -> BaroclinicQG:
    """A small basin, with a scheme that compiles faster than the default."""
    settings = {"scheme": Upwind(3), **settings}
    return BaroclinicQG.create(
        nx=NX,
        ny=NY,
        Lx=NX * SIDE,
        Ly=NY * SIDE,
        wind_amplitude=1e-9,
        bottom_drag=1e-7,
        mask=_land() if land else None,
        **settings,
    )


def _noise(seed: int = 0) -> jax.Array:
    return 1e-5 * jax.random.normal(jax.random.key(seed), (3, NY + 2, NX + 2), float)


def _store() -> jax.Array:
    return 1e-2 * jax.random.uniform(jax.random.key(1), (NY + 2, NX + 2))


@pytest.mark.parametrize("land", [False, True])
@pytest.mark.parametrize(
    "settings",
    [
        {},
        {"slip": 0.6, "lateral_viscosity": 50.0},
        {"scheme": None, "lateral_viscosity": 50.0},
        {"keep_volume": False},
        pytest.param({"scheme": WENOZ9, "slip": 0.6}, marks=pytest.mark.slow),
    ],
)
def test_the_flow_and_the_store_together_lose_no_energy_to_the_numerics(
    land: bool, settings: dict[str, Any]
) -> None:
    model = BackscatterQG.around(_model(land, **settings))
    state = model.state_of(_noise(), _store())
    water = (model.waters.area == 1.0).astype(float)
    share = (model.strat.H / model.strat.H.sum())[:, None, None]

    def above_the_shore(q: jax.Array) -> jax.Array:
        psi = model._invert_pv(q)
        return psi - model.waters.on_the_shore(psi)

    def energy(q: jax.Array) -> jax.Array:
        """Kinetic and available potential energy, by its definition."""
        return -0.5 * (share * above_the_shore(q) * q * water).sum()

    @jax.jit
    def rates(state: BackscatterQGState) -> tuple[Any, ...]:
        """∂ₜ of both energies, the work of wind and drag, and the parts of ∂ₜe."""
        tendency = model.vector_field(0.0, state)
        q = state.potential_vorticity
        _, flow = jax.jvp(energy, (q,), (tendency.potential_vorticity * water,))
        outside = model.wind(0.0, state).potential_vorticity
        outside = outside + model.drag(0.0, state).potential_vorticity
        work = -(share * above_the_shore(q) * outside * water).sum()
        parts = {name: part.sum() for name, part in model.eddy_budget(state).items()}
        return flow + tendency.eddy_energy.sum(), work, parts

    both, work, parts = rates(state)
    assert parts["loss"] > 0.0 > parts["return"]
    assert abs(parts["transport"]) < 1e-13 * parts["loss"]
    np.testing.assert_allclose(
        both,
        work + parts["decay"],
        rtol=0.0,
        atol=1e-13 * parts["loss"],
    )


def test_an_empty_store_leaves_the_flow_as_it_is() -> None:
    plain = _model(land=True, slip=0.6)
    model = BackscatterQG.around(plain)
    state = model.state_of(_noise())
    flow = BaroclinicQGState(potential_vorticity=state.potential_vorticity)
    np.testing.assert_allclose(
        eqx.filter_jit(model.vector_field)(0.0, state).potential_vorticity,
        eqx.filter_jit(plain.vector_field)(0.0, flow).potential_vorticity,
        rtol=1e-14,
    )


def test_a_uniform_store_is_carried_without_a_change() -> None:
    model = BackscatterQG.around(_model(land=True))
    psi = model._invert_pv(model.state_of(_noise()).potential_vorticity)
    water = (model.waters.area == 1.0).astype(float)
    # against the change of a store that is not uniform
    uneven = model._transport(_store() * water, psi)
    moved = model._transport(1e-2 * water, psi)
    assert float(jnp.abs(moved).max()) < 1e-12 * float(jnp.abs(uneven).max())


def test_the_loss_is_spread_and_not_changed_in_sum() -> None:
    near = BackscatterQG.around(_model(land=True), reach=1.0)
    far = BackscatterQG.around(_model(land=True), reach=1e5)
    q = near.state_of(_noise()).potential_vorticity
    loss = eqx.filter_jit(lambda q: near._loss(q, near._invert_pv(q)))(q)
    here, there = near._spread(loss), far._spread(loss)
    np.testing.assert_allclose(here.sum(), there.sum(), rtol=1e-12)
    assert float(there.std()) < 0.5 * float(here.std())


def test_no_energy_goes_back_to_the_grid_scale() -> None:
    model = BackscatterQG.around(_model())
    rows, columns = np.indices(model.grid.shape)
    waves = [(-1.0) ** (rows + columns), np.sin(np.pi * columns / 8)]
    store = model.state_of(_noise(), 1e-2).eddy_energy

    def gain(wave: np.ndarray) -> float:
        psi = jnp.asarray(wave) * jnp.ones((3, 1, 1))
        vorticity = model.ops.laplacian(psi, at="T")
        inside = (slice(6, -6), slice(6, -6))
        _, energy = model._return(store, psi)
        plain = -model.negative_viscosity(store) * vorticity[0] ** 2
        return float(energy[inside].sum() / plain[inside].sum())

    grid_scale, eddy = (gain(wave) for wave in waves)
    assert grid_scale < 1e-3
    assert eddy > 0.7


def test_nothing_passes_over_the_land_between_two_seas() -> None:
    ocean = np.pad(np.ones((NY, NX), bool), 1)
    ocean[:, 12] = False
    basin = BaroclinicQG.create(
        nx=NX,
        ny=NY,
        Lx=NX * SIDE,
        Ly=NY * SIDE,
        mask=gridax.Mask2D.from_mask(ocean),
        scheme=None,
        lateral_viscosity=50.0,
    )
    model = BackscatterQG.around(basin)
    west = (np.arange(NX + 2) < 12).astype(float)
    # the eastern sea is at rest, with energy in store
    state = model.state_of(_noise() * west, 1e-2)
    budget = eqx.filter_jit(model.eddy_budget)(state)
    returned = eqx.filter_jit(model.exchange)(0.0, state).potential_vorticity
    for field in (budget["loss"], budget["return"], returned):
        size = jnp.abs(field)
        assert float((size * (1 - west)).max()) < 1e-12 * float(size.max())
    q = state.potential_vorticity
    raw = eqx.filter_jit(lambda q: model._loss(q, model._invert_pv(q)))(q)
    np.testing.assert_allclose((budget["loss"] * west).sum(), (raw * west).sum())


def test_the_store_moves_with_the_mean_flow_and_spreads() -> None:
    model = BackscatterQG.around(_model(), decay=0.0, spreading=600.0)
    y, x = np.indices(model.grid.shape) * SIDE
    blob = jnp.asarray(np.exp(-((x - 2.4e5) ** 2 + (y - 2e5) ** 2) / (2 * 6e4**2)))
    speed = 0.1
    eastward = jnp.asarray(-speed * y) * jnp.ones((3, 1, 1))

    def rate(psi: jax.Array) -> jax.Array:
        return model._transport(blob * model._water(blob), psi)

    # K ∇²e at the centre of a Gaussian is −2 K e / σ², to second order in Δ
    spread = rate(jnp.zeros_like(eastward))
    np.testing.assert_allclose(spread[10, 12], -2 * 600.0 / 6e4**2, rtol=0.06)
    # −u ∂ₓe, with the error of an upwind difference
    carried = (rate(eastward) - spread)[10]
    centre = (carried * x[10]).sum() / blob[10].sum()
    np.testing.assert_allclose(centre, speed, rtol=0.1)


def test_a_store_goes_to_a_finer_grid() -> None:
    coarse, fine = (
        BackscatterQG.around(BaroclinicQG.create(nx=n, ny=n, scheme=Upwind(3)))
        for n in (12, 24)
    )
    q = 1e-6 * jax.random.normal(jax.random.key(0), (3, 14, 14))
    moved = regrid_state(coarse, coarse.state_of(q, 1e-2), fine)
    assert moved.eddy_energy.shape == fine.grid.shape
    np.testing.assert_allclose(moved.eddy_energy[6:18, 6:18], 1e-2)


def test_a_constrained_efficiency_gives_the_same_model() -> None:
    plain = BackscatterQG.around(_model())
    bound = eqx.tree_at(
        lambda m: m.efficiency, plain, Reparametrised("softplus").parameter(0.4)
    )
    state = plain.state_of(_noise(), _store())
    np.testing.assert_allclose(
        bound.negative_viscosity(state.eddy_energy),
        plain.negative_viscosity(state.eddy_energy),
    )
    for name in ("potential_vorticity", "eddy_energy"):
        ours, theirs = (
            getattr(m.vector_field(0.0, state), name) for m in (bound, plain)
        )
        np.testing.assert_allclose(ours, theirs, rtol=1e-12, atol=1e-25)


def test_the_return_stops_when_the_store_is_empty() -> None:
    model = BackscatterQG.around(_model())
    viscosity = model.negative_viscosity(jnp.array([[-1e-2, 0.0, 1e-9, 1.0]]))[0]
    np.testing.assert_array_equal(viscosity[:2], 0.0)
    assert viscosity[2] < 0.0
    # −c Δ √(2e) for a full store
    np.testing.assert_allclose(viscosity[3], -0.4 * SIDE * np.sqrt(2.0), rtol=1e-3)
    slope = jax.grad(lambda e: model.negative_viscosity(e).sum())(jnp.zeros((2, 2)))
    assert bool(jnp.isfinite(slope).all())


def test_a_run_gives_energy_back() -> None:
    plain = _model()
    model = BackscatterQG.around(plain)
    q = _noise()
    state = model.state_of(q, 1e-2)
    end = model.step(state, 1800.0)
    still = plain.step(BaroclinicQGState(potential_vorticity=q), 1800.0)
    energy = [
        float(m.diagnose(s).total_kinetic_energy)
        for m, s in ((model, end), (plain, still))
    ]
    assert energy[0] > energy[1]


def test_the_spectral_budget_names_the_return() -> None:
    model = BackscatterQG.around(_model(slip=0.6))
    budget = spectral_energy_budget(model, model.state_of(_noise(), 1e-2))
    assert float(budget.terms["backscatter"].sum()) > 0.0
    largest = max(float(jnp.abs(term).max()) for term in budget.terms.values())
    assert float(jnp.abs(budget.residual).max()) < 1e-13 * largest


def test_grad_reaches_the_efficiency_and_the_store() -> None:
    model = BackscatterQG.around(_model())
    state = model.state_of(_noise(), 1e-2)

    def cost(efficiency: jax.Array, store: jax.Array) -> jax.Array:
        changed = eqx.tree_at(lambda m: m.efficiency, model, efficiency)
        start = eqx.tree_at(lambda s: s.eddy_energy, state, store)
        q = changed.vector_field(0.0, start).potential_vorticity
        return 1e20 * (q**2).sum()

    at = (jnp.asarray(0.4), state.eddy_energy)
    slopes = jax.grad(cost, argnums=(0, 1))(*at)
    along = (jnp.asarray(1.0), _store())
    step = 1e-5
    ahead, behind = (
        cost(*(x + sign * step * d for x, d in zip(at, along, strict=True)))
        for sign in (1.0, -1.0)
    )
    expected = sum(jnp.vdot(a, b) for a, b in zip(slopes, along, strict=True))
    np.testing.assert_allclose((ahead - behind) / (2 * step), expected, rtol=1e-5)


def test_what_it_cannot_hold_is_refused() -> None:
    open_box = OpenBaroclinicQG.around(_model(), jnp.zeros((3, NY + 2, NX + 2)))
    with pytest.raises(ConfigurationError, match="not a OpenBaroclinicQG"):
        BackscatterQG.around(open_box)
    for name in ("floor", "smoothing", "reach"):
        with pytest.raises(ConfigurationError, match=f"{name} must be positive"):
            BackscatterQG.around(_model(), **{name: 0.0})
