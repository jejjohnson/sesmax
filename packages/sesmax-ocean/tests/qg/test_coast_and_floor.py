"""Friction along the coast and a sea floor in the layered QG model."""

from __future__ import annotations

import dataclasses
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from gauss_flows_maps.reparam import Reparametrised
from gridax import Mask2D

from sesmax_ocean.errors import ConfigurationError
from sesmax_ocean.qg import (
    BaroclinicQG,
    BaroclinicQGState,
    OpenBaroclinicQG,
    spectral_energy_budget,
)
from sesmax_ocean.scenarios import Geometry, Scenario, get_model


N = 12
SIDE = 5.0e4  # the side of a cell (m)
SIZE = {"nx": N, "ny": N, "Lx": N * SIDE, "Ly": N * SIDE}
SCHEMES = pytest.mark.parametrize("scheme", ["weno", "arakawa"])


@pytest.fixture(autouse=True)
def _float64() -> Any:
    with jax.enable_x64(True):
        yield


def _mask() -> Mask2D:
    """A box with an island of 3 x 3 cells: the nodes 6 to 9 of y and 7 to 10 of x."""
    wet = np.ones((N, N), dtype=bool)
    wet[6:9, 7:10] = False
    return Mask2D.from_mask(jnp.pad(jnp.asarray(wet), 1))


def _create(scheme: str = "weno", **settings: Any) -> BaroclinicQG:
    extra = {"scheme": None} if scheme == "arakawa" else {}
    return BaroclinicQG.create(**SIZE, **extra, **settings)


def _random(model: BaroclinicQG, layers: int = 3) -> BaroclinicQGState:
    q = 1e-5 * jax.random.normal(jax.random.key(0), (layers, *model.grid.shape))
    return model.apply_boundary_conditions(BaroclinicQGState(potential_vorticity=q))


def _rate(model: BaroclinicQG, state: BaroclinicQGState) -> np.ndarray:
    tendency = model.vector_field(0.0, state).potential_vorticity
    return np.asarray(tendency)[:, 1:-2, 1:-2]


@SCHEMES
@pytest.mark.parametrize("keep_volume", [True, False])
def test_a_slip_of_one_is_free_slip(scheme: str, keep_volume: bool) -> None:
    settings = {"lateral_viscosity": 500.0, "keep_volume": keep_volume}
    free = _create(scheme, **settings)
    state = _random(free)
    slipping = _rate(_create(scheme, slip=1.0, **settings), state)
    np.testing.assert_allclose(slipping, _rate(free, state), rtol=1e-12, atol=1e-24)
    rough = _rate(_create(scheme, slip=0.5, **settings), state)
    assert np.abs(rough - slipping).max() > 1e-3 * np.abs(slipping).max()


def test_the_vorticity_on_the_coast() -> None:
    """2 (1 − s) Δψ / d² on a straight coast, half of the sum at a corner."""
    model = _create(mask=_mask(), slip=0.6)
    psi = np.asarray(model._invert_pv(_random(model).potential_vorticity))
    zeta = np.asarray(model._slip_vorticity(jnp.asarray(psi)))
    share = 0.4 / SIDE**2
    # the western wall, and the southern coast of the island
    np.testing.assert_allclose(
        zeta[:, 4, 0], 2 * share * (psi[:, 4, 1] - psi[:, 4, 0]), rtol=1e-12
    )
    np.testing.assert_allclose(
        zeta[:, 6, 8], 2 * share * (psi[:, 5, 8] - psi[:, 6, 8]), rtol=1e-12
    )
    # its south-western corner, with water on two sides
    both = psi[:, 5, 7] + psi[:, 6, 6] - 2 * psi[:, 6, 7]
    np.testing.assert_allclose(zeta[:, 6, 7], share * both, rtol=1e-12)
    # none in a corner of the box, in the water or inside the island
    assert not zeta[:, [0, 3, 7], [0, 3, 8]].any()


def test_friction_along_the_wall_takes_energy() -> None:
    """The viscosity of a gyre takes more energy where the wall holds the water back."""
    y, x = np.mgrid[: N + 2, : N + 2] / N
    psi = np.sin(np.pi * x) ** 2 * np.sin(np.pi * y) ** 2
    psi[-1], psi[:, -1] = 0.0, 0.0

    def loss(slip: float) -> float:
        model = _create(num_layers=1, H=(500.0,), g_prime=(9.81,), slip=slip,
                        lateral_viscosity=100.0, keep_volume=False)  # fmt: skip
        reference = jnp.zeros((1, *model.grid.shape))
        q = OpenBaroclinicQG.around(
            dataclasses.replace(
                model, params=dataclasses.replace(model.params, slip=None)
            ),
            reference,
        ).state_of(1e4 * psi[None])
        rate = model.viscosity(0.0, q).potential_vorticity[0]
        # −∂ₜE = Σ ψ ∂ₜq
        return float((psi * np.asarray(rate)).sum())

    free, half, none = loss(1.0), loss(0.5), loss(0.0)
    assert 0.0 < free < half < none


def test_the_slip_has_a_gradient() -> None:
    """The derivative of a tendency in the slip, against a central difference."""
    model = _create(slip=0.6)
    state = _random(model)

    def size(slip: Any) -> Any:
        params = dataclasses.replace(model.params, slip=slip)
        changed = dataclasses.replace(model, params=params)
        return (changed.vector_field(0.0, state).potential_vorticity ** 2).sum()

    slope = jax.grad(size)(jnp.asarray(0.6))
    by_hand = (size(0.6 + 1e-4) - size(0.6 - 1e-4)) / 2e-4
    np.testing.assert_allclose(slope, by_hand, rtol=1e-4)


@SCHEMES
def test_a_sloping_floor_is_a_beta(scheme: str) -> None:
    """b = a y in one layer is the model with β + f₀ a / H."""
    column = {"num_layers": 1, "H": (4000.0,), "g_prime": (9.81,)}
    slope = 1e-4
    flat = _create(scheme, **column, coriolis_gradient=2e-11 + 9.375e-5 * slope / 4e3)
    floor = np.broadcast_to(slope * SIDE * np.arange(N + 2)[:, None], (N + 2, N + 2))
    sloping = _create(scheme, **column, coriolis_gradient=2e-11, seabed=floor)
    state = _random(flat, layers=1)
    np.testing.assert_allclose(_rate(sloping, state), _rate(flat, state), rtol=1e-9)


def _floor() -> np.ndarray:
    y, x = np.mgrid[: N + 2, : N + 2] / N
    return 300.0 * np.sin(2 * np.pi * x) * np.cos(np.pi * y)


def test_the_floor_acts_on_the_bottom_layer_and_does_no_work() -> None:
    flat, rough = _create("arakawa"), _create("arakawa", seabed=_floor())
    state = _random(flat)
    difference = _rate(rough, state) - _rate(flat, state)
    assert not difference[:2].any()
    # J(ψ, b) takes no energy from the bottom layer: Σ (ψ − ψ_wall) J(ψ, b) = 0
    psi = np.asarray(rough._invert_pv(state.potential_vorticity))[2]
    work = (psi - psi[0, 0])[1:-2, 1:-2] * difference[2]
    assert np.abs(work).sum() > 0.0
    assert abs(work.sum()) < 1e-12 * np.abs(work).sum()


@SCHEMES
def test_the_energy_budget_names_both(scheme: str) -> None:
    model = _create(scheme, slip=0.4, seabed=_floor(), lateral_viscosity=500.0)
    budget = spectral_energy_budget(model, _random(model))
    assert {"seabed", "coast_friction"} <= set(budget.terms)
    largest = max(float(jnp.abs(term).max()) for term in budget.terms.values())
    assert float(jnp.abs(budget.residual).max()) < 1e-13 * largest


def test_an_open_box_has_the_floor_and_no_slip() -> None:
    box = _create(seabed=_floor())
    psi = jnp.zeros((3, *box.grid.shape))
    opened, flat = (OpenBaroclinicQG.around(m, psi) for m in (box, _create()))
    state = _random(box)
    assert np.abs(_rate(opened, state) - _rate(flat, state))[2].max() > 0.0
    with pytest.raises(ConfigurationError, match="slip is for closed walls"):
        OpenBaroclinicQG.around(_create(slip=0.6), psi)


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"slip": 1.2}, "between 0 and 1"),
        ({"slip": 0.0, "poisson_bc": "dct", "keep_volume": False}, "needs poisson_bc"),
        ({"seabed": np.zeros((3, 3))}, "seabed has the shape"),
        ({"seabed": np.full((N + 2, N + 2), 3000.0)}, "above the bottom layer"),
    ],
)
def test_settings_that_make_no_sense(settings: dict, message: str) -> None:
    with pytest.raises(ConfigurationError, match=message):
        _create(**settings)


def test_a_constrained_slip_is_read_unwrapped() -> None:
    share = Reparametrised("sigmoid", lower=0.0, upper=1.0).parameter(0.6)
    bounded, plain = _create(slip=share), _create(slip=0.6)
    state = _random(plain)
    np.testing.assert_allclose(_rate(bounded, state), _rate(plain, state), rtol=1e-9)


def _spec(**params: float) -> dict[str, Any]:
    strat = {"H": [1000.0, 3000.0], "g_prime": [9.81, 0.025]}
    return {"name": "multilayer_qg", "stratification": strat, "params": params}


def _basin(shelf: slice, depth: float = 3800.0) -> Scenario:
    """A box of 40 x 40 cells of 50 km, with three columns of land and a shelf."""
    depths, wet = np.full((40, 40), depth), np.ones((40, 40))
    depths[:, shelf] = 200.0
    depths[:, :3], wet[:, :3] = 0.0, 0.0
    box = Geometry(
        kind="rectangular",
        nx=40,
        ny=40,
        Lx=2e6,
        Ly=2e6,
        mask=jnp.asarray(wet),
        bathymetry=jnp.asarray(depths),
    )
    return Scenario("box", box)


def test_a_scenario_gives_its_floor_when_the_run_smooths_it() -> None:
    """A shelf stops at the top of the bottom layer."""
    scenario, build = _basin(slice(30, 40)), get_model("multilayer_qg").build
    with pytest.raises(NotImplementedError, match="seabed_smoothing"):
        build(scenario, _spec(slip=0.6))
    model, _ = build(scenario, _spec(slip=0.6, seabed_smoothing=0.0))
    floor = np.asarray(model.seabed)
    assert float(model.params.slip) == pytest.approx(0.6)
    # node i lies between the cells i − 1 and i of the interior
    np.testing.assert_allclose(floor[4, 3:30], 200.0)
    np.testing.assert_allclose(floor[4, 30], (200.0 + 3000.0) / 2)
    np.testing.assert_allclose(floor[4, 31:], 3000.0)
    smooth, _ = build(scenario, _spec(seabed_smoothing=1.5e5))
    assert 200.0 < float(smooth.seabed[4, 29]) < 1600.0


@pytest.mark.parametrize("smoothing", [0.0, 1e4, 1.5e5])
def test_land_makes_no_step_in_the_floor_beside_a_coast(smoothing: float) -> None:
    build = get_model("multilayer_qg").build
    model, _ = build(_basin(slice(0, 0)), _spec(seabed_smoothing=smoothing))
    np.testing.assert_allclose(np.asarray(model.seabed)[:, 3:], 200.0)


def test_a_wide_shelf_stays_inside_the_bottom_layer() -> None:
    """The mean of many cells at the top of the layer rounds to a little above it."""
    build = get_model("multilayer_qg").build
    model, _ = build(_basin(slice(3, 25)), _spec(seabed_smoothing=2e5))
    assert float(model.seabed.max()) == 3000.0


def test_there_is_no_floor_to_smooth_without_a_bathymetry() -> None:
    box = Geometry(kind="rectangular", nx=8, ny=8, Lx=4e5, Ly=4e5)
    with pytest.raises(ConfigurationError, match="has none"):
        get_model("multilayer_qg").build(
            Scenario("box", box), _spec(seabed_smoothing=1e5)
        )
