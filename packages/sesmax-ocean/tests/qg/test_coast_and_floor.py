"""Friction along the coast and a sea floor in the layered QG model."""

from __future__ import annotations

import dataclasses
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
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
        ({"seabed": np.zeros((3, 3))}, "seabed has the shape"),
        ({"seabed": np.full((N + 2, N + 2), 3000.0)}, "above the bottom layer"),
    ],
)
def test_settings_that_make_no_sense(settings: dict, message: str) -> None:
    with pytest.raises(ConfigurationError, match=message):
        _create(**settings)


def _spec(**params: float) -> dict[str, Any]:
    strat = {"H": [1000.0, 3000.0], "g_prime": [9.81, 0.025]}
    return {"name": "multilayer_qg", "stratification": strat, "params": params}


def test_a_scenario_gives_its_floor_when_the_run_smooths_it() -> None:
    """Land does not raise the floor beside it, and a shelf stops at the layer's top."""
    depth, wet = np.full((8, 10), 3800.0), np.ones((8, 10))
    depth[:, 8] = 200.0
    depth[:, 0], wet[:, 0] = 0.0, 0.0
    box = Geometry(
        kind="rectangular",
        nx=10,
        ny=8,
        Lx=5e5,
        Ly=4e5,
        mask=jnp.asarray(wet),
        bathymetry=jnp.asarray(depth),
    )
    scenario = Scenario("box", box)
    with pytest.raises(NotImplementedError, match="seabed_smoothing"):
        get_model("multilayer_qg").build(scenario, _spec(slip=0.6))
    model, _ = get_model("multilayer_qg").build(
        scenario, _spec(slip=0.6, seabed_smoothing=0.0)
    )
    floor = np.asarray(model.seabed)
    assert float(model.params.slip) == pytest.approx(0.6)
    # node i lies between the cells i − 1 and i of the interior
    np.testing.assert_allclose(floor[4, 3:8], 200.0)
    np.testing.assert_allclose(floor[4, 8:10], (200.0 + 3000.0) / 2)
    smooth, _ = get_model("multilayer_qg").build(
        scenario, _spec(seabed_smoothing=1.5e5)
    )
    assert 200.0 < float(smooth.seabed[4, 8]) < 1600.0
    np.testing.assert_allclose(np.asarray(smooth.seabed)[4, 0:2], 200.0, atol=1.0)
