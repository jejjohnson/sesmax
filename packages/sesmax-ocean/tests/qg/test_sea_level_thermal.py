"""Thermal QG: the temperature of `SeaLevelQG` that acts on the flow."""

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from gridax import Mask2D
from gridax.schemes import WENO, Upwind

from sesmax_core.forcing import ConstantForcing
from sesmax_core.train import rollout
from sesmax_ocean.errors import ConfigurationError
from sesmax_ocean.qg import SeaLevelQG, SeaLevelTemperatureState, following_flux


BLOCK = 21600.0
F0, GRAVITY, SPEED = 9e-5, 9.80665, 2.7
RADIUS = SPEED / F0  # L_d (m)
STERIC = 0.05  # σ (m/K)


@pytest.fixture(autouse=True)
def _float64() -> Any:
    with jax.enable_x64(True):
        yield


def _nodes(cells: int, side: float) -> tuple[np.ndarray, np.ndarray]:
    y, x = np.mgrid[: cells + 2, : cells + 2] * side
    return x, y


def _model(
    cells: int, side: float, sea_level: Any = 0.0, warm: Any = 0.0, **changes: Any
) -> SeaLevelQG:
    """The model on ``cells`` squares, between steady maps of η and T."""
    shape = (cells + 2, cells + 2)
    settings: dict[str, Any] = {
        "background": ConstantForcing(jnp.broadcast_to(jnp.asarray(sea_level), shape)),
        "temperature_background": ConstantForcing(
            jnp.broadcast_to(jnp.asarray(warm), shape)
        ),
        "coriolis_parameter": F0,
        "wave_speed": SPEED,
        "substeps": 6,
        "steric_height": STERIC,
    }
    length = cells * side
    return SeaLevelQG.create(
        nx=cells, ny=cells, Lx=length, Ly=length, **{**settings, **changes}
    )


def _state(sea_level: Any, temperature: Any) -> SeaLevelTemperatureState:
    return SeaLevelTemperatureState(
        sea_level=jnp.asarray(sea_level), temperature=jnp.asarray(temperature)
    )


def _run(model: SeaLevelQG, state: Any, blocks: int) -> Any:
    path = rollout(model, state, dt=BLOCK, n_steps=blocks)
    return jax.tree.map(lambda leaf: leaf[-1], path)


def _eddy_and_blob() -> tuple[np.ndarray, np.ndarray]:
    """An eddy of 20 cm and a warm blob of 3 K on its flank, on 24 cells of 20 km."""
    x, y = _nodes(24, 2e4)
    eddy = 0.2 * np.exp(-((x - 2.4e5) ** 2 + (y - 2.4e5) ** 2) / 6e4**2)
    blob = 3.0 * np.exp(-((x - 2.9e5) ** 2 + (y - 2.4e5) ** 2) / 5e4**2)
    return eddy, blob


def _streamfunction(state: Any) -> np.ndarray:
    """ψ = (g/f₀) (η − σ T / 2)."""
    return GRAVITY / F0 * np.asarray(state.sea_level - 0.5 * STERIC * state.temperature)


def _energy(state: Any, side: float) -> float:
    """∑ (|∇ψ|² + ψ² / L_d²) / 2."""
    psi = _streamfunction(state)[:-1, :-1]
    slopes = sum((np.diff(psi, axis=axis) ** 2).sum() for axis in (0, 1)) / side**2
    return 0.5 * (slopes + (psi**2).sum() / RADIUS**2)


@pytest.mark.parametrize("warm_to_the_right", [True, False])
def test_a_wave_on_a_front_grows_as_in_theory(warm_to_the_right: bool) -> None:
    """A wave packet on uniform gradients, against the plane wave of the linear model.

    With ψ = −U y + ψ′, θ = −B y + θ′ and F = 1/L_d², a wave exp(i k x) obeys

        ∂ₜψ′ = i k [(F (U + B) / (k² + F) − U) ψ′ − F U / (k² + F) θ′]
        ∂ₜθ′ = i k [B ψ′ − U θ′]

    (Warneford and Dellar, 2013). It grows if U B > 0, the warm water to the right of
    the current, and not if U B < 0. The scheme and the width of the packet cost 2 %.
    """
    cells, side = 128, 1e4
    current, front = 0.5, 0.5 if warm_to_the_right else -0.5
    x, y = _nodes(cells, side)
    k, screening = 2 * np.pi / 1.6e5, RADIUS**-2
    share = screening / (k**2 + screening)
    matrix = (1j * k) * np.array(
        [[share * (current + front) - current, -share * current], [front, -current]]
    )
    rates, waves = np.linalg.eig(matrix)
    fastest = rates.real.argmax()
    rate, (wave_psi, wave_theta) = rates[fastest].real, waves[:, fastest]

    middle = 0.5 * cells * side
    packet = np.exp(1j * k * x - ((x - middle) ** 2 + (y - middle) ** 2) / 2.5e5**2)

    def fields(size: float) -> tuple[np.ndarray, np.ndarray]:
        psi = -current * (y - middle) + size * (wave_psi * packet).real
        theta = -front * (y - middle) + size * (wave_theta * packet).real
        # η = (f₀/g) (ψ + θ) and T = 2 f₀ θ / (g σ)
        return F0 / GRAVITY * (psi + theta), 2 * F0 / (GRAVITY * STERIC) * theta

    base = fields(0.0)
    model = _model(cells, side, *base, scheme=None, substeps=12)
    first = _state(*fields(10.0))
    last = _run(model, first, 4)

    def size(state: Any) -> float:
        warm = np.asarray(state.temperature) - base[1]
        return float(np.sqrt((warm[3:-4, 3:-4] ** 2).sum()))

    growth = np.log(size(last) / size(first)) / (4 * BLOCK)
    if warm_to_the_right:
        assert rate * 86400 > 0.5  # an e-folding within two days
        assert growth == pytest.approx(rate, rel=0.05)
    else:
        assert rate == pytest.approx(0.0, abs=1e-12)
        assert abs(growth) * 86400 < 0.02


def test_the_energy_stays_while_the_temperature_acts() -> None:
    eddy, blob = _eddy_and_blob()
    first = _state(eddy, blob)
    model = _model(24, 2e4, scheme=None, substeps=24)
    last = _run(model, first, 8)
    assert _energy(last, 2e4) == pytest.approx(_energy(first, 2e4), rel=1e-3)
    # which is no accident: the flow is another one than with a passive temperature
    passive = _run(_model(24, 2e4, scheme=None, steric_height=None), first, 8)
    assert float(jnp.abs(last.sea_level - passive.sea_level).max()) > 0.01


@pytest.mark.parametrize("scheme", [None, Upwind(3)])
def test_no_steric_height_is_a_passive_temperature(scheme: Any) -> None:
    first = _state(*_eddy_and_blob())
    zero, none = (
        _run(_model(24, 2e4, scheme=scheme, steric_height=height), first, 2)
        for height in (0.0, None)
    )
    np.testing.assert_allclose(zero.sea_level, none.sea_level, atol=1e-13)
    np.testing.assert_allclose(zero.temperature, none.temperature, atol=1e-12)


def _island() -> Mask2D:
    cells = np.ones((26, 26), dtype=bool)
    cells[8:16, 3:9] = False
    return Mask2D.from_mask(cells)


@pytest.mark.parametrize(
    "scheme",
    [
        None,
        pytest.param(Upwind(3), marks=pytest.mark.slow),
        pytest.param(WENO(9, variant="z"), marks=pytest.mark.slow),
    ],
)
@pytest.mark.parametrize("mask", [None, _island()], ids=["open", "island"])
def test_the_zero_of_the_temperature_says_nothing(
    mask: Mask2D | None, scheme: Any
) -> None:
    eddy, blob = _eddy_and_blob()
    settings: dict[str, Any] = {"mask": mask, "scheme": scheme}
    here = _run(_model(24, 2e4, **settings), _state(eddy, blob), 2)
    warmer = _state(eddy, blob + 7.0)
    there = _run(_model(24, 2e4, warm=7.0, **settings), warmer, 2)
    # 0.18 m of rise that must cancel, in double precision
    water = 1.0 if mask is None else mask.wet(at="X")
    moved = water * (there.sea_level - here.sea_level)
    np.testing.assert_allclose(moved, 0.0, atol=1e-12)


def test_a_step_back_undoes_a_step() -> None:
    first = _state(*_eddy_and_blob())
    model = _model(24, 2e4, scheme=None, coriolis_gradient=2e-11, substeps=48)
    again = model.step_back(model.step(first, BLOCK), BLOCK, t0=BLOCK)
    # the rim takes the map, where the start had the thin tail of the blob
    np.testing.assert_allclose(again.sea_level, first.sea_level, atol=1e-5)
    np.testing.assert_allclose(again.temperature, first.temperature, atol=1e-3)


def test_a_coast_keeps_the_sea_level_finite_and_ignores_what_land_holds() -> None:
    eddy, blob = _eddy_and_blob()
    model = _model(24, 2e4, scheme=None, mask=_island())
    odd = blob.copy()
    odd[9:15, 4:8] = 100.0  # nodes with land on every side
    plain, strange = (_run(model, _state(eddy, warm), 2) for warm in (blob, odd))
    np.testing.assert_allclose(strange.sea_level, plain.sea_level, atol=1e-12)
    assert float(jnp.abs(plain.sea_level).max()) < 0.3


def test_the_gradient_in_the_steric_height_matches_finite_differences() -> None:
    first = _state(*_eddy_and_blob())
    model = _model(24, 2e4, scheme=None, recompute=False)

    @jax.jit
    def cost(height: Any) -> Any:
        changed = eqx.tree_at(lambda m: m.steric_height, model, height)
        return jnp.sum(changed.step(first, BLOCK).sea_level ** 2)

    step = 1e-5
    slope = (cost(STERIC + step) - cost(STERIC - step)) / (2 * step)
    assert abs(float(slope)) > 1e-3
    at = jnp.asarray(STERIC)
    np.testing.assert_allclose(jax.grad(cost)(at), slope, rtol=1e-5)


def test_the_flux_that_holds_the_maps_feels_the_temperature() -> None:
    eddy, blob = _eddy_and_blob()
    model = _model(24, 2e4, eddy, blob)
    flux = following_flux(model, n_blocks=2, dt=BLOCK, share=1.0)
    held = eqx.tree_at(lambda m: m.flux, model, flux, is_leaf=lambda leaf: leaf is None)
    later = held.step(_state(eddy, blob), BLOCK)
    np.testing.assert_allclose(later.sea_level, eddy, atol=1e-9)


def test_rejects_what_thermal_qg_does_not_have() -> None:
    with pytest.raises(ConfigurationError, match="needs a temperature_background"):
        _model(24, 2e4, temperature_background=None)
    for other in ({"deep_current": (0.1, 0.0)}, {"wave_speed": np.full((26, 26), 2.0)}):
        with pytest.raises(ConfigurationError, match="does not go with"):
            _model(24, 2e4, **other)
