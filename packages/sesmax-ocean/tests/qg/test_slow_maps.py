"""`SeaLevelQG` with a Coriolis parameter and a wave speed that vary over the box."""

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from gridax import Mask2D
from gridax.schemes import Upwind

from sesmax_core.fields import values
from sesmax_core.forcing import ConstantForcing
from sesmax_core.train import rollout
from sesmax_ocean._src.qg.slow_maps import SlowMaps
from sesmax_ocean.errors import ConfigurationError
from sesmax_ocean.observables import ocean_observables
from sesmax_ocean.qg import (
    BaroclinicQG,
    SeaLevelQG,
    SeaLevelQGState,
    SeaLevelTemperatureState,
)


DAY = 86400.0
BLOCK = 21600.0
F0, BETA = 9e-5, 1.8e-11


@pytest.fixture(autouse=True)
def _float64() -> Any:
    with jax.enable_x64(True):
        yield


def _nodes(nx: int, ny: int, cell: float) -> tuple[np.ndarray, np.ndarray]:
    y, x = np.mgrid[: ny + 2, : nx + 2] * cell
    return x, y


def _model(nx: int, ny: int, cell: float, edges: Any = None, **changes: Any) -> Any:
    if edges is None:
        edges = np.zeros((ny + 2, nx + 2))
    settings: dict[str, Any] = {"substeps": 6, "scheme": None}
    return SeaLevelQG.create(
        nx=nx,
        ny=ny,
        Lx=nx * cell,
        Ly=ny * cell,
        background=ConstantForcing(jnp.asarray(edges)),
        **{**settings, **changes},
    )


@eqx.filter_jit
def _run(model: SeaLevelQG, start: Any, steps: int) -> Any:
    state = SeaLevelQGState(sea_level=jnp.asarray(start))
    return rollout(model, state, dt=BLOCK, n_steps=steps).sea_level[-1]


def _jet_and_eddy(nx: int, ny: int, cell: float) -> tuple[np.ndarray, np.ndarray]:
    x, y = _nodes(nx, ny, cell)
    jet = -0.4 * np.tanh((y - 0.5 * ny * cell) / (0.15 * ny * cell))
    r2 = (x - 0.5 * nx * cell) ** 2 + (y - 0.4 * ny * cell) ** 2
    return jet, 0.1 * np.exp(-r2 / 5e4**2)


@pytest.mark.parametrize(("scheme", "land"), [(Upwind(3), False), (None, True)])
def test_even_maps_give_the_run_of_the_numbers(scheme: Any, land: bool) -> None:
    nx, ny, cell = 24, 20, 2e4
    mask = None
    if land:
        cells = np.pad(np.ones((ny, nx)), 1)
        cells[1:6, 1:8] = 0.0
        mask = Mask2D.from_mask(cells)
    jet, eddy = _jet_and_eddy(nx, ny, cell)
    settings = {"edges": jet, "scheme": scheme, "mask": mask}
    numbers = _model(
        nx,
        ny,
        cell,
        coriolis_parameter=F0,
        coriolis_gradient=BETA,
        wave_speed=2.5,
        **settings,
    )
    # one c everywhere, β as a number
    even = _model(
        nx,
        ny,
        cell,
        coriolis_parameter=F0,
        coriolis_gradient=BETA,
        wave_speed=np.full((ny + 2, nx + 2), 2.5),
        **settings,
    )
    start = jet + eddy
    one, other = (_run(model, start, 4) for model in (numbers, even))
    moved = np.abs(one - start).max()
    assert moved > 0.01
    # five cycles of the multigrid solve leave about 1e-6 of ψ
    np.testing.assert_allclose(other, one, atol=1e-4 * moved)


def test_the_solve_converges_at_second_order() -> None:
    """ψ = sin(πx/L) sin(2πy/L) under a radius from 20 to 60 km."""
    length = 1e6

    def error(n: int) -> float:
        cell = length / n
        x, y = _nodes(n, n, cell)
        f = 7e-5 + 3e-5 * y[:, 0] / length
        speed = 1.8 + 2.0 * np.sin(np.pi * x / length) ** 2 * (1.0 - y / length)
        box = BaroclinicQG.create(
            nx=n, ny=n, Lx=length, Ly=length, num_layers=1, H=(0.7,), g_prime=(9.8,)
        )
        maps = SlowMaps.on(box, f, speed)
        psi = np.sin(np.pi * x / length) * np.sin(2.0 * np.pi * y / length)
        q = -(5.0 * (np.pi / length) ** 2 + (f[:, None] / speed) ** 2) * psi
        found = maps.streamfunction(jnp.asarray(q)[None])[0]
        return float(np.abs(found - psi)[:-1, :-1].max())

    coarse, fine = error(16), error(32)
    assert 3.5 < coarse / fine < 4.5


def test_a_long_wave_drifts_at_the_speed_of_its_own_place() -> None:
    """−β / (κ² + f²/c²), for a packet in the south and one in the north of a box.

    f changes by 40 % and c by a third, so the speeds differ by a factor of three.
    """
    nx, ny, cell = 100, 60, 2e4
    x, y = _nodes(nx, ny, cell)
    f = 7.5e-5 + 2.5e-11 * y[:, 0]
    speed = 3.0 - 1.0 * y / (ny * cell)
    model = _model(nx, ny, cell, coriolis_parameter=f, wave_speed=speed, substeps=2)
    wavenumber, rows = 2.0 * np.pi / 6e5, (15, 45)
    along = np.exp(-0.5 * ((x - 0.6 * nx * cell) / 2.5e5) ** 2) * np.cos(wavenumber * x)
    across = [np.exp(-0.5 * ((y - row * cell) / 1.0e5) ** 2) for row in rows]
    start = 1e-6 * sum(across) * along
    end = np.asarray(_run(model, start, 80))

    drifts, theories = [], []
    for row in rows:
        # the phase of the wave along the latitude of the packet
        carrier = np.exp(-1j * wavenumber * x[row])
        phases = [np.angle(np.sum(carrier * sea[row])) for sea in (start, end)]
        drifts.append((phases[0] - phases[1]) / wavenumber)
        # κ² has the wave and the width of the packet to the north and south
        squared = wavenumber**2 + 0.5 / 1.0e5**2
        radius2 = (speed[row, 0] / f[row]) ** 2
        theories.append(-2.5e-11 / (squared + 1.0 / radius2) * 20.0 * DAY)
    np.testing.assert_allclose(drifts, theories, rtol=0.05)


def test_a_current_across_a_front_of_the_wave_speed_stays() -> None:
    """ζ is zero in it, so nothing moves, also under an upwind scheme."""
    nx, ny, cell = 40, 20, 1e4
    x, y = _nodes(nx, ny, cell)
    speed = 2.0 + 1.0 * np.tanh((x - 2e5) / 1.5e4)
    slope = -6e-6 * y
    model = _model(
        nx, ny, cell, edges=slope, scheme=Upwind(3), wave_speed=np.maximum(speed, 1.0)
    )
    np.testing.assert_allclose(_run(model, slope, 8), slope, atol=1e-9)


def _sloping_maps(nx: int, ny: int, cell: float) -> dict[str, Any]:
    x, y = _nodes(nx, ny, cell)
    f = 8e-5 + 2.5e-11 * y[:, 0]
    speed = 2.8 - 1.0 * y / (ny * cell) + 0.3 * np.cos(np.pi * x / (nx * cell))
    return {"coriolis_parameter": f, "wave_speed": speed}


def test_the_zero_of_the_sea_level_changes_nothing() -> None:
    nx, ny, cell = 24, 20, 2e4
    jet, eddy = _jet_and_eddy(nx, ny, cell)
    maps = _sloping_maps(nx, ny, cell)

    def change(zero: float) -> np.ndarray:
        model = _model(nx, ny, cell, edges=jet + zero, **maps)
        start = jet + eddy + zero
        return np.asarray(_run(model, start, 2)) - start

    np.testing.assert_allclose(change(1.0), change(0.0), atol=1e-10)


def test_the_energy_of_a_closed_box_is_kept() -> None:
    """½ ∫ |∇ψ|² + ψ²/L_d² with one f, in Arakawa's Jacobian, on a nonlinear eddy."""
    nx, ny, cell = 32, 32, 1e4
    x, y = _nodes(nx, ny, cell)
    speed = 2.0 + 1.0 * y / (ny * cell)
    model = _model(nx, ny, cell, coriolis_parameter=F0, wave_speed=speed, substeps=24)
    r2 = ((x - 1.6e5) / 5e4) ** 2 + ((y - 1.6e5) / 3e4) ** 2
    start = 0.3 * np.exp(-r2)

    def energy(sea_level: Any) -> float:
        rise, climb = (np.diff(sea_level, axis=axis) / cell for axis in (0, 1))
        stored = (sea_level * F0 / speed) ** 2
        return float((rise**2).sum() + (climb**2).sum() + stored.sum())

    end = _run(model, start, 8)
    assert np.abs(end - start).max() > 0.05
    np.testing.assert_allclose(energy(end), energy(start), rtol=2e-3)


def test_back_and_forth_returns_to_the_start() -> None:
    nx, ny, cell = 24, 20, 2e4
    jet, eddy = _jet_and_eddy(nx, ny, cell)
    model = _model(nx, ny, cell, edges=jet, **_sloping_maps(nx, ny, cell))
    start = SeaLevelQGState(sea_level=jnp.asarray(jet + eddy))

    def forth(state: Any, block: Any) -> tuple[Any, None]:
        return model.step(state, BLOCK, t0=block * BLOCK), None

    def back(state: Any, block: Any) -> tuple[Any, None]:
        return model.step_back(state, BLOCK, t0=(block + 1.0) * BLOCK), None

    blocks = jnp.arange(8.0)
    later, _ = jax.lax.scan(forth, start, blocks)
    again, _ = jax.lax.scan(back, later, blocks, reverse=True)
    moved, left = (
        float(jnp.abs(state.sea_level - start.sea_level).max())
        for state in (later, again)
    )
    assert moved > 0.02
    assert left < 0.01 * moved


def test_a_pull_is_a_source_of_vorticity_at_the_local_radius() -> None:
    nx, ny, cell = 24, 20, 2e4
    maps = _sloping_maps(nx, ny, cell)
    model = _model(nx, ny, cell, **maps)
    x, _ = _nodes(nx, ny, cell)
    pull = np.zeros_like(x)
    pull[8, 5:20] = 0.1
    rest = SeaLevelQGState(sea_level=jnp.zeros_like(pull))
    pulled = model.nudged(rest, jnp.zeros_like(pull), jnp.asarray(pull)).sea_level
    screening = (maps["coriolis_parameter"][:, None] / maps["wave_speed"]) ** 2
    laplacian = model.box.ops.laplacian(pulled, at="T")
    inside = (slice(2, -3), slice(2, -3))
    np.testing.assert_allclose(
        (laplacian - screening * pulled)[inside],
        (-screening * pull)[inside],
        atol=1e-5 * screening.max() * 0.1,
    )


def test_a_temperature_and_the_observed_current_move_at_g_over_f() -> None:
    """A front in a uniform slope: u = −(g/f) ∂η/∂y of each latitude."""
    nx, ny, cell = 40, 20, 2e4
    x, y = _nodes(nx, ny, cell)
    f = 6e-5 + 1.5e-10 * y[:, 0]
    slope = -1e-6 * y
    warm = np.exp(-(((x - 3e5) / 1e5) ** 2))
    model = _model(
        nx,
        ny,
        cell,
        edges=slope,
        coriolis_parameter=f,
        temperature_background=ConstantForcing(jnp.asarray(warm)),
    )
    current = 9.80665 * 1e-6 / f
    start = SeaLevelTemperatureState(jnp.asarray(slope), temperature=jnp.asarray(warm))
    seen = ocean_observables(model)["u"].read(start)
    np.testing.assert_allclose(values(seen)[5, 5], current[5], rtol=1e-12)
    end = eqx.filter_jit(rollout)(model, start, dt=BLOCK, n_steps=8)
    np.testing.assert_allclose(
        end.sea_level[-1][5:-5, 5:-5], slope[5:-5, 5:-5], atol=2e-3
    )
    for row in (6, 14):
        moved = np.asarray(end.temperature[-1][row])
        centre = float((moved * x[row]).sum() / moved.sum())
        np.testing.assert_allclose(centre - 3e5, 2.0 * DAY * current[row], rtol=0.03)


def test_a_gradient_in_the_state_is_right_and_the_maps_are_constants() -> None:
    nx, ny, cell = 24, 20, 2e4
    jet, eddy = _jet_and_eddy(nx, ny, cell)
    maps = _sloping_maps(nx, ny, cell)
    model = _model(nx, ny, cell, edges=jet, recompute=False, **maps)

    @eqx.filter_jit
    @eqx.filter_value_and_grad
    def cost(unknown: tuple[jax.Array, SeaLevelQG]) -> jax.Array:
        size, model = unknown
        start = SeaLevelQGState(sea_level=jnp.asarray(jet) + size * eddy)
        return 1e3 * jnp.sum(model.step(start, BLOCK).sea_level ** 3)

    one, step = jnp.asarray(1.0), 1e-4
    _, (slope, in_model) = cost((one, model))
    above, below = (cost((one + side, model))[0] for side in (step, -step))
    np.testing.assert_allclose(slope, (above - below) / (2.0 * step), rtol=1e-6)
    # the solve is built for the maps, so a gradient in them would miss it
    for leaf in jax.tree.leaves((in_model.maps, in_model.box.consts)):
        assert not np.any(leaf)
    assert np.any(in_model.background.field)


def test_land_without_a_wave_speed_takes_that_of_the_water() -> None:
    cells = np.pad(np.ones((20, 24)), 1)
    cells[1:6, 1:8] = 0.0
    speed = np.full((22, 26), 2.0)
    speed[:5, :7] = np.nan
    model = _model(24, 20, 2e4, mask=Mask2D.from_mask(cells), wave_speed=speed)
    np.testing.assert_allclose(model.maps.screening, (9e-5 / 2.0) ** 2)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"coriolis_parameter": np.full(22, 9e-5), "coriolis_gradient": 1e-11}, "one"),
        ({"coriolis_parameter": np.full(20, 9e-5)}, "rows"),
        ({"coriolis_parameter": np.linspace(-1e-5, 3e-5, 22)}, "sign"),
        ({"wave_speed": np.full((20, 24), 2.0)}, "shape"),
        ({"wave_speed": np.eye(22, 26)}, "positive"),
        (
            {"wave_speed": np.full((22, 26), 2.0), "deep_current": (0.1, 0.0)},
            "deep_current",
        ),
    ],
)
def test_rejects_maps_that_do_not_fit(changes: Any, message: str) -> None:
    with pytest.raises(ConfigurationError, match=message):
        _model(24, 20, 2e4, **changes)
