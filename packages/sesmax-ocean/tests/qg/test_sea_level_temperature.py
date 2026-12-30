"""The sea-surface temperature that `SeaLevelQG` carries along with the sea level."""

from __future__ import annotations

from typing import Any

import gaussx_linalg
import jax
import jax.numpy as jnp
import kernellib
import lineax as lx
import numpy as np
import pytest
from argminax.solve import GaussNewtonCG
from gridax import Mask2D

from sesmax_core.forcing import ConstantForcing, InterpolatedForcing
from sesmax_core.train import rollout
from sesmax_experiment.problem import (
    LeastSquares,
    OperatorGaussian,
    PointObservations,
    Problem,
    TimeWindow,
    estimate,
)
from sesmax_ocean.errors import ConfigurationError
from sesmax_ocean.observables import ocean_observables
from sesmax_ocean.qg import (
    SeaLevelQG,
    SeaLevelQGState,
    SeaLevelTemperatureState,
    following_flux,
)


BLOCK = 21600.0
SIDE = 2.0e4  # the side of a cell (m)
CELLS = 24
SHAPE = (CELLS + 2, CELLS + 2)
F0, GRAVITY = 9e-5, 9.80665
REST = ConstantForcing(jnp.zeros(SHAPE))


@pytest.fixture(autouse=True)
def _float64() -> Any:
    with jax.enable_x64(True):
        yield


def _nodes() -> tuple[np.ndarray, np.ndarray]:
    y, x = np.mgrid[: SHAPE[0], : SHAPE[1]] * SIDE
    return x, y


def _blob(east: float, north: float, width: float = 5e4) -> np.ndarray:
    x, y = _nodes()
    return np.exp(-((x - east) ** 2 + (y - north) ** 2) / width**2)


def _slope(speed: float) -> np.ndarray:
    """The sea level (m) of a uniform current to the east (m/s)."""
    _, y = _nodes()
    return -F0 * speed / GRAVITY * (y - y.mean())


def _model(edges: Any = 0.0, **changes: Any) -> SeaLevelQG:
    settings: dict[str, Any] = {
        "background": ConstantForcing(jnp.broadcast_to(jnp.asarray(edges), SHAPE)),
        "temperature_background": ConstantForcing(jnp.zeros(SHAPE)),
        "coriolis_parameter": F0,
        "substeps": 6,
    }
    length = CELLS * SIDE
    return SeaLevelQG.create(
        nx=CELLS, ny=CELLS, Lx=length, Ly=length, **{**settings, **changes}
    )


def _state(sea_level: Any, temperature: Any = None) -> SeaLevelQGState:
    if temperature is None:
        return SeaLevelQGState(sea_level=jnp.asarray(sea_level))
    return SeaLevelTemperatureState(
        sea_level=jnp.asarray(sea_level), temperature=jnp.asarray(temperature)
    )


def _centre(field: np.ndarray) -> tuple[float, float]:
    x, y = _nodes()
    return (x * field).sum() / field.sum(), (y * field).sum() / field.sum()


@pytest.mark.parametrize("scheme", ["upwind", None])
def test_a_blob_moves_with_a_steady_flow_and_keeps_its_integral(scheme: Any) -> None:
    """Half of the 0.4 m/s is in the sea level, half is a deep current."""
    changes = {} if scheme == "upwind" else {"scheme": None}
    model = _model(_slope(0.2), deep_current=(0.2, 0.0), **changes)
    start = _state(_slope(0.2), 2.0 * _blob(1.6e5, 2.4e5))
    blocks = 10
    later = rollout(model, start, dt=BLOCK, n_steps=blocks)
    before, after = np.asarray(start.temperature), np.asarray(later.temperature)[-1]
    # nothing of it has reached an edge
    np.testing.assert_allclose(after.sum(), before.sum(), rtol=1e-3)
    moved = np.subtract(_centre(after), _centre(before))
    np.testing.assert_allclose(moved, (0.4 * BLOCK * blocks, 0.0), atol=0.1 * SIDE)
    # and the sea level is that of a model without temperature, to the last bit
    alone = rollout(
        _model(
            _slope(0.2),
            deep_current=(0.2, 0.0),
            temperature_background=None,
            **changes,
        ),
        _state(_slope(0.2)),
        dt=BLOCK,
        n_steps=blocks,
    )
    np.testing.assert_allclose(later.sea_level, alone.sea_level, atol=1e-14)


def test_the_edges_let_the_water_of_the_map_in() -> None:
    model = _model(_slope(0.5), temperature_background=ConstantForcing(jnp.ones(SHAPE)))
    later = rollout(
        model, _state(_slope(0.5), np.zeros(SHAPE)), dt=BLOCK, n_steps=10
    ).temperature[-1]
    # 0.5 m/s for 2.5 days is 5.4 cells beyond the two that the edge holds
    row = np.asarray(later)[CELLS // 2]
    np.testing.assert_allclose(row[:4], 1.0, atol=0.02)
    # and the edge where the water leaves holds the map too, which makes a step there
    np.testing.assert_allclose(row[12:-7], 0.0, atol=0.02)


def test_a_step_back_undoes_a_step() -> None:
    """With Arakawa's Jacobian, since an upwind scheme damps both ways."""
    warming = ConstantForcing(1e-6 * jnp.asarray(_blob(2.6e5, 2.6e5)))
    model = _model(temperature_flux=warming, scheme=None)
    start = _state(0.1 * _blob(2.2e5, 2.4e5, 8e4), _blob(2.8e5, 2.4e5, 8e4))
    there = model.step(start, BLOCK)
    back = model.step_back(there, BLOCK, t0=BLOCK)
    changed = float(jnp.abs(there.temperature - start.temperature).max())
    assert changed > 0.02
    # away from the edges, which hold the map
    missed = (back.temperature - start.temperature)[4:-5, 4:-5]
    assert float(jnp.abs(missed).max()) < 1e-2 * changed


def test_the_flux_of_the_temperature_is_added_alone_without_the_dynamics() -> None:
    times = BLOCK * jnp.arange(4.0)
    warming = InterpolatedForcing.from_data(
        times, 1e-6 * jnp.arange(4.0)[:, None, None] * jnp.ones(SHAPE)
    )
    model = _model(temperature_flux=warming, dynamics=False)
    start = _state(np.zeros(SHAPE), np.zeros(SHAPE))
    for each in (model, model.sampled_at(times)):
        later = rollout(each, start, dt=BLOCK, n_steps=4)
        np.testing.assert_allclose(later.temperature[-1], 6e-6 * BLOCK, rtol=1e-12)
        np.testing.assert_array_equal(later.sea_level, 0.0)


@pytest.mark.parametrize("scheme", ["upwind", None])
@pytest.mark.parametrize("on_land", [0.0, np.nan])
def test_what_an_image_holds_on_land_stays_there(scheme: Any, on_land: float) -> None:
    """Water of one temperature keeps it, whatever flows around the island."""
    wet = np.ones(SHAPE, dtype=bool)
    wet[10:14, 10:14] = False
    changes = {} if scheme == "upwind" else {"scheme": None}
    ones = ConstantForcing(jnp.ones(SHAPE))
    mask = Mask2D.from_mask(wet)
    model = _model(mask=mask, temperature_background=ones, **changes)
    # the corners of the cells of land
    land = np.zeros(SHAPE, dtype=bool)
    land[9:14, 9:14] = True
    start = _state(0.2 * _blob(1.6e5, 2.4e5, 8e4), np.where(land, on_land, 1.0))
    later = np.asarray(rollout(model, start, dt=BLOCK, n_steps=4).temperature[-1])
    np.testing.assert_allclose(later[~land], 1.0, rtol=1e-9)
    # a coast shows the water beside it
    np.testing.assert_allclose(later[9, 9:14], 1.0, rtol=1e-9)


def test_a_temperature_in_single_precision_runs_in_double() -> None:
    single = np.zeros(SHAPE, dtype=np.float32)
    model = _model(temperature_background=ConstantForcing(jnp.asarray(single)))
    assert model.step(_state(single, single), BLOCK).temperature.dtype == jnp.float64


@pytest.mark.slow
def test_the_misfit_of_the_temperature_reaches_the_sea_level() -> None:
    """Its gradient in the first sea level is that of differences, and not zero."""
    model, warm = _model(), jnp.asarray(_blob(2.8e5, 2.4e5))
    bump = jnp.asarray(_blob(2.2e5, 2.2e5, 8e4))

    def cost(size: jax.Array) -> jax.Array:
        later = rollout(model, _state(size * bump, warm), dt=BLOCK, n_steps=3)
        return 0.5 * jnp.sum((later.temperature[-1] - warm) ** 2)

    slope, step = jax.grad(cost)(0.1), 1e-5
    by_hand = (cost(0.1 + step) - cost(0.1 - step)) / (2 * step)
    assert abs(float(slope)) > 0.1
    np.testing.assert_allclose(slope, by_hand, rtol=1e-5)
    _, forward = jax.jvp(cost, (0.1,), (1.0,))
    np.testing.assert_allclose(forward, slope, rtol=1e-9)


def test_a_pull_on_the_sea_level_leaves_the_temperature() -> None:
    model = _model()
    first = _state(np.zeros(SHAPE), _blob(2.4e5, 2.4e5))
    weight = jnp.zeros(SHAPE).at[12].set(0.5)
    pulled = model.nudged(first, weight, 0.1 * weight)
    assert float(jnp.abs(pulled.sea_level).max()) > 0.0
    np.testing.assert_array_equal(pulled.temperature, first.temperature)


def test_the_flux_that_holds_the_maps_takes_no_temperature() -> None:
    eddy = 0.1 * _blob(2.4e5, 2.4e5, 8e4)
    settings: dict[str, Any] = {"n_blocks": 2, "dt": BLOCK, "share": 1.0}
    model = _model(eddy)
    held = following_flux(model, **settings)
    plain = following_flux(_model(eddy, temperature_background=None), **settings)
    np.testing.assert_array_equal(held(0.0, model.grid), plain(0.0, model.grid))


def test_the_temperature_is_an_observable_of_a_model_that_has_it() -> None:
    state = _state(np.zeros(SHAPE), _blob(2.4e5, 2.4e5))
    shown = ocean_observables(_model())["sst"].read(state)
    assert shown.loc == "T"
    np.testing.assert_array_equal(shown.data, state.temperature)
    assert "sst" not in ocean_observables(_model(temperature_background=None))


def test_the_state_and_the_model_agree_on_the_temperature() -> None:
    calm, warm = _state(np.zeros(SHAPE)), _state(np.zeros(SHAPE), np.zeros(SHAPE))
    for model, state in (
        (_model(), calm),
        (_model(temperature_background=None), warm),
    ):
        for move in (model.step, model.step_back):
            with pytest.raises(ConfigurationError, match="temperature_background"):
                move(state, BLOCK)
    with pytest.raises(ConfigurationError, match="needs a temperature_background"):
        _model(temperature_background=None, temperature_flux=REST)


def _prior(length: float, std: float) -> OperatorGaussian:
    """A Gaussian covariance of the scale ``length`` on the nodes."""
    x = SIDE * jnp.arange(SHAPE[0])[:, None]
    covariance = lx.MatrixLinearOperator(
        kernellib.RBF(lengthscale=length)(x, x), lx.positive_semidefinite_tag
    )
    jittered = gaussx_linalg.add_jitter(covariance, 1e-6)
    root = gaussx_linalg.cholesky(jittered).as_matrix()
    along, across = (
        lx.MatrixLinearOperator(size * root, lx.lower_triangular_tag)
        for size in (std, 1.0)
    )
    return OperatorGaussian(gaussx_linalg.Kronecker(along, across), jnp.zeros(SHAPE))


@pytest.mark.slow
def test_temperature_between_the_tracks_lowers_the_error_of_the_sea_level() -> None:
    """A twin of three days and one track, with another deformation radius in the truth.

    The images show half of the nodes, with an error of 0.3 K. The error with them is
    about half of that with the track alone.
    """
    window = TimeWindow(dt=BLOCK, n_steps=12)
    ocean = _state(
        0.2 * _blob(1.8e5, 1.8e5, 7e4) - 0.2 * _blob(3.2e5, 3.0e5, 7e4),
        2.0 * np.sin(_nodes()[0] / 5e4) * _blob(2.4e5, 2.4e5, 1.5e5),
    )
    truth = window.run(_model(wave_speed=2.4), ocean)
    rng = np.random.default_rng(0)

    def seen(
        field: Any, rows: np.ndarray, blocks: Any, std: float, name: str
    ) -> PointObservations:
        """The nodes ``rows`` at the ends of the blocks, with noise."""
        n, (j, i) = np.repeat(blocks, len(rows)), np.tile(rows, (len(blocks), 1)).T
        values = np.asarray(field)[n, j, i] + std * rng.normal(size=len(n))
        return PointObservations(
            values=jnp.asarray(values),
            std=std,
            coords=jnp.stack([j * SIDE, i * SIDE], axis=-1),
            times=jnp.asarray((n + 1) * BLOCK),
            valid=jnp.ones(len(n), dtype=bool),
            observable=name,
        )

    track = np.stack([np.arange(3, 21), np.full(18, 9)], axis=-1)
    pixels = np.argwhere(np.indices((18, 18)).sum(axis=0) % 2 == 0) + 3
    altimeter = seen(truth.sea_level, track, [5], 0.02, "ssh")
    images = seen(truth.temperature, pixels, [3, 7, 11], 0.3, "sst")

    def error(*sets: PointObservations) -> float:
        unknowns = {"state.sea_level": _prior(6e4, 0.12)}
        unknowns["state.temperature"] = _prior(6e4, 2.0)
        problem = Problem(
            model=_model(),
            state=_state(np.zeros(SHAPE), np.zeros(SHAPE)),
            window=window,
            observations=sets,
            unknowns=unknowns,
        )
        solver = GaussNewtonCG(rtol=1e-2, atol=1e-2)
        method = LeastSquares(solver, max_steps=6, posterior=False)
        found = estimate(problem, method=method).estimate
        start = _state(found["state.sea_level"], found["state.temperature"])
        off = window.run(_model(), start).sea_level - truth.sea_level
        return float(jnp.sqrt(jnp.mean(off[:, 3:-4, 3:-4] ** 2)))

    assert error(altimeter, images) < 0.7 * error(altimeter)
