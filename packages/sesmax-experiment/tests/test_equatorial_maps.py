"""Maps of a made-up equatorial band, with a Kelvin and a Rossby wave and eddies.

It is seen along the tracks of one satellite. Lengths are in km and times in days.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import kernellib as kl
import numpy as np
import pytest

from sesmax_experiment.mapping import log_evidence, optimal_interpolation
from sesmax_experiment.problem import PointObservations
from sesmax_param import equatorial_wave_covariance


#: c = 2.6 m/s in km/day, and L_eq in km.
SPEED, WIDTH = 224.64, 337.69
BASIN, NOISE = 8000.0, 0.01
DAYS = np.array([25.0, 30.0, 35.0])


@pytest.fixture(autouse=True)
def _float64() -> Any:
    with jax.enable_x64(True):
        yield


def _cosines(phase: np.ndarray) -> np.ndarray:
    return np.sqrt(2.0 / phase.shape[1]) * np.cos(phase).sum(axis=1)


def _band(points: np.ndarray) -> np.ndarray:
    """The waves by their theory, as sums of cosines that move at their speeds."""
    draw = np.random.default_rng(3)
    t, y, x = points.T
    xi, total = y / WIDTH, np.zeros(len(points))
    for shape, std, speed, length, lifetime in (
        (1.0, 0.03, SPEED, 1000.0, 20.0),
        (1.0 + 2.0 * xi**2, 0.03, -SPEED / 3.0, 500.0, 60.0),
    ):
        wavenumber = draw.normal(size=300) / length
        slow = draw.normal(size=300) / lifetime
        phase = np.outer(x - speed * t, wavenumber) + np.outer(t, slow)
        phase += draw.uniform(0.0, 2.0 * np.pi, 300)
        total += std * shape * np.exp(-0.5 * xi**2) * _cosines(phase)
    # eddies of 2 cm and 80 km that live for 15 days
    along, slow = draw.normal(size=(300, 2)) / 80.0, draw.normal(size=300) / 15.0
    phase = points[:, 1:] @ along.T + np.outer(t, slow)
    return total + 0.02 * _cosines(phase + draw.uniform(0.0, 2.0 * np.pi, 300))


def _tracks(equator: float = 0.0) -> PointObservations:
    """Three passes a day for 60 days, from south to north and back in turn."""
    draw = np.random.default_rng(1)
    start = np.arange(0.0, 60.0, 1.0 / 3.0)
    # the golden ratio spreads the crossings evenly over the band
    crossing = (0.38197 * np.arange(len(start)) % 1.0) * BASIN
    y = np.linspace(-900.0, 900.0, 7)
    slope = np.where(np.arange(len(start)) % 2 == 0, 0.35, -0.35)
    points = np.stack(
        np.broadcast_arrays(start[:, None], y, crossing[:, None] + slope[:, None] * y),
        axis=-1,
    ).reshape(-1, 3)
    values = _band(points) + NOISE * draw.normal(size=len(points))
    return PointObservations(
        values=jnp.asarray(values),
        std=NOISE,
        coords=jnp.asarray(points[:, 1:] + np.array([equator, 0.0])),
        times=jnp.asarray(points[:, 0]),
        valid=jnp.ones(len(points), dtype=bool),
        observable="ssh",
    )


def _eddies() -> kl.AbstractKernel:
    return kl.RBF(lengthscale=jnp.array([15.0, 80.0, 80.0]), variance=0.02**2)


def _waves(equator: float = 0.0) -> kl.Sum:
    """The two waves, with settings that are off by a tenth to a half."""
    return equatorial_wave_covariance(
        wave_speed=1.1 * SPEED,
        equator=equator,
        std=(0.04, 0.02),
        length=(700.0, 700.0),
        lifetime=(25.0, 40.0),
    )


def _broad(values: Any) -> kl.AbstractKernel:
    """A scale with a drift, free to be anything, in place of the waves."""
    lengths = jnp.exp(values[:3])
    in_space = kl.Advected(
        kl.RBF(lengthscale=lengths[1:]), jnp.stack([0.0 * values[4], values[4]])
    )
    in_time = kl.RBF(lengthscale=lengths[0]).select((0,))
    return jnp.exp(2.0 * values[3]) * (in_space.select((1, 2, 0)) * in_time)


def _targets(equator: float = 0.0) -> np.ndarray:
    y, x = np.meshgrid(
        np.linspace(-800.0, 800.0, 9), np.linspace(800.0, 7200.0, 17), indexing="ij"
    )
    return np.column_stack([y.ravel() + equator, x.ravel()])


def test_the_waves_beat_the_best_scales_without_them() -> None:
    seen, places = _tracks(), _targets()
    truth = np.stack(
        [_band(np.column_stack([np.full(len(places), day), places])) for day in DAYS]
    )
    thinned = jax.tree.map(lambda leaf: leaf[::3] if jnp.ndim(leaf) else leaf, seen)
    # days, km and km, the logarithm of the size, and the drift, where `fit_covariance`
    # ended from 20 days, 300 and 600 km, 4 cm and a drift of -60 or of 150 km/day
    best = jnp.array([3.641, 5.778, 6.425, -3.166, -77.4])

    @jax.jit
    def evidence(values: Any) -> Any:
        return log_evidence(_broad(values) + _eddies(), [thinned])[0]

    # each of the five is best where it is
    for step in jnp.diag(jnp.array([0.1, 0.1, 0.1, 0.1, 8.0])):
        assert evidence(best) > max(evidence(best + step), evidence(best - step))

    def error(kernel: kl.AbstractKernel) -> float:
        maps = optimal_interpolation(seen, kernel, places, DAYS, reach=21.0)
        return float(np.sqrt(np.mean((maps - truth) ** 2)))

    with_waves = error(_eddies() + _waves())
    without = error(_eddies() + _broad(best))
    # 1.7 cm against 1.9 cm, where the sea level has 5.7 cm
    assert with_waves < 0.9 * without


def test_a_box_that_is_not_centred_on_the_equator_gives_the_same_map() -> None:
    maps = [
        optimal_interpolation(
            _tracks(y),
            _eddies() + _waves(y),
            _targets(y),
            DAYS[:1],
            reach=21.0,
            target_kernel=_waves(y),
        )
        for y in (0.0, 700.0)
    ]
    np.testing.assert_allclose(maps[1], maps[0], atol=1e-10)
    assert maps[0].std() > 0.01
