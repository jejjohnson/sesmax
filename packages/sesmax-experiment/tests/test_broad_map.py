"""One fit of the broad part of a made-up ocean, against the exact answer.

The oceans are sums of waves in three dimensions, whose covariance is a Gaussian of the
straight line between two places, seen by satellites in circular orbits. Lengths are in
km, times in days and levels in m.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import kernellib as kl
import numpy as np
import pytest

from sesmax_experiment.mapping import (
    AveragedPoints,
    BroadMap,
    BroadShapes,
    BroadSystem,
    EddyError,
    average_points,
    broad_map,
    broad_shapes,
    broad_system,
    optimal_interpolation,
)
from sesmax_experiment.problem import PointObservations


RADIUS = kl.EARTH_RADIUS_KM
NOISE = 0.02


class Scale(NamedTuple):
    """A field of the covariance std² exp(−(r/length)² − (t/lifetime)²)."""

    std: float
    length: float
    lifetime: float

    @property
    def kernel(self) -> kl.AbstractKernel:
        lengths = jnp.array([self.lifetime, *[self.length] * 3]) / jnp.sqrt(2.0)
        return kl.RBF(lengthscale=lengths, variance=self.std**2)

    def draw(self, times: np.ndarray, places: np.ndarray, seed: int) -> np.ndarray:
        draw = np.random.default_rng(seed)
        waves = draw.normal(size=(300, 3)) * np.sqrt(2.0) / self.length
        omega = draw.normal(size=300) * np.sqrt(2.0) / self.lifetime
        phase = places @ waves.T + np.outer(times, omega)
        phase += draw.uniform(0.0, 2.0 * np.pi, 300)
        return self.std * np.sqrt(2.0 / 300) * np.cos(phase).sum(axis=1)


BROAD, EDDIES = Scale(0.099, 1370.0, 103.0), Scale(0.1, 120.0, 20.0)


@pytest.fixture(autouse=True)
def _float64() -> Any:
    with jax.enable_x64(True):
        yield


def _places(lon: Any, lat: Any) -> np.ndarray:
    lon, lat = np.broadcast_arrays(np.radians(lon), np.radians(lat))
    return RADIUS * np.stack(
        [np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1
    )


def _orbits(
    days: float, step: float, *, satellites: int, every: int = 1
) -> tuple[np.ndarray, np.ndarray]:
    """Times and places along one satellite after the other, one round in ``every``."""
    times, places = [], []
    for index in range(satellites):
        # 6.8 km of ground a second
        clock = np.arange(0.0, days, step / 6.8 / 86400.0)
        period = (100.0 + 3.0 * index) / 1440.0
        clock = clock[np.floor(clock / period) % every == 0]
        along = 2.0 * np.pi * clock / period + index
        tilt = np.radians([66.0, 98.5, 92.0][index])
        flat = np.stack([np.cos(along), np.sin(along) * np.cos(tilt)])
        node = -2.0 * np.pi * clock + 1.3 * index
        turn = np.array([[np.cos(node), -np.sin(node)], [np.sin(node), np.cos(node)]])
        x, y = np.einsum("abi,bi->ai", turn, flat)
        times.append(clock)
        places.append(RADIUS * np.stack([x, y, np.sin(along) * np.sin(tilt)], axis=1))
    return np.concatenate(times), np.concatenate(places)


def _lonlat(places: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lon = np.degrees(np.arctan2(places[:, 1], places[:, 0]))
    return lon, np.degrees(np.arcsin(places[:, 2] / RADIUS))


def _seen(times: np.ndarray, places: np.ndarray, values: Any) -> PointObservations:
    return PointObservations(
        values=jnp.asarray(values),
        std=NOISE,
        coords=jnp.asarray(places),
        times=jnp.asarray(times),
        valid=jnp.ones(len(times), dtype=bool),
        observable="ssh",
    )


def _box(west: float, east: float, half: float) -> Any:
    """A sea of one box, in whose middle the shapes are those of an open ocean."""
    lat, lon = np.arange(-88.0, 90.0, 4.0), np.arange(-178.0, 180.0, 4.0)
    return (
        lat,
        lon,
        (lon > west) & (lon < east) & (np.abs(lat)[:, None] < half),
    )


def _rms(values: Any) -> float:
    return float(np.sqrt(np.mean(np.square(values))))


# --- against the exact answer ---


class Sample(NamedTuple):
    seen: PointObservations
    places: np.ndarray
    truth: np.ndarray
    exact: np.ndarray
    std: float


def _sample(seed: int) -> Sample:
    """A box of 14° seen for 40 days, and its broad part on day 20 by a dense solve."""
    times, places = _orbits(40.0, 75.0, satellites=2)
    lon, lat = _lonlat(places)
    inside = (np.abs(lon) < 7.0) & (np.abs(lat) < 7.0)
    times, places = times[inside], places[inside]
    noise = NOISE * np.random.default_rng(seed).normal(size=len(times))
    values = BROAD.draw(times, places, seed) + EDDIES.draw(times, places, 50 + seed)
    seen = _seen(times, places, values + noise)
    lon, lat = np.meshgrid(np.linspace(-7.0, 7.0, 6), np.linspace(-7.0, 7.0, 6))
    targets = _places(lon.ravel(), lat.ravel())
    exact, variance = optimal_interpolation(
        seen,
        BROAD.kernel + EDDIES.kernel,
        targets,
        [20.0],
        reach=100.0,
        target_kernel=BROAD.kernel,
        return_variance=True,
    )
    truth = BROAD.draw(np.full(len(targets), 20.0), targets, seed)
    return Sample(seen, targets, truth, exact[0], float(np.sqrt(variance.mean())))


def _box_shapes() -> Any:
    return broad_shapes(
        std=BROAD.std,
        length=BROAD.length,
        lifetime=BROAD.lifetime,
        span=(0.0, 40.0),
        sea=_box(-50.0, 50.0, 50.0),
    )


@pytest.mark.slow
def test_with_single_points_in_one_group_the_map_is_the_exact_one() -> None:
    """Without averages and tiles only the shapes are left of the approximations."""
    sample = _sample(0)
    few = np.arange(len(sample.seen.values)) % 3 == 0
    seen = eqx.tree_at(lambda each: each.valid, sample.seen, jnp.asarray(few))
    exact = optimal_interpolation(
        seen,
        BROAD.kernel + EDDIES.kernel,
        sample.places,
        [20.0],
        reach=100.0,
        target_kernel=BROAD.kernel,
    )
    means = average_points(seen, length=1.0, pause=0.01)
    assert len(means.values) == few.sum()
    error = EddyError(EDDIES.kernel, tile=30000.0, slab=50.0)
    broad = broad_map(means, _box_shapes(), error=error)
    # the shapes have the covariance to 0.003, and the signal is 0.1
    np.testing.assert_allclose(broad.at(sample.places, [20.0]), exact, atol=1e-3)


@pytest.mark.slow
def test_with_averages_and_tiles_the_map_is_close_to_the_exact_one() -> None:
    shapes = _box_shapes()
    eddies = EddyError(EDDIES.kernel, tile=1000.0, slab=40.0)
    # the noise alone, which takes every average for an answer about the broad part
    white = EddyError(kl.RBF(lengthscale=1e-3, variance=1e-12), tile=1000.0, slab=40.0)
    apart, blind, errors, exact_errors, bar = [], [], [], [], []
    for seed in range(3):
        sample = _sample(seed)
        means = average_points(sample.seen, length=300.0, pause=0.01, gap=100.0)
        assert len(means.values) < 0.4 * len(sample.seen.values)
        found = broad_map(means, shapes, error=eddies).at(sample.places, [20.0])[0]
        apart.append(found - sample.exact)
        errors.append(found - sample.truth)
        exact_errors.append(sample.exact - sample.truth)
        other = broad_map(means, shapes, error=white).at(sample.places, [20.0])[0]
        blind.append(other - sample.exact)
        bar.append(sample.std)
    # 0.009 m apart, on an error bar of the exact map of 0.025 m
    assert _rms(apart) < 0.45 * _rms(bar)
    assert _rms(errors) < 1.2 * _rms(exact_errors)
    # with white noise the broad part follows the eddies
    assert _rms(blind) > 2.0 * _rms(apart)


# --- a globe ---

GLOBE_EDDIES = Scale(0.1, 300.0, 20.0)


def _rise(times: Any, places: np.ndarray) -> np.ndarray:
    """A season of 6 cm, of one sign in the north and the other in the south."""
    return 0.06 * places[:, 2] / RADIUS * np.cos(2.0 * np.pi * np.asarray(times) / 365)


@pytest.fixture(scope="module")
def globe() -> Any:
    """The maps of a rise and of eddies, which add up to that of their sum."""
    with jax.enable_x64(True):
        times, places = _orbits(30.0, 200.0, satellites=2, every=12)
        noise = NOISE * np.random.default_rng(0).normal(size=len(times))
        shapes = broad_shapes(std=0.06, length=3000.0, lifetime=103.0, span=(0, 30))
        error = EddyError(GLOBE_EDDIES.kernel, tile=4000.0, slab=30.0)

        def fitted(values: np.ndarray) -> BroadMap:
            seen = _seen(times, places, values)
            means = average_points(seen, length=600.0, pause=0.01, gap=300.0)
            return broad_map(means, shapes, error=error)

        eddies = GLOBE_EDDIES.draw(times, places, 1) + noise
        yield fitted(_rise(times, places)), fitted(eddies)


def test_the_backbone_finds_a_seasonal_rise_and_leaves_the_eddies(globe: Any) -> None:
    rise, eddies = globe
    draw = np.random.default_rng(3).normal(size=(500, 3))
    places = RADIUS * draw / np.linalg.norm(draw, axis=1)[:, None]
    truth = _rise(np.full(500, 15.0), places)
    assert _rms(rise.at(places, [15.0])[0] - truth) < 0.05 * _rms(truth)
    # less than a tenth of the variance of the eddies; it is 0.03
    assert np.var(eddies.at(places, [15.0])) < 0.05 * GLOBE_EDDIES.std**2
    # and so the sum of both, which the map is linear in, shows the rise
    both = rise.at(places, [15.0])[0] + eddies.at(places, [15.0])[0]
    assert _rms(both - truth) < 0.6 * _rms(truth)


def test_the_map_has_no_step_at_the_date_line(globe: Any) -> None:
    lat = np.linspace(-60.0, 60.0, 25)
    for broad in globe:
        west, east, beside = (
            broad.at(_places(lon, lat), [15.0]) for lon in (179.99999, -179.99999, 179)
        )
        # 2 m apart, against 110 km: the slope is the same on both sides
        assert np.abs(west - east).max() < 1e-3 * np.abs(west - beside).max()


def test_points_and_maps_are_read_alike(globe: Any) -> None:
    """More points than are read at once, against maps at their places and times."""
    _, eddies = globe
    times, places = _orbits(3.0, 200.0, satellites=1)
    # one place outside the sphere of the shapes' data, which does not count
    valid = np.arange(len(times)) % 7 != 0
    seen = _seen(np.where(valid, times, 1e6), places, np.zeros(len(times)))
    seen = eqx.tree_at(lambda each: each.valid, seen, jnp.asarray(valid))
    assert valid.sum() > 4096
    read = eddies.at(seen)
    np.testing.assert_array_equal(read[~valid], 0.0)
    some = np.flatnonzero(valid)[::500]
    maps = eddies.at(places, times[some])
    np.testing.assert_allclose(np.diag(maps[:, some]), read[some], rtol=1e-9)


# --- neighbours ---


@pytest.mark.slow
def test_two_neighbours_agree_better_when_they_share_the_broad_part() -> None:
    eddies = Scale(0.05, 150.0, 15.0)
    times, places = _orbits(30.0, 75.0, satellites=2, every=4)
    lon, lat = _lonlat(places)
    near = (np.abs(lon) < 30.0) & (np.abs(lat) < 30.0)
    times, places, lon, lat = times[near], places[near], lon[near], lat[near]
    shapes = broad_shapes(
        std=BROAD.std,
        length=BROAD.length,
        lifetime=BROAD.lifetime,
        span=(0.0, 30.0),
        sea=_box(-40.0, 40.0, 40.0),
    )
    error = EddyError(eddies.kernel, tile=30000.0, slab=30.0)
    x, y = np.meshgrid(np.linspace(-3.0, 3.0, 7), np.linspace(-9.0, 9.0, 15))
    shared = _places(x.ravel(), y.ravel())
    middle = np.full(len(shared), 15.0)
    apart: dict[str, list] = {"shared": [], "alone": []}
    wrong: dict[str, list] = {"shared": [], "alone": []}
    for seed in range(2):
        truth = BROAD.draw(middle, shared, seed) + eddies.draw(middle, shared, 9 + seed)
        values = BROAD.draw(times, places, seed) + eddies.draw(times, places, 9 + seed)
        values += NOISE * np.random.default_rng(seed).normal(size=len(times))
        seen = _seen(times, places, values)
        means = average_points(seen, length=375.0, pause=0.01, gap=150.0)
        broad = broad_map(means, shapes, error=error)
        left = values - broad.at(seen)
        for name, given, kernel, back in (
            ("shared", left, eddies.kernel, broad.at(shared, [15.0])[0]),
            # each explains the broad part from its own points, as well as it can
            ("alone", values, BROAD.kernel + eddies.kernel, 0.0),
        ):
            maps = []
            for side in (-1.0, 1.0):
                own = (side * lon > -3.0) & (side * lon < 20.0) & (np.abs(lat) < 10.0)
                points = _seen(times[own], places[own], given[own])
                found = optimal_interpolation(
                    points, kernel, shared, [15.0], reach=100.0
                )
                maps.append(found[0] + back)
            apart[name].append(maps[0] - maps[1])
            wrong[name].append(np.mean(maps, axis=0) - truth)
    # 0.009 m against 0.013 m
    assert _rms(apart["shared"]) < 0.9 * _rms(apart["alone"])
    assert _rms(wrong["shared"]) < 1.05 * _rms(wrong["alone"])


# --- the system ---


class Case(NamedTuple):
    means: AveragedPoints
    shapes: BroadShapes
    error: EddyError
    whole: BroadSystem


@pytest.fixture(scope="module")
def case() -> Any:
    """Points of two satellites on a globe, and the system of all of them."""
    with jax.enable_x64(True):
        means, shapes, error = _means()
        yield Case(means, shapes, error, broad_system(means, shapes, error=error))


def _means() -> tuple[AveragedPoints, BroadShapes, EddyError]:
    times, places = _orbits(40.0, 150.0, satellites=2, every=30)
    values = GLOBE_EDDIES.draw(times, places, 4)
    seen = _seen(times, places, values)
    means = average_points(seen, length=600.0, pause=0.01, gap=300.0)
    shapes = broad_shapes(std=0.1, length=4000.0, lifetime=103.0, span=(0.0, 40.0))
    return means, shapes, EddyError(GLOBE_EDDIES.kernel, tile=2500.0, slab=20.0)


def test_the_system_built_file_by_file_is_that_of_all_points(case: Case) -> None:
    means, shapes, error, whole = case
    # one file for the first slab, and one for the second
    late = np.asarray(means.node_times).mean(axis=1) >= 20.0
    files = [
        jax.tree.map(lambda leaf, rows=rows: leaf[rows], means)
        for rows in (~late, late)
    ]
    assert min(len(each.values) for each in files) > 100
    first, second = (broad_system(each, shapes, error=error) for each in files)
    joined = first + second
    scale = float(jnp.max(whole.information))
    np.testing.assert_allclose(
        joined.information, whole.information, atol=1e-12 * scale
    )
    np.testing.assert_allclose(
        joined.solved().amplitudes, whole.solved().amplitudes, atol=1e-10
    )
    # half of the points alone give another answer
    alone = first.solved().amplitudes
    assert _rms(alone - joined.solved().amplitudes) > 0.05 * _rms(alone)


def test_files_that_cut_a_group_count_shared_eddies_twice(case: Case) -> None:
    """The limit of the sum: two halves of one group claim more than they know."""
    means, shapes, error, whole = case
    odd = np.arange(len(means.values)) % 2 == 1
    halves = [
        broad_system(
            jax.tree.map(lambda leaf, rows=rows: leaf[rows], means), shapes, error=error
        )
        for rows in (odd, ~odd)
    ]
    joined = halves[0] + halves[1]
    # a sum over all directions of the amplitudes
    assert jnp.trace(joined.information) > 1.02 * jnp.trace(whole.information)


@pytest.mark.slow
def test_a_fast_set_of_shapes_takes_the_fast_part() -> None:
    """A basin that sloshes within days, beside a rise over the season."""
    times, places = _orbits(12.0, 300.0, satellites=2, every=2)
    slow, fast = Scale(0.08, 6000.0, 100.0), Scale(0.04, 6000.0, 4.0)
    values = slow.draw(times, places, 0) + fast.draw(times, places, 1)
    means = average_points(
        _seen(times, places, values), length=600.0, pause=0.01, gap=400
    )
    span = (0.0, 12.0)
    sets = [
        broad_shapes(std=s, length=length, lifetime=t, span=span)
        for s, length, t in (slow, fast)
    ]
    error = EddyError(Scale(0.01, 300.0, 5.0).kernel, tile=3000.0, slab=12.0)
    draw = np.random.default_rng(3).normal(size=(200, 3))
    at = RADIUS * draw / np.linalg.norm(draw, axis=1)[:, None]
    clock = np.array([4.0, 8.0])
    truth = np.stack(
        [
            slow.draw(np.full(200, day), at, 0) + fast.draw(np.full(200, day), at, 1)
            for day in clock
        ]
    )
    alone = _rms(broad_map(means, sets[0], error=error).at(at, clock) - truth)
    both = _rms(broad_map(means, sets, error=error).at(at, clock) - truth)
    assert both < 0.5 * alone


@pytest.mark.slow
def test_single_precision_changes_the_map_by_less_than_a_millimetre() -> None:
    times, places = _orbits(20.0, 100.0, satellites=1)
    lat = _lonlat(places)[1]
    times, places = times[np.abs(lat) < 3.0], places[np.abs(lat) < 3.0]
    values = BROAD.draw(times, places, 0) + EDDIES.draw(times, places, 1)

    def fitted() -> np.ndarray:
        shapes = broad_shapes(
            std=BROAD.std,
            length=BROAD.length,
            lifetime=BROAD.lifetime,
            span=(0.0, 20.0),
            sea=_box(-179.0, 179.0, 30.0),
        )
        means = average_points(_seen(times, places, values), length=300.0, pause=0.01)
        error = EddyError(EDDIES.kernel, tile=1000.0, slab=40.0)
        return broad_map(means, shapes, error=error).at(places[::9], [10.0])

    double = fitted()
    with jax.enable_x64(False):
        single = fitted()
    assert (double.dtype, single.dtype) == (np.float64, np.float32)
    np.testing.assert_allclose(single, double, atol=1e-3)


def test_single_precision_keeps_the_error_of_an_average() -> None:
    """The places are 6,400 km from the origin, and the lags of a group 100 km."""
    lon = np.arange(0.0, 16.2, 0.06)
    seen = _seen(lon / 5000.0, _places(lon, 40.0), np.zeros(len(lon)))
    means = average_points(seen, length=300.0, pause=0.1)
    double = np.asarray(EddyError(EDDIES.kernel, tile=1e4, slab=1.0)(means))
    with jax.enable_x64(False):
        single = jax.tree.map(lambda leaf: jnp.asarray(leaf, jnp.float32), means)
        kernel = jax.tree.map(
            lambda leaf: jnp.asarray(leaf, jnp.float32), EDDIES.kernel
        )
        found = np.asarray(EddyError(kernel, tile=1e4, slab=1.0)(single))
    assert found.dtype == np.float32
    np.testing.assert_allclose(found, double, atol=3e-6 * EDDIES.std**2)


def test_single_precision_cuts_pieces_after_a_long_way() -> None:
    """After 150 million km of track, where a step is less than the rounding."""
    lon = np.arange(0.0, 16.2, 0.06)
    far = _places(np.arange(12000) * 180.0, 0.0)
    places = np.concatenate([far, _places(lon, 0.0)])
    times = np.r_[np.arange(12000) * 1e-4, 10.0 + lon / 5000.0]
    with jax.enable_x64(False):
        seen = _seen(times, places, np.zeros(len(times)))
        means = average_points(seen, length=300.0, pause=1.0, gap=2e4)
    # one mean for each point of the long way, then the six of the piece alone
    assert len(means.values) == 12000 + 6


# --- averages and their error ---


def test_the_error_of_an_average_is_that_of_its_points() -> None:
    """Five nodes for 45 points of a piece of 300 km, against every pair of points."""
    lon = np.arange(0.0, 16.2, 0.06)  # 6.7 km apart, 270 points
    seen = _seen(lon / 5000.0, _places(lon, 0.0), np.zeros(len(lon)))
    means = average_points(seen, length=300.0, pause=0.1)
    count = len(means.values)
    assert count == 6
    found = np.asarray(EddyError(EDDIES.kernel, tile=1e4, slab=1.0)(means))
    points = jnp.concatenate([seen.times[:, None], seen.coords], axis=1)
    gram = np.asarray(EDDIES.kernel.gram(points)) + NOISE**2 * np.eye(len(lon))
    way = np.linalg.norm(np.diff(np.asarray(seen.coords), axis=0), axis=1).cumsum()
    piece = np.floor(np.append(0.0, way) / 300.0 + 1e-3).astype(int)
    share = np.eye(count)[piece] / np.bincount(piece)[:, None][piece]
    np.testing.assert_allclose(found, share.T @ gram @ share, atol=0.02 * found.max())
    # an average keeps half of the variance of the eddies, and neighbours share it:
    # ∫∫ exp(−(r/120)²) over 300 × 300 km is 0.55 of its area
    assert found[0, 0] / EDDIES.std**2 == pytest.approx(0.55, abs=0.02)
    assert found[0, 1] > 0.1 * found[0, 0]


def test_averages_stay_inside_a_pass_and_skip_what_is_not_valid() -> None:
    lon = np.array([0.0, 1.0, 2.0, 3.0, 9.0, 10.0, 10.5, 10.6])
    times = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5.0, 4.0])
    values = np.array([1.0, 3.0, np.nan, 5.0, 7.0, 9.0, 11.0, 13.0])
    std = np.array([0.1, 0.3, np.nan, 0.1, 0.1, 0.1, 0.1, 0.1])
    seen = eqx.tree_at(
        lambda each: (each.valid, each.std),
        _seen(times, _places(lon, 0.0), values),
        (jnp.asarray(np.isfinite(values)), jnp.asarray(std)),
    )
    means = average_points(seen, length=1e4, pause=1.0, gap=300.0)
    # a gap of 6°, a wait of 5 days, and a clock that runs backwards
    np.testing.assert_allclose(means.values, [3.0, 8.0, 11.0, 13.0])
    np.testing.assert_allclose(
        means.variance, [0.11 / 9.0, 0.02 / 4.0, 0.01, 0.01], rtol=1e-12
    )
    np.testing.assert_allclose(means.weights.sum(axis=1), 1.0)
    middle = jnp.einsum("aq,aqd->ad", means.weights, means.nodes)
    np.testing.assert_allclose(middle[1], _places(lon[4:6], 0.0).mean(axis=0))


def test_wrong_arguments_are_refused(case: Case) -> None:
    means, shapes, error, system = case
    late = eqx.tree_at(lambda each: each.node_times, means, means.node_times + 30.0)
    with pytest.raises(ValueError, match="the shapes only cover"):
        broad_system(late, shapes, error=error)
    other = eqx.tree_at(lambda each: each.shapes[0].knots, system, shapes.knots + 1.0)
    with pytest.raises(ValueError, match="of different shapes"):
        system + other
    broad = system.solved()
    with pytest.raises(ValueError, match="need times"):
        broad.at(_places([0.0], 0.0))
    with pytest.raises(ValueError, match="the shapes only cover"):
        broad.at(_places([0.0], 0.0), [41.0])
    seen = _seen(np.zeros(2), _places([0.0, 1.0], 0.0), np.zeros(2))
    flat = eqx.tree_at(lambda each: each.coords, seen, seen.coords[:, :2])
    with pytest.raises(ValueError, match="three coordinates"):
        average_points(flat, length=300.0, pause=0.1)
    empty = eqx.tree_at(lambda each: each.valid, seen, jnp.zeros(2, dtype=bool))
    with pytest.raises(ValueError, match="no row is valid"):
        average_points(empty, length=300.0, pause=0.1)
