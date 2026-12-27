"""Optimal interpolation, blended windows and back-and-forth nudging."""

from __future__ import annotations

import re
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import kernellib as kl
import numpy as np
import pytest
from functax.geometry import Axis, RectilinearGrid

from sesmax_experiment._src.mapping import solved
from sesmax_experiment.mapping import (
    GriddedPulls,
    back_and_forth,
    blend_places,
    blend_windows,
    correction_pattern,
    drift_covariance,
    dynamic_interpolation,
    explained_by,
    geostrophic_slopes,
    gridded_pulls,
    mean_correction,
    optimal_interpolation,
    unresolved_covariance,
)
from sesmax_experiment.problem import PointObservations


SCALES = np.array([7.0, 1.0, 1.0])


@pytest.fixture(autouse=True)
def _float64() -> Any:
    with jax.enable_x64(True):
        yield


def _gaussian() -> kl.AbstractKernel:
    """exp(−∑ (lag/scale)²)."""
    return kl.RBF(lengthscale=SCALES / np.sqrt(2.0))


def _observations(count: int = 60, **changes: Any) -> PointObservations:
    draw = np.random.default_rng(0)
    settings = {
        "values": jnp.asarray(draw.normal(0.0, 0.1, count)),
        "std": 0.05,
        "coords": jnp.asarray(draw.uniform(0.0, 5.0, (count, 2))),
        "times": jnp.asarray(draw.uniform(0.0, 30.0, count)),
        "valid": jnp.ones(count, dtype=bool),
        "observable": "ssh",
    }
    return PointObservations(**{**settings, **changes})


def _by_hand(seen: PointObservations, places: np.ndarray, day: float) -> np.ndarray:
    """The map of one day as the code of the data challenge writes it."""
    times, coords = np.asarray(seen.times), np.asarray(seen.coords)
    near = np.asarray(seen.valid) & (np.abs(times - day) < SCALES[0])
    points = np.column_stack([times, coords])[near]
    nodes = np.insert(places, 0, day, axis=1)

    def covariance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.exp(-(((a[:, None] - b[None]) / SCALES) ** 2).sum(-1))

    error = np.broadcast_to(np.asarray(seen.std), times.shape)[near] ** 2
    gram = covariance(points, points) + np.diag(error)
    return covariance(nodes, points) @ np.linalg.solve(
        gram, np.asarray(seen.values)[near]
    )


def test_each_map_is_the_estimate_from_the_points_near_it() -> None:
    valid = np.ones(60, dtype=bool)
    valid[::7] = False
    std = jnp.asarray(np.linspace(0.02, 0.1, 60))
    seen = _observations(valid=jnp.asarray(valid), std=std)
    places = np.random.default_rng(1).uniform(0.0, 5.0, (9, 2))
    days = [3.0, 12.0, 25.0]
    maps = optimal_interpolation(seen, _gaussian(), places, days, reach=7.0)
    expected = np.stack([_by_hand(seen, places, day) for day in days])
    np.testing.assert_allclose(maps, expected, rtol=1e-9, atol=1e-12)


def test_a_kernel_that_moves_takes_the_time_as_its_last_column() -> None:
    """An RBF carried by a velocity, which kernellib reads on (y, x, t)."""
    velocity = np.array([0.3, -0.2])
    drift = kl.Advected(kl.RBF(), velocity=jnp.asarray(velocity)).select((1, 2, 0))
    points = np.random.default_rng(0).uniform(0.0, 5.0, (20, 3))
    lags = points[:, None] - points[None]
    moved = lags[..., 1:] - velocity * lags[..., :1]
    expected = np.exp(-0.5 * np.sum(moved**2, axis=-1))
    np.testing.assert_allclose(drift(points, points), expected, atol=1e-12)
    # exact at the points when they have no error
    seen = _observations(
        count=20,
        std=1e-6,
        times=jnp.asarray(points[:, 0]),
        coords=jnp.asarray(points[:, 1:]),
    )
    day = float(points[0, 0])
    maps = optimal_interpolation(seen, drift, points[:1, 1:], [day], reach=10.0)
    assert float(maps[0, 0]) == pytest.approx(float(seen.values[0]), abs=1e-5)


def test_points_far_from_the_origin_keep_their_lags_in_single_precision() -> None:
    """Longitudes near 300, where a product of coordinates drops the lags."""
    draw = np.random.default_rng(0)
    far = np.array([300.0, 38.0, 300.0])
    points = far + draw.uniform(-5.0, 5.0, (400, 3))
    places = far[1:] + draw.uniform(-4.0, 4.0, (50, 2))
    values = 0.3 * np.sin(points.sum(axis=1))

    def maps(dtype: Any) -> np.ndarray:
        seen = _observations(
            values=jnp.asarray(values, dtype),
            coords=jnp.asarray(points[:, 1:], dtype),
            times=jnp.asarray(points[:, 0], dtype),
            valid=jnp.ones(400, bool),
        )
        kernel = kl.RBF(lengthscale=jnp.asarray(SCALES / np.sqrt(2.0), dtype))
        return optimal_interpolation(seen, kernel, places, [300.0], reach=7.0)

    # 2.5e-4 apart; with the lags taken at 300 the solve fails
    np.testing.assert_allclose(maps(jnp.float32), maps(jnp.float64), atol=1e-3)


def test_a_solve_that_fails_is_an_error() -> None:
    twice = _observations(count=2, std=0.0, coords=jnp.ones((2, 2)), times=jnp.zeros(2))
    with pytest.raises(Exception, match="the solve failed"):
        optimal_interpolation(twice, _gaussian(), np.ones((1, 2)), [0.0], reach=1.0)
    with pytest.raises(Exception, match="the solve failed"):
        dynamic_interpolation(
            _Growth(rate=1.0),
            jnp.ones((3, 1, 1)),
            jnp.ones((1, 1)),
            jnp.ones(1),
            lambda x: x[:, 0, 0],
            jnp.zeros(3),
            jnp.zeros((3, 3)),
            reference=1,
            dt=1.0,
            fade=1.0,
        )


def test_a_group_of_maps_shares_the_points_of_all_of_them() -> None:
    seen = _observations()
    places = np.array([[1.0, 2.0], [4.0, 3.0]])
    days = np.array([5.0, 6.0, 7.0])
    together = optimal_interpolation(
        seen, _gaussian(), places, days, reach=30.0, group=3
    )
    alone = optimal_interpolation(seen, _gaussian(), places, days, reach=30.0)
    np.testing.assert_allclose(together, alone, rtol=1e-9)
    # the points of days (−1, 13), not those within 6 days of each map
    near = np.asarray(seen.times) < 13.0
    kept = _observations(valid=jnp.asarray(near))
    np.testing.assert_allclose(
        optimal_interpolation(seen, _gaussian(), places, days, reach=6.0, group=3),
        optimal_interpolation(kept, _gaussian(), places, days, reach=30.0),
        rtol=1e-9,
    )


def test_interpolation_refuses_bad_times_and_groups() -> None:
    places = np.zeros((1, 2))
    with pytest.raises(ValueError, match="group must be positive"):
        optimal_interpolation(
            _observations(), _gaussian(), places, [1.0], reach=1.0, group=0
        )
    with pytest.raises(ValueError, match="times must increase"):
        optimal_interpolation(
            _observations(), _gaussian(), places, [2.0, 1.0], reach=1.0
        )


def test_the_variance_is_the_dense_one_and_leaves_the_maps() -> None:
    valid = np.arange(40) % 4 > 0
    seen = _observations(
        40, valid=jnp.asarray(valid), std=jnp.asarray(np.linspace(0.02, 0.1, 40))
    )
    places = np.array([[1.0, 2.0], [4.0, 3.0], [50.0, 50.0]])
    # and one day without a point near it
    days = [3.0, 15.0, 60.0]
    settings = {"reach": SCALES[0]}
    maps, variance = optimal_interpolation(
        seen, _gaussian(), places, days, return_variance=True, **settings
    )
    np.testing.assert_array_equal(
        maps, optimal_interpolation(seen, _gaussian(), places, days, **settings)
    )
    kernel, times = _gaussian(), np.asarray(seen.times)
    for day, found in zip(days[:2], variance[:2], strict=True):
        near = valid & (np.abs(times - day) < SCALES[0])
        points = np.column_stack([times, seen.coords])[near]
        nodes = np.insert(places, 0, day, axis=1)
        gram = np.asarray(kernel(points, points))
        gram = gram + np.diag(np.asarray(seen.std)[near] ** 2)
        cross = np.asarray(kernel(nodes, points))
        explained = np.sum(cross * np.linalg.solve(gram, cross.T).T, axis=1)
        np.testing.assert_allclose(found, 1.0 - explained, atol=1e-9)
    # the prior far from every point, in place and in time
    np.testing.assert_allclose(variance[:, 2], 1.0)
    np.testing.assert_allclose(variance[2], 1.0)


def test_a_place_seen_many_times_is_known_to_its_mean_error() -> None:
    count = 50
    seen = _observations(
        count, coords=jnp.zeros((count, 2)), times=jnp.full(count, 1.0), std=0.1
    )
    _, variance = optimal_interpolation(
        seen, _gaussian(), [[0.0, 0.0]], [1.0], reach=2.0, return_variance=True
    )
    np.testing.assert_allclose(variance, 0.1**2 / count, rtol=1e-3)


def test_two_standard_deviations_hold_the_truth_of_draws_from_the_prior() -> None:
    draw = np.random.default_rng(4)
    count, days = 60, np.arange(0.0, 20.0, 5.0)
    grid = np.stack(np.meshgrid(np.arange(6.0), np.arange(6.0)), -1).reshape(-1, 2)
    targets = np.concatenate([np.insert(grid, 0, day, axis=1) for day in days])
    points = np.column_stack(
        [draw.uniform(0.0, 15.0, count), draw.uniform(0.0, 5.0, (count, 2))]
    )
    every = np.concatenate([points, targets])
    gram = np.asarray(_gaussian()(every, every)) + 1e-9 * np.eye(len(every))
    root = np.linalg.cholesky(gram)
    inside = []
    for _ in range(20):
        field = root @ draw.normal(size=len(every))
        seen = _observations(
            count,
            values=jnp.asarray(field[:count] + 0.05 * draw.normal(size=count)),
            coords=jnp.asarray(points[:, 1:]),
            times=jnp.asarray(points[:, 0]),
        )
        maps, variance = optimal_interpolation(
            seen, _gaussian(), grid, days, reach=100.0, return_variance=True
        )
        misfit = maps.ravel() - field[count:]
        inside.append(np.abs(misfit) < 2.0 * np.sqrt(variance.ravel()))
    # 95.4 % for a normal, and neighbours are not independent
    assert 0.93 < np.mean(inside) < 0.975


def test_the_parts_of_a_covariance_add_up_to_the_map() -> None:
    fast = kl.RBF(lengthscale=SCALES, variance=0.02)
    slow = kl.RBF(lengthscale=np.array([60.0, 4.0, 4.0]), variance=0.01)
    seen, places = _observations(), np.array([[1.0, 2.0], [4.0, 3.0]])

    def mapped(part: kl.AbstractKernel | None) -> Any:
        return optimal_interpolation(
            seen, fast + slow, places, [5.0, 20.0], reach=10.0, target_kernel=part
        )

    np.testing.assert_allclose(mapped(fast) + mapped(slow), mapped(None), atol=1e-12)
    np.testing.assert_array_equal(mapped(fast + slow), mapped(None))


def test_a_wave_is_told_from_the_eddies_by_one_solve_of_both() -> None:
    """Eddies, and a wave of 62 days that is the same everywhere, in five draws."""
    draw = np.random.default_rng(1)
    count = 150
    eddies = kl.RBF(lengthscale=np.array([12.0, 3.0, 3.0]), variance=0.01)
    wave = kl.Cosine(period=62.0, variance=0.01).select((0,))
    days, place = np.arange(5.0, 60.0, 5.0), np.array([[4.0, 4.0], [2.0, 6.0]])
    targets = np.concatenate([np.insert(place, 0, day, axis=1) for day in days])
    points = np.column_stack(
        [draw.uniform(0.0, 60.0, count), draw.uniform(0.0, 8.0, (count, 2))]
    )
    every = np.concatenate([points, targets])
    gram = np.asarray(eddies(every, every)) + 1e-10 * np.eye(len(every))
    root, angle = np.linalg.cholesky(gram), 2.0 * np.pi * every[:, 0] / 62.0
    squares: dict[str, list[float]] = {}
    for _ in range(5):
        amplitudes = 0.1 * draw.normal(size=2)
        truth = {
            "eddies": root @ draw.normal(size=len(every)),
            "wave": amplitudes @ np.stack([np.sin(angle), np.cos(angle)]),
        }
        seen = _observations(
            count,
            values=jnp.asarray(sum(truth.values())[:count]),
            std=0.01,
            coords=jnp.asarray(points[:, 1:]),
            times=jnp.asarray(points[:, 0]),
        )
        for name, part in (("eddies", eddies), ("wave", wave)):
            for kind, kernel in (("both", eddies + wave), ("alone", part)):
                maps = optimal_interpolation(
                    seen, kernel, place, days, reach=100.0, group=11, target_kernel=part
                )
                misfit = maps.ravel() - truth[name][count:]
                squares.setdefault(f"{name} {kind}", []).append(np.mean(misfit**2))
    error = {name: np.sqrt(np.mean(each)) for name, each in squares.items()}
    assert error["eddies both"] < 0.6 * error["eddies alone"]
    assert error["wave both"] < 0.8 * error["wave alone"]


def test_the_covariance_of_a_current_is_a_finite_difference_of_that_of_height() -> None:
    """One current alone, whose map is k(s_*, ∂s) / k(∂s, ∂s) times its slope."""
    kernel = kl.RBF(lengthscale=np.array([5.0, 80.0, 120.0]), variance=0.04)
    slopes = geostrophic_slopes(1e-4, length=1000.0)
    at, places = np.array([2.0, 30.0, 50.0]), np.array([[0.0, 0.0], [90.0, 20.0]])
    nodes = np.insert(places, 0, 4.0, axis=1)
    step = 1e-2
    for name, (axis, factor) in slopes.items():
        seen = _observations(
            1,
            values=jnp.array([0.5]),
            std=0.0,
            coords=jnp.asarray(at[None, 1:]),
            times=jnp.asarray(at[:1]),
            observable=name,
        )
        maps = optimal_interpolation(
            seen, kernel, places, [4.0], reach=10.0, slopes=slopes
        )
        shift = step * np.eye(3)[1 + axis]
        ends = np.stack([at + shift, at - shift])
        weights = np.array([1.0, -1.0]) / (2.0 * step)
        cross = np.asarray(kernel(nodes, ends)) @ weights
        own = weights @ np.asarray(kernel(ends, ends)) @ weights
        np.testing.assert_allclose(maps[0], cross / own * 0.5 / factor, rtol=1e-5)


def test_currents_between_two_tracks_lower_the_error_of_the_height() -> None:
    f0, length = 9e-5, 100.0
    kernel = kl.RBF(lengthscale=np.array([10.0, length, length]), variance=0.04)
    y = np.linspace(-200.0, 200.0, 21)

    def eddy(north: Any, east: Any) -> Any:
        return 0.3 * np.exp(-0.5 * (north**2 + east**2) / length**2)

    # two tracks 300 km apart, on both sides of the eddy
    north, east = np.tile(y, 2), np.repeat([-150.0, 150.0], len(y))
    count = len(north)
    heights = _observations(
        count,
        values=jnp.asarray(eddy(north, east)),
        std=0.01,
        coords=jnp.asarray(np.column_stack([north, east])),
        times=jnp.zeros(count),
    )
    drifters = np.array([[40.0, 50.0], [-60.0, 20.0], [10.0, -70.0]])
    slopes = geostrophic_slopes(f0, length=1000.0)
    level = eddy(*drifters.T)
    currents = [
        _observations(
            3,
            # ∂x/∂s_d = −s_d x/ℓ²
            values=jnp.asarray(-factor * drifters[:, axis] * level / length**2),
            std=0.02,
            coords=jnp.asarray(drifters),
            times=jnp.zeros(3),
            observable=name,
        )
        for name, (axis, factor) in slopes.items()
    ]
    places = np.stack(np.meshgrid(y, y / 2.0), -1).reshape(-1, 2)

    def error(observations: Any) -> float:
        (level,) = optimal_interpolation(
            observations, kernel, places, [0.0], reach=5.0, slopes=slopes
        )
        return float(np.sqrt(np.mean((level - eddy(*places.T)) ** 2)))

    alone = error(heights)
    assert error([heights, *currents]) < 0.6 * alone
    # the heights in two sets are the heights
    halves = [
        eqx.tree_at(lambda each: each.valid, heights, jnp.asarray(some))
        for some in (np.arange(count) < 20, np.arange(count) >= 20)
    ]
    np.testing.assert_allclose(error(halves), alone, rtol=1e-9)


def test_a_current_needs_a_field_with_a_slope_and_a_name() -> None:
    seen = [_observations(3), _observations(3, observable="u")]
    settings = {"places": [[0.0, 0.0]], "times": [3.0], "reach": 30.0}
    rough = kl.Matern(nu=0.5, lengthscale=SCALES)
    with pytest.raises(ValueError, match="differentiable"):
        optimal_interpolation(seen, rough, slopes=geostrophic_slopes(1e-4), **settings)
    with pytest.raises(ValueError, match="slopes"):
        optimal_interpolation(seen, _gaussian(), **settings)
    with pytest.raises(ValueError, match="1 coordinates"):
        optimal_interpolation(
            seen[0], _gaussian(), **{**settings, "places": [[0.0], [1.0]]}
        )


def test_a_row_that_does_not_count_may_hold_anything() -> None:
    seen = _observations(8)
    first = jnp.arange(9) == 0
    more = _observations(
        9,
        values=jnp.r_[jnp.nan, seen.values],
        coords=jnp.concatenate([jnp.full((1, 2), jnp.nan), seen.coords]),
        times=jnp.r_[jnp.nan, seen.times],
        valid=~first,
    )
    settings = {"places": [[1.0, 2.0]], "times": [5.0, 25.0], "reach": 8.0}
    np.testing.assert_allclose(
        optimal_interpolation(more, _gaussian(), **settings),
        optimal_interpolation(seen, _gaussian(), **settings),
        atol=1e-12,
    )


def _series(seen: PointObservations | list[PointObservations], count: int) -> Any:
    """Series of values at the points of one set or several."""
    sets = [seen] if isinstance(seen, PointObservations) else seen
    points = sum(len(each.values) for each in sets)
    return np.random.default_rng(5).normal(0.0, 0.1, (count, points))


@pytest.mark.parametrize("on_grid", [False, True])
@pytest.mark.parametrize("group", [1, 4])
def test_many_series_at_the_same_points_are_a_loop_over_them(
    on_grid: bool, group: int
) -> None:
    valid = jnp.arange(60) % 7 != 0
    seen = _observations(valid=valid)
    many = _series(seen, 3)
    # what an invalid point holds does not matter
    many[:, ~np.asarray(valid)] = np.nan
    axis = Axis(jnp.linspace(0.0, 5.0, 4))
    places = RectilinearGrid((axis, axis)) if on_grid else np.ones((3, 2))
    settings = {"reach": 7.0, "group": group, "return_variance": True}
    # the last day has no point near it
    days = [3.0, 4.0, 11.0, 80.0]
    maps, variance = optimal_interpolation(
        seen, _gaussian(), places, days, values=many, **settings
    )
    assert maps.shape == (3, *variance.shape)
    for series, found in zip(many, maps, strict=True):
        one = eqx.tree_at(lambda each: each.values, seen, jnp.asarray(series))
        alone, spread = optimal_interpolation(
            one, _gaussian(), places, days, **settings
        )
        np.testing.assert_allclose(found, alone, atol=1e-13)
        np.testing.assert_array_equal(variance, spread)
    assert np.abs(maps[:, 0]).max() > 0.01


def test_many_series_of_heights_and_currents() -> None:
    height, current = _observations(20), _observations(15, observable="v")
    many = _series([height, current], 2)
    slopes = {"v": (1, 3.0)}
    places = np.ones((3, 2))
    maps = optimal_interpolation(
        [height, current],
        _gaussian(),
        places,
        [9.0],
        reach=9.0,
        slopes=slopes,
        values=many,
    )
    for series, found in zip(many, maps, strict=True):
        sets = [
            eqx.tree_at(lambda each: each.values, height, jnp.asarray(series[:20])),
            eqx.tree_at(lambda each: each.values, current, jnp.asarray(series[20:])),
        ]
        alone = optimal_interpolation(
            sets, _gaussian(), places, [9.0], reach=9.0, slopes=slopes
        )
        np.testing.assert_allclose(found, alone, atol=1e-13)


@pytest.mark.parametrize("count", [1, 9])
def test_many_series_take_one_factor(count: int) -> None:
    seen = _observations(23)
    points = jnp.column_stack([seen.times, seen.coords])
    program, *_ = eqx.filter_make_jaxpr(solved)(
        _gaussian(),
        points,
        jnp.asarray(_series(seen, count)),
        jnp.full(23, 0.05**2),
        seen.valid,
        "test",
    )
    assert len(re.findall(r"\bcholesky\b", str(program))) == 1


def test_series_need_a_value_at_every_point() -> None:
    seen = _observations(20)
    for wrong in (np.zeros((3, 19)), np.zeros(20), np.zeros((0, 20))):
        with pytest.raises(ValueError, match="for each of the 20 points"):
            optimal_interpolation(
                seen, _gaussian(), np.ones((1, 2)), [3.0], reach=7.0, values=wrong
            )


def test_windows_of_one_series_blend_back_into_it() -> None:
    days = np.arange(0.0, 31.0)
    series = np.sin(days)[:, None, None] * np.ones((1, 2, 3))
    windows = [slice(0, 16), slice(8, 24), slice(16, 31)]
    every, blended = blend_windows(
        [days[each] for each in windows], [series[each] for each in windows]
    )
    np.testing.assert_array_equal(every, days)
    np.testing.assert_allclose(blended, series, atol=1e-15)


def test_windows_that_touch_or_leave_a_gap_keep_their_maps() -> None:
    touching = [np.array([0.0, 1.0]), np.array([1.0, 2.0]), np.array([5.0])]
    _, blended = blend_windows(touching, [np.zeros(2), np.ones(2), np.full(1, 7.0)])
    assert blended.tolist() == [0.0, 0.5, 1.0, 7.0]


def test_windows_out_of_order_are_refused() -> None:
    first, second = np.array([0.0, 4.0]), np.array([1.0, 5.0])
    with pytest.raises(ValueError, match="in order"):
        blend_windows([second, first], [first, second])
    with pytest.raises(ValueError, match="three windows"):
        blend_windows([first, second, 2.0 + first], [first] * 3)
    with pytest.raises(ValueError, match="different times"):
        blend_windows([np.arange(4.0), np.array([1.5, 2.5, 3.5])], [first, second])


def test_whole_numbers_blend_without_rounding() -> None:
    windows = [np.arange(4), np.arange(1, 5)]
    _, blended = blend_windows(windows, [np.ones(4, int), np.ones(4, int)])
    np.testing.assert_allclose(blended, 1.0)


def test_a_point_between_two_distant_maps_reaches_neither() -> None:
    seen = _observations(count=1, times=jnp.array([50.0]))
    maps = optimal_interpolation(
        seen, _gaussian(), seen.coords, [0.0, 100.0], reach=1.0, group=2
    )
    assert not maps.any()


def test_the_gains_of_many_passes_add_up_to_one_at_most() -> None:
    days = np.arange(41.0)
    seen = _observations(
        count=41,
        values=jnp.asarray(np.sin(days)),
        coords=jnp.ones((41, 2)),
        times=jnp.asarray(days),
    )
    nodes = np.arange(3.0)
    pulls = gridded_pulls(seen, (nodes, nodes), days, gain=0.7, fade=4.0)
    assert float(pulls.weight.max()) == pytest.approx(1.0)
    path = back_and_forth(_Growth(rate=1.0), jnp.full((3, 3), 5.0), pulls, dt=1.0)
    assert float(jnp.abs(path[1:, 1, 1]).max()) < 1.0


def test_pulls_add_up_over_the_passes_and_skip_points_off_the_grid() -> None:
    nodes = np.arange(5.0)
    seen = _observations(
        count=4,
        values=jnp.array([1.0, 3.0, 5.0, 9.0]),
        coords=jnp.array([[1.0, 2.0], [1.0, 2.0], [1.0, 2.0], [7.0, 2.0]]),
        times=jnp.array([1.0, 1.0, 3.0, 1.0]),
    )
    pulls = gridded_pulls(
        seen, (nodes, nodes), nodes, gain=0.5, fade=2.0, taper=lambda r: 1.0 * (r < 1.0)
    )
    # day 2 is within two days of both passes, whose means are 2 and 5
    assert float(pulls.weight[2, 1, 2]) == pytest.approx(1.0)
    assert float(pulls.target[2, 1, 2]) == pytest.approx(0.5 * 2.0 + 0.5 * 5.0)
    assert float(pulls.weight.sum()) == pytest.approx(0.5 * (3 + 3))


class _Growth(eqx.Module):
    """x ← a x forward and x ← x / a back, and a pull added to the map."""

    rate: float = 1.1

    def step(self, state: Any, dt: Any, *, t0: Any = 0.0, adjoint: Any = None) -> Any:
        return state * self.rate + 0.0 * (dt + t0)

    def step_back(self, state: Any, dt: Any, *, t0: Any = 0.0) -> Any:
        return state / self.rate + 0.0 * (dt + t0)

    def nudged(self, state: Any, weight: Any, target: Any) -> Any:
        return state + target - weight * state


def test_nudging_finds_the_start_that_the_model_carries_to_the_observations() -> None:
    model, steps = _Growth(), 8
    truth = (
        2.0 * model.rate ** jnp.arange(steps + 1.0)[:, None, None] * jnp.ones((1, 2, 2))
    )
    seen = jnp.zeros(steps + 1).at[jnp.array([3, 7])].set(0.6)[:, None, None]
    weight = seen * jnp.ones((1, 2, 2))
    pulls = GriddedPulls(weight=weight, target=weight * truth)
    first = jnp.zeros((2, 2))
    errors = [
        float(
            jnp.abs(back_and_forth(model, first, pulls, dt=1.0, sweeps=n) - truth)[
                0
            ].max()
        )
        for n in (1, 2, 4)
    ]
    # the first guess is off by 2, and a sweep back pulls twice, a sweep forth twice
    np.testing.assert_allclose(errors, [2.0, 2.0 * 0.4**4, 2.0 * 0.4**12], rtol=1e-6)


def test_no_pull_and_one_sweep_is_the_model_alone() -> None:
    zeros = jnp.zeros((4, 2, 2))
    path = back_and_forth(
        _Growth(), jnp.ones((2, 2)), GriddedPulls(zeros, zeros), dt=1.0, sweeps=1
    )
    np.testing.assert_allclose(path[:, 0, 0], 1.1 ** np.arange(4), rtol=1e-12)
    with pytest.raises(ValueError, match="sweeps must be positive"):
        back_and_forth(
            _Growth(), jnp.ones((2, 2)), GriddedPulls(zeros, zeros), dt=1.0, sweeps=0
        )


def test_dynamic_interpolation_is_the_estimate_of_a_linear_model() -> None:
    """With xₜ₊₁ = a xₜ the fit is one regression, which can be written out."""
    draw = np.random.default_rng(0)
    model, steps, reference, fade = _Growth(rate=1.1), 6, 2, 4.0
    background = jnp.asarray(draw.normal(size=(steps + 1, 2, 3)))
    modes, std = draw.normal(size=(6, 4)), np.array([0.5, 1.0, 1.5, 2.0])
    nodes = (np.array([0, 1, 3, 6, 6]), np.array([0, 1, 1, 0, 1]), np.arange(5) % 3)
    values = draw.normal(size=5)
    root = draw.normal(size=(5, 5))
    error = root @ root.T + np.eye(5)
    settings = {"reference": reference, "dt": 1.0, "fade": fade}
    path = dynamic_interpolation(
        model, background, modes, std, lambda x: x[nodes], values, error, **settings
    )

    lags = np.arange(steps + 1) - reference
    trust, growth = np.exp(-((lags / fade) ** 2)), 1.1**lags
    mean = np.asarray(background)
    scale = trust * growth
    without = mean + trust[:, None, None] * (
        growth[:, None, None] * mean[reference] - mean
    )
    # row n: s_t Φ at the node of the point n
    jacobian = scale[nodes[0], None] * modes.reshape(2, 3, 4)[nodes[1], nodes[2]]
    precision = np.linalg.inv(error)
    amplitudes = np.linalg.solve(
        jacobian.T @ precision @ jacobian + np.diag(std**-2),
        jacobian.T @ precision @ (values - without[nodes]),
    )
    fitted = (modes @ amplitudes).reshape(2, 3)
    expected = without + scale[:, None, None] * fitted
    np.testing.assert_allclose(path, expected, atol=1e-9)

    again, variance = dynamic_interpolation(
        model,
        background,
        modes,
        std,
        lambda x: x[nodes],
        values,
        error,
        return_variance=True,
        **settings,
    )
    np.testing.assert_allclose(again, path, atol=1e-12)
    spread = np.linalg.inv(jacobian.T @ precision @ jacobian + np.diag(std**-2))
    np.testing.assert_allclose(
        variance.ravel(), np.einsum("nk,kl,nl->n", modes, spread, modes), rtol=1e-8
    )


def test_the_variance_takes_a_state_in_single_precision() -> None:
    """Points in double with an error of 1 mm on modes of 1 m."""
    draw = np.random.default_rng(0)
    nodes = np.arange(60)
    modes = np.cos(np.pi * np.outer(nodes + 0.5, np.arange(20)) / 60.0)
    rows = draw.integers(0, 60, 80)
    values = (modes @ draw.normal(size=20))[rows]

    def variance_in(precision: Any) -> Any:
        _, variance = dynamic_interpolation(
            _Growth(rate=1.0),
            jnp.zeros((2, 60), precision),
            modes,
            np.ones(20),
            lambda x: x[0][rows],
            values,
            1e-6 * np.eye(80),
            reference=0,
            dt=1.0,
            fade=10.0,
            return_variance=True,
        )
        return variance

    fine = variance_in(jnp.float64)
    np.testing.assert_allclose(variance_in(jnp.float32), fine, rtol=1e-3)
    assert float(fine.min()) > 0.0


def test_dynamic_interpolation_refuses_a_time_that_is_not_there() -> None:
    arguments = (_Growth(rate=1.0), jnp.zeros((3, 1, 1)), jnp.ones((1, 1)), jnp.ones(1))
    points = (lambda x: x[:, 0, 0], jnp.zeros(3), jnp.eye(3))
    with pytest.raises(ValueError, match="reference"):
        dynamic_interpolation(*arguments, *points, reference=3, dt=1.0, fade=1.0)
    with pytest.raises(ValueError, match="iterations"):
        dynamic_interpolation(
            *arguments, *points, reference=0, dt=1.0, fade=1.0, iterations=0
        )


def test_what_a_model_leaves_out_has_a_covariance() -> None:
    """With the 15 and 14 days of DYMOST, for which its own formula has none."""
    draw = np.random.default_rng(0)
    points = jnp.asarray(draw.uniform([-20.0, 0.0, 0.0], [20.0, 5.0, 5.0], (80, 3)))
    left_out = unresolved_covariance(_gaussian(), 0.0, 14.0)(points, points)
    assert float(jnp.linalg.eigvalsh(left_out).min()) > -1e-10
    share = 1.0 - np.exp(-2.0 * (np.asarray(points[:, 0]) / 14.0) ** 2)
    np.testing.assert_allclose(jnp.diag(left_out), share, atol=1e-12)


def test_a_drift_has_opposite_signs_on_the_two_sides() -> None:
    draw = np.random.default_rng(0)
    points = jnp.asarray(draw.uniform([-10.0, 0.0, 0.0], [10.0, 5.0, 5.0], (80, 3)))
    drift = drift_covariance(_gaussian(), 1.0, before=0.3, after=0.1)(points, points)
    assert float(jnp.linalg.eigvalsh(drift).min()) > -1e-10
    since = np.asarray(points[:, 0]) - 1.0
    np.testing.assert_allclose(
        jnp.diag(drift), (np.where(since < 0.0, 0.3, 0.1) * since) ** 2, atol=1e-12
    )
    apart = np.multiply.outer(since, since) < 0.0
    assert np.all(np.asarray(drift)[apart] < 0.0)


class _Quadratic(eqx.Module):
    """x ← x + dt x² forward, and the same step back, so a fit has to iterate."""

    def step(self, state: Any, dt: Any, *, t0: Any = 0.0, adjoint: Any = None) -> Any:
        return state + dt * state**2

    def step_back(self, state: Any, dt: Any, *, t0: Any = 0.0) -> Any:
        return state - dt * state**2


def test_a_first_guess_saves_iterations_and_leaves_the_solution() -> None:
    nodes = (np.array([0, 2, 3]), np.array([0, 1, 1]))
    values = jnp.array([0.9, 0.7, 1.1])

    def fitted(model: Any, iterations: int, first_guess: Any = None) -> np.ndarray:
        path = dynamic_interpolation(
            model,
            jnp.zeros((4, 2)),
            jnp.eye(2),
            jnp.ones(2),
            lambda x: x[nodes],
            values,
            0.1 * jnp.eye(3),
            reference=1,
            dt=0.2,
            fade=1e6,
            iterations=iterations,
            first_guess=first_guess,
        )
        return np.asarray(path)

    # the state at the reference is the amplitudes, because the background is zero
    solution = fitted(_Quadratic(), 30)
    near = fitted(_Quadratic(), 1, first_guess=solution[1])
    np.testing.assert_allclose(near, solution, rtol=1e-9)
    assert np.abs(fitted(_Quadratic(), 1) - solution).max() > 1e-2
    # a linear model needs one iteration from anywhere
    np.testing.assert_allclose(
        fitted(_Growth(), 1, first_guess=np.array([3.0, -2.0])),
        fitted(_Growth(), 1),
        rtol=1e-12,
    )
    with pytest.raises(ValueError, match="first guess"):
        fitted(_Growth(), 1, first_guess=np.zeros(3))


def test_the_fade_has_a_gradient_with_a_point_at_the_reference() -> None:
    points = jnp.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]])

    def total(fade: Any) -> Any:
        return jnp.sum(unresolved_covariance(_gaussian(), 0.0, fade)(points, points))

    slope = (total(14.0 + 1e-5) - total(14.0 - 1e-5)) / 2e-5
    assert float(jax.grad(total)(14.0)) == pytest.approx(float(slope), rel=1e-6)


def test_maps_in_single_precision_take_points_in_double() -> None:
    background = jnp.ones((3, 1, 1), jnp.float32)
    path = dynamic_interpolation(
        _Growth(rate=1.0),
        background,
        jnp.ones((1, 1)),
        jnp.ones(1),
        lambda x: x[:, 0, 0],
        jnp.zeros(3, jnp.float64),
        jnp.eye(3, dtype=jnp.float64),
        reference=1,
        dt=1.0,
        fade=1.0,
    )
    assert path.dtype == jnp.float32


def test_local_maps_of_one_field_blend_into_it() -> None:
    axis = np.arange(0.0, 9.0)
    places = np.stack(np.meshgrid(axis, axis, indexing="ij"), axis=-1).reshape(-1, 2)
    centers = np.array([[2.0, 2.0], [2.0, 6.0], [6.0, 2.0], [6.0, 6.0]])
    field = np.sin(places[:, 0]) + places[:, 1]
    blended = blend_places(centers, np.tile(field, (4, 1)), places, 4.0)
    np.testing.assert_allclose(blended, field)
    with pytest.raises(ValueError, match="farther"):
        blend_places(centers, np.tile(field, (4, 1)), places, 2.0)


def test_the_increments_are_what_the_pull_adds() -> None:
    """The pull of the last run forth; without the option, the maps alone."""
    model, seen = _Growth(), np.zeros((5, 2, 2))
    seen[2], seen[4] = 0.5, 0.25
    pulls = GriddedPulls(weight=jnp.asarray(seen), target=jnp.asarray(3.0 * seen))
    start = jnp.ones((2, 2))
    path, increments = back_and_forth(
        model, start, pulls, dt=1.0, return_increments=True
    )
    np.testing.assert_array_equal(path, back_and_forth(model, start, pulls, dt=1.0))
    np.testing.assert_allclose(
        increments, path[1:] - model.rate * path[:-1], atol=1e-14
    )
    # only the steps 2 and 4 are pulled
    assert not increments[::2].any() and increments[1::2].all()


def test_a_correction_is_compared_inside_the_rim() -> None:
    draw = np.random.default_rng(0)
    drift = jnp.asarray(draw.normal(size=(9, 8)))
    noise = draw.normal(size=(6, 9, 8))
    # the noise cancels over the blocks, and the rim is off
    corrections = 2.0 * (-0.5 * drift + noise - noise.mean(axis=0))
    mean = mean_correction(corrections.at[:, :2].add(50.0), 2.0)
    found = explained_by(mean, drift, rim=2)
    assert float(found.correlation) == pytest.approx(-1.0)
    assert float(found.ratio) == pytest.approx(0.5)
    assert float(explained_by(mean, drift).correlation) > -0.5
    with pytest.raises(ValueError, match="rim of 4 nodes"):
        explained_by(mean, drift, rim=4)
    with pytest.raises(ValueError, match="shape"):
        explained_by(mean, drift[1:])


def test_both_ways_is_the_mean_of_a_run_forth_and_one_back() -> None:
    draw = np.random.default_rng(2)
    model, start = _Growth(), jnp.ones((2, 2))
    weight = jnp.asarray(0.4 * draw.uniform(size=(6, 2, 2)))
    pulls = GriddedPulls(weight, weight * jnp.asarray(draw.normal(size=(6, 2, 2))))
    forth = back_and_forth(model, start, pulls, dt=1.0)
    back = [forth[-1]]
    for step in range(5, 0, -1):
        moved = back[0] / model.rate
        back.insert(0, model.nudged(moved, weight[step - 1], pulls.target[step - 1]))
    both, increments = back_and_forth(
        model, start, pulls, dt=1.0, both_ways=True, return_increments=True
    )
    np.testing.assert_allclose(both, 0.5 * (forth + jnp.stack(back)), rtol=1e-12)
    _, alone = back_and_forth(model, start, pulls, dt=1.0, return_increments=True)
    np.testing.assert_array_equal(increments, alone)


def test_a_model_that_reverses_exactly_comes_back_the_way_it_went() -> None:
    zeros = jnp.zeros((5, 2, 2))
    pulls = GriddedPulls(zeros, zeros)
    runs = [
        back_and_forth(_Growth(), jnp.ones((2, 2)), pulls, dt=1.0, both_ways=both)
        for both in (False, True)
    ]
    np.testing.assert_allclose(runs[1], runs[0], rtol=1e-12)


def _made_up_corrections(seen: str) -> jnp.ndarray:
    """60 random maps, one pattern per block, with one more thing in them."""
    rng = np.random.default_rng(0)
    corrections = rng.normal(size=(60, 16, 16))
    if seen == "early":
        corrections[:4] *= 5.0
    if seen == "uniform":
        # the whole box rises all the time
        corrections += 2.0
    if seen == "persistence":
        kept = np.exp(-1.0 / 8.0)
        for block in range(1, 60):
            corrections[block] *= np.sqrt(1.0 - kept**2)
            corrections[block] += kept * corrections[block - 1]
    return jnp.asarray(corrections)


def test_each_pattern_of_the_corrections_moves_its_own_number() -> None:
    dt = 0.25
    found = {
        seen: correction_pattern(_made_up_corrections(seen), dt)
        for seen in ("nothing", "early", "uniform", "persistence")
    }
    for name, pattern in found.items():
        # 4 blocks with a square of 25 and 56 with 1, against a share of 4 in 60
        expected = 15.0 * 100.0 / 156.0 if name == "early" else 1.0
        np.testing.assert_allclose(pattern.early, expected, rtol=0.1, atol=0.05)
        # a rise of 2 has a square of 4, beside a noise of 1
        share = 0.8 if name == "uniform" else 0.0
        np.testing.assert_allclose(pattern.uniform, share, atol=0.05)
        lasts = 8.0 * dt if name == "persistence" else 0.63 * dt
        np.testing.assert_allclose(pattern.persistence, lasts, rtol=0.2)


def test_corrections_that_never_change_last_the_whole_window() -> None:
    pattern = jnp.asarray(np.random.default_rng(1).normal(size=(5, 5)))
    kept = correction_pattern(jnp.stack([pattern] * 6), 2.0)
    np.testing.assert_allclose(kept.persistence, 10.0)
    level = correction_pattern(jnp.full((6, 7, 7), 0.1), 2.0)
    assert jnp.isnan(level.persistence)
    with pytest.raises(ValueError, match="between 1 and 5"):
        correction_pattern(jnp.ones((6, 5, 5)), 2.0, first=6)


def test_blocks_without_a_correction_do_not_count_as_a_pattern_that_lasts() -> None:
    maps = np.random.default_rng(2).normal(size=(8, 16, 16))
    one = correction_pattern(jnp.asarray(maps).at[1:].set(0.0), 1.0, first=1)
    assert jnp.isnan(one.persistence)
    # nothing is known of a lag of one block, and at two the maps are strangers
    every_other = jnp.asarray(maps).at[1::2].set(0.0)
    found = correction_pattern(every_other, 1.0)
    np.testing.assert_allclose(found.persistence, 1.26, atol=0.1)
    slope = jax.grad(lambda c: correction_pattern(c, 1.0).persistence)(every_other)
    assert jnp.isfinite(slope).all()


def _three_scales() -> kl.AbstractKernel:
    return (
        kl.RBF(lengthscale=jnp.array([8.0, 0.9, 1.1]), variance=0.04)
        + kl.RBF(lengthscale=jnp.array([3.0, 0.4, 0.5]), variance=0.005)
        + kl.RBF(lengthscale=20.0, variance=0.01)
    )


@pytest.mark.parametrize(
    "kernel",
    [
        pytest.param(_gaussian, id="one Gaussian"),
        pytest.param(_three_scales, id="a sum of Gaussians"),
        # not a product over the coordinates, so it is read node by node
        pytest.param(lambda: kl.Matern(nu=1.5, lengthscale=2.0), id="Matern"),
    ],
)
def test_the_map_on_a_grid_is_that_at_its_nodes(kernel: Any) -> None:
    y, x = np.linspace(0.0, 5.0, 7), np.linspace(-1.0, 4.0, 5)
    grid = RectilinearGrid((Axis(jnp.asarray(y)), Axis(jnp.asarray(x))))
    nodes = np.stack(np.meshgrid(y, x, indexing="ij"), axis=-1).reshape(-1, 2)
    settings = {"reach": 9.0, "group": 2, "return_variance": True}
    days = [3.0, 4.0, 11.0]
    at_nodes = optimal_interpolation(_observations(), kernel(), nodes, days, **settings)
    on_grid = optimal_interpolation(_observations(), kernel(), grid, days, **settings)
    for one, other in zip(on_grid, at_nodes, strict=True):
        assert one.shape == (3, 35)
        # rounding, which was 1e-14 when this was written
        np.testing.assert_allclose(one, other, rtol=1e-10, atol=1e-13)
