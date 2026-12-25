"""The fit of a period that a flow carries, against the dense solves it stands for."""

from __future__ import annotations

import dataclasses
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import kernellib as kl
import numpy as np
import pytest

from sesmax_experiment._src.flow_smoother import (
    _carried,
    _Clock,
    _faded_edges,
    _Flow,
    _read_amplitudes,
    _Seen,
    _smoothed,
)
from sesmax_experiment.mapping import (
    box_sines,
    flow_smoother,
)
from sesmax_experiment.problem import PointObservations


@pytest.fixture(autouse=True)
def _float64() -> Any:
    with jax.enable_x64(True):
        yield


#: 1000 km by 800 km, and a ghost node beyond the far edges.
Y, X = 40.0 * np.arange(22), 40.0 * np.arange(27)
NORTH, EAST = np.meshgrid(Y, X, indexing="ij")


def _points(
    values: Any, times: Any, places: Any, std: float = 0.01
) -> PointObservations:
    return PointObservations(
        values=jnp.asarray(values),
        std=std,
        coords=jnp.asarray(places),
        times=jnp.asarray(times, float),
        valid=jnp.ones(len(values), dtype=bool),
        observable="ssh",
    )


class _Wind(eqx.Module):
    """A field that a wind along x moves, with the maps held on the edges.

    A call first gives the ring beside the edges back to the maps, as `SeaLevelQG` does
    with the vorticity there, and then takes its steps.
    """

    maps: jax.Array
    speed: float
    substeps: int = eqx.field(static=True)

    def step(self, state: jax.Array, dt: Any, *, t0: Any = 0.0) -> jax.Array:
        day = jnp.minimum(jnp.asarray(t0, float), len(self.maps) - 2.0)
        first = day.astype(int)
        here = self.maps[first] + (day - first) * (
            self.maps[first + 1] - self.maps[first]
        )
        ring = np.ones(NORTH.shape, dtype=bool)
        ring[2:-3, 2:-3] = False
        level = jnp.where(ring, here, state)
        for _ in range(self.substeps):
            slope = jnp.zeros_like(level)
            slope = slope.at[:, 1:-1].set((level[:, 2:] - level[:, :-2]) / 80.0)
            level = jnp.where(
                ring, here, level - dt / self.substeps * self.speed * slope
            )
        return level


def test_sines_are_orthonormal_and_vanish_on_the_edges() -> None:
    sines = box_sines(Y, X, shortest=200.0)
    nodes = sines.on_nodes()
    amplitudes = jax.vmap(
        lambda sine: _read_amplitudes(sines, nodes, sine.reshape(NORTH.shape))
    )(nodes.T)
    np.testing.assert_allclose(amplitudes, np.eye(len(sines.orders)), atol=1e-12)
    edge = jnp.array([[0.0, 300.0], [800.0, 300.0], [300.0, 0.0], [300.0, 1000.0]])
    np.testing.assert_allclose(sines.at(edge), 0.0, atol=1e-12)


def test_the_variances_give_the_covariance_far_from_the_edges() -> None:
    sines = box_sines(Y, X, shortest=90.0)
    kernel = kl.RBF(lengthscale=jnp.array([80.0, 80.0]), variance=0.04)
    places = np.column_stack([np.linspace(400.0, 480.0, 5), np.linspace(400, 600, 5)])
    phi = sines.at(jnp.asarray(places))
    found = phi @ (sines.variances(kernel) * phi[0])
    np.testing.assert_allclose(found, kernel(places[:1], places)[0], atol=1e-4)


@pytest.mark.parametrize(("shortest", "match"), [(80.0, "closer"), (5e3, "no sine")])
def test_a_box_refuses_waves_that_it_cannot_hold(shortest: float, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        box_sines(Y, X, shortest=shortest)


def test_edges_keep_their_values_and_forget_the_inside() -> None:
    sines = box_sines(Y, X, shortest=200.0)
    fading = np.exp((EAST - X[-2]) / 80.0)
    inside = np.zeros(EAST.shape)
    inside[4:-5, 4:-5] = 1.0
    found = _faded_edges(sines, jnp.asarray(np.stack([fading, fading + inside])), 80.0)
    np.testing.assert_allclose(found[0][5:-6], fading[5:-6], atol=0.02)
    np.testing.assert_allclose(found[1], found[0], atol=1e-12)


@pytest.mark.parametrize("given_back", [True, False])
def test_a_block_moves_the_sines_as_the_model_does(given_back: bool) -> None:
    sines = box_sines(Y, X, shortest=250.0)
    nodes = sines.on_nodes()
    maps = jnp.zeros((2, *NORTH.shape))
    fine, short = _Wind(maps, 40.0, 4), _Wind(maps, 40.0, 1)
    # a model on open water that gives nothing back leaves the sines whole
    water = None if given_back else _Still()
    clock = _Clock(0.25, 4, 4)
    ((block),) = _carried(
        _Flow(fine, short, water), nodes, sines, maps, lambda level: level, clock
    )

    moved = jax.vmap(
        lambda sine: _read_amplitudes(
            sines, nodes, fine.step(sine.reshape(NORTH.shape), 0.25)
        )
    )(nodes.T).T
    still = np.eye(len(block))
    if given_back:
        assert np.linalg.norm(block - moved) < 0.12 * np.linalg.norm(moved - still)
    else:
        worn = _read_ring(sines, nodes)
        difference = np.linalg.norm(block - worn - moved)
        assert difference < 0.12 * np.linalg.norm(moved - still)


class _Still(eqx.Module):
    def step(self, state: jax.Array, dt: Any, *, t0: Any = 0.0) -> jax.Array:
        return state


def _read_ring(sines: Any, nodes: jax.Array) -> jax.Array:
    """What each sine has beside the edges, on the sines."""
    ring = np.ones(NORTH.shape)
    ring[2:-3, 2:-3] = 0.0
    return jax.vmap(
        lambda sine: _read_amplitudes(sines, nodes, ring * sine.reshape(NORTH.shape))
    )(nodes.T).T


def _dense(
    carry: np.ndarray,
    shift: np.ndarray,
    variance: np.ndarray,
    rate: np.ndarray,
    points: list[tuple[np.ndarray, np.ndarray]],
    noise: float,
    blocks: int,
) -> np.ndarray:
    """The mean of the amplitudes, from the covariance of all the blocks at once."""
    size = len(variance)
    zero, one = np.zeros((size, size)), np.eye(size)
    keep = np.diag(np.exp(-rate))
    across = np.diag(rate * variance)
    rest = np.block(
        [[np.diag(variance), across], [across, 2.0 * np.diag(rate**2 * variance)]]
    )
    still = np.block([[keep, keep], [zero, keep]])
    added = rest - still @ rest @ still.T
    mean, cov = [np.zeros(2 * size)], {(0, 0): rest}
    for t in range(1, len(points)):
        flow = carry[(t - 1) // blocks]
        step = np.block([[keep @ flow, keep], [zero, keep]])
        moved = np.concatenate([keep @ shift[t - 1], np.zeros(size)])
        mean.append(step @ mean[-1] + moved)
        for s in range(t):
            cov[t, s] = step @ cov[t - 1, s]
            cov[s, t] = cov[t, s].T
        cov[t, t] = step @ cov[t - 1, t - 1] @ step.T + added
    level = np.hstack([one, zero])
    count = range(len(points))
    prior = np.block([[level @ cov[t, s] @ level.T for s in count] for t in count])
    first = np.concatenate([level @ each for each in mean])
    seen = np.zeros((sum(len(y) for _, y in points), first.size))
    row = 0
    for t, (at, y) in enumerate(points):
        seen[row : row + len(y), t * size : (t + 1) * size] = at
        row += len(y)
    inner = seen @ prior @ seen.T + noise**2 * np.eye(row)
    missed = np.concatenate([y for _, y in points]) - seen @ first
    found = first + prior @ seen.T @ np.linalg.solve(inner, missed)
    return found.reshape(len(points), size)


def test_the_smoother_is_the_dense_solve_of_the_whole_period() -> None:
    rng = np.random.default_rng(1)
    size, blocks, noise = 3, 4, 0.3
    carry = np.eye(size) + 0.3 * rng.normal(size=(2, size, size))
    shift = 0.1 * rng.normal(size=(2 * blocks, size))
    variance, rate = np.array([1.0, 0.5, 0.2]), np.array([0.05, 0.12, 0.25])
    # some blocks have no points, and every block has room for three
    points = [
        (rng.normal(size=(n, size)), rng.normal(size=n))
        for n in (2, 0, 1, 3, 0, 0, 2, 1, 1)
    ]

    def padded(rows: np.ndarray, fill: float = 0.0) -> np.ndarray:
        room = [(0, 3 - len(rows))] + [(0, 0)] * (rows.ndim - 1)
        return np.pad(rows, room, constant_values=fill)

    seen = _Seen(
        sines=jnp.asarray(np.stack([padded(at) for at, _ in points])),
        misfit=jnp.asarray(np.stack([padded(y) for _, y in points])),
        variance=jnp.asarray(
            np.stack([padded(np.full(len(y), noise**2), 1.0) for _, y in points])
        ),
    )
    found = _smoothed(
        *(jnp.asarray(each) for each in (carry, shift, variance, rate)), seen, blocks
    )
    expected = _dense(carry, shift, variance, rate, points, noise, blocks)
    np.testing.assert_allclose(found, expected, atol=1e-10)


def test_without_the_flow_it_is_an_optimal_interpolation() -> None:
    rng = np.random.default_rng(2)
    days, blocks = 3, 2
    # at the starts of blocks, where the smoother takes them
    times = rng.integers(0, blocks * days + 1, 25) / blocks
    places = rng.uniform([250.0, 300.0], [550.0, 700.0], (25, 2))
    values = 0.2 * np.sin(places[:, 0] / 90.0 + times) * np.cos(places[:, 1] / 120.0)
    # one that is not valid, one after the period and one outside the box do not count
    more = _points(
        [5.0, *values, 5.0, 5.0],
        [1.0, *times, days + 0.5, 1.0],
        [[np.nan, 400.0], *places, [400.0, 400.0], [810.0, 400.0]],
        std=0.02,
    )
    more = dataclasses.replace(more, valid=more.valid.at[0].set(False))
    in_place, lifetime = kl.RBF(lengthscale=jnp.array([90.0, 90.0]), variance=0.04), 3.0
    maps = flow_smoother(
        None,
        more,
        box_sines(Y, X, shortest=140.0),
        jnp.zeros((days + 1, *NORTH.shape)),
        [(in_place, lifetime)],
        dt=1.0 / blocks,
        blocks=blocks,
        fade=80.0,
    )
    kernel = in_place.select((1, 2)) * kl.Matern(
        nu=1.5, lengthscale=jnp.sqrt(3.0) * lifetime
    ).select((0,))
    cells = np.array([[400.0, 480.0], [420.0, 520.0], [300.0, 600.0]])
    # k_*S (K_SS + σ_ε² I)⁻¹ y, for the cells of every day
    points = np.column_stack([times, places])
    targets = np.column_stack(
        [np.repeat(np.arange(days + 1.0), len(cells)), np.tile(cells, (days + 1, 1))]
    )
    noisy = np.asarray(kernel(points, points)) + 0.02**2 * np.eye(len(points))
    expected = np.asarray(kernel(targets, points)) @ np.linalg.solve(noisy, values)
    expected = expected.reshape(days + 1, len(cells))
    np.testing.assert_allclose(maps.at(cells), expected, atol=2e-3)
    assert np.abs(expected).max() > 0.1
    # the nodes and the places between them hold the same maps
    np.testing.assert_allclose(
        maps.at(np.array([[Y[10], X[12]]]))[:, 0], maps.on_nodes()[:, 10, 12]
    )


def test_a_flow_that_carries_the_map_beats_one_that_does_not() -> None:
    speed, days, blocks = 40.0, 6, 4
    mean = 0.3 * NORTH / 800.0

    def eddy(day: Any, north: Any, east: Any) -> Any:
        return 0.3 * np.exp(
            -((north - 400.0) ** 2 + (east - 380.0 - speed * day) ** 2) / 120.0**2
        )

    rng = np.random.default_rng(3)
    times = rng.uniform(0.0, days, 25)
    places = rng.uniform([200.0, 250.0], [600.0, 750.0], (25, 2))
    seen = _points(eddy(times, *places.T), times, places)
    truth = np.stack([eddy(day, NORTH, EAST) for day in range(days + 1)])

    def error(model_around: Any) -> float:
        maps = flow_smoother(
            model_around,
            seen,
            box_sines(Y, X, shortest=200.0),
            jnp.zeros(truth.shape),
            [(kl.RBF(lengthscale=jnp.array([90.0, 90.0]), variance=0.02), 4.0)],
            dt=1.0 / blocks,
            blocks=blocks,
            substeps=2,
            fade=80.0,
            mean=jnp.asarray(mean),
        )
        return float(np.sqrt(np.mean((maps.on_nodes() - truth) ** 2)))

    carried = error(lambda maps, steps: _Wind(maps, speed, steps))
    assert carried < 0.5 * error(None)


def test_a_period_needs_two_maps_and_whole_numbers() -> None:
    sines = box_sines(Y, X, shortest=300.0)
    seen = _points([0.1], [0.0], [[400.0, 400.0]])
    scales = [(kl.RBF(lengthscale=jnp.array([90.0, 90.0])), 4.0)]
    maps = jnp.zeros((2, *NORTH.shape))
    with pytest.raises(ValueError, match="two maps"):
        flow_smoother(None, seen, sines, maps[:1], scales, dt=1.0, fade=80.0)
    with pytest.raises(ValueError, match="and a scale"):
        flow_smoother(None, seen, sines, maps, [], dt=1.0, fade=80.0)
    with pytest.raises(ValueError, match="repeats"):
        flow_smoother(None, seen, sines, maps, scales, dt=1.0, fade=80.0, repeats=-1)


def test_without_a_point_the_maps_are_the_edges() -> None:
    first = jnp.asarray(np.stack([EAST / 1e3] * 2))
    maps = flow_smoother(
        None,
        _points(np.zeros(0), np.zeros(0), np.zeros((0, 2))),
        box_sines(Y, X, shortest=300.0),
        first,
        [(kl.RBF(lengthscale=jnp.array([90.0, 90.0])), 4.0)],
        dt=1.0,
        blocks=1,
        fade=80.0,
    )
    np.testing.assert_allclose(maps.on_nodes(), maps.edges)
    np.testing.assert_allclose(maps.edges[:, 5, 0], first[:, 5, 0])
