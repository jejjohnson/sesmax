"""The pull that interpolates the misfit of a pass."""

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import kernellib as kl
import numpy as np
import pytest

from sesmax_experiment.mapping import (
    CovariancePull,
    PassPulls,
    back_and_forth,
    optimal_interpolation,
    pass_pulls,
)
from sesmax_experiment.problem import PointObservations


AXES = (np.arange(6.0), 10.0 + 0.5 * np.arange(9.0))
NOISE = 0.2


@pytest.fixture(autouse=True)
def _float64() -> Any:
    with jax.enable_x64(True):
        yield


class _Still(eqx.Module):
    """A model whose map does not move."""

    def step(self, state: Any, dt: Any, *, t0: Any = 0.0, adjoint: Any = None) -> Any:
        return state

    def step_back(self, state: Any, dt: Any, *, t0: Any = 0.0) -> Any:
        return state


def _kernel(length: Any = 1.3) -> kl.AbstractKernel:
    return kl.RBF(lengthscale=length)


def _pass(count: int = 12, time: float = 1.0) -> PointObservations:
    """A line across the box, seen at one time."""
    along = np.linspace(0.02, 0.98, count)
    draw = np.random.default_rng(0)
    return PointObservations(
        values=jnp.asarray(draw.normal(0.0, 0.1, count)),
        std=np.sqrt(NOISE),
        coords=jnp.asarray(np.column_stack([5.0 * along, 10.5 + 3.0 * along])),
        times=jnp.full(count, time),
        valid=jnp.ones(count, dtype=bool),
        observable="ssh",
    )


def _at(pulls: PassPulls, step: int) -> tuple[Any, Any, Any]:
    return pulls.coords[step], pulls.values[step], pulls.held[step]


def test_one_pass_over_a_map_at_rest_is_an_optimal_interpolation() -> None:
    seen, times = _pass(), np.arange(3.0)
    model = CovariancePull(_Still(), AXES, _kernel(), NOISE)
    path = back_and_forth(
        model, jnp.zeros((6, 9)), pass_pulls(seen, times), dt=1.0, sweeps=1
    )
    nodes = np.stack(np.meshgrid(*AXES, indexing="ij"), axis=-1).reshape(-1, 2)
    in_space = _kernel().select((1, 2))
    expected = optimal_interpolation(seen, in_space, nodes, [1.0], reach=0.5)
    np.testing.assert_allclose(path[1].ravel(), expected[0], atol=1e-12)
    # the pass pulls once, at its own step
    np.testing.assert_array_equal(path[0], 0.0)
    np.testing.assert_array_equal(path[2], path[1])


def test_only_the_misfit_pulls() -> None:
    """A map that is a plane already holds the points of that plane."""
    y, x = np.meshgrid(*AXES, indexing="ij")
    seen = _pass()
    plane = 0.3 * seen.coords[:, 0] - 0.1 * seen.coords[:, 1]
    seen = eqx.tree_at(lambda s: s.values, seen, plane)
    model = CovariancePull(_Still(), AXES, _kernel(), NOISE)
    state = jnp.asarray(0.3 * y - 0.1 * x)
    pulled = model.nudged(state, *_at(pass_pulls(seen, [0.0, 1.0]), 1))
    np.testing.assert_allclose(pulled, state, atol=1e-12)


def test_empty_rows_change_neither_the_map_nor_its_gradient() -> None:
    coords, values, held = _at(pass_pulls(_pass(), [0.0, 1.0]), 1)
    start = jnp.asarray(np.random.default_rng(1).normal(0.0, 0.1, (6, 9)))
    weight = jnp.asarray(np.random.default_rng(2).normal(size=(6, 9)))

    @eqx.filter_jit
    @jax.value_and_grad
    def total(unknowns: Any, pull: Any) -> Any:
        length, noise, state = unknowns
        model = CovariancePull(_Still(), AXES, _kernel(length), noise)
        return jnp.sum(weight * model.nudged(state, *pull))

    def padded(empty: int) -> Any:
        # what an empty row holds is not read, on the grid or off it
        pull = (
            jnp.concatenate([coords, jnp.full((empty, 2), 3.0)]),
            jnp.concatenate([values, jnp.full(empty, 7.0)]),
            jnp.concatenate([held, jnp.zeros(empty, dtype=bool)]),
        )
        return total((1.3, NOISE, start), pull)

    value, slopes = padded(0)
    assert all(float(jnp.abs(slope).max()) > 0.0 for slope in slopes)
    for empty in (1, 50):
        other, others = padded(empty)
        assert float(other) == pytest.approx(float(value), rel=1e-12)
        for one, two in zip(slopes, others, strict=True):
            np.testing.assert_allclose(two, one, rtol=1e-9, atol=1e-13)


def test_a_point_off_the_grid_does_not_pull() -> None:
    seen, model = _pass(), CovariancePull(_Still(), AXES, _kernel(), NOISE)
    without = eqx.tree_at(lambda s: s.valid, seen, seen.valid.at[0].set(False))
    for place in ([5.0 + 1e-9, 12.0], [2.0, 14.1], [-3.0, 12.0]):
        moved = eqx.tree_at(lambda s: s.coords, seen, seen.coords.at[0].set(place))
        maps = [
            model.nudged(jnp.zeros((6, 9)), *_at(pass_pulls(each, [0.0, 1.0]), 1))
            for each in (moved, without)
        ]
        np.testing.assert_allclose(*maps, atol=1e-14)


def test_the_land_is_not_moved() -> None:
    pull = _at(pass_pulls(_pass(), [0.0, 1.0]), 1)
    sea = jnp.ones((6, 9), dtype=bool).at[2:4, 3:5].set(False)
    everywhere = CovariancePull(_Still(), AXES, _kernel(), NOISE)
    at_sea = CovariancePull(_Still(), AXES, _kernel(), NOISE, sea)
    whole, some = (m.nudged(jnp.zeros((6, 9)), *pull) for m in (everywhere, at_sea))
    assert float(jnp.abs(whole[~sea]).min()) > 0.0
    np.testing.assert_array_equal(some, jnp.where(sea, whole, 0.0))


def test_a_pass_at_the_first_step_is_met_on_the_way_back() -> None:
    pulls = pass_pulls(_pass(time=0.0), np.arange(3.0))
    model = CovariancePull(_Still(), AXES, _kernel(), NOISE)
    one, two = (
        back_and_forth(model, jnp.zeros((6, 9)), pulls, dt=1.0, sweeps=sweeps)
        for sweeps in (1, 2)
    )
    np.testing.assert_array_equal(one, 0.0)
    assert float(jnp.abs(two).max()) > 0.0


def test_points_go_to_the_nearest_step_of_the_window() -> None:
    seen = _pass(count=5)
    times = jnp.array([9.4, 9.6, 10.4, 12.6, 11.0])
    valid = jnp.array([True, True, True, True, False])
    seen = eqx.tree_at(lambda s: (s.times, s.valid), seen, (times, valid))
    pulls = pass_pulls(seen, [10.0, 11.0, 12.0])
    assert pulls.held.tolist() == [[True, True], [False, False], [False, False]]
    np.testing.assert_array_equal(pulls.values[0], seen.values[1:3])
    np.testing.assert_array_equal(pulls.coords[0], seen.coords[1:3])


def test_a_pull_refuses_what_it_cannot_read() -> None:
    with pytest.raises(ValueError, match="evenly spaced"):
        pass_pulls(_pass(), [0.0, 1.0, 3.0])
    with pytest.raises(ValueError, match="evenly spaced"):
        pass_pulls(_pass(), [0.0])
    model = CovariancePull(_Still(), AXES, _kernel(), NOISE)
    pull = _at(pass_pulls(_pass(), [0.0, 1.0]), 1)
    with pytest.raises(ValueError, match="one map of the shape"):
        model.nudged(jnp.zeros((9, 6)), *pull)
