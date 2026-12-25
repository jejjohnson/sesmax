"""The mean and the spread of back-and-forth nudging over perturbed runs."""

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sesmax_experiment.mapping import (
    GriddedPulls,
    back_and_forth,
    back_and_forth_ensemble,
)
from sesmax_experiment.problem import PointObservations


@pytest.fixture(autouse=True)
def _float64() -> Any:
    with jax.enable_x64(True):
        yield


class _Drift(eqx.Module):
    """x ← x + dt v forward, and back."""

    speed: float

    def step(self, state: Any, dt: Any, *, t0: Any = 0.0, adjoint: Any = None) -> Any:
        return state + dt * self.speed

    def step_back(self, state: Any, dt: Any, *, t0: Any = 0.0) -> Any:
        return state - dt * self.speed

    def nudged(self, state: Any, weight: Any, target: Any) -> Any:
        return state + target - weight * state


def _seen(std: float) -> PointObservations:
    """One value on each of three nodes, at the step 2."""
    return PointObservations(
        values=jnp.array([1.0, 2.0, 3.0]),
        std=std,
        coords=jnp.zeros((3, 1)),
        times=jnp.full(3, 2.0),
        valid=jnp.ones(3, dtype=bool),
        observable="ssh",
    )


def _pulls(seen: PointObservations) -> GriddedPulls:
    """Half of the misfit at the step 2 of 0 … 3."""
    at = 0.5 * (jnp.arange(4.0) == 2.0)[:, None]
    return GriddedPulls(weight=at * jnp.ones(3), target=at * seen.values)


def test_without_perturbations_the_spread_is_zero() -> None:
    model, start, settings = _Drift(0.3), jnp.ones(3), {"dt": 1.0, "sweeps": 2}
    found = back_and_forth_ensemble(
        model,
        jnp.stack([start] * 4),
        _seen(0.0),
        _pulls,
        key=jax.random.key(0),
        **settings,
    )
    np.testing.assert_array_equal(found.std, 0.0)
    alone = back_and_forth(model, start, _pulls(_seen(0.0)), **settings)
    np.testing.assert_allclose(found.mean, alone, rtol=1e-14)


def test_the_spread_adds_up_starts_noise_and_models() -> None:
    """One run forth that halves the misfit once, so the spread can be written out."""
    draw = np.random.default_rng(0)
    count, std = 400, 0.2
    starts, speeds = draw.normal(0.0, 0.1, (count, 3)), draw.normal(0.0, 0.05, count)
    found = back_and_forth_ensemble(
        [_Drift(speed) for speed in jnp.asarray(speeds)],
        jnp.asarray(starts),
        _seen(std),
        _pulls,
        dt=1.0,
        key=jax.random.key(0),
        sweeps=1,
    )
    before = starts + speeds[:, None]
    np.testing.assert_allclose(found.mean[1], before.mean(axis=0), atol=1e-14)
    np.testing.assert_allclose(found.std[1], before.std(axis=0, ddof=1), rtol=1e-12)
    # x = (start + 2 v + y + ε) / 2; a standard deviation from 400 draws is good to
    # 1/√800 = 3.5 %, so within four of those
    expected = 0.5 * np.sqrt(0.1**2 + (2 * 0.05) ** 2 + std**2)
    np.testing.assert_allclose(found.std[2], expected, rtol=0.14)


def test_an_ensemble_refuses_one_member_and_a_wrong_number_of_models() -> None:
    settings = {"dt": 1.0, "key": jax.random.key(0)}
    with pytest.raises(ValueError, match="two members"):
        back_and_forth_ensemble(
            _Drift(0.0), jnp.ones((1, 3)), _seen(0.1), _pulls, **settings
        )
    with pytest.raises(ValueError, match="3 models and 2 starts"):
        back_and_forth_ensemble(
            [_Drift(0.0)] * 3, jnp.ones((2, 3)), _seen(0.1), _pulls, **settings
        )


def test_a_member_may_be_the_mean_of_both_ways() -> None:
    model, start = _Drift(0.3), jnp.ones(3)
    settings = {"dt": 1.0, "sweeps": 2, "both_ways": True}
    starts, key = jnp.stack([start] * 2), jax.random.key(0)
    found = back_and_forth_ensemble(
        model, starts, _seen(0.0), _pulls, key=key, **settings
    )
    alone = back_and_forth(model, start, _pulls(_seen(0.0)), **settings)
    np.testing.assert_allclose(found.mean, alone, rtol=1e-14)
