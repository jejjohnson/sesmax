"""A fit that ends when observations held out of it get worse (sesmax#509).

A regression on 30 Fourier modes from 40 noisy points, with 200 more held out: linear,
so the converged fit is the posterior mean of its prior, and wrong by what the prior is.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax
import optimistix as optx
import pytest

from sesmax_experiment.monitor import BaseMonitor, HeldOutMonitor
from sesmax_experiment.problem import (
    EstimateResult,
    Gaussian,
    Minimise,
    Observations,
    Problem,
    TimeWindow,
    estimate,
    twin,
)


MODES, NOISE = 30, 0.3
SOLVER = optx.OptaxMinimiser(optax.lbfgs(), rtol=1e-6, atol=1e-6)


@pytest.fixture(autouse=True)
def _float64() -> Any:
    with jax.enable_x64(True):
        yield


def _regression(wide: bool) -> tuple[Problem, Observations, np.ndarray]:
    """The problem, what is held out of it, and the true amplitudes."""
    draw = np.random.default_rng(0)
    places, waves = draw.uniform(size=240), np.arange(1, MODES // 2 + 1)
    phases = 2.0 * np.pi * np.multiply.outer(places, waves)
    modes = np.concatenate([np.cos(phases), np.sin(phases)], axis=1)
    std = np.tile(1.0 / waves**2, 2)
    truth = std * draw.normal(size=MODES)
    values = modes @ truth + NOISE * draw.normal(size=places.size)

    def seen(rows: slice) -> Observations:
        reading = jnp.asarray(modes[rows])
        return Observations(
            values=jnp.asarray(values[rows])[None],
            std=NOISE,
            operator=lambda state: reading @ state,
        )

    prior = jnp.full(MODES, 10.0) if wide else jnp.asarray(std)
    problem = Problem(
        model=None,
        state=jnp.zeros(MODES),
        window=TimeWindow.at(),
        observations=seen(slice(0, 40)),
        unknowns={"state": Gaussian(jnp.zeros(MODES), prior)},
    )
    return problem, seen(slice(40, 240)), truth


def _error(result: EstimateResult, truth: np.ndarray) -> float:
    return float(np.sqrt(np.mean((result.estimate["state"] - truth) ** 2)))


def _watched(problem: Problem, *monitors: Any, **settings: Any) -> EstimateResult:
    method = Minimise(SOLVER, posterior=False, monitors=monitors, **settings)
    return estimate(problem, method=method)


class _Keep(BaseMonitor):
    name = "keep"

    def __init__(self) -> None:
        self.white: list[Any] = []

    def on_chunk_end(self, model: Any, state: Any, info: Any) -> Any:
        self.white.append(state.white)
        return super().on_chunk_end(model, state, info)


def test_a_prior_that_is_too_wide_is_stopped_near_the_truth() -> None:
    problem, held_out, truth = _regression(wide=True)
    monitor, keep = HeldOutMonitor(held_out), _Keep()
    stopped = _watched(problem, monitor, keep)
    converged = _watched(problem)
    assert bool(converged.converged) and not bool(stopped.converged)
    assert stopped.n_evaluations < 0.5 * converged.n_evaluations
    # 0.11 against 0.34
    assert _error(stopped, truth) < 0.5 * _error(converged, truth)

    # the estimate is the iterate with the smallest misfit held out, not the last
    unseen = dataclasses.replace(problem, observations=held_out)
    curve = [float(jnp.mean(unseen.misfit(white) ** 2)) for white in keep.white]
    best = int(np.argmin(curve))
    assert best < len(curve) - 1 == stopped.n_evaluations - 1
    np.testing.assert_array_equal(stopped.white, keep.white[best])
    assert monitor.best.index == best + 1


def test_with_the_true_prior_the_fit_runs_to_its_end() -> None:
    problem, held_out, truth = _regression(wide=False)
    watched, alone = _watched(problem, HeldOutMonitor(held_out)), _watched(problem)
    assert bool(alone.converged)
    assert watched.n_evaluations == alone.n_evaluations
    assert _error(watched, truth) < 1.1 * _error(alone, truth)


def test_the_best_iterate_comes_back_when_the_steps_run_out() -> None:
    problem, held_out, _ = _regression(wide=True)
    monitor = HeldOutMonitor(held_out, patience=100)
    result = _watched(problem, monitor, max_steps=8)
    assert result.n_evaluations == 8 and not bool(result.converged)
    assert monitor.best.index < 8
    np.testing.assert_array_equal(result.white, monitor.best.white)
    # from the best one a new fit gets worse, and its start is what comes back
    again = _watched(
        problem, HeldOutMonitor(held_out), start=dataclasses.replace(monitor.best)
    )
    np.testing.assert_array_equal(again.white, monitor.best.white)


def test_only_the_minimum_counts_as_converged() -> None:
    problem, held_out, _ = _regression(wide=True)
    monitor = HeldOutMonitor(held_out, patience=1000)
    result, alone = _watched(problem, monitor), _watched(problem, _Keep())
    # the minimiser ran to its end, and what comes back is a much earlier iterate
    assert result.n_evaluations == alone.n_evaluations and bool(alone.converged)
    assert monitor.best.index < alone.n_evaluations and not bool(result.converged)


def test_a_twin_leaves_one_set_out() -> None:
    problem, held_out, truth = _regression(wide=True)
    both = dataclasses.replace(problem, observations=(problem.observations, held_out))
    monitors = []

    def method(unseen: Observations) -> Minimise:
        monitors.append(HeldOutMonitor(unseen))
        return Minimise(SOLVER, posterior=False, monitors=tuple(monitors))

    settings = {"key": jax.random.key(0), "start": jnp.asarray(truth)}
    report = twin(None, both, method=method, leave_out=1, **settings)
    assert report.observations.values.shape == (1, 40)
    assert report.held_out.values.shape == (1, 200)
    # drawn again from the truth, with a noise of its own
    exact = held_out.operator(jnp.asarray(truth))
    left = np.asarray(report.held_out.values[0] - exact)
    assert np.std(left) == pytest.approx(NOISE, rel=0.2)  # 4 standard errors
    assert monitors[0].held_out is report.held_out
    assert not bool(report.result.converged)
    with pytest.raises(ValueError, match="as a function"):
        twin(None, both, method=Minimise(SOLVER), leave_out=1, **settings)
    with pytest.raises(ValueError, match="gave a Minimise"):
        twin(None, both, method=lambda _: Minimise(SOLVER), **settings)
    for wrong in (2, -1):
        with pytest.raises(ValueError, match="leave_out"):
            twin(None, both, method=method, leave_out=wrong, **settings)
    with pytest.raises(ValueError, match="leave another"):
        twin(None, problem, method=method, leave_out=0, **settings)


def test_a_monitor_refuses_what_it_cannot_judge() -> None:
    problem, held_out, _ = _regression(wide=False)
    with pytest.raises(ValueError, match="patience must be positive"):
        HeldOutMonitor(held_out, patience=0)
    nothing = dataclasses.replace(held_out, mask=jnp.zeros((1, 200), dtype=bool))
    with pytest.raises(ValueError, match="no value held out"):
        _watched(problem, HeldOutMonitor(nothing))
    with pytest.raises(ValueError, match="one monitor that keeps"):
        _watched(
            problem, HeldOutMonitor(held_out), HeldOutMonitor(held_out), max_steps=1
        )
