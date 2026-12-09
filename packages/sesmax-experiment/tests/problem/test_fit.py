"""A fit watched as a run is: monitors, a record and checkpoints (sesmax#276).

The initial state of Lorenz-96 with F = 8 known, on the twin of
``tests/support/lorenz96_twin.py`` (400 observations of half the variables
over 20 steps of 0.05, with a background), by BFGS on the whitened control,
in float64: the problem of the issue's fit table, with the draws of seed 0.
"""

from __future__ import annotations

import dataclasses
import json
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optimistix as optx
import pytest
from lorenz96_twin import N_Y, WINDOW, twin
from pipekit_experiment import JSONLWriter

from sesmax_core.train import rollout
from sesmax_experiment._src.problem.fit import stepped_minimise
from sesmax_experiment._src.sim.record import HealthRecord
from sesmax_experiment.monitor import (
    BaseMonitor,
    ChunkInfo,
    CostMonitor,
    ExpectedCostMonitor,
    InnovationMonitor,
    MonitorVerdict,
)
from sesmax_experiment.problem import (
    FitCheckpointing,
    Gaussian,
    Iterate,
    Minimise,
    Observations,
    Problem,
    TimeWindow,
    estimate,
)
from sesmax_experiment.run import ChunkFrame, RunStopped, every_chunks
from sesmax_testing import L96State, Lorenz96


@pytest.fixture(autouse=True, scope="module")
def _float64():
    with jax.enable_x64(True):
        yield


SOLVER = optx.BFGS(rtol=1e-8, atol=1e-8)


@pytest.fixture(scope="module")
def problem():
    with jax.enable_x64(True):
        _, background, observations = twin()
        return Problem(
            model=Lorenz96.create(F=8.0),
            state=background,
            window=WINDOW,
            observations=observations,
            unknowns={"state": Gaussian(background, 1.0)},
        )


@pytest.fixture(scope="module")
def compiled(problem):
    with jax.enable_x64(True):
        return estimate(problem, method=Minimise(SOLVER, posterior=False))


class _StopAt(BaseMonitor):
    name = "stop_at"

    def __init__(self, at: int) -> None:
        self.at = at

    def on_chunk_end(self, model, state, info) -> MonitorVerdict:
        if state.index == self.at:
            return MonitorVerdict(
                terminate=True, reason="the time is up", resumable=True
            )
        return MonitorVerdict()


def _jsonl(path):
    """The writer of a run's ``metrics.jsonl``: flat lines, ``null`` for NaN."""
    return JSONLWriter(path, layout="flat", nonfinite="null", timestamp=False)


@pytest.mark.slow
class TestAFitAnIterationAtATime:
    def test_stepped_from_the_host_is_the_compiled_call(
        self, problem, compiled, tmp_path
    ):
        writer = _jsonl(tmp_path / "fit.jsonl")
        watched = Minimise(
            SOLVER,
            posterior=False,
            monitors=(CostMonitor(), ExpectedCostMonitor(problem.count)),
            record=writer,
        )
        result = estimate(problem, method=watched)
        writer.close()
        assert bool(result.converged)
        assert result.n_evaluations == compiled.n_evaluations
        np.testing.assert_array_equal(result.white, compiled.white)
        lines = [
            json.loads(line)
            for line in (tmp_path / "fit.jsonl").read_text().splitlines()
        ]
        assert [line["step"] for line in lines] == list(range(1, len(lines) + 1))
        assert len(lines) == compiled.n_evaluations
        last = lines[-1]
        np.testing.assert_allclose(last["cost"], compiled.cost_end, rtol=1e-12)
        np.testing.assert_allclose(
            last["expected_cost.ratio"], float(compiled.cost_end) / (0.5 * N_Y)
        )
        assert last["cost"] < lines[0]["cost"]

    def test_continued_with_the_minimisers_state_is_the_same_fit(
        self, problem, compiled, tmp_path
    ):
        half = compiled.n_evaluations // 2
        checkpointing = FitCheckpointing(every_chunks(half), tmp_path)
        first = Minimise(
            SOLVER, max_steps=half, posterior=False, checkpointing=checkpointing
        )
        stopped = estimate(problem, method=first)
        assert not bool(stopped.converged)
        start = checkpointing.latest(first.initial(problem))
        assert isinstance(start, Iterate)
        assert start.index == half
        result = estimate(
            problem, method=Minimise(SOLVER, posterior=False, start=start)
        )
        assert result.n_evaluations == compiled.n_evaluations
        np.testing.assert_array_equal(result.white, compiled.white)

    def test_continued_from_the_control_alone_is_another_fit(
        self, problem, compiled, tmp_path
    ):
        """The minimiser's memory is part of the state of a fit.

        With the draws of seed 0 the fresh BFGS converges, but in 327 more
        iterations instead of the 190 left, to a control 2.7e-8 away; the
        issue's prototype, with other draws, had not converged after 500.
        """
        half = compiled.n_evaluations // 2
        first = Minimise(SOLVER, max_steps=half, posterior=False, record=None)
        stopped = estimate(problem, method=first)
        fresh = first.initial(problem, white=stopped.white)
        result = estimate(
            problem,
            method=Minimise(SOLVER, max_steps=500, posterior=False, start=fresh),
        )
        assert result.n_evaluations != compiled.n_evaluations - half
        difference = float(jnp.max(jnp.abs(result.white - compiled.white)))
        assert difference > 0.0

    def test_a_monitor_stops_the_fit_and_a_good_state_resumes(self, problem, compiled):
        with pytest.raises(RunStopped, match="the time is up") as stopped:
            estimate(
                problem,
                method=Minimise(SOLVER, posterior=False, monitors=(_StopAt(5),)),
            )
        assert stopped.value.resumable
        start = stopped.value.frame.state
        assert start.index == 5
        result = estimate(
            problem, method=Minimise(SOLVER, posterior=False, start=start)
        )
        np.testing.assert_array_equal(result.white, compiled.white)

    def test_the_innovations_are_watched(self, problem, compiled):
        monitor = InnovationMonitor()
        keep = _Keep()
        estimate(
            problem,
            method=Minimise(SOLVER, posterior=False, monitors=(monitor,), record=keep),
        )
        chi2 = keep.lines[-1][1]["innovation.chi2"]
        expected = estimate(problem, method=Minimise(SOLVER)).diagnose()["chi2"]
        np.testing.assert_allclose(chi2, expected, rtol=1e-10)


class _Keep:
    def __init__(self) -> None:
        self.lines: list[tuple[int, dict]] = []

    def write(self, step, metrics) -> None:
        self.lines.append((step, dict(metrics)))

    def close(self) -> None: ...


def test_the_expected_cost_of_400_observations_is_200():
    assert ExpectedCostMonitor(400).expected == 200.0


@pytest.mark.parametrize(
    "monitor", [CostMonitor(), ExpectedCostMonitor(400)], ids=lambda m: m.name
)
def test_a_fit_monitor_refuses_a_traced_iterate(monitor):
    iterate = Iterate(
        index=1,
        white=jnp.zeros(2),
        solver_state=None,
        cost=jnp.asarray(1.0),
        gradient_norm=jnp.asarray(1.0),
        n_obs=4,
    )

    def watch(cost):
        return monitor.on_chunk_end(None, dataclasses.replace(iterate, cost=cost), None)

    with pytest.raises(TypeError, match=monitor.name):
        jax.jit(watch)(jnp.asarray(1.0))


def test_a_non_finite_cost_stops_the_fit():
    iterate = Iterate(
        index=1,
        white=jnp.zeros(2),
        solver_state=None,
        cost=jnp.asarray(jnp.nan),
        gradient_norm=jnp.asarray(1.0),
        n_obs=4,
    )
    verdict = CostMonitor().on_chunk_end(None, iterate, _info())
    assert verdict.terminate
    assert not verdict.resumable
    assert "not finite" in verdict.reason


def _info():
    return ChunkInfo(
        index=0, n_chunks=1, t0=0.0, t1=1.0, wall_seconds=0.0, is_snapshot=False
    )


def _read(path) -> list[dict]:
    """The one reader of a record, a line of JSON per chunk or iteration."""
    return [json.loads(line) for line in path.read_text().splitlines()]


@pytest.mark.slow
def test_a_run_and_an_estimate_write_the_same_record(tmp_path):
    """The gate of step E6, on a small problem: F of Lorenz-96 over 3 steps."""
    run_writer = _jsonl(tmp_path / "run.jsonl")
    record = HealthRecord(run_writer, t1=2.0)
    for index in range(2):
        info = ChunkInfo(
            index=index,
            n_chunks=2,
            t0=float(index),
            t1=float(index + 1),
            wall_seconds=0.1,
            is_snapshot=False,
        )
        record(ChunkFrame(state=None, info=info, metrics={"nonfinite.ok": 1.0}))
    run_writer.close()

    with jax.enable_x64(True):
        state = L96State(x=8.0 + jnp.sin(jnp.arange(8.0)))
        seen = rollout(Lorenz96.create(F=8.0), state, dt=0.05, n_steps=3).x[:, ::2]
        problem = Problem(
            model=Lorenz96.create(F=7.0),
            state=state,
            window=TimeWindow(dt=0.05, n_steps=3),
            observations=Observations(
                values=seen, std=0.5, operator=lambda s: s.x[::2]
            ),
            unknowns={"params.F": Gaussian(7.0, 1.0)},
        )
        fit_writer = _jsonl(tmp_path / "fit.jsonl")
        estimate(
            problem,
            method=Minimise(
                SOLVER, posterior=False, monitors=(CostMonitor(),), record=fit_writer
            ),
        )
        fit_writer.close()

    run, fit = _read(tmp_path / "run.jsonl"), _read(tmp_path / "fit.jsonl")
    shared = {"step", "t", "wall_seconds", "host_seconds", "eta_seconds"}
    assert shared <= set(run[0]) and shared <= set(fit[0])
    assert [line["step"] for line in fit] == list(range(1, len(fit) + 1))
    assert "cost.cost" in fit[-1] and "nonfinite.ok" in run[-1]


class _Toy(eqx.Module):
    """A duck-typed problem of three controls with a given cost."""

    fn: Any
    size: int = 3
    count: int = 3

    def cost(self, white):
        return self.fn(white)


class TestANonFiniteFit:
    def test_a_non_finite_control_stops_the_fit_as_failed(self):
        """The gradient of sqrt|w| at 0 is NaN, so gradient descent steps to NaN.

        ``optx.minimise`` stops with ``RESULTS.nonfinite`` after 3 steps here;
        before the check the stepped loop went on to ``max_steps``.
        """
        toy = _Toy(lambda w: jnp.sum((w - 1.0) ** 2) + jnp.sum(jnp.sqrt(jnp.abs(w))))
        solver = optx.GradientDescent(learning_rate=0.1, rtol=1e-8, atol=1e-8)
        iterate, converged = stepped_minimise(toy, solver, max_steps=50)
        assert not bool(converged)
        assert iterate.index < 5
        assert not bool(jnp.all(jnp.isfinite(iterate.white)))

    def test_a_non_finite_cost_at_the_start_takes_no_step(self):
        toy = _Toy(lambda w: jnp.sum(jnp.log(w - 1.0)))
        iterate, converged = stepped_minimise(toy, SOLVER, max_steps=50)
        assert not bool(converged)
        assert iterate.index == 0
