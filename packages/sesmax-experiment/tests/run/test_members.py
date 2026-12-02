"""An ensemble as one run: members= and mesh= of run_chunks."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import textwrap
from typing import Any

import diffrax as dfx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import AxisType

from sesmax_experiment.monitor import (
    BaseMonitor,
    MonitorVerdict,
    NonFiniteMonitor,
    SignalMonitor,
    WatchdogMonitor,
)
from sesmax_experiment.run import RunStopped, Timeline, run_chunks
from sesmax_testing import L96State, Lorenz96


@pytest.fixture(autouse=True)
def _float64():
    with jax.enable_x64(True):
        yield


B = 64
TIMELINE = Timeline.build(0.0, 0.5, chunk=0.1)  # 5 chunks of 10 steps


def _ensemble() -> tuple[Lorenz96, L96State]:
    rng = np.random.default_rng(0)
    return Lorenz96.create(F=8.0), L96State(
        x=jnp.asarray(8.0 + rng.normal(size=(B, 40)))
    )


@pytest.mark.slow
def test_a_member_is_its_own_run() -> None:
    model, states = _ensemble()
    run = run_chunks(model, states, TIMELINE, dt=0.01, members=B)
    assert run.state.x.shape == (B, 40)
    assert run.frame.info.stats["num_steps"] == 10
    for index in (0, 17, B - 1):
        alone = run_chunks(model, L96State(x=states.x[index]), TIMELINE, dt=0.01)
        np.testing.assert_array_equal(run.state.x[index], alone.state.x)


@pytest.mark.slow
def test_a_member_that_blows_up_does_not_stop_the_others() -> None:
    model, states = _ensemble()
    states = L96State(x=states.x.at[5].multiply(1e200))
    run = run_chunks(
        model, states, TIMELINE, dt=0.01, members=B, monitors=[NonFiniteMonitor()]
    )
    assert run.frame.metrics["members.survival"] == (B - 1) / B
    # It failed in the first chunk, so it is held at its initial state.
    np.testing.assert_array_equal(run.state.x[5], states.x[5])
    alone = run_chunks(model, L96State(x=states.x[6]), TIMELINE, dt=0.01)
    np.testing.assert_array_equal(run.state.x[6], alone.state.x)


@pytest.mark.slow
def test_a_member_whose_adaptive_solve_fails_does_not_stop_the_others() -> None:
    """Its controller rejects steps until max_steps; the others finish."""
    model, states = _ensemble()
    states = L96State(x=states.x[:4].at[1].multiply(1e200))
    adaptive = {
        "solver": dfx.Tsit5(),
        "stepsize_controller": dfx.PIDController(rtol=1e-6, atol=1e-9),
        "max_steps": 256,
    }
    run = run_chunks(model, states, TIMELINE, dt=0.01, members=4, **adaptive)
    assert run.frame.metrics["members.survival"] == 3 / 4
    np.testing.assert_array_equal(run.state.x[1], states.x[1])
    alone = run_chunks(model, L96State(x=states.x[2]), TIMELINE, dt=0.01, **adaptive)
    np.testing.assert_allclose(run.state.x[2], alone.state.x, rtol=1e-12)


class _SettlesAt(BaseMonitor):
    """Asks for a complete stop once, in the chunk its member's x[0] names."""

    name = "settles"

    def on_run_start(self, model: Any, state0: Any, *, spec: Any) -> None:
        self._at = int(state0.x[0])

    def on_chunk_end(self, model: Any, state: Any, info: Any) -> MonitorVerdict:
        due = info.index == self._at
        return MonitorVerdict(
            terminate=due, reason="settled" if due else None, complete=True
        )


def test_members_that_settle_in_different_chunks_stop_the_run() -> None:
    model = Lorenz96.create(F=8.0)
    x = jnp.zeros((3, 40)).at[:, 0].set(jnp.arange(3.0))
    with pytest.raises(RunStopped, match="every member asks to stop") as caught:
        run_chunks(
            model, L96State(x=x), TIMELINE, dt=0.01, members=3, monitors=[_SettlesAt()]
        )
    assert caught.value.complete and caught.value.frame.info.index == 2


class _BadStart(BaseMonitor):
    name = "bad_start"

    def on_run_start(self, model: Any, state0: Any, *, spec: Any) -> None:
        raise ValueError("bad monitor")


def test_a_member_s_monitor_whose_start_raises_ends_the_whole_run_s() -> None:
    model, states = _ensemble()
    before = (signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGINT))
    with pytest.raises(ValueError, match="bad monitor"):
        run_chunks(
            model,
            states,
            TIMELINE,
            dt=0.01,
            members=B,
            monitors=[SignalMonitor(), _BadStart()],
        )
    after = (signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGINT))
    assert after == before


@pytest.mark.slow
def test_the_run_stops_when_every_member_has_failed() -> None:
    model, states = _ensemble()
    states = L96State(x=states.x * 1e200)
    with pytest.raises(RunStopped, match="every member failed") as caught:
        run_chunks(
            model, states, TIMELINE, dt=0.01, members=B, monitors=[NonFiniteMonitor()]
        )
    assert not caught.value.resumable
    assert caught.value.frame.metrics["members.survival"] == 0.0


@pytest.mark.slow
def test_a_monitor_of_the_whole_run_is_asked_once() -> None:
    model, states = _ensemble()
    with pytest.raises(RunStopped, match="watchdog") as caught:
        run_chunks(
            model,
            states,
            TIMELINE,
            dt=0.01,
            members=B,
            monitors=[WatchdogMonitor(max_wall_s=0.0)],
        )
    assert caught.value.resumable and caught.value.frame.info.index == 0


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"members": 8}, "leading axis of 8 members"),
        ({"members": 0}, "must be positive"),
        ({"mesh": "any"}, "give members="),
    ],
)
def test_what_is_refused(kwargs: dict, match: str) -> None:
    model, states = _ensemble()
    with pytest.raises(ValueError, match=match):
        run_chunks(model, states, TIMELINE, dt=0.01, **kwargs)


def test_an_explicit_mesh_is_refused() -> None:
    model, states = _ensemble()
    mesh = jax.make_mesh((1,), ("d",), axis_types=(AxisType.Explicit,))
    with pytest.raises(ValueError, match=r"AxisType\.Auto"):
        run_chunks(model, states, TIMELINE, dt=0.01, members=B, mesh=mesh)


@pytest.mark.slow
def test_members_on_four_devices_are_those_of_one() -> None:
    """Four devices forced on one CPU: the numbers, not the speed."""
    code = """
    import jax, jax.numpy as jnp, numpy as np
    from jax.sharding import AxisType
    jax.config.update("jax_enable_x64", True)
    from sesmax_experiment.run import Timeline, run_chunks
    from sesmax_testing import L96State, Lorenz96

    assert jax.device_count() == 4
    model = Lorenz96.create(F=8.0)
    rng = np.random.default_rng(0)
    states = L96State(x=jnp.asarray(8.0 + rng.normal(size=(64, 40))))
    timeline = Timeline.build(0.0, 0.5, chunk=0.5)
    mesh = jax.make_mesh((4,), ("d",), axis_types=(AxisType.Auto,))
    split = run_chunks(model, states, timeline, dt=0.01, members=64, mesh=mesh)
    one = run_chunks(model, states, timeline, dt=0.01, members=64)
    sharding = split.state.x.sharding
    assert len(sharding.device_set) == 4, sharding
    assert not sharding.is_fully_replicated, sharding
    assert {s.data.shape for s in split.state.x.addressable_shards} == {(16, 40)}
    np.testing.assert_array_equal(split.state.x, one.state.x)
    print("ok")
    """
    env = {"XLA_FLAGS": "--xla_force_host_platform_device_count=4"}
    process = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        env=os.environ | env,
        capture_output=True,
        text=True,
    )
    assert process.returncode == 0, process.stderr
    assert process.stdout.strip() == "ok"


class _Steps(BaseMonitor):
    """Records the step counts each chunk reports, once for the whole run."""

    name = "steps"
    per_member = False

    def __init__(self) -> None:
        self.seen: list[tuple[int, int]] = []

    def on_chunk_end(self, model: Any, state: Any, info: Any) -> MonitorVerdict:
        self.seen.append((info.stats["num_steps"], info.stats["num_rejected_steps"]))
        return MonitorVerdict()


@pytest.mark.slow
def test_a_held_member_s_steps_are_not_counted() -> None:
    """The counts of a run with a failed member are those of the run without it."""
    model, states = _ensemble()
    states = L96State(x=states.x[:4].at[1].multiply(1e200))
    adaptive = {
        "solver": dfx.Tsit5(),
        "stepsize_controller": dfx.PIDController(rtol=1e-6, atol=1e-9),
        "max_steps": 256,
    }
    with_failed, without = _Steps(), _Steps()
    run = run_chunks(
        model,
        states,
        TIMELINE,
        dt=0.01,
        members=4,
        monitors=[with_failed],
        **adaptive,
    )
    kept = L96State(x=states.x[jnp.array([0, 2, 3])])
    alone = run_chunks(
        model, kept, TIMELINE, dt=0.01, members=3, monitors=[without], **adaptive
    )
    assert run.frame.metrics["members.survival"] == 3 / 4
    assert with_failed.seen == without.seen
    assert run.frame.info.stats["num_steps"] == alone.frame.info.stats["num_steps"]
    assert run.frame.info.stats["result_successful"]
