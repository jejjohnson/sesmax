"""Stability as the share of an ensemble that survives: survival_fraction."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sesmax_experiment.monitor import NonFiniteMonitor
from sesmax_experiment.run import Timeline, run_chunks, survival_fraction
from sesmax_testing import L96State, LinearSW1DState, Lorenz96, gravity_wave_1d


@pytest.fixture(autouse=True)
def _float64():
    with jax.enable_x64(True):
        yield


B = 8


def _lorenz96() -> tuple[Lorenz96, L96State]:
    rng = np.random.default_rng(0)
    return Lorenz96.create(F=8.0), L96State(
        x=jnp.asarray(8.0 + rng.normal(size=(B, 40)))
    )


def _shallow_water() -> tuple[object, LinearSW1DState]:
    model, state = gravity_wave_1d(nx=100)
    scale = jnp.linspace(0.5, 1.5, B)[:, None]
    return model, LinearSW1DState(
        h=scale * state.h[None], u=scale * state.u[None], v=scale * state.v[None]
    )


def test_a_stable_dt_keeps_every_member() -> None:
    model, states = _lorenz96()
    result = survival_fraction(model, states, t1=2.0, dt=0.01, chunk=0.5)
    assert (result.n_survived, result.n_members) == (B, B)
    assert result.fraction == 1.0
    assert np.isnan(result.failure_time).all()
    assert result.resolution == 0.5
    assert str(result) == f"{B} of {B} members survived to t=2"


def test_a_far_too_large_dt_keeps_none() -> None:
    """Every member fails, which ends the run; the result still reports it."""
    model, states = _lorenz96()
    result = survival_fraction(model, states, t1=20.0, dt=1.0, chunk=5.0)
    assert (result.n_survived, result.n_members) == (0, B)
    assert not result.survived.any()
    assert set(result.failure_time.tolist()) <= {5.0, 10.0, 15.0, 20.0}


def test_a_member_seeded_with_a_nan_fails_alone() -> None:
    model, states = _lorenz96()
    states = L96State(x=states.x.at[3, 7].set(jnp.nan))
    result = survival_fraction(model, states, t1=1.0, dt=0.01, chunk=0.25)
    assert (result.n_survived, result.n_members) == (B - 1, B)
    expected = np.full(B, np.nan)
    # Not finite from the start: it fails at t0, not at the first check.
    expected[3] = 0.0
    np.testing.assert_array_equal(result.failure_time, expected)
    np.testing.assert_array_equal(result.survived, np.arange(B) != 3)


@pytest.mark.slow
@pytest.mark.parametrize(("dt", "survivors"), [(60.0, B), (6000.0, 0)])
def test_linear_shallow_water_at_a_stable_and_an_unstable_dt(
    dt: float, survivors: int
) -> None:
    """The gravity wave's CFL step is dx / c = 1e4 m / 31.3 m/s, about 320 s."""
    model, states = _shallow_water()
    result = survival_fraction(model, states, t1=6.0e5, dt=dt, chunk=1.2e5)
    assert (result.n_survived, result.n_members) == (survivors, B)


def test_a_custom_health_check_fails_a_member() -> None:
    model, states = _lorenz96()
    states = L96State(x=states.x.at[0].multiply(10.0))
    result = survival_fraction(
        model,
        states,
        t1=0.1,
        dt=0.01,
        chunk=0.05,
        is_healthy=lambda state: bool(np.max(np.abs(state.x)) < 50.0),
    )
    assert result.n_survived == B - 1
    # Already above the bound at t0.
    assert result.failure_time[0] == 0.0


def test_a_member_unhealthy_at_t0_fails_at_t0() -> None:
    model, states = _lorenz96()
    bound = 30.0
    x = states.x.at[0].set(2.0 * bound)
    result = survival_fraction(
        model,
        L96State(x=x),
        t0=1.0,
        t1=1.2,
        dt=0.01,
        chunk=0.1,
        is_healthy=lambda state: bool(np.max(np.abs(state.x)) < bound),
    )
    assert result.failure_time[0] == 1.0
    assert np.isnan(result.failure_time[1:]).all()


def test_the_run_records_when_each_member_failed() -> None:
    model, states = _lorenz96()
    states = L96State(x=states.x.at[5].multiply(1e200))
    timeline = Timeline.build(0.0, 0.3, chunk=0.1)
    run = run_chunks(
        model, states, timeline, dt=0.01, members=B, monitors=[NonFiniteMonitor()]
    )
    expected = [np.nan] * B
    expected[5] = 0.1
    np.testing.assert_array_equal(run.frame.failure_time, expected)
    single = run_chunks(model, L96State(x=states.x[0]), timeline, dt=0.01)
    assert single.frame.failure_time is None


@pytest.mark.parametrize(("t1", "dt"), [(1.0, 1.0), (100.0, 100.0), (1.0, 0.01)])
def test_the_model_sees_exactly_the_requested_dt(monkeypatch, t1, dt) -> None:
    from sesmax_experiment._src.run.stages import AdvanceChunk

    grids = []
    original = AdvanceChunk._settings

    def record(self, t0, t1_):
        settings = original(self, t0, t1_)
        grids.append(np.diff(np.asarray(settings["stepsize_controller"].ts)))
        return settings

    monkeypatch.setattr(AdvanceChunk, "_settings", record)
    model, states = _lorenz96()
    survival_fraction(model, states, t1=t1, dt=dt)
    steps = np.concatenate(grids)
    np.testing.assert_allclose(steps, dt)
    assert len(steps) == round(t1 / dt)


def test_a_chunk_that_is_not_whole_steps_or_a_dt_beyond_the_run_is_refused() -> None:
    model, states = _lorenz96()
    with pytest.raises(ValueError, match="whole number of steps"):
        survival_fraction(model, states, t1=1.0, dt=0.1, chunk=0.25)
    with pytest.raises(ValueError, match="at most the run"):
        survival_fraction(model, states, t1=1.0, dt=2.0)
