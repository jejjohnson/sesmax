"""A window over given save times, apart from the solver step (sesmax#322)."""

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jaxtyping import Array

from sesmax_experiment.problem import Observations, Problem, TimeWindow
from sesmax_testing import L96State, Lorenz96


MODEL = Lorenz96.create(F=8.0)
STATE = L96State(x=8.0 + jnp.sin(jnp.arange(12.0)))


class Clock(eqx.Module):
    """``dx/dt = t``: one exact midpoint step, so ``x(t) = t² / 2`` from 0."""

    def step(self, state: Array, dt: float, *, t0: float = 0.0, **kw) -> Array:
        return state + dt * (t0 + dt / 2)


class TestValidation:
    def test_needs_steps_or_times(self):
        with pytest.raises(ValueError, match="n_steps or ts"):
            TimeWindow(dt=0.1)
        with pytest.raises(ValueError, match="n_steps or ts"):
            TimeWindow(dt=0.1, n_steps=3, ts=(0.1, 0.2, 0.3))

    @pytest.mark.parametrize("ts", [(0.2, 0.1), (0.0, 0.1), ()])
    def test_times_increase_after_t0(self, ts):
        with pytest.raises(ValueError, match="increasing and after t0"):
            TimeWindow(dt=0.1, ts=ts)

    @pytest.mark.parametrize(("dt", "ts"), [(0.1, (1e-8, 0.2)), (1.0, (5e-7, 2.0))])
    def test_the_first_time_is_a_step_after_t0(self, dt, ts):
        """A time that rounds to step 0 would read the state at t0 as saved."""
        with pytest.raises(ValueError, match="more than ON_GRID steps after t0"):
            TimeWindow(dt=dt, ts=ts)

    def test_times_from_an_array(self):
        window = TimeWindow(dt=0.1, ts=jnp.array([0.25, 0.5]))
        assert window.ts == (0.25, 0.5)
        assert window.size == 2
        assert jnp.allclose(window.times, jnp.array([0.25, 0.5]))
        steps = TimeWindow(dt=0.5, n_steps=3, t0=1.0).times
        assert jnp.allclose(steps, jnp.array([1.5, 2.0, 2.5]))


class TestSolverSteps:
    def test_steps_stop_at_each_save_time(self):
        """Steps of dt, a short one to each time off the grid, then the grid again."""
        ends, saved = TimeWindow(dt=0.1, ts=(0.25, 0.3, 0.55))._grid()
        expected = jnp.array([0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.55])
        assert jnp.allclose(jnp.asarray(ends), expected)
        assert saved == [2, 3, 6]

    def test_the_time_is_carried(self):
        """With dx/dt = t, the state at each save time is t² / 2."""
        ts = (0.25, 0.3, 0.55, 1.0)
        got = TimeWindow(dt=0.1, ts=ts).run(Clock(), jnp.asarray(0.0))
        assert jnp.allclose(got, jnp.asarray(ts) ** 2 / 2, rtol=1e-6)


@pytest.mark.slow
class TestTrajectory:
    def test_on_the_step_grid_it_is_the_step_window_to_the_bit(self):
        window = TimeWindow(dt=0.05, n_steps=8, t0=0.5)
        every = window.run(MODEL, STATE)
        picked = TimeWindow(dt=0.05, t0=0.5, ts=0.5 + 0.05 * jnp.array([2, 3, 7, 8]))
        got = picked.run(MODEL, STATE)
        assert jnp.array_equal(got.x, every.x[jnp.array([1, 2, 6, 7])])
        all_steps = TimeWindow(dt=0.05, t0=0.5, ts=window.times).run(MODEL, STATE)
        assert jnp.array_equal(all_steps.x, every.x)

    @pytest.mark.parametrize(("dt", "atol"), [(0.03, 1e-3), (0.007, 1e-6)])
    def test_off_the_grid_the_states_are_at_the_times(self, dt, atol):
        """Off the grid, the states match a run whose grid holds the times.

        The reference steps 0.01, on whose grid the times lie; Tsit5 with
        steps of 0.03 and 0.007 is off by 2.4e-4 and 4.1e-7 (measured, float64).
        """
        ts = (0.13, 0.2, 0.37)
        with jax.enable_x64(True):
            state = L96State(x=8.0 + jnp.sin(jnp.arange(12.0)))
            reference = TimeWindow(dt=0.01, ts=ts).run(MODEL, state)
            got = TimeWindow(dt=dt, ts=ts).run(MODEL, state)
            assert got.x.shape == (3, 12)
            assert jnp.allclose(got.x, reference.x, rtol=0.0, atol=atol)

    def test_a_problem_saves_at_the_times(self):
        window = TimeWindow(dt=0.05, ts=(0.13, 0.2, 0.37))
        seen = window.run(MODEL, STATE).x[:, ::2]
        problem = Problem(
            model=MODEL,
            state=STATE,
            window=window,
            observations=Observations(
                values=seen, std=0.5, operator=lambda s: s.x[::2]
            ),
            unknowns={},
        )
        assert problem.misfit(jnp.zeros(0)).shape == (18,)
        assert jnp.allclose(problem.misfit(jnp.zeros(0)), 0.0)


class _Ahead(eqx.Module):
    """x ← x + dt a(t), whose rate a is known before the run."""

    rates: Any = None
    starts: Any = None

    def sampled_at(self, times: Any) -> _Ahead:
        return _Ahead(rates=2.0 * times, starts=times)

    def step(self, state: Any, dt: Any, *, t0: Any = 0.0, adjoint: Any = None) -> Any:
        return state + dt * jnp.interp(t0, self.starts, self.rates)


@pytest.mark.parametrize(
    ("window", "starts"),
    [
        ({"dt": 1.0, "n_steps": 3}, [0.0, 1.0, 2.0]),
        ({"dt": 1.0, "ts": [1.0, 1.5]}, [0.0, 1.0]),
    ],
)
def test_a_model_is_sampled_at_the_starts_of_the_steps(window, starts) -> None:
    window = TimeWindow(**window)
    steps = np.diff([*starts, float(window.times[-1])])
    path = window.run(_Ahead(), jnp.zeros(()))
    expected = np.cumsum(steps * 2.0 * np.asarray(starts))
    np.testing.assert_allclose(path, expected, rtol=1e-6)
