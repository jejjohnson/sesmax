"""One problem and several methods: LeastSquares, Ensemble, Variational (sesmax#272).

The Lorenz-96 twin of ``test_problem.py`` (``tests/support/lorenz96_twin.py``):
the joint problem of the state and F, with truth F = 8 and prior
F ~ N(7, 1), solved by BFGS, by Levenberg-Marquardt, by argminax's
Gauss-Newton with an inner CG and by filterax's ensemble Kalman inversion; and
the state alone with F = 8, solved by BFGS and by vardax's 4D-Var.
"""

from __future__ import annotations

import dataclasses

import diffrax as dfx
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import optimistix as optx
import pytest
from argminax.solve import GaussNewtonCG
from lorenz96_twin import N_Y, WINDOW, twin

from sesmax_experiment.problem import (
    Ensemble,
    Gaussian,
    LeastSquares,
    Minimise,
    Observations,
    Problem,
    Variational,
    Window,
    estimate,
)
from sesmax_testing import Lorenz96


fx = pytest.importorskip("filterax")
vdx = pytest.importorskip("vardax")


@pytest.fixture(autouse=True, scope="module")
def _float64():
    with jax.enable_x64(True):
        yield


BFGS = optx.BFGS(rtol=1e-8, atol=1e-8)


@pytest.fixture(scope="module")
def joint():
    """The truth, and the joint problem of the state and F."""
    with jax.enable_x64(True):
        truth, background, observations = twin()
        problem = Problem(
            model=Lorenz96.create(F=7.0),
            state=background,
            window=WINDOW,
            observations=observations,
            unknowns={
                "state": Gaussian(background, 1.0),
                "params.F": Gaussian(7.0, 1.0),
            },
        )
        return truth, problem


@pytest.fixture(scope="module")
def results(joint):
    """The three methods on the one joint problem, and BFGS as the reference."""
    _, problem = joint
    forward = dataclasses.replace(problem, adjoint=dfx.DirectAdjoint())
    with jax.enable_x64(True):
        return {
            "bfgs": estimate(problem, method=Minimise(BFGS)),
            "lm": estimate(
                forward,
                method=LeastSquares(optx.LevenbergMarquardt(rtol=1e-8, atol=1e-8)),
            ),
            "gauss_newton_cg": estimate(
                forward, method=LeastSquares(GaussNewtonCG(rtol=1e-8, atol=1e-8))
            ),
            "eki": estimate(problem, method=Ensemble(fx.EKI, n_members=50)),
        }


def _rms(a, b) -> float:
    return float(jnp.sqrt(jnp.mean((a - b) ** 2)))


@pytest.mark.slow
class TestOneProblemThreeMethods:
    """The gate of step E3: one problem, three methods, a documented difference."""

    @pytest.mark.parametrize("name", ["lm", "gauss_newton_cg"])
    def test_least_squares_reaches_the_minimum_of_bfgs(self, results, name):
        reference, result = results["bfgs"], results[name]
        assert bool(result.converged)
        # Both stop at rtol = atol = 1e-8 on the iterate; the minimum of J is
        # flat to second order, so the costs agree far closer than the controls.
        np.testing.assert_allclose(result.cost_end, reference.cost_end, rtol=1e-8)
        np.testing.assert_allclose(result.white, reference.white, atol=1e-5)
        assert result.n_evaluations < reference.n_evaluations
        np.testing.assert_allclose(result.dof_signal, reference.dof_signal, rtol=1e-6)

    def test_the_ensemble_has_f_within_its_spread_of_the_truth(self, joint, results):
        _, problem = joint
        result = results["eki"]
        assert result.covariance is None
        assert result.members.shape == (50, problem.size)
        f = jnp.array([problem.decode(w)["params.F"] for w in result.members])
        spread = float(jnp.std(f, ddof=1))
        assert abs(float(result.estimate["params.F"]) - 8.0) < 3 * spread

    def test_the_answers_differ_as_documented(self, joint, results):
        """The account of ``docs/api/experiment_problem.md``.

        The three gradient methods find one minimum of J (cost 200.0 here,
        against 0.5 N_y = 200). The ensemble inversion has no gradient: its 50
        members stay in their own span, the scheduler had not reached its
        pseudo-time of 1 after its 50 iterations, and it ends far above that
        minimum (2168 here) with a state barely closer to the truth than the
        background (RMS 0.88 against 0.93), though F is within its spread.
        """
        truth, problem = joint
        gradient = ("bfgs", "lm", "gauss_newton_cg")
        for name in gradient:
            result = results[name]
            assert abs(float(result.cost_end) - 0.5 * N_Y) < 3 * np.sqrt(0.5 * N_Y)
            assert _rms(result.estimate["state"].x, truth.x) < 0.35
        eki = results["eki"]
        assert float(eki.cost_end) > 5 * float(results["bfgs"].cost_end)
        assert float(eki.cost_end) < float(eki.cost_start)
        assert eki.n_evaluations == 50
        prior = _rms(problem.state.x, truth.x)
        assert _rms(eki.estimate["state"].x, truth.x) < prior
        for result in results.values():
            np.testing.assert_allclose(result.expected_cost, 0.5 * N_Y)


@pytest.fixture(scope="module")
def state_only(joint):
    truth, problem = joint
    background = problem.state
    return truth, dataclasses.replace(
        problem,
        model=Lorenz96.create(F=8.0),
        unknowns={"state": Gaussian(background, 1.0)},
    )


@pytest.mark.slow
class TestVariational:
    def test_strong_four_d_var_is_the_minimum_of_bfgs(self, state_only):
        _, problem = state_only
        with jax.enable_x64(True):
            reference = estimate(problem, method=Minimise(BFGS))
            result = estimate(
                problem,
                method=Variational(
                    vdx.StrongFourDVar, {"minimiser": BFGS, "max_steps": 10_000}
                ),
            )
        np.testing.assert_allclose(result.cost_end, reference.cost_end, rtol=1e-8)
        np.testing.assert_allclose(result.white, reference.white, atol=1e-6)

    def test_weak_four_d_var_with_a_small_model_error(self, state_only):
        truth, problem = state_only
        with jax.enable_x64(True):
            reference = estimate(problem, method=Minimise(BFGS))
            model_error = lx.DiagonalLinearOperator(jnp.full(40, 1e-3**2))
            result = estimate(
                problem,
                method=Variational(
                    vdx.WeakFourDVar,
                    {
                        "model_err_cov_op": model_error,
                        "minimiser": BFGS,
                        "max_steps": 10_000,
                    },
                ),
            )
        assert result.estimate["model_error"].shape == (WINDOW.n_steps, 40)
        # With sigma_eta = 1e-3 per step the weak analysis is the strong one up
        # to the model error it may absorb: 1.4e-3 RMS in the initial state here.
        gap = _rms(result.estimate["state"].x, reference.estimate["state"].x)
        assert gap < 5e-3
        assert _rms(result.estimate["state"].x, truth.x) < 0.35

    def test_on_grid_times_are_the_step_window_with_steps_masked(self, state_only):
        """``ts`` on the step grid is the ``n_steps`` window with the others unseen."""
        _, problem = state_only
        steps = jnp.array([2, 3, 7, 12, 20])
        obs = problem.observations
        masked = jnp.zeros(obs.values.shape, bool).at[steps - 1].set(True)
        picked = Observations(
            values=obs.values[steps - 1], std=obs.std, operator=obs.operator
        )
        method = Variational(
            vdx.StrongFourDVar, {"minimiser": BFGS, "max_steps": 10_000}
        )
        with jax.enable_x64(True):
            every = dataclasses.replace(
                problem, observations=dataclasses.replace(obs, mask=masked)
            )
            on_grid = dataclasses.replace(
                problem,
                window=Window(dt=WINDOW.dt, ts=WINDOW.dt * steps),
                observations=picked,
            )
            reference = estimate(every, method=method)
            result = estimate(on_grid, method=method)
        np.testing.assert_allclose(result.white, reference.white, atol=1e-10)
        np.testing.assert_allclose(result.cost_end, reference.cost_end, rtol=1e-10)

    def test_off_grid_times_are_refused(self, state_only):
        _, problem = state_only
        off = dataclasses.replace(problem, window=Window(dt=0.05, ts=(0.07, 0.2)))
        with pytest.raises(ValueError, match="on the step grid"):
            estimate(off, method=Variational(vdx.StrongFourDVar))

    def test_only_the_state_is_accepted(self, joint):
        _, problem = joint
        with pytest.raises(ValueError, match="initial state only"):
            estimate(problem, method=Variational(vdx.WeakFourDVar))
