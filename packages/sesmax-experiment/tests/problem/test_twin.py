"""Twin experiments and the diagnostics of an EstimateResult (sesmax#274).

The Lorenz-96 twin of ``tests/support/lorenz96_twin.py``: the truth is
Lorenz-96 with F = 8 from the spun-up state, and the joint problem assimilates
with F = 7 and the prior F ~ N(7, 1), the state's prior one draw (standard
deviation 1) around the background. ``twin`` draws its own observations with
its key.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import optimistix as optx
import pytest
from lorenz96_twin import N_Y, WINDOW, twin as lorenz96_twin

from sesmax_core.train import rollout
from sesmax_experiment.problem import (
    EstimateResult,
    Gaussian,
    Minimise,
    Problem,
    TwinResult,
    estimate,
    twin,
)
from sesmax_testing import Lorenz96


@pytest.fixture(autouse=True, scope="module")
def _float64():
    with jax.enable_x64(True):
        yield


BFGS = Minimise(optx.BFGS(rtol=1e-8, atol=1e-8))
# The error in F over three seeded twins was 0.8, 0.5 and 1.0 of its spread.
SPREADS = 3


@pytest.fixture(scope="module")
def setup():
    with jax.enable_x64(True):
        truth, background, observations = lorenz96_twin()
        joint = Problem(
            model=Lorenz96.create(F=7.0),
            state=background,
            window=WINDOW,
            observations=observations,
            unknowns={
                "state": Gaussian(background, 1.0),
                "params.F": Gaussian(7.0, 1.0),
            },
        )
        return truth, joint


@pytest.fixture(scope="module")
def report(setup) -> TwinResult:
    truth, joint = setup
    with jax.enable_x64(True):
        return twin(
            Lorenz96.create(F=8.0),
            joint,
            method=BFGS,
            key=jax.random.key(0),
            start=truth,
        )


@pytest.mark.slow
class TestTwin:
    def test_the_truth_is_within_the_stated_spread(self, report):
        """The gate of step E4."""
        result = report.result
        spread = float(jnp.sqrt(result.covariance[-1, -1]))
        error = float(result.estimate["params.F"]) - 8.0
        assert abs(error) < SPREADS * spread
        np.testing.assert_allclose(report.truth["params.F"], 8.0)

    def test_the_estimate_is_closer_to_the_truth_than_the_prior(self, report):
        assert set(report.rmse) == set(report.prior_rmse) == {"state", "params.F"}
        for path in report.rmse:
            assert float(report.rmse[path]) < float(report.prior_rmse[path])
        # the prior of F is 7, one from the truth
        np.testing.assert_allclose(report.prior_rmse["params.F"], 1.0)

    def test_the_same_key_gives_the_same_twin(self, setup, report):
        truth, joint = setup
        again = twin(
            Lorenz96.create(F=8.0),
            joint,
            method=BFGS,
            key=jax.random.key(0),
            start=truth,
        )
        np.testing.assert_array_equal(
            again.observations.values, report.observations.values
        )
        np.testing.assert_array_equal(again.result.white, report.result.white)
        for path in report.rmse:
            np.testing.assert_array_equal(again.rmse[path], report.rmse[path])

    def test_the_drawn_noise_has_the_stated_error(self, setup, report):
        truth, joint = setup
        run = rollout(
            Lorenz96.create(F=8.0), truth, dt=WINDOW.dt, n_steps=WINDOW.n_steps
        )
        noise = report.observations.values - jax.vmap(joint.observations.operator)(run)
        # the sample standard deviation of N_y draws of 0.5 has standard
        # error 0.5 / sqrt(2 N_y)
        assert abs(float(jnp.std(noise)) - 0.5) < 3 * 0.5 / np.sqrt(2 * N_Y)

    def test_the_assimilating_model_cannot_be_the_truth(self, setup):
        _, joint = setup
        with pytest.raises(ValueError, match="not the assimilating one"):
            twin(Lorenz96.create(F=7.0), joint, method=BFGS, key=jax.random.key(0))

    def test_a_truth_at_the_background_is_refused_when_the_state_is_unknown(
        self, setup
    ):
        _, joint = setup
        with pytest.raises(ValueError, match="start= or spinup="):
            twin(Lorenz96.create(F=8.0), joint, method=BFGS, key=jax.random.key(0))


@pytest.mark.slow
class TestDiagnose:
    def test_chi2_is_near_one_when_the_priors_and_the_error_are_right(self, setup):
        """The state alone, with F = 8 known: the priors are right.

        For a linear operator chi2 has standard deviation sqrt(2 / N_y) =
        0.07. Lorenz-96 over this window is not linear, and over the five
        draws measured for sesmax#274 (this one, the joint problem and three
        twins) it ranged from 0.73 to 1.02, so the bound is 0.35 (this draw
        gives 0.86).
        """
        _, joint = setup
        problem = Problem(
            model=Lorenz96.create(F=8.0),
            state=joint.state,
            window=WINDOW,
            observations=joint.observations,
            unknowns={"state": Gaussian(joint.state, 1.0)},
        )
        stats = estimate(problem, method=BFGS).diagnose()
        assert abs(float(stats["chi2"]) - 1.0) < 0.35
        # the posterior spread is below the prior's, which is 1
        assert 0.0 < float(stats["spread"]) < 1.0
        assert float(stats["innovation_rms"]) > 1.0

    def test_the_cost_summaries_are_kept(self, report):
        stats = report.result.diagnose()
        assert {"cost_start", "cost_end", "expected_cost", "cost_ratio"} <= set(stats)
        np.testing.assert_allclose(stats["expected_cost"], 0.5 * N_Y)


def test_a_result_without_residuals_gives_the_cost_summaries():
    result = EstimateResult(
        estimate={},
        white=jnp.zeros(0),
        covariance=None,
        dof_signal=None,
        cost_start=jnp.asarray(4.0),
        cost_end=jnp.asarray(2.0),
        expected_cost=jnp.asarray(2.0),
        converged=jnp.asarray(True),
        n_evaluations=0,
    )
    assert set(result.diagnose()) == {
        "cost_start",
        "cost_end",
        "expected_cost",
        "cost_ratio",
    }


def test_chi2_of_a_linear_problem_is_the_innovation_statistic():
    """For a linear h, S^-1 d is the residual at the minimum, so chi2 is exact."""
    with jax.enable_x64(True):
        key_j, key_d = jax.random.split(jax.random.key(3))
        jacobian = jax.random.normal(key_j, (6, 3))
        d = jax.random.normal(key_d, (6,))
        # minimum of 1/2 |w|^2 + 1/2 |d - J w|^2
        white = jnp.linalg.solve(jnp.eye(3) + jacobian.T @ jacobian, jacobian.T @ d)
        result = EstimateResult(
            estimate={},
            white=white,
            covariance=None,
            dof_signal=None,
            cost_start=jnp.asarray(0.0),
            cost_end=jnp.asarray(0.0),
            expected_cost=jnp.asarray(3.0),
            converged=jnp.asarray(True),
            n_evaluations=0,
            innovation=d,
            analysis_residual=d - jacobian @ white,
        )
        s = jnp.eye(6) + jacobian @ jacobian.T
        np.testing.assert_allclose(
            result.diagnose()["chi2"], d @ jnp.linalg.solve(s, d) / 6, rtol=1e-12
        )
