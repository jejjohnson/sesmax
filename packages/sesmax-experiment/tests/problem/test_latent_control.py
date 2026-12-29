"""A control in a basis, and a latent filter through Ensemble (sesmax#273).

The Lorenz-96 twin of ``tests/support/lorenz96_twin.py`` with F = 8 known and
the initial state unknown. A ``Gaussian`` on the state and a full-rank
identity basis (``vardax.LinearParameterization``) with the same variance are
one problem, so they give one estimate. With the background moved off the
truth along 12 random orthonormal modes, the truth lies in the span of those
modes, and an estimate in 12 unknowns recovers it. filterax's ``LatentETKF``
through ``Ensemble`` with the identity basis is filterax's flat ``ETKF`` on the
plain model, from the same members.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import diffrax as dfx
import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest
from argminax.solve import GaussNewtonCG
from lorenz96_twin import WINDOW, twin

from sesmax_experiment.problem import (
    ControlMap,
    Ensemble,
    Gaussian,
    LeastSquares,
    OperatorGaussian,
    Problem,
    estimate,
    twin as twin_experiment,
)
from sesmax_testing import L96State, Lorenz96


fx = pytest.importorskip("filterax")
vdx = pytest.importorskip("vardax")
da = pytest.importorskip("sesmax_core.da")

# every test runs Gauss-Newton or a filter through the window: seconds each
pytestmark = pytest.mark.slow


@pytest.fixture(autouse=True, scope="module")
def _float64():
    with jax.enable_x64(True):
        yield


N_MODES = 12
GN = LeastSquares(GaussNewtonCG(rtol=1e-10, atol=1e-10))


def _problem(background: L96State, observations, unknown) -> Problem:
    return Problem(
        model=Lorenz96.create(F=8.0),
        state=background,
        window=WINDOW,
        observations=observations,
        unknowns={"state": unknown},
        adjoint=dfx.DirectAdjoint(),
    )


def _identity(background: L96State, variance: float = 1.0):
    return vdx.LinearParameterization(
        vdx.linear_basis(jnp.eye(40), variance=variance), background=background.x
    )


@pytest.fixture(scope="module")
def setup():
    with jax.enable_x64(True):
        return twin()


@pytest.fixture(scope="module")
def modes():
    """12 random orthonormal columns of a 40 by 40 rotation."""
    with jax.enable_x64(True):
        q, _ = jnp.linalg.qr(jax.random.normal(jax.random.key(3), (40, 40)))
        return q[:, :N_MODES]


class TestGaussianIsAMap:
    def test_satisfies_the_protocol(self):
        assert isinstance(Gaussian(0.0, 1.0), ControlMap)
        assert isinstance(_identity(L96State(x=jnp.zeros(40))), ControlMap)

    def test_penalty_is_half_the_squared_norm(self):
        g = Gaussian(jnp.array([1.0, -2.0]), jnp.array([0.5, 3.0]))
        w = jnp.array([0.3, -1.2])
        np.testing.assert_allclose(g.penalty(w), 0.5 * jnp.sum(w**2))
        np.testing.assert_array_equal(g.init_control(), jnp.zeros(2))
        np.testing.assert_allclose(g.decode(w), g.mean + g.std * w)

    def test_rejects_an_object_that_is_no_map(self, setup):
        _, background, observations = setup
        problem = _problem(background, observations, object())
        with pytest.raises(TypeError, match="StateParameterization"):
            _ = problem.size


class TestBasisControl:
    def test_full_rank_identity_basis_is_the_gaussian(self, setup):
        """Same prior, same problem: the estimates agree to the solver's tolerance."""
        _, background, observations = setup
        gaussian = estimate(
            _problem(background, observations, Gaussian(background, 2.0)), method=GN
        )
        basis = estimate(
            _problem(background, observations, _identity(background, 4.0)),
            method=GN,
        )
        np.testing.assert_allclose(
            basis.estimate["state"].x, gaussian.estimate["state"].x, atol=1e-8
        )
        np.testing.assert_allclose(basis.white, gaussian.white, atol=1e-8)
        np.testing.assert_allclose(basis.dof_signal, gaussian.dof_signal, atol=1e-8)
        np.testing.assert_allclose(basis.cost_end, gaussian.cost_end, rtol=1e-10)

    def test_recovers_a_state_inside_the_span(self, setup, modes):
        truth, _, observations = setup
        offset = modes @ jax.random.normal(jax.random.key(4), (N_MODES,))
        background = L96State(x=truth.x + offset)
        control = vdx.LinearParameterization(
            vdx.linear_basis(modes, variance=1.0), background=background.x
        )
        problem = _problem(background, observations, control)
        assert problem.size == N_MODES
        result = estimate(problem, method=GN)
        assert bool(result.converged)
        error = result.estimate["state"].x - truth.x
        prior_error = background.x - truth.x
        # The spin-up is chaotic, so rounding picks the truth, and the size of the
        # error with it: over 16 truths its RMS was 0.03 to 0.11, against 0.49 at the
        # background. What holds for each is that the error fits its own covariance.
        spread = jnp.sqrt(jnp.trace(result.covariance) / error.size)
        assert float(spread) < 0.2 * float(jnp.sqrt(jnp.mean(prior_error**2)))
        along = modes.T @ error
        misfit = along @ jnp.linalg.solve(result.covariance, along)
        # the 99.9 % point of χ² with 12 degrees of freedom; those truths gave 5 to 30
        assert float(misfit) < 32.9
        # the estimate moves the background only along the modes
        move = result.estimate["state"].x - background.x
        np.testing.assert_allclose(modes @ (modes.T @ move), move, atol=1e-10)
        # ω in the basis's coordinates, P in the control, Φ P Φᵀ in the state
        omega = problem.latent(result.white)["state"]
        np.testing.assert_allclose(modes @ omega, move, atol=1e-10)
        assert result.covariance.shape == (N_MODES, N_MODES)
        assert float(result.dof_signal) <= N_MODES
        state_cov = problem.unknown_covariance(result.white, result.covariance)["state"]
        np.testing.assert_allclose(
            state_cov, modes @ result.covariance @ modes.T, atol=1e-12
        )


class _Shift(eqx.Module):
    """``z = x_b + ω`` with a given penalty and start, as a ``ControlMap``."""

    background: L96State
    start: jax.Array
    penalty_fn: Any = eqx.field(static=True)

    def decode(self, theta, t=None):
        return L96State(x=self.background.x + theta)

    def penalty(self, theta):
        return self.penalty_fn(theta)

    def init_control(self, *, key=None):
        return self.start


class TestPenaltyIsChecked:
    """The whitening holds the penalty exactly, or the problem refuses it."""

    def test_weight_decay_started_off_its_minimum(self, setup):
        """½‖ω‖² from ω₀ = 0.5: the cost is R(ω) plus the misfit, exactly.

        Before the fix the whitening was centred on ω₀, and the cost at
        w = 0.7 was 9284.72 against the true 9303.72.
        """
        _, background, observations = setup
        control = _Shift(background, 0.5 * jnp.ones(40), lambda t: 0.5 * jnp.sum(t**2))
        problem = _problem(background, observations, control)
        w = 0.7 * jnp.ones(problem.size)
        omega = problem.latent(w)["state"]
        expected = control.penalty(omega) + 0.5 * jnp.sum(problem.misfit(w) ** 2)
        np.testing.assert_allclose(problem.cost(w), expected, rtol=1e-12)
        # u = 0 is the minimiser of the penalty, not init_control
        np.testing.assert_allclose(
            problem.latent(jnp.zeros(40))["state"], 0.0, atol=1e-12
        )

    def test_rejects_a_quartic_term(self, setup):
        _, background, observations = setup
        control = _Shift(
            background,
            jnp.zeros(40),
            lambda t: 0.5 * jnp.sum(t**2) + 0.25 * jnp.sum(t**4),
        )
        problem = _problem(background, observations, control)
        with pytest.raises(eqx.EquinoxRuntimeError, match="not quadratic"):
            problem.cost(jnp.zeros(problem.size))

    def test_rejects_a_zero_weight_decay(self, setup):
        _, background, observations = setup
        control = _Shift(background, jnp.zeros(40), lambda t: 0.0 * jnp.sum(t**2))
        problem = _problem(background, observations, control)
        with pytest.raises(eqx.EquinoxRuntimeError, match="not positive definite"):
            problem.cost(jnp.zeros(problem.size))


def _flat_etkf_mean(background, observations, std: float) -> jax.Array:
    """filterax's flat ETKF on the plain model, members drawn with ``std``."""
    noise = jax.random.normal(jax.random.key(1), (20, 40))
    members = background.x + std * noise
    flat = fx.ETKF(
        dynamics=da.FilteraxDynamics(model=Lorenz96.create(F=8.0), template=background),
        obs_op=lambda x: x[::2],
    ).assimilate(
        members,
        [(observations.values[i], WINDOW.times[i]) for i in range(WINDOW.size)],
        lx.DiagonalLinearOperator(0.25 * jnp.ones(20)),
        t0=WINDOW.t0,
    )
    return jnp.mean(flat.analysis_history, axis=1)


class TestLatentFilter:
    def test_gaussian_state_with_std_is_the_flat_etkf(self, setup):
        """A Gaussian of std 2 is the flat ETKF from members scaled by 2."""
        _, background, observations = setup
        latent = estimate(
            _problem(background, observations, Gaussian(background, 2.0)),
            method=Ensemble(fx.LatentETKF, n_members=20, seed=1),
        )
        flat_mean = _flat_etkf_mean(background, observations, 2.0)
        np.testing.assert_allclose(latent.trajectory.x, flat_mean, atol=1e-9)

    def test_identity_basis_is_the_flat_etkf(self, setup):
        """LatentETKF on the identity basis equals ETKF on the plain model."""
        _, background, observations = setup
        method = Ensemble(fx.LatentETKF, n_members=20, seed=1)
        latent = estimate(
            _problem(background, observations, _identity(background)), method=method
        )
        members = background.x + jax.random.normal(jax.random.key(1), (20, 40))
        flat = fx.ETKF(
            dynamics=da.FilteraxDynamics(
                model=Lorenz96.create(F=8.0), template=background
            ),
            obs_op=lambda x: x[::2],
        ).assimilate(
            members,
            [(observations.values[i], WINDOW.times[i]) for i in range(WINDOW.size)],
            lx.DiagonalLinearOperator(0.25 * jnp.ones(20)),
            t0=WINDOW.t0,
        )
        flat_mean = jnp.mean(flat.analysis_history, axis=1)
        np.testing.assert_allclose(latent.trajectory.x, flat_mean, atol=1e-9)
        np.testing.assert_allclose(latent.estimate["state"].x, flat_mean[-1], atol=1e-9)

    def test_gaussian_state_is_the_same_filter(self, setup):
        _, background, observations = setup
        method = Ensemble(fx.LatentETKF, n_members=20, seed=1)
        a = estimate(
            _problem(background, observations, _identity(background)), method=method
        )
        b = estimate(
            _problem(background, observations, Gaussian(background, 1.0)), method=method
        )
        np.testing.assert_allclose(a.trajectory.x, b.trajectory.x, atol=1e-9)

    def test_diagonal_operator_state_is_the_gaussian_filter(self, setup):
        """A diagonal OperatorGaussian state runs the filter of its Gaussian."""
        _, background, observations = setup
        method = Ensemble(fx.LatentETKF, n_members=20, seed=1)
        diagonal = OperatorGaussian(
            lx.DiagonalLinearOperator(2.0 * jnp.ones(40)), mean=background.x
        )
        a = estimate(_problem(background, observations, diagonal), method=method)
        b = estimate(
            _problem(background, observations, Gaussian(background, 2.0)), method=method
        )
        np.testing.assert_allclose(a.trajectory.x, b.trajectory.x, atol=1e-9)

    def test_runs_in_a_basis_and_returns_an_ensemble_result(self, setup, modes):
        truth, _, observations = setup
        offset = modes @ jax.random.normal(jax.random.key(4), (N_MODES,))
        background = L96State(x=truth.x + offset)
        control = vdx.LinearParameterization(
            vdx.linear_basis(modes, variance=1.0), background=background.x
        )
        result = estimate(
            _problem(background, observations, control),
            method=Ensemble(fx.LatentETKF, n_members=30),
        )
        assert result.members.shape == (30, N_MODES)
        assert result.trajectory.x.shape == (WINDOW.size, 40)
        assert result.covariance is None
        assert bool(result.converged)
        assert result.diagnose()["spread"].shape == ()

    def test_twin_scores_the_analysis_at_the_last_saved_time(self, setup):
        """The truth evolves, so the analysis is scored against its final state."""
        truth, background, observations = setup
        problem = dataclasses.replace(
            _problem(background, observations, Gaussian(background, 1.0)),
            model=Lorenz96.create(F=7.5),
        )
        result = twin_experiment(
            Lorenz96.create(F=8.0),
            problem,
            method=Ensemble(fx.LatentETKF, n_members=30, seed=1),
            key=jax.random.key(2),
            start=truth,
        )
        final = WINDOW.run(Lorenz96.create(F=8.0), truth).x[-1]
        free = WINDOW.run(Lorenz96.create(F=7.5), background).x[-1]
        np.testing.assert_allclose(result.truth["state"].x, final, atol=1e-12)
        estimate_error = jnp.sqrt(
            jnp.mean((result.result.estimate["state"].x - final) ** 2)
        )
        prior_error = jnp.sqrt(jnp.mean((free - final) ** 2))
        np.testing.assert_allclose(result.rmse["state"], estimate_error, rtol=1e-12)
        np.testing.assert_allclose(result.prior_rmse["state"], prior_error, rtol=1e-12)
        assert result.rmse["state"] < result.prior_rmse["state"]

    def test_refuses_a_parameter_unknown(self, setup):
        _, background, observations = setup
        problem = dataclasses.replace(
            _problem(background, observations, Gaussian(background, 1.0)),
            unknowns={
                "state": Gaussian(background, 1.0),
                "params.F": Gaussian(7.0, 1.0),
            },
        )
        with pytest.raises(ValueError, match="state only"):
            estimate(problem, method=Ensemble(fx.LatentETKF, n_members=10))
