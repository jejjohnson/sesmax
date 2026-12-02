"""Model error handed to vardax (sesmax#264): units, step invariance, two routes.

Needs vardax (``sesmax-core[da]``); skipped without it.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest


vdx = pytest.importorskip("vardax")

import lineax as lx
import optimistix as optx

from sesmax_core import ForcingTerm, TermFn, TermModel, add_to
from sesmax_core.da import VardaxForwardModel
from sesmax_param import SpatialBasis, bias
from sesmax_param.da import coloured, to_vardax
from sesmax_testing import L96State, Lorenz96


def _spatial() -> SpatialBasis:
    return SpatialBasis.from_array(
        jnp.array([[1.0, 0.0], [0.5, 1.0], [0.0, 2.0]]), std=jnp.array([1e-3, 2e-3])
    )


def _increment_variance(basis) -> np.ndarray:
    """Var δ_k(s_n) = ∑_c χ̄_kc² sigma_c² ∑_d Φ_nd² sigma_d², shape (T, N)."""
    temporal = np.asarray(basis.temporal) ** 2 @ np.asarray(basis.temporal_variance)
    spatial = np.asarray(basis.spatial) ** 2 @ np.asarray(basis.spatial_variance)
    return np.outer(temporal, spatial)


class TestToVardax:
    def test_bias_has_the_step_in_its_temporal_mode_and_the_same_coefficients(self):
        coeffs = jnp.array([[0.3, -0.7]])
        error = eqx.tree_at(
            lambda e: e.coeffs, bias(_spatial(), grid_shape=(3,)), coeffs
        )
        basis = to_vardax(error, dt=0.25, n_steps=6)
        np.testing.assert_allclose(basis.temporal, 0.25, rtol=1e-6)
        np.testing.assert_array_equal(basis.spatial, error.spatial.Phi)
        np.testing.assert_allclose(basis.temporal_variance, [1.0])
        np.testing.assert_allclose(
            basis.spatial_variance, error.spatial.std**2, rtol=1e-6
        )
        # the increment after each step is Δt η, with W = A
        increments = basis.pattern(coeffs)
        np.testing.assert_allclose(
            increments, 0.25 * jnp.tile(error(0.0), (6, 1)), rtol=1e-6
        )

    def test_bias_increment_variance_scales_with_the_step_squared(self):
        error = bias(_spatial(), grid_shape=(3,))
        coarse = _increment_variance(to_vardax(error, dt=0.2, n_steps=5))
        fine = _increment_variance(to_vardax(error, dt=0.1, n_steps=10))
        np.testing.assert_allclose(coarse[0] / fine[0], 4.0, rtol=1e-5)
        # and per unit time the error is the same: Var η = Var δ / Δt²
        np.testing.assert_allclose(coarse / 0.2**2, fine[:5] / 0.1**2, rtol=1e-5)

    def test_rejects_a_step_that_is_not_positive(self):
        with pytest.raises(ValueError, match="dt must be strictly positive"):
            to_vardax(bias(_spatial(), grid_shape=(3,)), dt=0.0, n_steps=3)

    def test_rejects_an_empty_window(self):
        with pytest.raises(ValueError, match="n_steps"):
            to_vardax(bias(_spatial(), grid_shape=(3,)), dt=1.0, n_steps=0)


class TestColoured:
    def test_temporal_modes_are_vardax_ar1_held_over_each_step(self):
        error = coloured(
            _spatial(), grid_shape=(3,), dt=0.5, n_steps=8, timescale=2.0, n_modes=4
        )
        reference = vdx.ModelErrorBasis.ar1(
            8,
            dt=0.5,
            timescale=2.0,
            variance=1.0,
            spatial=_spatial().Phi,
            spatial_variance=_spatial().std ** 2,
            n_modes=4,
        )
        np.testing.assert_allclose(
            error.temporal_std**2, reference.temporal_variance, rtol=1e-5
        )
        basis = to_vardax(error, dt=0.5, n_steps=8)
        np.testing.assert_allclose(
            basis.temporal, 0.5 * reference.temporal, rtol=1e-5, atol=1e-7
        )

    def test_a_refined_step_describes_the_same_error(self):
        error = coloured(_spatial(), grid_shape=(3,), dt=0.5, n_steps=8, timescale=2.0)
        coeffs = jax.random.normal(jax.random.PRNGKey(0), error.coeffs.shape)
        coarse = to_vardax(error, dt=0.5, n_steps=8).pattern(coeffs)
        fine = to_vardax(error, dt=0.25, n_steps=16).pattern(coeffs)
        # two half steps add up to one whole step
        np.testing.assert_allclose(
            fine[0::2] + fine[1::2], coarse, rtol=1e-5, atol=1e-9
        )


# --- The two routes to one bias (the page's gate, P4) -------------------------
#
# Lorenz-96 with 40 variables, true forcing 8, assimilated with 7, so the bias
# is a tendency of 1 on every variable. All 40 variables are observed after
# each of 10 steps of 0.05 (400 observations), with noise of std 1, and the
# background of x₀ has std 1. The bias has one spatial mode of prior std 1.

K, DT, N_STEPS, OBS_STD, BG_STD = 40, 0.05, 10, 1.0, 1.0


def _twin():
    truth_model = Lorenz96.create(F=8.0)
    state = L96State(x=8.0 * jnp.ones(K).at[0].add(0.01))
    # onto the attractor
    for _ in range(300):
        state = truth_model.step(state, DT)
    trajectory = [state.x]
    for _ in range(N_STEPS):
        state = truth_model.step(state, DT)
        trajectory.append(state.x)
    trajectory = jnp.stack(trajectory)
    observations = trajectory + OBS_STD * jax.random.normal(
        jax.random.PRNGKey(0), trajectory.shape
    )
    background = trajectory[0] + BG_STD * jax.random.normal(jax.random.PRNGKey(1), (K,))
    return trajectory[0], background, observations


def _ours(error, background, observations):
    """x₀ and A from a tendency inside the step, a 41-value control and BFGS."""
    wrong = Lorenz96.create(F=7.0)

    def residuals(control):
        # whitened: x₀ = μ + sigma_b v, A = sigma_c sigma_d ω
        white_state, white_error = control
        model = TermModel(
            terms=TermFn(wrong.vector_field)
            + ForcingTerm(error.whiten(white_error), place=add_to("x"))
        )
        state = L96State(x=background + BG_STD * white_state)
        misfits = []
        for k in range(N_STEPS):
            state = model.step(state, DT, t0=k * DT)
            misfits.append((observations[k + 1] - state.x) / OBS_STD)
        return jnp.concatenate([white_state, white_error.ravel(), *misfits])

    def cost(control, _args):
        return 0.5 * jnp.sum(residuals(control) ** 2)

    initial = (jnp.zeros(K), jnp.zeros(error.coeffs.shape))
    solution = optx.minimise(
        cost, optx.BFGS(rtol=1e-6, atol=1e-6), initial, max_steps=500
    )
    white_state, white_error = solution.value
    # posterior spread of A from the Gauss-Newton Hessian JᵀJ in whitened units
    flat, unravel = jax.flatten_util.ravel_pytree(solution.value)
    jacobian = jax.jacrev(lambda f: residuals(unravel(f)))(flat)
    covariance = jnp.linalg.inv(jacobian.T @ jacobian)
    spread = jnp.sqrt(covariance[-1, -1]) * error.prior_std()[0, 0]
    x0 = background + BG_STD * white_state
    return x0, error.whiten(white_error).coeffs[0, 0], spread


def _vardax(error, background, observations):
    """x₀ and W from WeakFourDVar, with the step inside the temporal modes."""
    wrong = Lorenz96.create(F=7.0)
    weak = vdx.WeakFourDVar(
        forward=VardaxForwardModel(model=wrong, template=L96State(x=background), dt=DT),
        obs_op=vdx.MaskedIdentity(),
        prior_mean=background,
        prior_cov_op=lx.DiagonalLinearOperator(jnp.full(K, BG_STD**2)),
        obs_cov_op=lx.DiagonalLinearOperator(jnp.full(K, OBS_STD**2)),
        model_err_basis=to_vardax(error, dt=DT, n_steps=N_STEPS),
        cov_solver=lx.AutoLinearSolver(well_posed=True),
        minimiser=optx.BFGS(rtol=1e-6, atol=1e-6),
        max_steps=500,
    )
    # x₀ is not observed, as in our route
    mask = jnp.ones_like(observations).at[0].set(0.0)
    x0, coefficients = weak(vdx.Batch1D(input=observations[None], mask=mask[None]))
    return x0[0], coefficients[0, 0, 0]


@pytest.mark.slow
def test_both_routes_estimate_the_bias_within_its_posterior_spread():
    x0_true, background, observations = _twin()
    error = bias(SpatialBasis.from_array(jnp.ones((K, 1))), grid_shape=(K,))
    x0_ours, bias_ours, spread = _ours(error, background, observations)
    x0_vardax, bias_vardax = _vardax(error, background, observations)

    def rms(x):
        return float(jnp.sqrt(jnp.mean((x - x0_true) ** 2)))

    # each estimate within two posterior standard deviations of the truth
    assert abs(float(bias_ours) - 1.0) < 2.0 * float(spread)
    assert abs(float(bias_vardax) - 1.0) < 2.0 * float(spread)
    # the routes differ as an increment after a step differs from a tendency
    # inside it, an O(Δt²) effect, well inside the spread
    assert abs(float(bias_ours - bias_vardax)) < 0.5 * float(spread)
    # both improve on the background, and agree on x₀
    assert rms(x0_ours) < rms(background)
    assert rms(x0_vardax) < rms(background)
    assert abs(rms(x0_ours) - rms(x0_vardax)) < 0.1 * rms(background)
