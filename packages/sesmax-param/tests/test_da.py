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
from sesmax_param import (
    HatInTime,
    ModelError,
    PiecewiseConstantInTime,
    SpatialBasis,
    TemporalBasis,
    bias,
)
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
            lambda e: e.coeffs.stored, bias(_spatial(), grid_shape=(3,)), coeffs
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

    def test_piecewise_constant_off_the_steps_is_the_exact_overlap_integral(self):
        # cells [0, 0.5), [0.5, 1), [1, ∞) with values 1, 2, 4; steps of 0.4
        gate = PiecewiseConstantInTime(
            values=jnp.array([[1.0], [2.0], [4.0]]), t0=0.0, dt=0.5
        )
        error = _with_gate(gate)
        basis = to_vardax(error, dt=0.4, n_steps=3)
        # [0, .4]: .4·1;  [.4, .8]: .1·1 + .3·2;  [.8, 1.2]: .2·2 + .2·4
        np.testing.assert_allclose(basis.temporal[:, 0], [0.4, 0.7, 1.2], rtol=1e-6)
        # from a start inside a cell and before the gate's t₀, where the
        # first row holds: [-.2, .1]: .3·1;  [.1, .4]: .3·1;  [.4, .7]: .1·1 + .2·2
        basis = to_vardax(error, dt=0.3, n_steps=3, t0=-0.2)
        np.testing.assert_allclose(basis.temporal[:, 0], [0.3, 0.3, 0.5], rtol=1e-6)

    def test_hat_knots_off_the_steps_are_rejected(self):
        error = _with_gate(HatInTime(knots=jnp.array([0.0, 0.5, 1.0])))
        np.testing.assert_allclose(
            to_vardax(error, dt=0.25, n_steps=4).temporal.sum(axis=0),
            [0.25, 0.5, 0.25],
            rtol=1e-6,
        )
        with pytest.raises(ValueError, match="knots"):
            to_vardax(error, dt=0.4, n_steps=2)

    def test_a_gate_with_its_own_steps_must_be_on_the_rollouts(self):
        error = _with_gate(_SteppedCosine(t0=1.0, dt=0.5))
        to_vardax(error, dt=0.25, n_steps=4)
        to_vardax(error, dt=0.25, n_steps=4, t0=1.5)
        with pytest.raises(ValueError, match="do not lie on the steps"):
            to_vardax(error, dt=0.4, n_steps=4)
        with pytest.raises(ValueError, match="do not lie on the steps"):
            to_vardax(error, dt=0.25, n_steps=4, t0=1.1)


class _SteppedCosine(TemporalBasis):
    """A smooth gate that carries a step grid of its own, for the alignment check."""

    t0: float = eqx.field(static=True)
    dt: float = eqx.field(static=True)

    def weights(self, t: float) -> jax.Array:
        return jnp.cos(jnp.atleast_1d(t - self.t0))


def _with_gate(gate: TemporalBasis) -> ModelError:
    m = jax.eval_shape(gate.weights, 0.0).shape[0]
    return ModelError(
        coeffs=jnp.zeros((m, 2)),
        temporal=gate,
        spatial=_spatial(),
        temporal_std=jnp.ones(m),
        grid_shape=(3,),
    )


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
        coeffs = jax.random.normal(jax.random.PRNGKey(0), error.coeffs.stored.shape)
        coarse = to_vardax(error, dt=0.5, n_steps=8).pattern(coeffs)
        fine = to_vardax(error, dt=0.25, n_steps=16).pattern(coeffs)
        # two half steps add up to one whole step
        np.testing.assert_allclose(
            fine[0::2] + fine[1::2], coarse, rtol=1e-5, atol=1e-9
        )

    def test_the_window_starts_at_the_gates_t0_unless_told_otherwise(self):
        def build(t0):
            return coloured(
                _spatial(), grid_shape=(3,), dt=0.5, n_steps=8, timescale=2.0, t0=t0
            )

        at_zero = to_vardax(build(0.0), dt=0.5, n_steps=8).temporal
        at_ten = to_vardax(build(10.0), dt=0.5, n_steps=8).temporal
        np.testing.assert_allclose(at_ten, at_zero, rtol=1e-6)
        assert np.linalg.matrix_rank(np.asarray(at_ten)) == 8
        # an explicit start is honoured: half a step into the gate
        shifted = to_vardax(build(10.0), dt=0.5, n_steps=7, t0=10.25).temporal
        np.testing.assert_allclose(
            shifted, 0.5 * (at_zero[:-1] + at_zero[1:]), rtol=1e-5, atol=1e-7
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

    initial = (jnp.zeros(K), jnp.zeros(error.coeffs.stored.shape))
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
    return x0, error.whiten(white_error).coeffs.stored[0, 0], spread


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
    # inside it, an O(Δt²) effect inside the spread: 0.09 of it on this draw
    # and up to 0.2 on others, while a fold off by a factor of 0.8 or 1.25
    # gives 0.32 or 0.46 here (the scale itself is checked deterministically by
    # test_increments_after_the_step_match_the_tendency_to_second_order)
    assert abs(float(bias_ours - bias_vardax)) < 0.25 * float(spread)
    # both improve on the background, and agree on x₀
    assert rms(x0_ours) < rms(background)
    assert rms(x0_vardax) < rms(background)
    assert abs(rms(x0_ours) - rms(x0_vardax)) < 0.1 * rms(background)


def _window_gap(dt: float, *, scale: float = 1.0) -> float:
    """Max gap after 4 steps between the error inside the step and after it.

    Route 1 adds η = Φ Aᵀ χ(t) to the tendency of Lorenz-96; route 2 steps
    Lorenz-96 alone and adds row k of ``to_vardax(...).pattern(A)`` after
    step k + 1, as vardax's rollout does. ``scale`` multiplies the temporal
    modes, a stand-in for a fold with the wrong units.
    """
    model = Lorenz96.create(F=8.0)
    spatial = SpatialBasis.from_array(
        jax.random.normal(jax.random.PRNGKey(2), (8, 2)), std=jnp.ones(2)
    )
    error = bias(spatial, grid_shape=(8,)).whiten(jnp.array([[1.5, -0.5]]))
    coeffs = error.coeffs.stored
    with_error = TermModel(
        terms=TermFn(model.vector_field) + ForcingTerm(error, place=add_to("x"))
    )
    basis = to_vardax(error, dt=dt, n_steps=4)
    increments = scale * basis.pattern(coeffs)
    start = L96State(x=8.0 + jax.random.normal(jax.random.PRNGKey(3), (8,)))
    inside, after = start, start
    for k in range(4):
        inside = with_error.step(inside, dt, t0=k * dt)
        after = L96State(x=model.step(after, dt, t0=k * dt).x + increments[k])
    return float(jnp.max(jnp.abs(inside.x - after.x)))


@pytest.mark.slow
def test_increments_after_the_step_match_the_tendency_to_second_order():
    # one step differs by ½ Δt² J η + O(Δt³), so four steps by O(Δt²): the gap
    # falls by about 4 per halving; a fold off by a constant factor leaves an
    # O(Δt) gap, which falls by 2
    gaps = [_window_gap(dt) for dt in (0.02, 0.01, 0.005)]
    ratios = [gaps[0] / gaps[1], gaps[1] / gaps[2]]
    assert all(3.5 < ratio < 4.5 for ratio in ratios), (gaps, ratios)
