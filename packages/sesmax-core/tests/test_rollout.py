"""Tests for the training rollouts on a model defined here.

somax's own suite (``tests/test_train.py`` at 9cb19b3) runs on the linear
shallow-water term model, which moves into ``sesmax_testing`` later
and brings that suite with it. These tests check the same contracts now on
a linear decay with a closed-form trajectory.
"""

from __future__ import annotations

import diffrax
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optimistix as optx
import pytest
from jaxtyping import Array, PyTree

from sesmax_core import Model, Params, State
from sesmax_core.train import ModelStep, rollout, rollout_loss, state_mse


DT = 0.1


class Scalar(State):
    x: Array


class DecayParams(Params):
    rate: Array


class Decay(Model):
    """dx/dt = -r x."""

    params: DecayParams

    def vector_field(
        self, t: float, state: PyTree, args: PyTree | None = None
    ) -> PyTree:
        return Scalar(x=-self.params.rate * state.x)

    def apply_boundary_conditions(self, state: PyTree) -> PyTree:
        return state


@pytest.fixture
def model() -> Decay:
    return Decay(params=DecayParams(rate=jnp.asarray(0.5)))


@pytest.fixture
def state0() -> Scalar:
    return Scalar(x=jnp.array([1.0, -2.0, 0.5]))


def test_rollout_matches_a_python_loop(model, state0):
    traj = rollout(model, state0, dt=DT, n_steps=5)
    state = state0
    for k in range(5):
        state = model.step(state, DT)
        np.testing.assert_allclose(traj.x[k], state.x, rtol=1e-6)


def test_rollout_follows_the_closed_form(model, state0):
    traj = rollout(model, state0, dt=DT, n_steps=10)
    expected = np.exp(-0.5 * DT * 10) * np.asarray(state0.x)
    # one Tsit5 step per DT: float32, 5th order in a smooth decay
    np.testing.assert_allclose(traj.x[-1], expected, rtol=1e-5)


def test_rollout_can_include_the_initial_state_and_subsample(model, state0):
    traj = rollout(model, state0, dt=DT, n_steps=6, save_every=2, include_initial=True)
    assert traj.x.shape == (4, 3)
    np.testing.assert_allclose(traj.x[0], state0.x)
    full = rollout(model, state0, dt=DT, n_steps=6)
    np.testing.assert_allclose(traj.x[1:], full.x[1::2], rtol=1e-6)


def test_rollout_loss_is_zero_on_its_own_trajectory_and_positive_otherwise(
    model, state0
):
    ref = rollout(model, state0, dt=DT, n_steps=4)
    assert float(rollout_loss(model, state0, ref, dt=DT)) == pytest.approx(0.0)
    other = Decay(params=DecayParams(rate=jnp.asarray(1.0)))
    assert float(rollout_loss(other, state0, ref, dt=DT)) > 0.0


def test_rollout_loss_is_the_mean_snapshot_loss(model, state0):
    ref = jax.tree_util.tree_map(
        jnp.zeros_like, rollout(model, state0, dt=DT, n_steps=4)
    )
    pred = rollout(model, state0, dt=DT, n_steps=4)
    expected = np.mean(
        [float(state_mse(Scalar(x=pred.x[k]), Scalar(x=ref.x[k]))) for k in range(4)]
    )
    got = float(rollout_loss(model, state0, ref, dt=DT))
    assert got == pytest.approx(expected, rel=1e-6)


def test_gradient_of_the_rollout_loss_matches_finite_differences(state0):
    ref = rollout(
        Decay(params=DecayParams(rate=jnp.asarray(0.8))), state0, dt=DT, n_steps=8
    )

    def loss(rate):
        m = Decay(params=DecayParams(rate=rate))
        return rollout_loss(m, state0, ref, dt=DT)

    rate = jnp.asarray(0.5)
    grad = float(jax.grad(loss)(rate))
    eps = 1e-3
    fd = (float(loss(rate + eps)) - float(loss(rate - eps))) / (2 * eps)
    # central difference in float32: agreement to ~1e-3 relative
    assert grad == pytest.approx(fd, rel=1e-2)
    assert grad < 0.0  # the reference decays faster, so raising the rate helps


def test_model_step_is_a_pipekit_operator_over_time_and_state(model, state0):
    step = ModelStep(model=model, dt=DT)
    t1, s1 = step((jnp.asarray(0.0), state0))
    assert float(t1) == pytest.approx(DT)
    np.testing.assert_allclose(s1.x, model.step(state0, DT).x, rtol=1e-6)
    assert eqx.is_array(s1.x)


# ---------------------------------------------------------------------------
# The adjoint of a rollout (#269)
# ---------------------------------------------------------------------------


class DirectAdjoint:
    """A spec, matched by its class name as integrix's resolver does."""


def _final_x(model, state0, rate, adjoint):
    tuned = eqx.tree_at(lambda m: m.params.rate, model, rate)
    traj = rollout(tuned, state0, dt=DT, n_steps=4, adjoint=adjoint)
    return traj.x[-1]


def test_the_default_adjoint_has_no_forward_mode(model, state0):
    """Pins why ``adjoint`` exists: diffrax's default refuses a JVP."""
    with pytest.raises(TypeError):
        jax.jvp(
            lambda r: _final_x(model, state0, r, None),
            (jnp.asarray(0.5),),
            (jnp.asarray(1.0),),
        )


@pytest.mark.parametrize("adjoint", [diffrax.DirectAdjoint(), DirectAdjoint()])
def test_a_direct_adjoint_gives_the_forward_derivative(model, state0, adjoint):
    """d x(t) / d r = -t x(t) for dx/dt = -r x, up to the stepper's error."""
    rate = jnp.asarray(0.5)
    x, dx = jax.jvp(
        lambda r: _final_x(model, state0, r, adjoint), (rate,), (jnp.asarray(1.0),)
    )
    t = 4 * DT
    np.testing.assert_allclose(dx, -t * x, rtol=1e-4)


def test_a_spec_and_a_diffrax_adjoint_give_the_same_rollout(model, state0):
    a = rollout(model, state0, dt=DT, n_steps=5, adjoint=DirectAdjoint())
    b = rollout(model, state0, dt=DT, n_steps=5, adjoint=diffrax.DirectAdjoint())
    np.testing.assert_array_equal(a.x, b.x)


def test_no_adjoint_gives_the_rollout_of_before(model, state0):
    """``adjoint=None`` passes nothing to ``step``: bitwise the loop."""
    traj = rollout(model, state0, dt=DT, n_steps=5, adjoint=None)
    state = state0
    for k in range(5):
        state = model.step(state, DT, t0=k * DT)
        np.testing.assert_array_equal(traj.x[k], state.x)


@pytest.mark.slow
def test_rollout_loss_forwards_the_adjoint(model, state0):
    ref = rollout(model, state0, dt=DT, n_steps=3)
    wrong = eqx.tree_at(lambda m: m.params.rate, model, jnp.asarray(0.7))

    def grad(adjoint):
        return eqx.filter_grad(
            lambda m: rollout_loss(m, state0, ref, dt=DT, adjoint=adjoint)
        )(wrong).params.rate

    np.testing.assert_allclose(grad(diffrax.DirectAdjoint()), grad(None), rtol=1e-10)
    # Forward mode reaches the loss only through the adjoint it was given.
    jax.jvp(
        lambda r: rollout_loss(
            eqx.tree_at(lambda m: m.params.rate, model, r),
            state0,
            ref,
            dt=DT,
            checkpoint=False,
            adjoint=diffrax.DirectAdjoint(),
        ),
        (jnp.asarray(0.7),),
        (jnp.asarray(1.0),),
    )


def test_model_step_records_its_adjoint(model):
    step = ModelStep(model=model, dt=DT, adjoint=diffrax.DirectAdjoint())
    assert step.get_config()["adjoint"] == "DirectAdjoint"
    assert ModelStep(model=model, dt=DT).get_config()["adjoint"] is None


@pytest.mark.slow
def test_levenberg_marquardt_fits_a_rate_through_a_rollout(model, state0):
    """Gauss-Newton needs forward mode; with ``DirectAdjoint`` it recovers the rate."""
    obs = rollout(model, state0, dt=DT, n_steps=6).x

    def residual(rate, adjoint):
        return (_traj_x(model, state0, rate, adjoint) - obs).ravel()

    solver = optx.LevenbergMarquardt(rtol=1e-10, atol=1e-10)
    sol = optx.least_squares(
        residual, solver, jnp.asarray(0.2), args=diffrax.DirectAdjoint(), max_steps=50
    )
    np.testing.assert_allclose(sol.value, 0.5, rtol=1e-6)
    with pytest.raises(TypeError):
        optx.least_squares(residual, solver, jnp.asarray(0.2), args=None, max_steps=50)


def _traj_x(model, state0, rate, adjoint):
    tuned = eqx.tree_at(lambda m: m.params.rate, model, rate)
    return rollout(tuned, state0, dt=DT, n_steps=6, adjoint=adjoint).x


@pytest.mark.slow
def test_the_implicit_gradient_of_a_bilevel_problem_runs_through_a_rollout(
    model, state0
):
    """An outer loss of an inner minimiser, by the implicit function theorem.

    Inner: x̂₀(λ) = argmin ½‖x(t; x₀) - y‖² + ½λ‖x₀‖².
    Outer: L(λ) = ½‖x̂₀(λ) - x₀ᵗʳᵘᵉ‖².
    The implicit gradient differentiates the inner gradient once more, which
    is forward mode through the rollout.
    """
    y = rollout(model, state0, dt=DT, n_steps=4).x[-1]

    def inner(x0, lam):
        x = rollout(
            model, Scalar(x=x0), dt=DT, n_steps=4, adjoint=diffrax.DirectAdjoint()
        ).x[-1]
        return 0.5 * jnp.sum((x - y) ** 2) + 0.5 * lam * jnp.sum(x0**2)

    def outer(lam):
        sol = optx.minimise(
            inner,
            optx.BFGS(rtol=1e-12, atol=1e-12),
            jnp.zeros_like(state0.x),
            args=lam,
            adjoint=optx.ImplicitAdjoint(),
            max_steps=200,
        )
        return 0.5 * jnp.sum((sol.value - state0.x) ** 2)

    lam = jnp.asarray(0.3)
    g = jax.grad(outer)(lam)
    h = 1e-4
    fd = (outer(lam + h) - outer(lam - h)) / (2 * h)
    np.testing.assert_allclose(g, fd, rtol=1e-3)


class Clock(Model):
    """dx/dt = 1: after a rollout x is the time that was integrated."""

    def vector_field(
        self, t: float, state: PyTree, args: PyTree | None = None
    ) -> PyTree:
        return Scalar(x=jnp.ones_like(state.x))

    def apply_boundary_conditions(self, state: PyTree) -> PyTree:
        return state


def test_the_clock_does_not_drift_in_single_precision():
    """Four months of 901 s steps end at n Δt, to the rounding of one number."""
    seen = []

    class Recorder(Clock):
        def step(self, state, dt, *, t0=0.0, **kw):
            return Scalar(x=jnp.stack([t0, dt]))

    n_steps = 12_000
    with jax.enable_x64(False):
        seen = rollout(Recorder(), Scalar(x=jnp.zeros(2)), dt=901.0, n_steps=n_steps).x
    start, length = np.asarray(seen, dtype=np.float64).T
    want = 901.0 * np.arange(n_steps)
    # the spacing of float32 at 1.08e7 is one second
    np.testing.assert_allclose(start, want, atol=1.0)
    # a model with a step of its own gets the step as it was given
    np.testing.assert_array_equal(length, 901.0)


def test_the_solves_add_up_where_a_step_is_near_the_rounding_of_the_time():
    """At 1e6 s float32 is spaced by 0.0625 s, so adding 0.1 s adds 0.125 s."""
    with jax.enable_x64(False):
        states = rollout(Clock(), Scalar(x=jnp.zeros(())), dt=0.1, n_steps=100, t0=1e6)
        last = float(states.x[-1])
    assert last == pytest.approx(10.0, abs=0.0625)


def test_the_steps_of_a_rollout_add_up_to_its_window():
    trajectory = rollout(Clock(), Scalar(x=jnp.zeros(())), dt=0.1, n_steps=50)
    np.testing.assert_allclose(trajectory.x, 0.1 * np.arange(1, 51), rtol=1e-6)
