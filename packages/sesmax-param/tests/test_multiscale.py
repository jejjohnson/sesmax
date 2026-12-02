"""The residual s(x) = R f(x) - f_c(R x) (sesmax#267) on the two-tier Lorenz-96."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np

from sesmax_param import residual
from sesmax_testing import L96State, L96TState, Lorenz96, Lorenz96t


K, J, F, H, B, C = 36, 10, 20.0, 1.0, 10.0, 10.0


def _keep_slow(state: L96TState) -> L96State:
    return L96State(x=state.x)


def _states(n: int) -> L96TState:
    kx, ky = jr.split(jr.key(0))
    return L96TState(x=5.0 * jr.normal(kx, (n, K)), y=0.5 * jr.normal(ky, (n, J * K)))


def _round_off(x: jax.Array) -> float:
    """A bound on the round-off of a tendency of size |x|² in the dtype of x."""
    return 64.0 * float(jnp.finfo(x.dtype).eps) * float(jnp.max(x**2) + F)


def _two_tier_residual():
    fine = Lorenz96t.create(F=F, h=H, b=B, c=C)
    return residual(fine, Lorenz96.create(F=F), _keep_slow)


def test_two_tier_residual_is_the_coupling_term() -> None:
    states = _states(8)
    s = jax.vmap(_two_tier_residual())(states)
    closed = -(H * C / B) * states.y.reshape(8, J, K).sum(axis=1)
    assert s.x.shape == (8, K)
    np.testing.assert_allclose(s.x, closed, rtol=0.0, atol=_round_off(states.x))


def test_the_other_layout_of_the_fast_variables_is_wrong() -> None:
    states = _states(4)
    s = jax.vmap(_two_tier_residual())(states)
    wrong = -(H * C / B) * states.y.reshape(4, K, J).sum(axis=2)
    assert float(jnp.max(jnp.abs(s.x - wrong))) > 1.0


def test_identity_restriction_of_the_same_model_is_zero() -> None:
    model = Lorenz96t.create(F=F)
    state = jax.tree.map(lambda a: a[0], _states(1))
    s = residual(model, model, lambda x: x)(state)
    assert all(float(jnp.max(jnp.abs(leaf))) == 0.0 for leaf in jax.tree.leaves(s))


def test_a_known_closure_is_recovered() -> None:
    """f = f_c + c, so s = c for a closure c of the kept state."""
    coarse = Lorenz96.create(F=F)
    closure = lambda x: 0.3 - 0.2 * x + 0.01 * x**3
    fine = lambda st: L96State(x=coarse.vector_field(0.0, st).x + closure(st.x))
    state = L96State(x=_states(1).x[0])
    s = eqx.filter_jit(residual(fine, coarse, lambda x: x))(state)
    np.testing.assert_allclose(
        s.x, closure(state.x), rtol=0.0, atol=_round_off(state.x)
    )


def test_gradient_reaches_the_coarse_parameters() -> None:
    """ds/dF of the coarse model is -1 per kept variable."""
    states = jax.tree.map(lambda a: a[0], _states(1))
    fine = Lorenz96t.create(F=F)

    def total(coarse: Lorenz96) -> jax.Array:
        return jnp.sum(residual(fine, coarse, _keep_slow)(states).x)

    grads = eqx.filter_grad(total)(Lorenz96.create(F=F))
    np.testing.assert_allclose(grads.params.F, -float(K))
