"""The chaotic two-tier Lorenz-96 case and its recorded growth rate (sesmax#260)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

import sesmax_testing as sxt
from sesmax_core.train import rollout


#: building the case spins the model up for 1,000 units of time
pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def case():
    with jax.enable_x64(True):
        yield sxt.lorenz96_two_tier()


def _growth_rate(x, *, n_intervals=200, interval=0.5, dt=0.01, size=1e-8):
    """lambda of the coarse model: the mean log growth of a renormalised difference."""
    coarse = sxt.Lorenz96.create(F=20.0)
    n_steps = round(interval / dt)
    advance = jax.jit(
        lambda s: rollout(coarse, sxt.L96State(x=s), dt=dt, n_steps=n_steps).x[-1]
    )
    direction = jax.random.normal(jax.random.key(0), x.shape)
    a, b = x, x + size * direction / jnp.linalg.norm(direction)
    total = 0.0
    for _ in range(n_intervals):
        a, b = advance(a), advance(b)
        difference = b - a
        norm = jnp.linalg.norm(difference)
        total += float(jnp.log(norm / size))
        b = a + size * difference / norm
    return total / (n_intervals * interval)


def test_the_case_is_the_chaotic_regime_on_its_attractor(case):
    assert case.state.x.shape == (36,)
    assert case.state.y.shape == (360,)
    assert float(case.model.params.F) == 20.0
    assert bool(jnp.all(jnp.isfinite(case.state.y)))
    assert "fast index first" in sxt.lorenz96_two_tier.__doc__
    assert "F = 20" in sxt.lorenz96_two_tier.__doc__


def test_the_growth_rate_is_positive_and_recorded(case):
    """A fresh estimate from the case's slow variables matches the record.

    The record is a mean over 1,000 units of time. Estimates over 100 units
    spread from 4.54 to 4.89 (standard deviation 0.11), so this one runs over
    400 units, whose spread is half that, and 0.15 is about three times it;
    from the case's state it gives 4.66.
    """
    assert case.growth_rate is not None and case.growth_rate > 0.0
    with jax.enable_x64(True):
        measured = _growth_rate(case.state.x, n_intervals=800)
    assert measured == pytest.approx(case.growth_rate, abs=0.15)


def test_the_residual_in_closed_form_with_the_fast_index_first(case):
    """-(h c / b) sum_j Y_{j,k} equals R f(x) - f_c(R x)."""
    with jax.enable_x64(True):
        x, y = case.state.x, case.state.y
        full = case.model.vector_field(0.0, case.state).x
        coarse = sxt.Lorenz96.create(F=20.0).vector_field(0.0, sxt.L96State(x=x)).x
        closed = -(1.0 * 10.0 / 10.0) * y.reshape(10, 36).sum(axis=0)
        assert float(jnp.max(jnp.abs(closed - (full - coarse)))) <= 3e-14
        other = -y.reshape(36, 10).sum(axis=1)
        assert float(jnp.max(jnp.abs(other - (full - coarse)))) > 1e-3
