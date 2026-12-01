"""Tests for ``SeasonalWindForcing``.

Moved from ``packages/sesmax-core/tests/core/test_forcing.py`` with the class
(sesmax#261); only the imports changed.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp

from sesmax_core import ForcingProtocol
from sesmax_param import SeasonalWindForcing


class DummyGrid(eqx.Module):
    """Minimal grid for testing."""

    nx: int = 10


# ---------------------------------------------------------------------------
# SeasonalWindForcing
# ---------------------------------------------------------------------------


class TestSeasonalWindForcing:
    def test_amplitude_at_t0(self):
        """At t=0 with phase=0, cos(0)=1, so result = tau0."""
        tau0 = jnp.array([1.0, 2.0, 3.0])
        forcing = SeasonalWindForcing(tau0=tau0, omega=2.0 * jnp.pi)
        result = forcing(t=0.0, grid=DummyGrid())
        assert jnp.allclose(result, tau0)

    def test_varies_with_time(self):
        """Result changes between t=0 and t=T/4."""
        tau0 = jnp.array(5.0)
        omega = 2.0 * jnp.pi  # period = 1
        forcing = SeasonalWindForcing(tau0=tau0, omega=omega)
        r0 = forcing(t=0.0, grid=DummyGrid())
        r_quarter = forcing(t=0.25, grid=DummyGrid())
        # cos(0) = 1, cos(pi/2) = 0
        assert jnp.isclose(r0, 5.0)
        assert jnp.isclose(r_quarter, 0.0, atol=1e-6)

    def test_phase_offset(self):
        """Phase shifts the cosine."""
        tau0 = jnp.array(1.0)
        forcing = SeasonalWindForcing(tau0=tau0, omega=2.0 * jnp.pi, phase=jnp.pi / 2)
        # cos(0 + pi/2) = 0
        result = forcing(t=0.0, grid=DummyGrid())
        assert jnp.isclose(result, 0.0, atol=1e-6)

    def test_grad_through_tau0(self):
        """jax.grad flows through the learnable tau0 amplitude."""

        def loss(forcing):
            return jnp.sum(forcing(t=0.0, grid=DummyGrid()) ** 2)

        tau0 = jnp.array([1.0, 2.0])
        forcing = SeasonalWindForcing(tau0=tau0, omega=1.0)
        grads = jax.grad(loss)(forcing)
        # d/d(tau0) sum((tau0 * cos(0))^2) = d/d(tau0) sum(tau0^2) = 2*tau0
        assert jnp.allclose(grads.tau0, 2.0 * tau0)

    def test_is_forcing_protocol(self):
        forcing = SeasonalWindForcing(tau0=jnp.array(1.0), omega=1.0)
        assert isinstance(forcing, ForcingProtocol)
