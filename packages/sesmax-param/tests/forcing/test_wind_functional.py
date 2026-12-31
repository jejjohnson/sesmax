"""Tests for the raw wind-stress primitives.

Moved from sesmax-core's ``tests/forcing_ops/test_forcing_functional.py``,
whose drag and damping classes went to ``parameterizations/`` (sesmax#262).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from gridax.stencils import interior

from sesmax_param.forcing import bulk_wind_stress, wind_stress_tendency


class TestWindStressTendency:
    def test_scalar_normalization(self):
        tau = 0.1 * jnp.ones((4, 5))
        du = wind_stress_tendency(tau, rho0=1025.0, dz_top=50.0)
        assert du.shape == tau.shape
        np.testing.assert_allclose(du, 0.1 / (1025.0 * 50.0), rtol=1e-12)

    def test_spatially_varying_thickness(self):
        tau = jnp.ones((2, 3))
        dz = jnp.arange(1.0, 7.0).reshape(2, 3)
        du = wind_stress_tendency(tau, rho0=2.0, dz_top=dz)
        np.testing.assert_allclose(du, 1.0 / (2.0 * dz), rtol=1e-12)

    def test_linear_in_stress(self):
        tau = jnp.linspace(-1.0, 1.0, 7)
        du = wind_stress_tendency(tau, rho0=1000.0, dz_top=10.0)
        du2 = wind_stress_tendency(2.0 * tau, rho0=1000.0, dz_top=10.0)
        np.testing.assert_allclose(du2, 2.0 * du, rtol=1e-12)

    def test_power_user_pattern(self):
        """Interior slice -> primitive -> interior() pad back."""
        u = jnp.zeros((6, 7))
        tau_on_u = jnp.ones((6, 7))
        du = interior(wind_stress_tendency(tau_on_u[1:-1, 1:-1], 1.0, 2.0), u)
        assert du.shape == u.shape
        np.testing.assert_allclose(du[1:-1, 1:-1], 0.5)
        np.testing.assert_allclose(du[0], 0.0)
        np.testing.assert_allclose(du[:, -1], 0.0)


class TestBulkWindStress:
    def test_it_is_along_the_wind_and_grows_with_its_square(self):
        tau_x, tau_y = bulk_wind_stress(
            jnp.array([3.0, 6.0]), jnp.array([-4.0, -8.0]), 1e-3, air_density=1.25
        )
        np.testing.assert_allclose(tau_x, [0.01875, 0.075], rtol=1e-6)
        np.testing.assert_allclose(tau_y, [-0.025, -0.1], rtol=1e-6)

    def test_grad_is_zero_at_rest(self):
        slope = jax.grad(lambda u: bulk_wind_stress(u, 0.0 * u, 1e-3)[0])(0.0)
        assert float(slope) == 0.0
