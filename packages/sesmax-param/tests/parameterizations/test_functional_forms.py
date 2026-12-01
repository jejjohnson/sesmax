"""Tests of the pointwise drag and relaxation, once the Layer 0 functions.

Moved from sesmax-core's ``tests/forcing_ops/test_forcing_functional.py``
with the same inputs and numbers; ``linear_drag_tendency``,
``quadratic_drag_tendency`` and ``rayleigh_tendency`` are now the terms
``LinearDrag``, ``QuadraticDrag`` and ``RayleighRelaxation`` without a grid
(sesmax#262), called through the adapters of ``param_calls``.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from param_calls import linear_drag_tendency, quadratic_drag_tendency, rayleigh_tendency


class TestLinearDragTendency:
    def test_scalar_coefficient(self):
        vel = jnp.array([[1.0, -2.0], [3.0, 0.0]])
        np.testing.assert_allclose(linear_drag_tendency(vel, r=0.1), -0.1 * vel)

    def test_spatially_varying_coefficient(self):
        vel = jnp.ones((3, 3))
        r = jnp.arange(9.0).reshape(3, 3)
        np.testing.assert_allclose(linear_drag_tendency(vel, r), -r)

    def test_opposes_flow(self):
        vel = jnp.array([2.0, -3.0, 0.5])
        dvel = linear_drag_tendency(vel, r=1e-3)
        assert bool((jnp.sign(dvel) == -jnp.sign(vel)).all())


class TestQuadraticDragTendency:
    def test_formula(self):
        vel = jnp.array([1.0, -2.0])
        speed = jnp.array([3.0, 4.0])
        dvel = quadratic_drag_tendency(vel, speed, cd=1e-3, h_bot=10.0)
        np.testing.assert_allclose(dvel, -1e-3 * speed * vel / 10.0, rtol=1e-12)

    def test_quadratic_scaling(self):
        """For 1-D flow (speed = |vel|) doubling vel quadruples the drag."""
        vel = jnp.array([0.5, -1.5])
        d1 = quadratic_drag_tendency(vel, jnp.abs(vel), cd=2e-3, h_bot=5.0)
        d2 = quadratic_drag_tendency(2 * vel, jnp.abs(2 * vel), cd=2e-3, h_bot=5.0)
        np.testing.assert_allclose(d2, 4.0 * d1, rtol=1e-12)

    def test_opposes_flow(self):
        vel = jnp.array([2.0, -3.0])
        dvel = quadratic_drag_tendency(vel, jnp.abs(vel), cd=1e-3, h_bot=1.0)
        assert bool((jnp.sign(dvel) == -jnp.sign(vel)).all())


class TestRayleighTendency:
    def test_pure_damping(self):
        q = jnp.array([1.0, -2.0, 4.0])
        np.testing.assert_allclose(rayleigh_tendency(q, r=0.25), -0.25 * q)

    def test_relaxes_toward_reference(self):
        q = jnp.zeros((4, 4))
        q_ref = jnp.ones((4, 4))
        dq = rayleigh_tendency(q, r=1e-2, q_ref=q_ref)
        np.testing.assert_allclose(dq, 1e-2)

    def test_zero_at_reference(self):
        q = jnp.linspace(0.0, 1.0, 5)
        np.testing.assert_allclose(rayleigh_tendency(q, r=3.0, q_ref=q), 0.0)

    def test_scalar_reference(self):
        q = jnp.array([2.0])
        np.testing.assert_allclose(rayleigh_tendency(q, r=1.0, q_ref=0.5), -1.5)


class TestJaxTransforms:
    def test_jit(self):
        vel = jnp.ones((5, 5))
        out = jax.jit(linear_drag_tendency)(vel, 0.2)
        np.testing.assert_allclose(out, -0.2)

    def test_grad_wrt_coefficient(self):
        vel = jnp.array([1.0, 2.0, 3.0])

        def loss(r):
            return jnp.sum(linear_drag_tendency(vel, r))

        np.testing.assert_allclose(jax.grad(loss)(0.5), -6.0)

    def test_grad_wrt_drag_coefficient_quadratic(self):
        vel = jnp.array([2.0])

        def loss(cd):
            return jnp.sum(quadratic_drag_tendency(vel, jnp.abs(vel), cd, 4.0))

        np.testing.assert_allclose(jax.grad(loss)(1.0), -1.0)

    def test_vmap_over_layers(self):
        q = jnp.ones((3, 4, 4))
        r = jnp.array([1.0, 2.0, 3.0])
        dq = jax.vmap(rayleigh_tendency)(q, r)
        np.testing.assert_allclose(dq[:, 0, 0], -r)
