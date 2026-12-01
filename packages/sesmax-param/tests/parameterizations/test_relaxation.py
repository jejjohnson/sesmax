"""Tests of the pointwise linear drag and Rayleigh relaxation.

Moved from sesmax-core's ``tests/forcing_ops/test_relaxation.py`` with the
same inputs and numbers; ``linear_drag`` and ``rayleigh_relaxation`` are now
``LinearDrag`` and ``RayleighRelaxation`` (sesmax#262), called through the
adapters of ``param_calls``.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
from param_calls import layer_drag, sponge


class TestLinearDrag:
    def test_single_layer_2d(self):
        u = jnp.ones((8, 8))
        v = 2.0 * jnp.ones((8, 8))
        du, dv = layer_drag(u, v, coef=0.1)
        np.testing.assert_allclose(du, -0.1, atol=1e-12)
        np.testing.assert_allclose(dv, -0.2, atol=1e-12)

    def test_only_selected_layer_drags(self):
        u = jnp.ones((3, 8, 8))
        du, _ = layer_drag(u, u, coef=0.5)
        assert bool((du[0] == 0).all()) and bool((du[1] == 0).all())
        np.testing.assert_allclose(du[-1], -0.5, atol=1e-12)

    def test_layer_index_selectable(self):
        u = jnp.ones((3, 4, 4))
        du, _ = layer_drag(u, u, coef=1.0, layer=0)
        np.testing.assert_allclose(du[0], -1.0, atol=1e-12)
        assert bool((du[1:] == 0).all())

    def test_nan_in_an_undragged_layer_gives_an_exact_zero(self):
        # The old linear_drag(..., layer=) left land (NaN) above the bottom out.
        u = jnp.ones((3, 4, 4)).at[0, 1, 1].set(jnp.nan)
        du, _ = layer_drag(u, u, coef=0.5)
        np.testing.assert_array_equal(du[:-1], 0.0)
        np.testing.assert_allclose(du[-1], -0.5, atol=1e-12)

    def test_opposes_velocity(self):
        u = jnp.array([[2.0, -3.0]])
        du, _ = layer_drag(u, u, coef=0.25)
        # drag always points opposite the flow
        assert bool((jnp.sign(du) == -jnp.sign(u)).all())


class TestRayleighRelaxation:
    def test_restores_toward_reference(self):
        x = jnp.zeros((6, 6))
        x_ref = jnp.ones((6, 6))
        dx = sponge(x, x_ref, coef=1e-2, weight=1.0)
        np.testing.assert_allclose(dx, 1e-2, atol=1e-12)

    def test_zero_at_reference(self):
        x = jnp.full((6, 6), 3.0)
        dx = sponge(x, x, coef=0.5, weight=1.0)
        np.testing.assert_allclose(dx, 0.0, atol=1e-12)

    def test_weight_localises(self):
        x = jnp.zeros((4, 4))
        x_ref = jnp.ones((4, 4))
        weight = jnp.zeros((4, 4)).at[0, :].set(1.0)
        dx = sponge(x, x_ref, coef=1.0, weight=weight)
        assert bool((dx[0] != 0).all()) and bool((dx[1:] == 0).all())

    def test_drag_is_relaxation_to_zero(self):
        # linear_drag (single layer) is the x_ref = 0 special case.
        u = jnp.array([[1.0, -2.0, 3.0]])
        du, _ = layer_drag(u, u, coef=0.3)
        dx = sponge(u, jnp.zeros_like(u), coef=0.3, weight=1.0)
        np.testing.assert_allclose(du, dx, atol=1e-12)
