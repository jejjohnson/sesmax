"""Tests for ``NonlinearShallowWater2D.from_reduced_gravity``.

The factory is ``create`` with ``g`` set to the reduced gravity and ``H0`` to
the depth of the upper layer, so its model must equal that one exactly and its
gravity waves must travel at ``sqrt(g' H)``.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sesmax_ocean.swm import NonlinearShallowWater2D, NonlinearSW2DState


# The defaults of the first interface below the surface in
# MultilayerShallowWater2D.create.
G_PRIME, H = 0.025, 400.0


def _random_state(model, key):
    shape = (model.grid.Ny, model.grid.Nx)
    kh, ku, kv = jax.random.split(key, 3)
    return model.apply_boundary_conditions(
        NonlinearSW2DState(
            thickness=H + jax.random.normal(kh, shape),
            zonal_velocity=0.1 * jax.random.normal(ku, shape),
            meridional_velocity=0.1 * jax.random.normal(kv, shape),
        )
    )


def _gravity_wave_speed(model):
    """The phase speed of the longest x-wave, from the model's linearisation.

    At rest on an f-plane with ``f0 = 0``, applying the linearised tendency
    twice to a thickness wave ``cos(k x)`` gives ``-c**2 k_eff**2`` times it,
    with ``k_eff = 2 sin(k dx / 2) / dx`` the wavenumber of the C-grid
    differences. The factor is fitted by least squares over the interior.
    """
    grid = model.grid
    zeros = jnp.zeros((grid.Ny, grid.Nx))
    rest = NonlinearSW2DState(
        thickness=zeros + model.consts.mean_depth,
        zonal_velocity=zeros,
        meridional_velocity=zeros,
    )

    def tangent(direction):
        def tendency(state):
            return model.vector_field(0.0, model.apply_boundary_conditions(state))

        return jax.jvp(tendency, (rest,), (direction,))[1]

    dx = grid.spacing("x")
    k = 2.0 * np.pi / grid.Lx
    x = jnp.arange(grid.Nx) * dx
    dh = jnp.broadcast_to(jnp.cos(k * x + 0.3), (grid.Ny, grid.Nx))
    twice = tangent(
        tangent(
            NonlinearSW2DState(
                thickness=dh, zonal_velocity=zeros, meridional_velocity=zeros
            )
        )
    ).thickness
    interior = (slice(1, -1), slice(1, -1))
    k_eff = 2.0 * np.sin(k * dx / 2.0) / dx
    wave = np.asarray(dh[interior], dtype=float)
    factor = -np.vdot(np.asarray(twice[interior], dtype=float), wave) / np.vdot(
        wave, wave
    )
    return float(np.sqrt(factor)) / k_eff


class TestFromReducedGravity:
    def test_sets_gravity_and_depth(self):
        model = NonlinearShallowWater2D.from_reduced_gravity(G_PRIME, H, nx=8, ny=8)
        assert model.consts.gravity == G_PRIME
        assert model.consts.mean_depth == H

    @pytest.mark.slow
    def test_equals_create_with_g_prime_and_H(self):
        kw = {"nx": 16, "ny": 16, "lateral_viscosity": 10.0, "bc": "wall"}
        model = NonlinearShallowWater2D.from_reduced_gravity(G_PRIME, H, **kw)
        reference = NonlinearShallowWater2D.create(g=G_PRIME, mean_depth=H, **kw)
        state = _random_state(model, jax.random.key(0))
        got = model.vector_field(0.0, state)
        expected = reference.vector_field(0.0, state)
        for name in ("thickness", "zonal_velocity", "meridional_velocity"):
            np.testing.assert_array_equal(getattr(got, name), getattr(expected, name))

    @pytest.mark.parametrize("name", ["g", "mean_depth"])
    def test_rejects_what_it_sets(self, name):
        with pytest.raises(ValueError, match=name):
            NonlinearShallowWater2D.from_reduced_gravity(G_PRIME, H, **{name: 1.0})

    @pytest.mark.parametrize(("g_prime", "depth"), [(0.0, H), (G_PRIME, -1.0)])
    def test_rejects_non_positive(self, g_prime, depth):
        with pytest.raises(ValueError, match="must be a finite positive number"):
            NonlinearShallowWater2D.from_reduced_gravity(g_prime, depth)

    @pytest.mark.slow
    def test_waves_travel_at_sqrt_g_prime_H(self):
        """The step bound dx/c grows by sqrt(g/g') against the full gravity."""
        kw = {"nx": 16, "ny": 8, "coriolis_parameter": 0.0}
        reduced = NonlinearShallowWater2D.from_reduced_gravity(G_PRIME, H, **kw)
        full = NonlinearShallowWater2D.create(g=9.81, mean_depth=H, **kw)
        c_reduced = _gravity_wave_speed(reduced)
        c_full = _gravity_wave_speed(full)
        np.testing.assert_allclose(c_reduced, np.sqrt(G_PRIME * H), rtol=1e-5)
        np.testing.assert_allclose(
            c_full / c_reduced, np.sqrt(9.81 / G_PRIME), rtol=1e-5
        )
