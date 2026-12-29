"""The initial conditions and test cases of the ocean models (sesmax#145).

The balanced starts satisfy ``f u = -g ∂h/∂y`` on the C-grid, the generators
give the fields their docstrings describe, they go through ``jax.jit``, and the
starts the scenarios use are these functions.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from gridax import BC, CartesianCGrid2D, Extrapolation, GridOps, fill_ghosts

from sesmax_ocean.initial_conditions import (
    add_random_noise,
    at_rest,
    flat,
    gaussian_blob,
    gaussian_mountain,
    geostrophic_balance,
    random_vorticity,
    step_function,
    uniform_westerly,
    zonal_jet,
)


F0, G = 1.0e-4, 9.81
INTERIOR = (slice(1, -1), slice(1, -1))


@pytest.fixture(autouse=True, scope="module")
def _float64():
    with jax.enable_x64(True):
        yield


@pytest.fixture(scope="module")
def grid() -> CartesianCGrid2D:
    with jax.enable_x64(True):
        return CartesianCGrid2D.from_interior(16, 12, 1.6e6, 1.2e6)


def test_a_uniform_westerly_is_in_geostrophic_balance(grid) -> None:
    h, u, v = uniform_westerly(grid, H0=500.0, U=0.2, f0=F0, g=G)
    balanced_u, balanced_v = geostrophic_balance(h, F0, G, grid)
    np.testing.assert_allclose(balanced_u[INTERIOR], u[INTERIOR], rtol=1e-12)
    np.testing.assert_allclose(balanced_v[INTERIOR], 0.0, atol=1e-15)
    assert float(jnp.abs(v).max()) == 0.0


def test_the_balanced_velocity_satisfies_f_u_equals_minus_g_dh_dy(grid) -> None:
    h = gaussian_blob(grid, H0=500.0, amplitude=2.0, center=(8.0e5, 6.0e5), width=2.0e5)
    _, Y = jnp.meshgrid(
        jnp.arange(grid.Nx) * grid.spacing("x"), jnp.arange(grid.Ny) * grid.spacing("y")
    )
    f = F0 + 2.0e-11 * Y
    u, v = geostrophic_balance(h, f, G, grid)
    ops = GridOps(grid)
    linear = BC(x=Extrapolation(1), y=Extrapolation(1))

    def derivative(axis: str, face: str, other: str):
        filled = fill_ghosts(h, grid, linear, stagger="T")
        across = ops.difference(filled, axis=axis, src="T", dst=face)
        across = fill_ghosts(across, grid, linear, stagger=face)
        return ops.interpolate(across, src=face, dst=other)

    dh_dy = derivative("y", "V", "U")
    dh_dx = derivative("x", "U", "V")
    f = fill_ghosts(f, grid, linear, stagger="T")
    f_u = ops.interpolate(f, src="T", dst="U")
    f_v = ops.interpolate(f, src="T", dst="V")
    np.testing.assert_allclose(
        (f_u * u)[INTERIOR], (-G * dh_dy)[INTERIOR], rtol=1e-12, atol=1e-20
    )
    np.testing.assert_allclose(
        (f_v * v)[INTERIOR], (G * dh_dx)[INTERIOR], rtol=1e-12, atol=1e-20
    )
    # With f > 0 the flow turns clockwise about a high, so u is eastward north
    # of the centre.
    north = int(jnp.argmin(jnp.abs(Y[:, 0] - 8.0e5)))
    assert float(u[north, 8]) > 0.0


def test_the_height_fields(grid) -> None:
    h, u, v = at_rest(grid, 250.0)
    assert h.shape == grid.shape and float(jnp.abs(h - 250.0).max()) == 0.0
    assert float(jnp.abs(u).max()) == float(jnp.abs(v).max()) == 0.0
    jet_u, jet_v = zonal_jet(grid, speed=1.0, width=1.0e5, perturbation=0.0)
    # the axis is a line of the grid, half a cell from the nearest centres
    assert float(jet_u.max()) == pytest.approx(np.exp(-0.5 * 0.5**2))
    assert float(jnp.abs(jet_v).max()) == 0.0
    step = step_function(grid, H0=1.0, amplitude=0.5, x0=8.0e5)
    assert set(np.unique(np.asarray(step)).tolist()) == {1.0, 1.5}
    assert float(step[5, 0]) == 1.5 and float(step[5, -1]) == 1.0


def test_the_starts_are_centred_in_the_basin(grid) -> None:
    """Mirror images about the middle, where the first cell is half a cell in."""
    middle = (grid.Lx / 2, grid.Ly / 2)
    h = gaussian_blob(grid, H0=500.0, amplitude=2.0, center=middle, width=2.0e5)
    h = h[INTERIOR]
    np.testing.assert_allclose(h, h[::-1, ::-1], rtol=1e-14)
    westerly, _, _ = uniform_westerly(grid, H0=500.0, U=0.2, f0=F0, g=G)
    np.testing.assert_allclose(westerly[INTERIOR].mean(), 500.0, rtol=1e-14)
    u, v = zonal_jet(grid, speed=1.0, width=1.0e5, perturbation=0.1)
    np.testing.assert_allclose(u[INTERIOR], u[INTERIOR][::-1], rtol=1e-12)
    # v is on the northern faces, the walls included
    np.testing.assert_allclose(v[:-1], v[:-1][::-1], rtol=1e-12)


def test_the_topographies(grid) -> None:
    assert float(jnp.abs(flat(grid)).max()) == 0.0
    mountain = gaussian_mountain(grid, height=300.0, center=(8.0e5, 6.0e5), width=1.0e5)
    # the peak is on a corner of the grid, half a cell from four centres
    nearest = 300.0 * np.exp(-0.5 * 2 * 0.5**2)
    assert float(mountain.max()) == pytest.approx(nearest)
    assert float(mountain.min()) >= 0.0


def test_the_random_vorticity_has_its_amplitude_and_zero_walls(grid) -> None:
    q = random_vorticity(grid, amplitude=1.0e-5, k_peak=4.0, k_width=1.0, seed=3)
    rms = float(jnp.sqrt(jnp.mean(q[INTERIOR] ** 2)))
    assert rms == pytest.approx(1.0e-5, rel=1e-12)
    assert float(jnp.abs(q[:, 0]).max()) == float(jnp.abs(q[0]).max()) == 0.0


def test_the_noise_has_its_amplitude() -> None:
    noisy = add_random_noise(jnp.zeros((200, 200)), 0.1, jax.random.key(0))
    # 40 000 independent draws: the sample std has a relative standard error of
    # 1/sqrt(2 n) = 0.35 %, so 2 % is more than five standard errors.
    assert float(noisy.std()) == pytest.approx(0.1, rel=0.02)


def test_the_generators_go_through_jit(grid) -> None:
    @jax.jit
    def start(amplitude: jax.Array, key: jax.Array):
        h = gaussian_blob(
            grid, H0=500.0, amplitude=amplitude, center=(8.0e5, 6.0e5), width=2.0e5
        )
        u, v = geostrophic_balance(h, F0, G, grid)
        return add_random_noise(h, 1.0e-3, key), u, v

    h, u, v = start(jnp.asarray(2.0), jax.random.key(0))
    assert h.shape == u.shape == v.shape == grid.shape
    assert bool(jnp.isfinite(u).all())
