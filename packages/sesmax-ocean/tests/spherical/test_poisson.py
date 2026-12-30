"""The direct Poisson solve on a band of the sphere without land."""

from __future__ import annotations

import einx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from gridax import (
    BC,
    Dirichlet,
    Periodic,
    SphericalCGrid2D,
    area_weights,
    embed,
    fill_ghosts,
    interior,
    laplacian,
)
from reference import float64

from sesmax_ocean._src.spherical._poisson import solve_band_poisson


WALLS = BC(x=Periodic(), y=Dirichlet(0.0))


def _grid(num_lon: int, num_lat: int, south=-80.0, north=80.0) -> SphericalCGrid2D:
    return SphericalCGrid2D.from_interior(
        num_lon, num_lat, (0.0, 360.0), (south, north)
    )


def _laplacian(psi, grid):
    filled = fill_ghosts(embed(psi, grid), grid, WALLS, stagger="T")
    return interior(laplacian(filled, grid), grid)


def _noise(num_lat: int, num_lon: int, seed: int = 0):
    return jnp.asarray(np.random.default_rng(seed).normal(size=(num_lat, num_lon)))


@pytest.mark.parametrize(
    ("num_lon", "num_lat", "south", "north"),
    [(16, 8, -80.0, 80.0), (15, 9, -30.0, 70.0), (64, 32, -88.0, 88.0)],
    ids=["even", "odd-one-sided", "near-the-poles"],
)
def test_it_inverts_the_laplacian_of_gridax(num_lon, num_lat, south, north) -> None:
    with float64():
        grid = _grid(num_lon, num_lat, south, north)
        psi = _noise(num_lat, num_lon)
        recovered = solve_band_poisson(_laplacian(psi, grid), grid)
        np.testing.assert_allclose(recovered, psi, rtol=0.0, atol=1e-11)


def test_it_converges_to_a_solution_known_in_closed_form() -> None:
    """ψ = cos φ − cos 60° has ∇²ψ = −(cos 2φ / cos φ) / R², zero at 60° N and S."""
    errors = []
    with float64():
        for num_lat in (16, 32):
            grid = _grid(8, num_lat, -60.0, 60.0)
            latitude = jnp.asarray(grid.coords("y"))[1:-1]
            vorticity = -jnp.cos(2.0 * latitude) / jnp.cos(latitude) / grid.R**2
            expected = jnp.cos(latitude) - 0.5
            psi = solve_band_poisson(einx.id("y -> y x", vorticity, x=8), grid)
            errors.append(float(jnp.abs(psi[:, 0] - expected).max()))
    # second order: the error falls by four when the spacing halves
    assert errors[0] / errors[1] == pytest.approx(4.0, rel=0.1)


def test_it_is_symmetric_and_negative_with_the_cell_areas() -> None:
    """What conjugate gradients needs of it as a preconditioner."""
    with float64():
        grid = _grid(16, 8)
        weights = interior(area_weights(grid), grid)
        first, second = _noise(8, 16, 1), _noise(8, 16, 2)
        there = jnp.vdot(first, solve_band_poisson(second / weights, grid))
        back = jnp.vdot(second, solve_band_poisson(first / weights, grid))
        own = jnp.vdot(first, solve_band_poisson(first / weights, grid))
    assert float(there) == pytest.approx(float(back), rel=1e-12)
    assert float(own) < 0.0


def test_it_keeps_the_dtype_of_float32() -> None:
    psi = solve_band_poisson(jnp.ones((8, 16), jnp.float32), _grid(16, 8))
    assert psi.dtype == jnp.float32


def test_jit_and_vmap_agree_with_a_loop() -> None:
    with float64():
        grid = _grid(16, 8)
        batch = jnp.stack([_noise(8, 16, seed) for seed in range(3)])

        def solve(vorticity):
            return solve_band_poisson(vorticity, grid)

        loop = jnp.stack([solve(member) for member in batch])
        scale = float(jnp.abs(loop).max())
        mapped = jax.jit(jax.vmap(solve))(batch)
        np.testing.assert_allclose(mapped, loop, rtol=0.0, atol=1e-13 * scale)


def test_the_gradient_matches_central_differences() -> None:
    with float64():
        grid = _grid(16, 8)
        point, direction = _noise(8, 16, 3), _noise(8, 16, 4)

        def loss(vorticity):
            return jnp.sum((solve_band_poisson(vorticity, grid) / grid.R**2) ** 2)

        slope = float(jnp.vdot(jax.grad(loss)(point), direction))
        step = 1e-3
        ahead, behind = loss(point + step * direction), loss(point - step * direction)
    # the loss is quadratic, so a central difference is exact up to rounding
    assert slope == pytest.approx(float(ahead - behind) / (2.0 * step), rel=1e-9)
