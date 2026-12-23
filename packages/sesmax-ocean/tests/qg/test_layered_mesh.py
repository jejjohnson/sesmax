"""The multilayer QG model on a mesh, against exact solutions and the one on a grid."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import meshax as mx
import numpy as np
import pytest

from sesmax_core.component import AssertionFailedError
from sesmax_ocean.errors import ConfigurationError
from sesmax_ocean.meshes import basin_mesh
from sesmax_ocean.qg import (
    BaroclinicMeshQG,
    BaroclinicMeshQGState,
    BaroclinicQG,
    BaroclinicQGState,
)
from sesmax_ocean.resolution import check_deformation_radius


SIDE = 1.0e6
SQUARE = SIDE * np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
GYRE = {"lateral_viscosity": 2.0e3, "bottom_drag": 1.0e-7, "wind_amplitude": 1.0e-9}


@pytest.fixture(autouse=True)
def _float64() -> Iterator[None]:
    """float64 for every thread: JAX runs the inversion's callback on its own."""
    before = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", before)


def _around_an_island(**numbers: Any) -> BaroclinicMeshQG:
    mesh = basin_mesh(SQUARE, coast=1.0e5, islands=[0.35 * SIDE + 0.3 * SQUARE])
    return BaroclinicMeshQG.create(mesh, **numbers)


def _random(model: BaroclinicMeshQG) -> BaroclinicMeshQGState:
    q = 1e-5 * jax.random.normal(jax.random.key(0), (3, model.mesh.n_vertices))
    return model.apply_boundary_conditions(BaroclinicMeshQGState(q))


def _stretching(model: Any) -> np.ndarray:
    """f₀² A, from the layers and not from the modes."""
    H, g_prime = (np.asarray(x) for x in (model.strat.H, model.strat.g_prime))
    A = np.zeros((len(H), len(H)))
    for k, g in enumerate(g_prime):
        # the interface on top of layer k
        A[k, k] += 1.0 / (H[k] * g)
        if k > 0:
            A[k - 1, k - 1] += 1.0 / (H[k - 1] * g)
            A[k - 1, k] -= 1.0 / (H[k - 1] * g)
            A[k, k - 1] -= 1.0 / (H[k] * g)
    return float(model.consts.coriolis_parameter) ** 2 * A


def test_the_inversion_is_that_of_the_matrix_of_the_water() -> None:
    """(∇² − f₀² A) ψ = q vertex by vertex, by a dense solve that knows no modes."""
    model = _around_an_island(keep_volume=False)
    q = np.asarray(_random(model).potential_vorticity)
    wet = np.asarray(model.interior) > 0.0
    laplacian = np.asarray(mx.laplacian(np.eye(wet.size), model.geometry, at="vertex"))
    # one row per field, so the matrix is the transpose
    laplacian = laplacian.T[np.ix_(wet, wet)]
    matrix = np.kron(np.eye(3), laplacian) - np.kron(
        _stretching(model), np.eye(wet.sum())
    )
    expected = np.linalg.solve(matrix, q[:, wet].ravel()).reshape(3, -1)
    psi = np.asarray(model._invert_pv(jnp.asarray(q)))
    np.testing.assert_allclose(psi[:, wet], expected, rtol=1e-8, atol=1e-6)
    assert not psi[:, ~wet].any()


def test_the_inversion_keeps_the_volumes() -> None:
    """∫ ψₖ dA = 0, ψₖ is one number on the coasts, and q is still the PV of ψ."""
    model = _around_an_island()
    q = _random(model).potential_vorticity
    psi = model._invert_pv(q)
    area = np.asarray(model.geometry.vertex_area)
    volumes, size = (
        np.abs(psi * area).sum(1) if a else np.abs((psi * area).sum(1)) for a in (0, 1)
    )
    assert np.all(volumes < 1e-11 * size)
    wet = np.asarray(model.interior) > 0.0
    coast = np.asarray(psi)[:, ~wet]
    np.testing.assert_allclose(coast, np.broadcast_to(coast[:, :1], coast.shape))
    assert np.abs(coast).min() > 0.0
    stretching = _stretching(model) @ np.asarray(psi)
    pv = np.asarray(mx.laplacian(psi, model.geometry, at="vertex")) - stretching
    np.testing.assert_allclose(pv[:, wet], q[:, wet], rtol=1e-6, atol=1e-13)
    # on the coast ζ = 0, which is what the tendency reads
    np.testing.assert_allclose(model._with_coast(q)[:, ~wet], -stretching[:, ~wet])


def test_the_advection_moves_vorticity_and_makes_none() -> None:
    model = _around_an_island()
    state = _random(model)
    rate = model.dynamics(0.0, state).potential_vorticity
    weight = model.geometry.vertex_area
    size = np.sum(weight * np.abs(rate), axis=1)
    assert np.all(np.abs(np.sum(weight * rate, axis=1)) < 1e-12 * size)


def test_the_drag_is_on_the_bottom_and_the_coast_is_held() -> None:
    model = _around_an_island(**GYRE)
    state = _random(model)
    drag = np.asarray(model.drag(0.0, state).potential_vorticity)
    zeta = np.asarray(model.diagnose(state).relative_vorticity)
    np.testing.assert_allclose(drag[-1], -1.0e-7 * zeta[-1], rtol=1e-12)
    assert not drag[:-1].any()
    tendency = np.asarray(model.vector_field(0.0, state).potential_vorticity)
    assert not tendency[:, np.asarray(model.interior) == 0.0].any()


def test_a_derivative_in_the_coriolis_parameter() -> None:
    """Against a central difference of the same inversion, for f₀ ± δ."""
    model = _around_an_island()
    q = _random(model).potential_vorticity

    @eqx.filter_jit
    def loss(f0: jax.Array) -> jax.Array:
        there = eqx.tree_at(lambda m: m.consts.coriolis_parameter, model, f0)
        return jnp.sum((1e-4 * there._invert_pv(q)) ** 2)

    f0 = model.consts.coriolis_parameter
    step = 1e-4 * f0
    by_hand = (loss(f0 + step) - loss(f0 - step)) / (2.0 * step)
    assert jax.grad(loss)(f0) == pytest.approx(float(by_hand), rel=1e-5)


@pytest.mark.slow
def test_the_double_gyre_is_that_of_the_grid() -> None:
    """Ten days from rest, with edges about as long as the cells are wide."""
    on_mesh = BaroclinicMeshQG.create(basin_mesh(SQUARE, coast=SIDE / 24), **GYRE)
    on_grid = BaroclinicQG.create(nx=24, ny=24, Lx=SIDE, Ly=SIDE, **GYRE)
    ends = []
    for model, state in (
        (on_mesh, BaroclinicMeshQGState(jnp.zeros((3, on_mesh.mesh.n_vertices)))),
        (on_grid, BaroclinicQGState(jnp.zeros((3, *on_grid.grid.shape)))),
    ):
        ys = model.integrate(state, t0=0.0, t1=8.64e5, dt=3600.0).ys
        ends.append(model.diagnose(jax.tree.map(lambda leaf: leaf[-1], ys)))
    mesh, grid = ends
    np.testing.assert_allclose(mesh.kinetic_energy, grid.kinetic_energy, rtol=0.03)
    np.testing.assert_allclose(
        mesh.streamfunction.max(axis=1), grid.streamfunction.max(axis=(1, 2)), rtol=0.03
    )


def test_its_resolution_is_checked_against_the_longest_edge() -> None:
    model = _around_an_island()
    assert model.largest_spacing > model.smallest_spacing
    with pytest.raises(AssertionFailedError, match="L_d/dx"):
        check_deformation_radius(None, model)


def test_the_layers_agree_in_number() -> None:
    with pytest.raises(ConfigurationError, match="one number per layer"):
        _around_an_island(H=(500.0, 3500.0))
