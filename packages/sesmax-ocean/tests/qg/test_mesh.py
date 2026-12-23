"""The barotropic QG model on a mesh, against exact solutions and the one on a grid."""

from __future__ import annotations

import dataclasses
import sys
from typing import Any

import diffrax as dfx
import equinox as eqx
import jax
import jax.numpy as jnp
import meshax as mx
import numpy as np
import pytest
from meshax import build

from sesmax_core.component import AssertionFailedError
from sesmax_ocean.checks import check_pv_inversion
from sesmax_ocean.errors import GeometryError
from sesmax_ocean.eval import compute_eval_metrics
from sesmax_ocean.meshes import basin_mesh
from sesmax_ocean.qg import (
    BarotropicMeshQG,
    BarotropicMeshQGState,
    BarotropicQG,
    BarotropicQGState,
)
from sesmax_ocean.resolution import check_munk_width


SIDE = 1.0e6
SQUARE = SIDE * np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
GYRE = {"lateral_viscosity": 2.0e3, "bottom_drag": 1.0e-7, "wind_amplitude": 1.0e-12}


@pytest.fixture(autouse=True)
def _float64():
    """float64 for every thread: JAX runs the inversion's callback on its own."""
    before = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", before)


def _model(coast: float = 1.0e5, **numbers: float) -> BarotropicMeshQG:
    return BarotropicMeshQG.create(basin_mesh(SQUARE, coast=coast), **numbers)


def _around_an_island(coast: float = 1.0e5) -> mx.TriMesh:
    return basin_mesh(SQUARE, coast=coast, islands=[0.35 * SIDE + 0.3 * SQUARE])


def _after(model: Any, state: Any, dt: float, n_steps: int = 10) -> Any:
    # two stages compile sooner than the default's six
    ys = model.integrate(state, t0=0.0, t1=n_steps * dt, dt=dt, solver=dfx.Heun()).ys
    return jax.tree.map(lambda leaf: leaf[-1], ys)


def _eddies(model: BarotropicMeshQG, scale: float = 1.0e-5) -> BarotropicMeshQGState:
    """A vorticity of a few modes, zero on the coast."""
    x, y = np.pi * model.mesh.vertices.T / SIDE
    q = np.sin(2 * x) * np.sin(y) + np.sin(x) * np.sin(3 * y)
    return model.apply_boundary_conditions(
        BarotropicMeshQGState(potential_vorticity=jnp.asarray(scale * q))
    )


def test_the_inversion_converges_to_a_known_streamfunction() -> None:
    """ψ = sin(πx/L) sin(2πy/L) has ∇²ψ = −5 (π/L)² ψ; the order is about two."""
    errors = []
    for coast in (1.0e5, 5.0e4):
        model = _model(coast)
        x, y = np.pi * model.mesh.vertices.T / SIDE
        psi = np.sin(x) * np.sin(2 * y)
        q = jnp.asarray(-5.0 * (np.pi / SIDE) ** 2 * psi)
        errors.append(np.abs(eqx.filter_jit(model._invert_pv)(q) - psi).max())
    # measured: 0.042 and 0.0079, a ratio of 5.3
    assert errors[1] < 1e-2
    assert errors[0] / errors[1] > 3.0


def test_a_rossby_wave_goes_west() -> None:
    """At rest but for ψ, ∂ₜq = −β ∂ₓψ: no wind, no friction and a weak flow."""
    model = _model(5.0e4)
    beta = float(model.consts.coriolis_gradient)
    x, y = np.pi * model.mesh.vertices.T / SIDE
    # weak enough for J(ψ, q) to be nothing beside βv
    q = -5.0 * (np.pi / SIDE) ** 2 * 1e-3 * np.sin(x) * np.sin(2 * y)
    tendency = model.vector_field(
        0.0, BarotropicMeshQGState(potential_vorticity=jnp.asarray(q))
    ).potential_vorticity
    exact = -beta * 1e-3 * np.pi / SIDE * np.cos(x) * np.sin(2 * y)
    inner = model.interior > 0.0
    error = np.abs(tendency - exact)[inner].max() / np.abs(exact).max()
    assert error < 0.05


def test_the_advection_moves_vorticity_and_makes_none() -> None:
    model = _model(5.0e4)
    state = _eddies(model)
    rate = model.dynamics(0.0, state).potential_vorticity
    weight = model.geometry.vertex_area
    total = state.potential_vorticity + model.beta_y
    size = np.sum(weight * np.abs(rate))
    assert abs(np.sum(weight * rate)) < 1e-12 * size
    # a centred flux without divergence keeps the square too
    assert abs(np.sum(weight * total * rate)) < 1e-12 * np.abs(total).max() * size


def test_friction_takes_energy_and_the_coast_is_held() -> None:
    model = _model(lateral_viscosity=2.0e3, bottom_drag=1.0e-7)
    state = _eddies(model)
    end = _after(model, state, 3600.0)
    before, after = (model.diagnose(s).invariants() for s in (state, end))
    assert after["kinetic_energy"] < before["kinetic_energy"]
    assert after["enstrophy"] < before["enstrophy"]
    on_coast = np.asarray(model.interior) == 0.0
    assert np.all(np.asarray(end.potential_vorticity)[on_coast] == 0.0)
    assert np.all(model.vector_field(0.0, end).potential_vorticity[on_coast] == 0.0)


@pytest.mark.slow
def test_the_double_gyre_is_that_of_the_grid() -> None:
    """Ten days from rest, with edges about as long as the cells are wide."""
    on_mesh = _model(SIDE / 24, **GYRE)
    on_grid = BarotropicQG.create(nx=24, ny=24, **GYRE)
    vertices = jnp.zeros(on_mesh.mesh.n_vertices)
    cells = jnp.zeros(on_grid.grid.shape)
    # 120 steps of two hours
    mesh_end = _after(on_mesh, BarotropicMeshQGState(vertices), 7200.0, 120)
    grid_end = _after(on_grid, BarotropicQGState(cells), 7200.0, 120)
    mesh, grid = on_mesh.diagnose(mesh_end), on_grid.diagnose(grid_end)
    # measured: 0.04 % and 0.06 % apart
    assert mesh.kinetic_energy == pytest.approx(float(grid.kinetic_energy), rel=0.01)
    assert mesh.streamfunction.max() == pytest.approx(
        float(grid.streamfunction.max()), rel=0.01
    )


def test_grad_reaches_the_wind_and_the_start() -> None:
    model = _model(2.0e5, **GYRE)

    @eqx.filter_jit
    def energy(amplitude: jax.Array, q: jax.Array) -> jax.Array:
        windy = eqx.tree_at(lambda m: m.params.wind_amplitude, model, amplitude)
        end = _after(windy, BarotropicMeshQGState(q), 7200.0, 5)
        return windy.diagnose(end).kinetic_energy

    q = _eddies(model, 1e-6).potential_vorticity
    tau = model.params.wind_amplitude
    by_tau, by_q = jax.grad(energy, argnums=(0, 1))(tau, q)
    step = 1e-3 * tau
    slope = (energy(tau + step, q) - energy(tau - step, q)) / (2 * step)
    # the energy is close to a quadratic of both, so the central slope is close too
    assert by_tau == pytest.approx(float(slope), rel=1e-6)
    along = 1e-3 * q
    slope = (energy(tau, q + along) - energy(tau, q - along)) / 2
    assert jnp.vdot(by_q, along) == pytest.approx(float(slope), rel=1e-6)


def test_an_ensemble_is_its_members() -> None:
    model = _model(2.0e5, **GYRE)
    members = jnp.stack([_eddies(model, s).potential_vorticity for s in (1e-6, 2e-6)])
    tendency = eqx.filter_vmap(
        lambda q: model.vector_field(0.0, BarotropicMeshQGState(q)).potential_vorticity
    )
    alone = model.vector_field(0.0, BarotropicMeshQGState(members[1]))
    np.testing.assert_allclose(
        tendency(members)[1], alone.potential_vorticity, rtol=1e-12, atol=1e-24
    )


def test_the_checks_and_metrics_read_it() -> None:
    model = _model(**GYRE)
    check_pv_inversion(None, model, tol=1e-10)
    metrics = compute_eval_metrics(model, _eddies(model))
    assert set(metrics) == {"invariant_kinetic_energy", "invariant_enstrophy"}
    # δ_M = (ν/β)^(1/3) = 50 km, against edges of 100 km and more at the coast
    assert 1.0e5 <= model.coast_spacing < 1.3e5
    with pytest.raises(AssertionFailedError):
        check_munk_width(None, model)


def test_an_open_boundary_is_refused() -> None:
    covering = build.triangulate(build.lattice((0.0, 0.0, SIDE, SIDE), 1.0e5))
    with pytest.raises(GeometryError, match="boundaries tagged"):
        BarotropicMeshQG.create(covering)


def test_no_flow_crosses_an_island() -> None:
    model = BarotropicMeshQG.create(_around_an_island(), **GYRE)
    assert len(mx.boundary_loops(model.mesh)) == 2
    end = _after(model, _eddies(model), 3600.0)
    psi = np.asarray(model.diagnose(end).streamfunction)
    on_coast = np.asarray(model.interior) == 0.0
    assert np.all(psi[on_coast] == 0.0)
    assert np.abs(psi).max() > 0.0


def test_the_extra_is_named_when_it_is_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    mesh = basin_mesh(SQUARE, coast=2.5e5)
    monkeypatch.setitem(sys.modules, "meshax", None)
    with pytest.raises(ImportError, match=r"sesmax-ocean\[mesh\]"):
        BarotropicMeshQG.create(mesh)


def test_the_state_has_the_field_of_the_grid_s() -> None:
    names = [
        [field.name for field in dataclasses.fields(state)]
        for state in (BarotropicMeshQGState, BarotropicQGState)
    ]
    assert names[0] == names[1]
    assert BarotropicMeshQGState.scale_kinds == BarotropicQGState.scale_kinds
