"""Tests for the 2D linear shallow water model.

somax's file (``tests/models/test_swm_2d.py`` at 9cb19b3) also tests the
nonlinear 2D model; that class moves with it to the ocean component.
"""

from __future__ import annotations

import dataclasses

import diffrax as dfx
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sesmax_core import Diagnostics, Model, Params, PhysConsts, State
from sesmax_testing import (
    LinearShallowWater2D,
    LinearSW2DDiagnostics,
    LinearSW2DParams,
    LinearSW2DPhysConsts,
    LinearSW2DState,
)


def _gaussian_2d(X, Y, mu_x, mu_y, sigma):
    return jnp.exp(-0.5 * (((X - mu_x) / sigma) ** 2 + ((Y - mu_y) / sigma) ** 2))


# ---------------------------------------------------------------------------
# LinearShallowWater2D
# ---------------------------------------------------------------------------


class TestLinearShallowWater2D:
    def test_is_somax_model(self):
        model = LinearShallowWater2D.create(nx=16, ny=16)
        assert isinstance(model, Model)

    def test_state_types(self):
        assert issubclass(LinearSW2DState, State)
        assert issubclass(LinearSW2DParams, Params)
        assert issubclass(LinearSW2DPhysConsts, PhysConsts)
        assert issubclass(LinearSW2DDiagnostics, Diagnostics)

    def test_vector_field_finite(self):
        model = LinearShallowWater2D.create(nx=16, ny=16, f0=1e-4)
        h0 = jnp.zeros((model.grid.Ny, model.grid.Nx))
        u0 = jnp.zeros_like(h0)
        v0 = jnp.zeros_like(h0)
        state0 = LinearSW2DState(h=h0 + 0.1, u=u0, v=v0)
        state0 = model.apply_boundary_conditions(state0)
        tendency = model.vector_field(0.0, state0)
        assert jnp.all(jnp.isfinite(tendency.h))
        assert jnp.all(jnp.isfinite(tendency.u))
        assert jnp.all(jnp.isfinite(tendency.v))

    def test_integrate(self):
        model = LinearShallowWater2D.create(nx=16, ny=16)
        h0 = jnp.zeros((model.grid.Ny, model.grid.Nx))
        state0 = LinearSW2DState(h=h0, u=jnp.zeros_like(h0), v=jnp.zeros_like(h0))
        sol = model.integrate(state0, t0=0.0, t1=100.0, dt=1.0)
        assert isinstance(sol, dfx.Solution)
        assert jnp.all(jnp.isfinite(sol.ys.h))

    def test_geostrophic_balance_small_tendency(self):
        """A geostrophically balanced state should have near-zero tendencies.

        For f-plane with h = h0 * exp(-(x-x0)^2 / (2*sigma^2)):
        Geostrophic balance: f*v = g * dh/dx, f*u = -g * dh/dy
        """
        f0, g, H0 = 1e-4, 9.81, 100.0
        nx, ny = 32, 32
        Lx = Ly = 1e6
        model = LinearShallowWater2D.create(
            nx=nx, ny=ny, Lx=Lx, Ly=Ly, g=g, f0=f0, H0=H0, bc="periodic"
        )
        x = jnp.arange(model.grid.Nx) * model.grid.spacing("x")
        y = jnp.arange(model.grid.Ny) * model.grid.spacing("y")
        X, Y = jnp.meshgrid(x, y)

        # Gaussian height perturbation
        sigma = Lx / 10.0
        h0 = 0.01 * _gaussian_2d(X, Y, Lx / 2, Ly / 2, sigma)
        # Geostrophic velocity: u = -(g/f0) * dh/dy, v = (g/f0) * dh/dx
        dh_dx = -(X - Lx / 2) / sigma**2 * h0
        dh_dy = -(Y - Ly / 2) / sigma**2 * h0
        u0 = -(g / f0) * dh_dy
        v0 = (g / f0) * dh_dx

        state0 = LinearSW2DState(h=h0, u=u0, v=v0)
        state0 = model.apply_boundary_conditions(state0)
        tendency = model.vector_field(0.0, state0)

        # Tendencies should be small relative to the fields
        s = (slice(2, -2), slice(2, -2))
        h_scale = float(jnp.max(jnp.abs(h0[s])))
        assert float(jnp.max(jnp.abs(tendency.h[s]))) < 0.5 * h_scale

    def test_diagnose(self):
        model = LinearShallowWater2D.create(nx=16, ny=16)
        h0 = 0.1 * jnp.ones((model.grid.Ny, model.grid.Nx))
        state = LinearSW2DState(h=h0, u=jnp.zeros_like(h0), v=jnp.zeros_like(h0))
        diag = model.diagnose(state)
        assert isinstance(diag, LinearSW2DDiagnostics)
        assert float(diag.energy) > 0.0
        assert diag.relative_vorticity.shape == h0.shape

    def test_grad_through_params(self):
        model = LinearShallowWater2D.create(nx=16, ny=16, lateral_viscosity=1.0)
        h0 = 0.1 * jnp.ones((model.grid.Ny, model.grid.Nx))
        state0 = LinearSW2DState(h=h0, u=jnp.zeros_like(h0), v=jnp.zeros_like(h0))

        @eqx.filter_grad
        def grad_fn(m):
            sol = m.integrate(state0, t0=0.0, t1=50.0, dt=1.0)
            return jnp.sum(sol.ys.h**2)

        grads = grad_fn(model)
        assert jnp.isfinite(grads.params.lateral_viscosity)


# ---------------------------------------------------------------------------
# No flow through a closed wall (sesmax#202)
# ---------------------------------------------------------------------------

_WALL_ARGS = dict(nx=16, ny=16, Lx=1e6, Ly=1e6, bc="wall")


def _wall_models():
    from sesmax_testing import LinearShallowWater2D, LinearSWM2DTermModel

    return {
        "monolithic": LinearShallowWater2D.create(**_WALL_ARGS),
        "terms": LinearSWM2DTermModel.create(**_WALL_ARGS),
    }


def _bump(located: bool):
    from gridax import CField

    from sesmax_testing import LinearSW2DState

    h = jnp.zeros((18, 18)).at[9, 14].set(1.0)  # a bump near the eastern wall
    fields = {"h": h, "u": 0.0 * h, "v": 0.0 * h}
    if located:
        fields = {
            k: CField(x, ("y", "x"), loc=at)
            for (k, x), at in zip(fields.items(), "TUV", strict=True)
        }
    return LinearSW2DState(**fields)


def _raw_end(model, state, days: float):
    """The state a diffrax solve of the model's own terms returns, unfilled.

    ``integrate`` and ``step`` apply the boundary conditions to what they
    return, which hides a flow on a wall face; a caller that solves
    ``build_terms()`` itself (a forward model) does not.
    """
    n_steps = int(days * 144)
    solution = dfx.diffeqsolve(
        model.build_terms(),
        dfx.Tsit5(),
        0.0,
        days * 86400.0,
        600.0,
        state,
        saveat=dfx.SaveAt(t1=True),
        max_steps=n_steps + 1,
    )
    return jax.tree.map(lambda x: x[-1], solution.ys)


@pytest.mark.slow
@pytest.mark.parametrize("located", [False, True], ids=["arrays", "cfields"])
@pytest.mark.parametrize("name", ["monolithic", "terms"])
def test_a_run_between_walls_has_no_flow_through_them(name, located):
    """Ten days of an f-plane box: the eastern and northern wall faces stay at 0."""
    model = _wall_models()[name]
    start = model.apply_boundary_conditions(_bump(located))
    end = _raw_end(model, start, days=10)
    u, v = (np.asarray(x.data if located else x) for x in (end.u, end.v))
    assert np.abs(u[1:-1, 1:-2]).max() > 1e-3  # the flow inside is there
    np.testing.assert_array_equal(u[1:-1, -2], 0.0)
    np.testing.assert_array_equal(v[-2, 1:-1], 0.0)


@pytest.mark.slow
@pytest.mark.parametrize("name", ["monolithic", "terms"])
def test_a_day_between_walls_has_no_flow_through_them(name):
    """The same as the ten-day run, short enough for the fast tier."""
    model = _wall_models()[name]
    end = _raw_end(model, model.apply_boundary_conditions(_bump(False)), days=1)
    np.testing.assert_array_equal(end.u[1:-1, -2], 0.0)
    np.testing.assert_array_equal(end.v[-2, 1:-1], 0.0)


def _random_state(seed: int = 0):
    from sesmax_testing import LinearSW2DState

    rng = np.random.default_rng(seed)
    h, u, v = (jnp.asarray(rng.normal(size=(18, 18))) for _ in range(3))
    return LinearSW2DState(h=h, u=0.1 * u, v=0.1 * v)


def test_the_tendency_is_zero_on_the_walls_and_unchanged_inside():
    from sesmax_testing import LinearShallowWater2D

    model = LinearShallowWater2D.create(
        **_WALL_ARGS, f0=1e-4, lateral_viscosity=1e4, bottom_drag=1e-6
    )
    state = model.apply_boundary_conditions(_random_state())
    held = model.vector_field(0.0, state)
    # The same tendency without the hold: bc_type is read by the hold only.
    unheld = dataclasses.replace(model, bc_type="periodic").vector_field(0.0, state)
    for face in (0, -2):
        np.testing.assert_array_equal(held.u[1:-1, face], 0.0)
        np.testing.assert_array_equal(held.v[face, 1:-1], 0.0)
    np.testing.assert_array_equal(held.h, unheld.h)
    inside_u, inside_v = (slice(1, -1), slice(1, -2)), (slice(1, -2), slice(1, -1))
    np.testing.assert_array_equal(held.u[inside_u], unheld.u[inside_u])
    np.testing.assert_array_equal(held.v[inside_v], unheld.v[inside_v])
    # Before the fix, the Coriolis term left a flow on the wall faces.
    assert np.abs(unheld.u[1:-1, -2]).max() > 0.0


@pytest.mark.parametrize("bc", ["periodic", "wall"])
def test_the_two_models_give_the_same_tendency(bc):
    from sesmax_testing import LinearShallowWater2D, LinearSWM2DTermModel

    args = {**_WALL_ARGS, "bc": bc}
    mono = LinearShallowWater2D.create(**args, lateral_viscosity=1e4)
    terms = LinearSWM2DTermModel.from_model(mono)
    state = mono.apply_boundary_conditions(_random_state(1))
    a, b = mono.vector_field(0.0, state), terms.vector_field(0.0, state)
    # Up to the wall faces; the outermost ghost face is refilled before every
    # tendency, and the term model holds only its Coriolis term there.
    inside = (slice(1, -1), slice(1, -1))
    for x, y in ((a.h, b.h), (a.u, b.u), (a.v, b.v)):
        np.testing.assert_allclose(x[inside], y[inside], rtol=1e-12, atol=1e-12)
