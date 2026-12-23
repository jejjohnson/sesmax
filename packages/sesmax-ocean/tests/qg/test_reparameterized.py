"""Tests for the reparameterized quasi-geostrophic model.

Moved from somax 9cb19b3: ``tests/models/test_qg_reparameterized.py``. The two
tests that build the model through a scenario stay until the scenarios move.
"""

from __future__ import annotations

import diffrax as dfx
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from pipekit_array.testing import assert_order

from sesmax_core import Diagnostics, Model
from sesmax_core.vertical import build_coupling_matrix
from sesmax_ocean.qg import ReparameterizedQG, ReparamQGDiagnostics
from sesmax_ocean.swm import MultilayerShallowWater2D, MultilayerSW2DState


def _make_model(**kw):
    defaults = dict(
        nx=16,
        ny=16,
        num_layers=2,
        H=(500.0, 500.0),
        g_prime=(9.81, 0.02),
    )
    defaults.update(kw)
    return ReparameterizedQG.create(**defaults)


def _rest_state(model):
    nl = model.consts.num_layers
    Ny, Nx = model.grid.Ny, model.grid.Nx
    h0 = jnp.ones((nl, Ny, Nx)) * model.strat.H[:, None, None]
    u0 = jnp.zeros((nl, Ny, Nx))
    v0 = jnp.zeros((nl, Ny, Nx))
    return MultilayerSW2DState(thickness=h0, zonal_velocity=u0, meridional_velocity=v0)


class TestReparamQGContract:
    def test_is_a_model(self):
        model = _make_model()
        assert isinstance(model, Model)

    def test_wraps_multilayer_swm(self):
        model = _make_model()
        assert isinstance(model.swm, MultilayerShallowWater2D)

    def test_diagnostics_type(self):
        assert issubclass(ReparamQGDiagnostics, Diagnostics)

    def test_uses_swm_state(self):
        """QG and SWM share the same state type."""
        model = _make_model()
        state = _rest_state(model)
        assert isinstance(state, MultilayerSW2DState)


class TestReparamQGProjection:
    def test_rest_state_fixed_point(self):
        """At rest (u=v=0, h=H), projection should be identity."""
        model = _make_model()
        state = _rest_state(model)
        projected = model.project(state)
        assert jnp.allclose(projected.thickness, state.thickness, atol=1e-6)
        assert jnp.allclose(projected.zonal_velocity, state.zonal_velocity, atol=1e-10)
        assert jnp.allclose(
            projected.meridional_velocity, state.meridional_velocity, atol=1e-10
        )

    def test_idempotent(self):
        """Projection should be approximately idempotent: P(P(x)) ~ P(x).

        The residual comes from averaging the thickness to the corners in Q and
        the pressure to the centres in G. It is O(dx^2) for a smooth state, which
        ``TestReparamQGAccuracy`` checks, but not for the bump of one cell here.
        """
        model = _make_model()
        state = _rest_state(model)
        Ny, Nx = model.grid.Ny, model.grid.Nx
        # Add perturbation
        h_pert = state.thickness.at[0, Ny // 2, Nx // 2].add(1.0)
        state = MultilayerSW2DState(
            thickness=h_pert,
            zonal_velocity=state.zonal_velocity,
            meridional_velocity=state.meridional_velocity,
        )

        proj1 = model.project(state)
        proj2 = model.project(proj1)
        # Discrete operators introduce O(dx^2) residuals
        assert jnp.allclose(proj2.thickness, proj1.thickness, atol=0.1)
        assert jnp.allclose(proj2.zonal_velocity, proj1.zonal_velocity, atol=0.1)
        assert jnp.allclose(
            proj2.meridional_velocity, proj1.meridional_velocity, atol=0.1
        )

    def test_projection_produces_geostrophic_balance(self):
        """Projected state should satisfy approximate geostrophic balance."""
        model = _make_model()
        state = _rest_state(model)
        Ny, Nx = model.grid.Ny, model.grid.Nx
        h_pert = state.thickness.at[0, Ny // 2, Nx // 2].add(1.0)
        state = MultilayerSW2DState(
            thickness=h_pert,
            zonal_velocity=state.zonal_velocity,
            meridional_velocity=state.meridional_velocity,
        )

        projected = model.project(state)
        # Projected state should have nonzero velocity (geostrophic)
        assert float(jnp.max(jnp.abs(projected.zonal_velocity))) > 0
        assert float(jnp.max(jnp.abs(projected.meridional_velocity))) > 0

    def test_projection_finite(self):
        """Projection should produce finite results."""
        model = _make_model()
        state = _rest_state(model)
        Ny, Nx = model.grid.Ny, model.grid.Nx
        h_pert = state.thickness.at[0, Ny // 2, Nx // 2].add(1.0)
        state = MultilayerSW2DState(
            thickness=h_pert,
            zonal_velocity=state.zonal_velocity,
            meridional_velocity=state.meridional_velocity,
        )

        projected = model.project(state)
        assert jnp.all(jnp.isfinite(projected.thickness))
        assert jnp.all(jnp.isfinite(projected.zonal_velocity))
        assert jnp.all(jnp.isfinite(projected.meridional_velocity))


BASIN = 1e6
CORIOLIS = 1e-4


def _balanced_flow(n):
    """A model with ``n`` cells a side, and a geostrophic state of a smooth pressure.

    p = P sin(2πx/L) sin(πy/L) in each layer, zero on the walls, with the exact
    velocity and thickness, and its PV (∇² − f₀² A) p at the corners.
    """
    model = ReparameterizedQG.create(
        nx=n, ny=n, Lx=BASIN, Ly=BASIN, coriolis_parameter=CORIOLIS
    )
    corner = np.arange(n + 2) * BASIN / n
    centre = corner - 0.5 * BASIN / n
    k, m = 2.0 * np.pi / BASIN, np.pi / BASIN
    amplitude = np.array([3e3, 2e3, -1e3])
    coupling = np.asarray(build_coupling_matrix(model.strat.H, model.strat.g_prime))
    stretched = coupling @ amplitude
    depth = np.asarray(model.strat.H)

    def field(scale, along_y, along_x):
        return jnp.asarray(scale[:, None, None] * np.outer(along_y, along_x))

    anomaly = field(
        depth * CORIOLIS * stretched, np.sin(m * centre), np.sin(k * centre)
    )
    state = MultilayerSW2DState(
        thickness=anomaly + depth[:, None, None],
        zonal_velocity=field(-m * amplitude, np.cos(m * centre), np.sin(k * corner)),
        meridional_velocity=field(
            k * amplitude, np.sin(m * corner), np.cos(k * centre)
        ),
    )
    vorticity = field(
        -(k**2 + m**2) * amplitude - CORIOLIS**2 * stretched,
        np.sin(m * corner),
        np.sin(k * corner),
    )
    return model, state, vorticity


def _relative_error(got, expected):
    """The largest difference inside the ghost ring, over the largest value."""
    got, expected = got[:, 1:-1, 1:-1], expected[:, 1:-1, 1:-1]
    return float(jnp.abs(got - expected).max() / jnp.abs(expected).max())


def _projection_errors(n):
    """The errors of Q, of P and of P P on a balanced state."""
    model, state, vorticity = _balanced_flow(n)
    once = model.project(state)
    twice = model.project(once)
    depth = model.strat.H[:, None, None]
    # the PV is not defined on the walls: compare from the first corner inside
    got = model._potential_vorticity(state)[:, :-1, :-1]
    return {
        "potential vorticity": _relative_error(got, vorticity[:, :-1, :-1]),
        "zonal velocity": _relative_error(once.zonal_velocity, state.zonal_velocity),
        "meridional velocity": _relative_error(
            once.meridional_velocity, state.meridional_velocity
        ),
        "thickness": _relative_error(once.thickness - depth, state.thickness - depth),
        "second projection": _relative_error(twice.zonal_velocity, once.zonal_velocity),
    }


class TestReparamQGAccuracy:
    def test_second_order_up_to_the_walls(self):
        """Halving the cells divides every error by 4: nothing is half a cell off."""
        with jax.enable_x64(True):
            coarse, fine = _projection_errors(16), _projection_errors(32)
        for name, error in fine.items():
            assert error < 0.02, name
            assert_order([coarse[name], error], 2, atol=0.1, at_least=False)


class TestReparamQGPhysics:
    def test_rest_state_zero_tendency(self):
        """Uniform h=H, u=v=0, no forcing -> zero tendency."""
        model = _make_model()
        state = _rest_state(model)
        state = model.apply_boundary_conditions(state)
        tend = model.vector_field(0.0, state)
        assert float(jnp.max(jnp.abs(tend.thickness))) < 1e-10
        assert float(jnp.max(jnp.abs(tend.zonal_velocity))) < 1e-10
        assert float(jnp.max(jnp.abs(tend.meridional_velocity))) < 1e-10

    def test_vector_field_finite(self):
        model = _make_model(lateral_viscosity=100.0)
        state = _rest_state(model)
        Ny, Nx = model.grid.Ny, model.grid.Nx
        h_pert = state.thickness.at[0, Ny // 2, Nx // 2].add(1.0)
        state = MultilayerSW2DState(
            thickness=h_pert,
            zonal_velocity=state.zonal_velocity,
            meridional_velocity=state.meridional_velocity,
        )
        state = model.apply_boundary_conditions(state)
        tend = model.vector_field(0.0, state)
        assert jnp.all(jnp.isfinite(tend.thickness))
        assert jnp.all(jnp.isfinite(tend.zonal_velocity))
        assert jnp.all(jnp.isfinite(tend.meridional_velocity))


class TestReparamQGIntegration:
    @pytest.mark.slow
    def test_integrate_short(self):
        model = _make_model(lateral_viscosity=100.0)
        state0 = _rest_state(model)
        sol = model.integrate(state0, t0=0.0, t1=1000.0, dt=10.0)
        assert isinstance(sol, dfx.Solution)
        assert jnp.all(jnp.isfinite(sol.ys.thickness))

    def test_integrate_with_perturbation(self):
        model = _make_model(lateral_viscosity=100.0)
        state0 = _rest_state(model)
        Ny, Nx = model.grid.Ny, model.grid.Nx
        h_pert = state0.thickness.at[0, Ny // 2, Nx // 2].add(1.0)
        state0 = MultilayerSW2DState(
            thickness=h_pert,
            zonal_velocity=state0.zonal_velocity,
            meridional_velocity=state0.meridional_velocity,
        )
        sol = model.integrate(state0, t0=0.0, t1=1000.0, dt=10.0)
        assert jnp.all(jnp.isfinite(sol.ys.thickness))

    @pytest.mark.slow
    def test_three_layer(self):
        model = ReparameterizedQG.create(
            nx=16,
            ny=16,
            num_layers=3,
            H=(400.0, 1100.0, 2500.0),
            g_prime=(9.81, 0.025, 0.0125),
            lateral_viscosity=100.0,
        )
        state0 = _rest_state(model)
        sol = model.integrate(state0, t0=0.0, t1=1000.0, dt=10.0)
        assert jnp.all(jnp.isfinite(sol.ys.thickness))


class TestReparamQGDiagnostics:
    def test_diagnose_shapes(self):
        model = _make_model()
        state = _rest_state(model)
        diag = model.diagnose(state)
        assert isinstance(diag, ReparamQGDiagnostics)
        nl = model.consts.num_layers
        Ny, Nx = model.grid.Ny, model.grid.Nx
        assert diag.streamfunction.shape == (nl, Ny, Nx)
        assert diag.ageostrophic_zonal_velocity.shape == (nl, Ny, Nx)
        assert diag.ageostrophic_meridional_velocity.shape == (nl, Ny, Nx)

    def test_ageostrophic_zero_at_rest(self):
        """Ageostrophic velocity should be zero at rest."""
        model = _make_model()
        state = _rest_state(model)
        diag = model.diagnose(state)
        assert float(jnp.max(jnp.abs(diag.ageostrophic_zonal_velocity))) < 1e-10
        assert float(jnp.max(jnp.abs(diag.ageostrophic_meridional_velocity))) < 1e-10


class TestReparamQGGrad:
    def test_grad_through_params(self):
        model = _make_model(lateral_viscosity=100.0)
        state0 = _rest_state(model)
        Ny, Nx = model.grid.Ny, model.grid.Nx
        h_pert = state0.thickness.at[0, Ny // 2, Nx // 2].add(0.1)
        state0 = MultilayerSW2DState(
            thickness=h_pert,
            zonal_velocity=state0.zonal_velocity,
            meridional_velocity=state0.meridional_velocity,
        )

        @eqx.filter_grad
        def grad_fn(m):
            sol = m.integrate(state0, t0=0.0, t1=50.0, dt=1.0)
            return jnp.sum(sol.ys.thickness**2)

        grads = grad_fn(model)
        assert jnp.isfinite(grads.swm.params.lateral_viscosity)
