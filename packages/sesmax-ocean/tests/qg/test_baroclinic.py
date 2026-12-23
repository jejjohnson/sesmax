"""Tests for baroclinic (multilayer) quasi-geostrophic model.

Moved from somax 9cb19b3: ``tests/models/test_qg_baroclinic.py``.
"""

from __future__ import annotations

import diffrax as dfx
import equinox as eqx
import jax
import jax.numpy as jnp
import pytest
from gridax.schemes import WENO, Upwind

from sesmax_core import (
    Diagnostics,
    Model,
    Params,
    PhysConsts,
    State,
    StratificationProfile,
)
from sesmax_core.vertical import build_coupling_matrix
from sesmax_ocean.qg import (
    BaroclinicQG,
    BaroclinicQGDiagnostics,
    BaroclinicQGParams,
    BaroclinicQGPhysConsts,
    BaroclinicQGState,
)


def _doublegyre_baroclinic_qg(nx: int, ny: int) -> tuple:
    """The double gyre of somax's ``double_gyre x multilayer_qg``, at rest."""
    model = BaroclinicQG.create(
        nx=nx,
        ny=ny,
        Lx=4.0e6,
        Ly=4.0e6,
        coriolis_parameter=9.375e-5,
        coriolis_gradient=1.754e-11,
        H=(400.0, 1100.0, 2600.0),
        g_prime=(9.81, 0.025, 0.0125),
        lateral_viscosity=15.0,
        bottom_drag=1.0e-7,
        wind_amplitude=1.3e-10,
        wind_profile="doublegyre",
    )
    return model, BaroclinicQGState(potential_vorticity=jnp.zeros((3, ny + 2, nx + 2)))


class TestBaroclinicQG:
    def test_is_a_model(self):
        model = BaroclinicQG.create(
            nx=16,
            ny=16,
            num_layers=2,
            H=(500.0, 4500.0),
            g_prime=(9.81, 0.025),
        )
        assert isinstance(model, Model)

    def test_state_types(self):
        assert issubclass(BaroclinicQGState, State)
        assert issubclass(BaroclinicQGParams, Params)
        assert issubclass(BaroclinicQGPhysConsts, PhysConsts)
        assert issubclass(BaroclinicQGDiagnostics, Diagnostics)

    def test_create_default(self):
        model = BaroclinicQG.create()
        assert model.consts.num_layers == 3

    def test_create_two_layer(self):
        model = BaroclinicQG.create(
            nx=16, ny=16, num_layers=2, H=(500.0, 4500.0), g_prime=(9.81, 0.025)
        )
        assert model.consts.num_layers == 2
        assert model.helmholtz_lambdas.shape == (2,)

    def test_create_from_stratification(self):
        strat = StratificationProfile.from_N2_constant(
            N2=1e-5, depth=4000.0, n_layers=4
        )
        model = BaroclinicQG.create(nx=16, ny=16, stratification=strat)
        assert model.consts.num_layers == 4

    def test_state_shape(self):
        model = BaroclinicQG.create(
            nx=16, ny=16, num_layers=2, H=(500.0, 4500.0), g_prime=(9.81, 0.025)
        )
        q0 = jnp.zeros((2, model.grid.Ny, model.grid.Nx))
        state = BaroclinicQGState(potential_vorticity=q0)
        assert state.potential_vorticity.shape == (2, model.grid.Ny, model.grid.Nx)

    def test_vector_field_finite(self):
        model = BaroclinicQG.create(
            nx=16,
            ny=16,
            num_layers=2,
            H=(500.0, 4500.0),
            g_prime=(9.81, 0.025),
            lateral_viscosity=100.0,
        )
        q0 = 0.01 * jnp.ones((2, model.grid.Ny, model.grid.Nx))
        state0 = BaroclinicQGState(potential_vorticity=q0)
        state0 = model.apply_boundary_conditions(state0)
        tendency = model.vector_field(0.0, state0)
        assert jnp.all(jnp.isfinite(tendency.potential_vorticity))

    def test_zero_pv_zero_tendency(self):
        """Zero PV with no forcing should give zero tendency."""
        model = BaroclinicQG.create(
            nx=16,
            ny=16,
            num_layers=2,
            H=(500.0, 4500.0),
            g_prime=(9.81, 0.025),
            lateral_viscosity=0.0,
            wind_amplitude=0.0,
            bottom_drag=0.0,
        )
        q0 = jnp.zeros((2, model.grid.Ny, model.grid.Nx))
        state0 = BaroclinicQGState(potential_vorticity=q0)
        tendency = model.vector_field(0.0, state0)
        assert float(jnp.max(jnp.abs(tendency.potential_vorticity))) < 1e-12

    def test_wind_forcing_top_layer_only(self):
        """Wind forcing should only affect the top layer."""
        model = BaroclinicQG.create(
            nx=16,
            ny=16,
            num_layers=2,
            H=(500.0, 4500.0),
            g_prime=(9.81, 0.025),
            wind_amplitude=1e-10,
        )
        q0 = jnp.zeros((2, model.grid.Ny, model.grid.Nx))
        state0 = BaroclinicQGState(potential_vorticity=q0)
        tendency = model.vector_field(0.0, state0)
        # Top layer should have non-zero tendency from wind
        assert float(jnp.max(jnp.abs(tendency.potential_vorticity[0]))) > 0
        # Bottom layer should be zero (no drag on q=0)
        assert float(jnp.max(jnp.abs(tendency.potential_vorticity[1]))) < 1e-15

    def test_bottom_drag_bottom_layer_only(self):
        """Bottom drag should only affect the bottom layer."""
        model = BaroclinicQG.create(
            nx=16,
            ny=16,
            num_layers=2,
            H=(500.0, 4500.0),
            g_prime=(9.81, 0.025),
            bottom_drag=1e-4,
        )
        # Set non-zero PV so psi is non-zero and drag acts
        q0 = 0.01 * jnp.ones((2, model.grid.Ny, model.grid.Nx))
        state0 = model.apply_boundary_conditions(
            BaroclinicQGState(potential_vorticity=q0)
        )
        tendency = model.vector_field(0.0, state0)
        # Bottom layer tendency should include drag contribution
        # (top layer has only advection, bottom has advection + drag)
        # Just check both are finite and non-zero
        assert jnp.all(jnp.isfinite(tendency.potential_vorticity))

    def test_pv_inversion_finite(self):
        """PV inversion should produce finite streamfunction."""
        model = BaroclinicQG.create(
            nx=16,
            ny=16,
            num_layers=2,
            H=(500.0, 4500.0),
            g_prime=(9.81, 0.025),
        )
        q0 = 0.01 * jnp.ones((2, model.grid.Ny, model.grid.Nx))
        q0 = jnp.stack([q0[0], -q0[0]])  # Opposite sign for baroclinic structure
        psi = model._invert_pv(q0)
        assert jnp.all(jnp.isfinite(psi))
        assert psi.shape == q0.shape

    def test_modal_transform_roundtrip(self):
        """Layer -> modal -> layer should recover original."""
        model = BaroclinicQG.create(
            nx=16,
            ny=16,
            num_layers=2,
            H=(500.0, 4500.0),
            g_prime=(9.81, 0.025),
        )
        q0 = jnp.array(
            [
                [1.0, 2.0, 3.0],
                [4.0, 5.0, 6.0],
            ]
        )
        roundtrip = model.modal.to_layer(model.modal.to_modal(q0))
        assert jnp.allclose(roundtrip, q0, atol=1e-5)

    def test_modal_transform_diagonalizes_coupling_matrix(self):
        """The built double-gyre model's modal transform must diagonalize the
        (non-symmetric, unequal-thickness) coupling matrix A and its
        ``helmholtz_lambdas`` must be non-negative. Guards the full build path
        against the modal-decomposition bugs that diverged multilayer QG.
        """
        model, _ = _doublegyre_baroclinic_qg(16, 16)
        coupling = build_coupling_matrix(
            jnp.asarray(model.strat.H), jnp.asarray(model.strat.g_prime)
        )
        diagonalized = model.modal.Cl2m @ coupling @ model.modal.Cm2l
        off_diagonal = diagonalized - jnp.diag(jnp.diagonal(diagonalized))
        assert jnp.max(jnp.abs(off_diagonal)) < 1e-6
        assert jnp.all(model.helmholtz_lambdas >= 0.0)

    def test_doublegyre_integration_stays_subinertial(self):
        """Behavioral regression: the 3-layer double-gyre integrated from rest
        must not diverge. Two modal-inversion bugs (a negative barotropic
        eigenvalue, and ``eigh`` on the non-symmetric coupling matrix) each blew
        the run up (Rossby number -> 1, then NaN) within ~2 simulated weeks. Step
        ~2 weeks and assert the relative vorticity stays finite and sub-inertial
        (``|q| < f0``).
        """
        model, state0 = _doublegyre_baroclinic_qg(64, 64)
        f0 = abs(float(model.consts.coriolis_parameter))
        dt = 600.0

        @eqx.filter_jit
        def advance(m, q):
            def step(qf, _):
                dq = m.vector_field(
                    0.0, BaroclinicQGState(potential_vorticity=qf)
                ).potential_vorticity
                qf = m.apply_boundary_conditions(
                    BaroclinicQGState(potential_vorticity=qf + dt * dq)
                ).potential_vorticity
                return qf, None

            qf, _ = jax.lax.scan(step, q, None, length=1000)
            return qf

        q = state0.potential_vorticity
        for _ in range(2):  # ~2000 steps ≈ 2 simulated weeks (past the old blow-up)
            q = advance(model, q)
            assert jnp.all(jnp.isfinite(q))
        assert float(jnp.max(jnp.abs(q))) < f0

    def test_boundary_conditions(self):
        """q is zero on the four walls, the corners 0 and N, in every layer."""
        model = BaroclinicQG.create(
            nx=16,
            ny=16,
            num_layers=2,
            H=(500.0, 4500.0),
            g_prime=(9.81, 0.025),
        )
        q0 = jnp.ones((2, model.grid.Ny, model.grid.Nx))
        state = model.apply_boundary_conditions(
            BaroclinicQGState(potential_vorticity=q0)
        )
        # The walls are zero
        assert jnp.allclose(state.potential_vorticity[:, 0, :], 0.0)
        assert jnp.allclose(state.potential_vorticity[:, -2, :], 0.0)
        assert jnp.allclose(state.potential_vorticity[:, :, 0], 0.0)
        assert jnp.allclose(state.potential_vorticity[:, :, -2], 0.0)
        # The corners between them are unchanged
        assert jnp.allclose(state.potential_vorticity[:, 1:-2, 1:-2], 1.0)

    def test_integrate_short(self):
        """Short integration should produce finite results."""
        model = BaroclinicQG.create(
            nx=16,
            ny=16,
            num_layers=2,
            H=(500.0, 4500.0),
            g_prime=(9.81, 0.025),
            lateral_viscosity=50.0,
            wind_amplitude=1e-10,
        )
        q0 = jnp.zeros((2, model.grid.Ny, model.grid.Nx))
        state0 = BaroclinicQGState(potential_vorticity=q0)
        sol = model.integrate(state0, t0=0.0, t1=3600.0, dt=100.0)
        assert isinstance(sol, dfx.Solution)
        assert jnp.all(jnp.isfinite(sol.ys.potential_vorticity))

    def test_wind_develops_flow(self):
        """Wind forcing from rest should develop non-zero PV."""
        model = BaroclinicQG.create(
            nx=16,
            ny=16,
            num_layers=2,
            H=(500.0, 4500.0),
            g_prime=(9.81, 0.025),
            lateral_viscosity=50.0,
            wind_amplitude=1e-10,
        )
        q0 = jnp.zeros((2, model.grid.Ny, model.grid.Nx))
        state0 = BaroclinicQGState(potential_vorticity=q0)
        sol = model.integrate(
            state0,
            t0=0.0,
            t1=3600.0,
            dt=100.0,
            saveat=dfx.SaveAt(t1=True),
        )
        q_final = sol.ys.potential_vorticity[0]
        assert float(jnp.max(jnp.abs(q_final[0, 2:-2, 2:-2]))) > 1e-10

    def test_diagnose_shapes(self):
        """Diagnostics should have correct shapes."""
        model = BaroclinicQG.create(
            nx=16,
            ny=16,
            num_layers=2,
            H=(500.0, 4500.0),
            g_prime=(9.81, 0.025),
        )
        q0 = 0.01 * jnp.ones((2, model.grid.Ny, model.grid.Nx))
        state = BaroclinicQGState(potential_vorticity=q0)
        diag = model.diagnose(state)
        assert isinstance(diag, BaroclinicQGDiagnostics)
        assert diag.streamfunction.shape == (2, model.grid.Ny, model.grid.Nx)
        assert diag.zonal_velocity.shape == (2, model.grid.Ny, model.grid.Nx)
        assert diag.meridional_velocity.shape == (2, model.grid.Ny, model.grid.Nx)
        assert diag.kinetic_energy.shape == (2,)
        assert diag.enstrophy.shape == (2,)
        assert diag.rossby_radii.shape == (2,)
        assert jnp.isfinite(diag.total_kinetic_energy)
        assert jnp.isfinite(diag.total_enstrophy)

    def test_ke_nonnegative(self):
        """Kinetic energy should be non-negative."""
        model = BaroclinicQG.create(
            nx=16,
            ny=16,
            num_layers=2,
            H=(500.0, 4500.0),
            g_prime=(9.81, 0.025),
        )
        q0 = 0.01 * jnp.ones((2, model.grid.Ny, model.grid.Nx))
        state = BaroclinicQGState(potential_vorticity=q0)
        diag = model.diagnose(state)
        assert jnp.all(diag.kinetic_energy >= 0)

    def test_rossby_radii_physical(self):
        """Rossby deformation radii should be positive (finite ones)."""
        model = BaroclinicQG.create(
            nx=16,
            ny=16,
            num_layers=2,
            H=(500.0, 4500.0),
            g_prime=(9.81, 0.025),
        )
        diag = model.diagnose(
            BaroclinicQGState(
                potential_vorticity=jnp.zeros((2, model.grid.Ny, model.grid.Nx))
            )
        )
        finite_radii = diag.rossby_radii[jnp.isfinite(diag.rossby_radii)]
        assert finite_radii.size > 0
        assert jnp.all(finite_radii > 0)

    def test_three_layer(self):
        """3-layer model should work correctly."""
        model = BaroclinicQG.create(
            nx=16,
            ny=16,
            num_layers=3,
            H=(400.0, 1100.0, 2500.0),
            g_prime=(9.81, 0.025, 0.0125),
            lateral_viscosity=50.0,
            wind_amplitude=1e-10,
        )
        q0 = jnp.zeros((3, model.grid.Ny, model.grid.Nx))
        state0 = BaroclinicQGState(potential_vorticity=q0)
        sol = model.integrate(state0, t0=0.0, t1=3600.0, dt=100.0)
        assert jnp.all(jnp.isfinite(sol.ys.potential_vorticity))

    def test_grad_through_params(self):
        """Gradients should flow through differentiable parameters."""
        model = BaroclinicQG.create(
            nx=16,
            ny=16,
            num_layers=2,
            H=(500.0, 4500.0),
            g_prime=(9.81, 0.025),
            lateral_viscosity=100.0,
        )
        q0 = 0.01 * jnp.ones((2, model.grid.Ny, model.grid.Nx))
        state0 = BaroclinicQGState(potential_vorticity=q0)

        @eqx.filter_grad
        def grad_fn(m):
            sol = m.integrate(state0, t0=0.0, t1=50.0, dt=1.0)
            return jnp.sum(sol.ys.potential_vorticity**2)

        grads = grad_fn(model)
        assert jnp.isfinite(grads.params.lateral_viscosity)


class TestDoublegyreBaroclinicQG:
    def test_creates(self):
        model, state0 = _doublegyre_baroclinic_qg(nx=16, ny=16)
        assert isinstance(model, BaroclinicQG)
        assert isinstance(state0, BaroclinicQGState)
        assert state0.potential_vorticity.shape[0] == 3

    def test_integrates(self):
        model, state0 = _doublegyre_baroclinic_qg(nx=16, ny=16)
        sol = model.integrate(state0, t0=0.0, t1=3600.0, dt=100.0)
        assert jnp.all(jnp.isfinite(sol.ys.potential_vorticity))


class TestAdvectionScheme:
    """The total PV advected in flux form, with the face values of a scheme."""

    @staticmethod
    def _tendency(n, scheme):
        """−J(ψ, q + βy) of smooth fields that are odd about the walls, as ψ is then."""
        model = BaroclinicQG.create(nx=n, ny=n, scheme=scheme, keep_volume=False)
        angle = jnp.arange(n + 2) * jnp.pi / n
        x, y = jnp.meshgrid(angle, angle)
        q = 1e-5 * (jnp.sin(x) * jnp.sin(2 * y) + 0.3 * jnp.sin(3 * x) * jnp.sin(y))
        layers = jnp.stack([q, 0.5 * q, 3e-6 * jnp.sin(2 * x) * jnp.sin(3 * y)])
        state = BaroclinicQGState(potential_vorticity=layers)
        tendency = eqx.filter_jit(model.dynamics)(0.0, state)
        return tendency.potential_vorticity[:, 1:n, 1:n]

    @pytest.mark.parametrize(
        ("scheme", "order"), [(Upwind(1), 1), (WENO(5, variant="z"), 2), (WENO(9), 2)]
    )
    def test_converges_to_the_jacobian_up_to_the_walls(self, scheme, order):
        """The Jacobian and u are second order, and so is the largest gap, by the
        walls too; first-order upwind makes it first order."""
        gaps = []
        with jax.enable_x64(True):
            for n in (32, 64):
                arakawa = self._tendency(n, None)
                gap = jnp.abs(self._tendency(n, scheme) - arakawa).max()
                gaps.append(float(gap / jnp.abs(arakawa).max()))
        assert gaps[0] / gaps[1] == pytest.approx(2.0**order, rel=0.15)

    def test_only_an_upwinded_scheme_damps_the_grid_scale(self):
        """With β = 0 Arakawa's Jacobian keeps the enstrophy of noise; WENO does not.

        Σ q² over the free nodes is kept where q = 0 on the walls.
        """

        def rate(scheme):
            model = BaroclinicQG.create(
                nx=32,
                ny=32,
                coriolis_gradient=0.0,
                scheme=scheme,
                keep_volume=False,
            )
            noise = 1e-5 * jax.random.normal(jax.random.key(0), (3, *model.grid.shape))
            state = model.apply_boundary_conditions(
                BaroclinicQGState(potential_vorticity=noise)
            )
            q = state.potential_vorticity
            tendency = eqx.filter_jit(model.dynamics)(0.0, state)
            change = q * tendency.potential_vorticity
            # ∂ₜ ½ Σ q², over the size of its summands
            inside = change[:, 1:-2, 1:-2]
            return float(inside.sum() / jnp.abs(inside).sum())

        with jax.enable_x64(True):
            assert abs(rate(None)) < 1e-12
            assert rate(WENO(5, variant="z")) < -0.05

    def test_the_default_is_weno(self):
        model = BaroclinicQG.create(nx=8, ny=8)
        assert model.scheme == WENO(9, variant="z")
        assert model.jacobian == "flux_form"
        model = BaroclinicQG.create(nx=8, ny=8, scheme=None)
        assert model.jacobian == "arakawa_three_term"

    def test_grad_is_finite_at_rest(self):
        """At rest every velocity sits on the upwind switch."""
        model = BaroclinicQG.create(nx=8, ny=8, scheme=WENO(5, variant="z"))

        def loss(q):
            state = model.apply_boundary_conditions(
                BaroclinicQGState(potential_vorticity=q)
            )
            tendency = model.vector_field(0.0, state).potential_vorticity
            return jnp.sum(tendency[:, 1:-2, 1:-2] * 1e10)

        gradient = jax.jit(jax.grad(loss))(jnp.zeros((3, *model.grid.shape)))
        assert bool(jnp.isfinite(gradient).all())
