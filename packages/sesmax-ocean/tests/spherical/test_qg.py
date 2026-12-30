"""Tests for the spherical barotropic QG model.

Moved from somax 9cb19b3: ``tests/models/test_spherical_qg.py``.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import paramax
import pytest
from gauss_flows_maps.reparam import Reparametrised
from gridax import Mask2D

from sesmax_core import frozen
from sesmax_ocean.spherical import SphericalQG, SphericalQGState


RADIUS = 6.371e6
OMEGA_EARTH = 7.292e-5
INTERIOR = (slice(1, -1), slice(1, -1))


def build(nx=48, ny=24, **kw):
    defaults = {
        "lon_range": (0.0, 360.0),
        "lat_range": (-80.0, 80.0),
        "planet_radius": RADIUS,
        "rotation_rate": OMEGA_EARTH,
        "wind_profile": "none",
    }
    return SphericalQG.create(nx=nx, ny=ny, **{**defaults, **kw})


def latitudes(grid):
    return np.broadcast_to(np.asarray(grid.coords("y"))[:, None], grid.shape)


def longitudes(grid):
    return np.broadcast_to(np.asarray(grid.coords("x"))[None, :], grid.shape)


def smooth_streamfunction(model, amplitude=1.0e7):
    """A smooth field vanishing on the polar rows, as the solve assumes."""
    lat = latitudes(model.grid)
    lon = longitudes(model.grid)
    field = amplitude * np.sin(2.0 * lon) * np.cos(lat) ** 2
    return model._expand(jnp.asarray(field[1:-1, 1:-1]))


def zonal_streamfunction(model, amplitude=1.0e7):
    """Zonally symmetric: depends on latitude only."""
    lat = latitudes(model.grid)
    field = amplitude * np.cos(np.pi * lat / (2.0 * np.deg2rad(80.0)))
    return model._expand(jnp.asarray(field[1:-1, 1:-1]))


class TestPVInversion:
    def test_recovers_a_known_streamfunction(self):
        model = build()
        psi_true = smooth_streamfunction(model)
        recovered = model.invert_pv(model.laplacian(psi_true))
        error = float(
            jnp.abs(recovered[INTERIOR] - psi_true[INTERIOR]).max()
            / jnp.abs(psi_true[INTERIOR]).max()
        )
        assert error < 1e-5

    def test_round_trips_through_the_laplacian(self):
        model = build()
        rng = np.random.RandomState(0)
        q = model._expand(
            jnp.asarray(1e-5 * rng.randn(model.grid.Ny - 2, model.grid.Nx - 2))
        )
        residual = model.laplacian(model.invert_pv(q)) - q
        relative = float(jnp.abs(residual[INTERIOR]).max() / jnp.abs(q[INTERIOR]).max())
        assert relative < 1e-4

    def test_zero_vorticity_gives_zero_streamfunction(self):
        """The normalisation divides by the residual norm; zero must be safe."""
        model = build()
        zeros = jnp.zeros((model.grid.Ny, model.grid.Nx))
        psi = model.invert_pv(zeros)
        assert np.isfinite(np.asarray(psi)).all()
        np.testing.assert_array_equal(np.asarray(psi), 0.0)

    def test_is_linear(self):
        model = build()
        psi_a = smooth_streamfunction(model)
        psi_b = zonal_streamfunction(model)
        q_a, q_b = model.laplacian(psi_a), model.laplacian(psi_b)
        combined = model.invert_pv(q_a + 3.0 * q_b)
        separate = model.invert_pv(q_a) + 3.0 * model.invert_pv(q_b)
        # Measured against the field magnitude, not pointwise: the ratio of
        # two rounding errors blows up where the streamfunction is zero.
        magnitude = float(jnp.abs(separate[INTERIOR]).max())
        difference = float(jnp.abs(combined[INTERIOR] - separate[INTERIOR]).max())
        assert difference / magnitude < 1e-3

    def test_streamfunction_vanishes_on_the_polar_walls(self):
        """The Dirichlet condition that makes the problem well posed.

        The grid is cell-centred, so the wall lies on the *face*
        between the ghost centre and the first interior centre — and
        it is their average that the condition constrains, not the
        ghost value on its own. Zeroing the ghost centre instead would
        place ``psi = 0`` half a cell outside the wall.
        """
        model = build()
        psi = np.asarray(model.invert_pv(model.laplacian(smooth_streamfunction(model))))
        magnitude = float(np.abs(psi[INTERIOR]).max())
        np.testing.assert_allclose(
            0.5 * (psi[0, :] + psi[1, :]), 0.0, atol=1e-9 * magnitude
        )
        np.testing.assert_allclose(
            0.5 * (psi[-1, :] + psi[-2, :]), 0.0, atol=1e-9 * magnitude
        )

    def test_the_polar_ghosts_are_antisymmetric(self):
        """The mechanism behind the wall condition above."""
        model = build()
        psi = np.asarray(model.invert_pv(model.laplacian(smooth_streamfunction(model))))
        np.testing.assert_allclose(psi[0, :], -psi[1, :], rtol=1e-6)
        np.testing.assert_allclose(psi[-1, :], -psi[-2, :], rtol=1e-6)

    def test_the_ghost_row_is_not_simply_zero(self):
        """Otherwise the wall test above would pass for the old reason."""
        model = build()
        psi = np.asarray(model.invert_pv(model.laplacian(smooth_streamfunction(model))))
        assert float(np.abs(psi[1, :]).max()) > 0.0
        assert float(np.abs(psi[0, :]).max()) > 0.0

    def test_scales_with_the_planet_radius(self):
        """psi ~ q R^2, so a bigger planet gives a bigger streamfunction."""
        small = build(planet_radius=1.0e6)
        large = build(planet_radius=4.0e6)
        rng = np.random.RandomState(1)
        q = jnp.asarray(1e-5 * rng.randn(small.grid.Ny, small.grid.Nx))
        q = small._expand(q[INTERIOR])
        ratio = float(
            jnp.abs(large.invert_pv(q)).max() / jnp.abs(small.invert_pv(q)).max()
        )
        assert ratio == pytest.approx(16.0, rel=0.05)


class TestVelocities:
    def test_are_non_divergent(self):
        """A streamfunction flow has no divergence, up to discretisation."""
        model = build()
        psi = smooth_streamfunction(model)
        u, v = model.velocities(psi)
        divergence = model.ops.divergence(u, v)
        inner = (slice(2, -2), slice(2, -2))
        speed = float(jnp.maximum(jnp.abs(u).max(), jnp.abs(v).max()))
        scale = speed / float(model.grid.R * model.grid.dlat)
        assert float(jnp.abs(divergence[inner]).max()) < 0.2 * scale

    def test_a_zonal_streamfunction_gives_no_meridional_flow(self):
        # In float64: the corner averages of a psi of 1e7 round at 1e-7 m/s.
        with jax.enable_x64(True):
            model = build()
            _, v = model.velocities(zonal_streamfunction(model))
            assert float(jnp.abs(v[INTERIOR]).max()) == pytest.approx(0.0, abs=1e-9)

    def test_sign_convention_is_the_usual_one(self):
        """u = -dpsi/dy: a poleward-increasing psi gives westward flow."""
        model = build()
        lat = latitudes(model.grid)
        psi = model._expand(jnp.asarray((1.0e7 * lat)[1:-1, 1:-1]))
        u, _ = model.velocities(psi)
        assert float(jnp.mean(u[2:-2, 2:-2])) < 0.0


class TestCoriolisAndBeta:
    def test_f_is_the_full_latitudinal_sine(self):
        model = build()
        np.testing.assert_allclose(
            model.f_field, 2.0 * OMEGA_EARTH * jnp.sin(latitudes(model.grid)), rtol=1e-6
        )

    def test_a_zonally_symmetric_state_is_steady(self):
        """No meridional flow and no zonal structure means no advection.

        This is what confirms beta enters through advection of absolute
        vorticity rather than through a hard-coded constant.
        """
        model = build()
        psi = zonal_streamfunction(model)
        state = model.apply_boundary_conditions(
            SphericalQGState(potential_vorticity=model.laplacian(psi))
        )
        tendency = model.vector_field(0.0, state)
        inner = (slice(2, -2), slice(2, -2))
        vorticity_scale = float(jnp.abs(state.potential_vorticity[inner]).max())
        rate = vorticity_scale * 2.0 * OMEGA_EARTH
        assert float(jnp.abs(tendency.potential_vorticity[inner]).max()) < 0.05 * rate

    def test_a_zonally_varying_state_is_not_steady(self):
        """Otherwise the steadiness test above would be vacuous."""
        model = build()
        state = model.apply_boundary_conditions(
            SphericalQGState(
                potential_vorticity=model.laplacian(smooth_streamfunction(model))
            )
        )
        tendency = model.vector_field(0.0, state)
        inner = (slice(2, -2), slice(2, -2))
        assert float(jnp.abs(tendency.potential_vorticity[inner]).max()) > 0.0


class TestBoundaryConditions:
    def test_longitude_wraps(self):
        model = build()
        rng = np.random.RandomState(2)
        state = model.apply_boundary_conditions(
            SphericalQGState(
                potential_vorticity=jnp.asarray(rng.randn(model.grid.Ny, model.grid.Nx))
            )
        )
        np.testing.assert_allclose(
            state.potential_vorticity[:, 0], state.potential_vorticity[:, -2]
        )
        np.testing.assert_allclose(
            state.potential_vorticity[:, -1], state.potential_vorticity[:, 1]
        )

    def test_vorticity_is_zero_on_the_polar_rows(self):
        model = build()
        rng = np.random.RandomState(3)
        state = model.apply_boundary_conditions(
            SphericalQGState(
                potential_vorticity=jnp.asarray(rng.randn(model.grid.Ny, model.grid.Nx))
            )
        )
        np.testing.assert_array_equal(np.asarray(state.potential_vorticity)[0, :], 0.0)
        np.testing.assert_array_equal(np.asarray(state.potential_vorticity)[-1, :], 0.0)


class TestDiagnostics:
    def test_invariants_are_advertised(self):
        model = build()
        state = SphericalQGState(
            potential_vorticity=model.laplacian(smooth_streamfunction(model))
        )
        assert set(model.diagnose(state).invariants()) == {
            "kinetic_energy",
            "enstrophy",
            "circulation",
        }

    def test_energy_and_enstrophy_are_positive(self):
        model = build()
        state = SphericalQGState(
            potential_vorticity=model.laplacian(smooth_streamfunction(model))
        )
        diagnostics = model.diagnose(state)
        assert float(diagnostics.kinetic_energy) > 0.0
        assert float(diagnostics.enstrophy) > 0.0

    def test_a_state_at_rest_has_no_energy(self):
        model = build()
        zeros = jnp.zeros((model.grid.Ny, model.grid.Nx))
        diagnostics = model.diagnose(SphericalQGState(potential_vorticity=zeros))
        assert float(diagnostics.kinetic_energy) == pytest.approx(0.0)
        assert float(diagnostics.enstrophy) == pytest.approx(0.0)

    def test_energy_scales_quadratically_with_amplitude(self):
        model = build()
        psi = smooth_streamfunction(model)
        single = float(
            model.diagnose(
                SphericalQGState(potential_vorticity=model.laplacian(psi))
            ).kinetic_energy
        )
        double = float(
            model.diagnose(
                SphericalQGState(potential_vorticity=model.laplacian(2.0 * psi))
            ).kinetic_energy
        )
        assert double / single == pytest.approx(4.0, rel=1e-3)


class TestIntegration:
    @pytest.mark.slow
    def test_stays_finite(self):
        model = build(nx=32, ny=16, lateral_viscosity=1e4)
        state = model.apply_boundary_conditions(
            SphericalQGState(
                potential_vorticity=model.laplacian(smooth_streamfunction(model, 1e6))
            )
        )
        out = model.integrate(state, t0=0.0, t1=6 * 3600.0, dt=1800.0).ys
        assert np.isfinite(np.asarray(out.potential_vorticity)).all()

    def test_the_state_actually_evolves(self):
        model = build(nx=32, ny=16)
        state = model.apply_boundary_conditions(
            SphericalQGState(
                potential_vorticity=model.laplacian(smooth_streamfunction(model, 1e6))
            )
        )
        final = jax.tree_util.tree_map(
            lambda leaf: leaf[-1],
            model.integrate(state, t0=0.0, t1=6 * 3600.0, dt=1800.0).ys,
        )
        change = float(
            jnp.abs(final.potential_vorticity - state.potential_vorticity).max()
        )
        assert change > 1e-3 * float(jnp.abs(state.potential_vorticity).max())


class TestTransforms:
    @pytest.mark.slow
    def test_jit(self):
        model = build(nx=32, ny=16)
        state = SphericalQGState(
            potential_vorticity=model.laplacian(smooth_streamfunction(model))
        )
        jitted = eqx.filter_jit(lambda m, s: m.vector_field(0.0, s))
        got = jitted(model, state).potential_vorticity
        expected = model.vector_field(0.0, state).potential_vorticity
        # Relative to the tendency's own magnitude, as jit reorders sums.
        difference = float(jnp.abs(got - expected).max())
        assert difference / float(jnp.abs(expected).max()) < 1e-3

    def test_grad_reaches_the_parameters(self):
        model = build(nx=32, ny=16, lateral_viscosity=1e4)
        state = SphericalQGState(
            potential_vorticity=model.laplacian(smooth_streamfunction(model))
        )

        def loss(m):
            return jnp.sum(m.vector_field(0.0, state).potential_vorticity ** 2)

        grads = eqx.filter_grad(loss)(model)
        assert np.isfinite(float(grads.params.lateral_viscosity))

    def test_grid_is_a_pytree_not_a_static_field(self):
        model = build()
        leaves = jax.tree_util.tree_leaves(model.grid)
        arrays = [leaf for leaf in leaves if hasattr(leaf, "shape") and leaf.shape]
        assert arrays


class TestGeometryRestrictionsAreStated:
    """``psi = 0`` on both polar rows is a wall, not a pole.

    A zonal solid-body flow has ``psi`` proportional to ``sin(phi)``,
    which takes different values at the two poles and cannot be
    represented at all under that condition — so a full-sphere range
    would silently solve a different problem.
    """

    def test_a_full_sphere_latitude_range_is_rejected(self):
        with pytest.raises(ValueError, match="reaches a pole"):
            build(lat_range=(-90.0, 90.0))

    def test_a_regional_longitude_span_is_rejected(self):
        with pytest.raises(ValueError, match="periodic"):
            build(lon_range=(0.0, 120.0))

    def test_a_band_is_still_accepted(self):
        assert build(lat_range=(-85.0, 85.0)) is not None


class TestPvInversionAssertionAcceptsThisModel:
    """The preflight check must recognise the spherical spelling.

    The Cartesian model keeps its inversion private and its Laplacian
    on ``ops``; this one exposes ``invert_pv`` and a separate
    ``laplacian`` operator, and the check used to reject it before
    testing anything.
    """

    def test_the_model_exposes_the_pair_the_check_looks_for(self):
        model = build()
        assert callable(model.invert_pv)
        assert callable(model.laplacian)

    def test_the_round_trip_the_check_performs_closes(self):
        model = build()
        psi = smooth_streamfunction(model)
        q = model.laplacian(psi)
        residual = model.laplacian(model.invert_pv(q)) - q
        relative = float(
            jnp.linalg.norm(residual[INTERIOR]) / jnp.linalg.norm(q[INTERIOR])
        )
        assert relative < 1e-4


class TestConstrainedRowsStayConstrained:
    """``q = 0`` on the polar rows must survive a step.

    The integrator projects only the RHS input, so a nonzero tendency
    there would accumulate and break the Dirichlet condition the PV
    inversion assumes.
    """

    def state(self, model):
        return model.apply_boundary_conditions(
            SphericalQGState(
                potential_vorticity=model.laplacian(smooth_streamfunction(model))
            )
        )

    def test_the_tendency_vanishes_on_the_polar_rows(self):
        model = build()
        tendency = model.vector_field(0.0, self.state(model))
        np.testing.assert_array_equal(
            np.asarray(tendency.potential_vorticity)[0, :], 0.0
        )
        np.testing.assert_array_equal(
            np.asarray(tendency.potential_vorticity)[-1, :], 0.0
        )

    def test_the_interior_tendency_is_not_zero(self):
        model = build()
        tendency = model.vector_field(0.0, self.state(model))
        assert float(jnp.abs(tendency.potential_vorticity[2:-2, 2:-2]).max()) > 0.0

    def test_the_condition_survives_an_integration(self):
        model = build(nx=32, ny=16, lateral_viscosity=1e4)
        out = model.integrate(self.state(model), t0=0.0, t1=6 * 3600.0, dt=1800.0).ys
        final = np.asarray(out.potential_vorticity[-1])
        np.testing.assert_allclose(final[0, :], 0.0, atol=1e-12)
        np.testing.assert_allclose(final[-1, :], 0.0, atol=1e-12)


class TestTheWindSourceRespectsTheMask:
    """An unmasked source injects vorticity over land.

    Nothing projects it back out of the returned state, so it
    persists into the snapshots and into ``diagnose``.
    """

    def model(self):
        bare = build()
        wet = np.ones((bare.grid.Ny, bare.grid.Nx), dtype=bool)
        wet[8:12, 5:9] = False
        mask = Mask2D.from_mask(jnp.asarray(wet))
        return build(mask=mask, wind_amplitude=1.0, wind_profile="zonal"), mask

    def state(self, model):
        return SphericalQGState(
            potential_vorticity=jnp.zeros((model.grid.Ny, model.grid.Nx))
        )

    def test_no_source_on_dry_cells(self):
        model, mask = self.model()
        dq = np.asarray(model.vector_field(0.0, self.state(model)).potential_vorticity)
        dry = ~np.asarray(mask.wet(at="T")).astype(bool)
        # The polar rows are zeroed by the boundary condition anyway;
        # look only at the land block in the interior.
        np.testing.assert_allclose(dq[1:-1][dry[1:-1]], 0.0, atol=0.0)

    def test_the_wet_cells_are_still_forced(self):
        model, _ = self.model()
        dq = np.asarray(model.vector_field(0.0, self.state(model)).potential_vorticity)
        assert float(np.abs(dq).max()) > 0.0


class TestTheInversionIgnoresVorticityOnLand:
    """The masked Laplacian is zero on land, so vorticity there has no solution.

    Conjugate gradients on such a right-hand side diverged (1e-6 of noise on
    an island gave a streamfunction of 1e239), and the tendency with it.
    """

    def test_land_vorticity_does_not_change_the_streamfunction(self):
        bare = build()
        wet = np.ones((bare.grid.Ny, bare.grid.Nx), dtype=bool)
        wet[8:12, 5:9] = False
        model = build(mask=Mask2D.from_mask(jnp.asarray(wet)))
        dry = ~np.asarray(model.mask.wet(at="T")).astype(bool)
        q = 1e-6 * jax.random.normal(jax.random.key(0), dry.shape)
        on_ocean = jnp.where(jnp.asarray(dry), 0.0, q)
        psi = np.asarray(model.invert_pv(q))
        assert np.isfinite(psi).all()
        np.testing.assert_allclose(
            psi, np.asarray(model.invert_pv(on_ocean)), rtol=0.0, atol=0.0
        )


def _with_land(nx, ny, *, land="block", **kw):
    """A model with land: a ``block``, one with a ``lake``, or caps with a ``strait``.

    The strait of two cells opens in a zonal wall, south of which land covers the
    wall of the band, so that ψ is about 14 times as large as without land.
    """
    wet = np.ones((ny + 2, nx + 2), dtype=bool)
    if land == "strait":
        wet[: ny // 6] = False
        wet[ny // 2] = False
        wet[ny // 2, nx // 3 : nx // 3 + 2] = True
    else:
        wet[ny // 3 : 2 * ny // 3, nx // 4 : nx // 2] = False
    if land == "lake":
        wet[ny // 2 - 2 : ny // 2 + 2, nx // 3 - 2 : nx // 3 + 2] = True
    return build(nx=nx, ny=ny, mask=Mask2D.from_mask(jnp.asarray(wet)), **kw)


def _planetary_vorticity(model):
    """A smooth vorticity of zonal wavenumber 4."""
    lat, lon = latitudes(model.grid), longitudes(model.grid)
    return jnp.asarray(1e-5 * np.sin(4.0 * lon) * np.cos(lat) ** 4)


def _relative_residual(model, q, psi):
    q = model._masked(q)[INTERIOR]
    residual = model.laplacian(psi)[INTERIOR] - q
    return float(jnp.linalg.norm(residual) / jnp.linalg.norm(q))


class TestTheInversionOnAFineGrid:
    """Plain conjugate gradients stopped at 500 steps, and nothing said so.

    At 256 x 128 cells it needed 862, and psi was wrong by 0.9 %. In float32 a
    smooth vorticity gave NaN from 128 x 64 cells on.
    """

    def test_it_recovers_the_streamfunction(self):
        with jax.enable_x64(True):
            model = build(nx=256, ny=128)
            psi = smooth_streamfunction(model)
            recovered = model.invert_pv(model.laplacian(psi))
            error = jnp.linalg.norm(recovered - psi) / jnp.linalg.norm(psi)
        assert float(error) < 1e-11

    def test_it_solves_beside_land_in_a_few_steps(self):
        with jax.enable_x64(True):
            model = _with_land(256, 128, cg_max_steps=15)
            q = _planetary_vorticity(model)
            assert _relative_residual(model, q, model.invert_pv(q)) < 1e-5

    @pytest.mark.parametrize("land", [None, "block", "strait"])
    def test_float32_is_as_accurate_as_its_rounding(self, land):
        """Behind a strait the residual of a correct ψ is as large as q in float32."""

        def invert():
            if land is None:
                model = build(nx=256, ny=128)
            else:
                model = _with_land(256, 128, land=land)
            q = _planetary_vorticity(model) + jnp.asarray(1e-5)
            return np.asarray(eqx.filter_jit(model.invert_pv)(q))

        with jax.enable_x64(False):
            single = invert()
        with jax.enable_x64(True):
            double = invert()
        assert (single.dtype, double.dtype) == (np.float32, np.float64)
        # eps N² is 2e-3 for 128 rows; the uniform part of q took 3e-5 of it
        assert np.abs(single - double).max() < 1e-4 * np.abs(double).max()


class TestAnInversionThatFailsRaises:
    """It used to return its last iterate, of 1e37 for a lake."""

    @pytest.mark.parametrize("jit", [False, True], ids=["eager", "jit"])
    def test_too_few_steps(self, jit):
        model = _with_land(48, 24, cg_max_steps=2)
        invert = eqx.filter_jit(model.invert_pv) if jit else model.invert_pv
        with pytest.raises(eqx.EquinoxRuntimeError, match="did not converge"):
            invert(_planetary_vorticity(model))

    @pytest.mark.parametrize("size", [48, 128])
    def test_a_lake_has_no_solution(self, size):
        model = _with_land(size, size // 2, land="lake")
        with pytest.raises(eqx.EquinoxRuntimeError, match="land closes off"):
            eqx.filter_jit(model.invert_pv)(jnp.full(model.grid.shape, 1e-5))


@pytest.mark.parametrize("land", [False, True], ids=["open", "land"])
def test_a_run_that_blew_up_stays_nan(land):
    """The monitors of a run look for it, so the inversion must not raise."""
    model = _with_land(16, 8) if land else build(nx=16, ny=8)
    q = jnp.zeros(model.grid.shape).at[2, 2].set(jnp.nan)
    assert np.isnan(np.asarray(model.invert_pv(q))[INTERIOR]).any()


@pytest.mark.parametrize("double", [False, True], ids=["float32", "float64"])
def test_the_gradient_beside_land_scales_with_the_cotangent(double):
    """The solve of the gradient has a tolerance of its own.

    It took that of the inversion, which is far too large or too small when the
    cotangent has another size than the vorticity.
    """
    with jax.enable_x64(double):
        model = _with_land(16, 8)
        q = _planetary_vorticity(model)
        cotangent = model._masked(smooth_streamfunction(model, 1.0))

        @jax.jit
        def both_sides(size):
            psi, pullback = jax.vjp(model.invert_pv, q)
            (gradient,) = pullback(size * cotangent)
            # ⟨ψ̄, L⁻¹ q⟩ = ⟨L⁻ᵀ ψ̄, q⟩
            return size * jnp.vdot(cotangent, psi), jnp.vdot(gradient, q)

        for size in (1e-20, 1.0, 1e20):
            forward, backward = both_sides(size)
            assert float(backward) == pytest.approx(float(forward), rel=1e-5)


class TestSphericalQgFactoryPreservesConstrainedParameters:
    """``jnp.asarray`` cannot convert a paramax wrapper."""

    def test_a_positive_viscosity_is_accepted(self):
        model = build(lateral_viscosity=Reparametrised("softplus").parameter(1.0e3))
        assert isinstance(model.params.lateral_viscosity, paramax.Parameterize)
        assert float(paramax.unwrap(model.params).lateral_viscosity) == pytest.approx(
            1.0e3, rel=1e-4
        )

    def test_a_frozen_drag_is_accepted(self):
        assert isinstance(
            build(bottom_drag=frozen(1e-7)).params.bottom_drag, paramax.NonTrainable
        )

    def test_plain_numbers_still_work(self):
        assert float(build(bottom_drag=1e-7).params.bottom_drag) == pytest.approx(1e-7)


@pytest.mark.parametrize("land", [False, True], ids=["open", "land"])
def test_gradients_are_finite_with_no_vorticity(land):
    """The inversion is linear, so its gradient at q = 0 is that at any other q."""
    with jax.enable_x64(True):
        model = _with_land(16, 8) if land else build(nx=16, ny=8)
        psi = smooth_streamfunction(model, 1.0)

        def loss(q):
            return jnp.vdot(psi, model.invert_pv(q))

        gradient = jax.jit(jax.grad(loss))
        at_rest = gradient(jnp.zeros(model.grid.shape))
        moving = gradient(model.laplacian(psi))
    assert np.abs(at_rest).max() > 0.0
    np.testing.assert_allclose(
        at_rest, moving, rtol=1e-4, atol=1e-4 * np.abs(moving).max()
    )
