"""Tests for the reduced-order basis forcing (sesmax_param._src.basis).

The headline test is the QG-parity check: a one-column ``BasisForcing`` lifted
by ``ForcingTerm`` reproduces the hand-written ``dq = dq + tau0 * wind_forcing``
tendency bit for bit, validating the design's central "the existing forcing is
the one-column special case" claim without any functax dependency.
"""

from __future__ import annotations

from typing import ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import paramax
import pytest
from jaxtyping import Array, Float

from sesmax_core import ForcingTerm, State, add_to, add_vector_to
from sesmax_core.domain import Domain
from sesmax_param import (
    BasisForcing,
    ConstantInTime,
    FourierInTime,
    GaussianWindowsInTime,
    HatInTime,
    SeasonalWindForcing,
    SpatialBasis,
    TransformedForcing,
    VectorBasisForcing,
    control_filter,
    matern_spectral_density,
    spatial_from_divfree,
    spatial_from_eof,
    spatial_from_fourier,
    spatial_from_gabor,
    spatial_from_graph_laplacian,
    spatial_from_rbf,
    spatial_from_spherical_rbf,
    spatial_from_wavelet,
    tile_in_time,
)


# The QG state these tests were written against, copied from somax 9cb19b3
# (somax/_src/models/qg/barotropic.py): only its field and class variable
# matter for ForcingTerm.
class BarotropicQGState(State):
    """State for the barotropic quasi-geostrophic model (as in somax)."""

    q: Float[Array, "Ny Nx"]
    mask_locations: ClassVar[dict[str, str]] = {"q": "h"}


def _divfree_forcing(domain, **kw):
    """Divergence-free (u, v) forcing from the core's generic pieces.

    What somax's ``geostrophic_currents`` preset builds (it moves with the
    ocean component, with the other presets and their tests): a
    ``spatial_from_divfree`` frame, constant in time, zero coefficients.
    """
    spatial = spatial_from_divfree(domain, **kw)
    m = spatial.Phi.shape[1]
    return VectorBasisForcing(
        coeffs=jnp.zeros(m),
        spatial=spatial,
        temporal=ConstantInTime(m=m),
        grid_shape=tuple(domain.Nx),
    )


def _one_column_forcing(pattern, coeff):
    """A one-column BasisForcing: field(t) = coeff * pattern (constant in time)."""
    phi = pattern.reshape(-1)[:, None]
    spatial = SpatialBasis.from_array(phi)
    return BasisForcing(
        coeffs=jnp.array([coeff]),
        spatial=spatial,
        temporal=ConstantInTime(m=1),
        grid_shape=pattern.shape,
    )


class TestSpatialBasis:
    def test_synthesize_shape_and_value(self):
        phi = jnp.arange(12.0).reshape(6, 2)
        sb = SpatialBasis.from_array(phi)
        coeffs = jnp.array([1.0, -2.0])
        np.testing.assert_allclose(sb.synthesize(coeffs), phi @ coeffs, atol=1e-6)

    def test_default_std_is_ones(self):
        sb = SpatialBasis.from_array(jnp.ones((4, 3)))
        np.testing.assert_array_equal(sb.prior_std(), jnp.ones(3))

    def test_analyze_synthesize_roundtrip_orthonormal(self):
        # Orthonormal columns => analyze is the exact inverse of synthesize.
        q, _ = jnp.linalg.qr(jax.random.normal(jax.random.PRNGKey(0), (8, 3)))
        sb = SpatialBasis.from_array(q)
        coeffs = jnp.array([0.5, -1.0, 2.0])
        np.testing.assert_allclose(sb.analyze(sb.synthesize(coeffs)), coeffs, atol=1e-5)


class TestBasisForcing:
    def test_call_reshapes_to_grid(self):
        bf = _one_column_forcing(jnp.ones((5, 7)), coeff=3.0)
        out = bf(0.0)
        assert out.shape == (5, 7)
        np.testing.assert_allclose(out, 3.0, atol=1e-6)

    def test_whiten_sets_scaled_coeffs(self):
        phi = jnp.ones((6, 3))
        std = jnp.array([2.0, 0.5, 4.0])
        bf = BasisForcing(
            coeffs=jnp.zeros(3),
            spatial=SpatialBasis.from_array(phi, std=std),
            temporal=ConstantInTime(m=3),
            grid_shape=(2, 3),
        )
        u = jnp.array([1.0, -2.0, 0.5])
        whitened = bf.whiten(u)
        np.testing.assert_allclose(whitened.coeffs, std * u, atol=1e-6)
        # round-trip: dividing by std recovers u
        np.testing.assert_allclose(whitened.coeffs / std, u, atol=1e-6)

    def test_regularization_value(self):
        std = jnp.array([2.0, 0.5])
        coeffs = jnp.array([4.0, 1.0])
        bf = BasisForcing(
            coeffs=coeffs,
            spatial=SpatialBasis.from_array(jnp.ones((4, 2)), std=std),
            temporal=ConstantInTime(m=2),
            grid_shape=(2, 2),
        )
        expected = 0.5 * jnp.sum((coeffs / std) ** 2)
        np.testing.assert_allclose(bf.regularization(), expected, atol=1e-6)


class TestSeasonalWindParity:
    def test_one_mode_fourier_reproduces_seasonal_wind(self):
        # SeasonalWindForcing(tau0, omega, phase) = tau0 * cos(omega t + phase).
        tau0 = jax.random.normal(jax.random.PRNGKey(1), (4, 5))
        omega, phase = 2.0 * jnp.pi / 10.0, 0.3
        swf = SeasonalWindForcing(tau0=tau0, omega=omega, phase=phase)

        bf = BasisForcing(
            coeffs=jnp.array([1.0]),
            spatial=SpatialBasis.from_array(tau0.reshape(-1)[:, None]),
            temporal=FourierInTime(freqs=jnp.array([omega]), phases=jnp.array([phase])),
            grid_shape=tau0.shape,
        )
        for t in (0.0, 1.7, 5.0, 9.3):
            np.testing.assert_allclose(bf(t), swf(t, grid=None), atol=1e-6)


class TestForcingTermQGParity:
    def test_reproduces_qg_wind_tendency_bitwise(self):
        # QG barotropic adds  dq = dq + tau0 * wind_forcing  (qg/barotropic.py:146).
        Ny, Nx = 8, 8
        tau0 = 0.7
        wind_forcing = jax.random.normal(jax.random.PRNGKey(2), (Ny, Nx))

        # one-column BasisForcing reproduces  tau0 * wind_forcing
        forcing = _one_column_forcing(wind_forcing, coeff=tau0)
        term = ForcingTerm(forcing, place=add_to("q"))

        state = BarotropicQGState(q=jnp.zeros((Ny, Nx)))
        tendency = term(0.0, state)

        # hand-written QG line, exactly:
        expected_dq = jnp.zeros((Ny, Nx)) + tau0 * wind_forcing
        np.testing.assert_array_equal(tendency.q, expected_dq)

    def test_zeros_other_components(self):
        # ForcingTerm writes only the targeted component; the rest stays zero.
        state = BarotropicQGState(q=jnp.ones((4, 4)))
        forcing = _one_column_forcing(jnp.ones((4, 4)), coeff=1.0)
        term = ForcingTerm(forcing, place=add_to("q"))
        tendency = term(0.0, state)
        # only q is touched and it equals the field (not state.q + field, since
        # the term builds its own zeros tendency)
        np.testing.assert_allclose(tendency.q, jnp.ones((4, 4)), atol=1e-6)

    def test_layer_placement(self):
        # add_to("q", layer=0) targets a single layer of a stacked component.
        class LayeredState(eqx.Module):
            q: jnp.ndarray

        state = LayeredState(q=jnp.zeros((3, 4, 4)))
        forcing = _one_column_forcing(jnp.ones((4, 4)), coeff=2.0)
        term = ForcingTerm(forcing, place=add_to("q", layer=0))
        tendency = term(0.0, state)
        np.testing.assert_allclose(tendency.q[0], 2.0, atol=1e-6)
        assert bool((tendency.q[1:] == 0).all())


class TestControlScoping:
    def test_control_filter_selects_only_coeffs(self):
        bf = _one_column_forcing(jnp.ones((4, 4)), coeff=1.0)
        diff, _static = eqx.partition(bf, control_filter(bf))
        # coeffs survive in the differentiable partition; the dictionary does not
        assert diff.coeffs is not None
        assert diff.spatial.Phi is None
        assert diff.spatial.std is None

    def test_grad_only_flows_to_coeffs(self):
        bf = _one_column_forcing(
            jax.random.normal(jax.random.PRNGKey(3), (4, 4)), coeff=1.0
        )
        filt = control_filter(bf)
        diff, static = eqx.partition(bf, filt)

        def loss(diff):
            forcing = eqx.combine(diff, static)
            return jnp.sum(forcing(0.5) ** 2)

        grads = jax.grad(loss)(diff)
        assert grads.coeffs is not None
        assert bool(jnp.any(grads.coeffs != 0.0))
        assert grads.spatial.Phi is None  # never differentiated


class TestTransformedForcing:
    def test_inverse_applied(self):
        base = _one_column_forcing(jnp.ones((3, 3)), coeff=2.0)  # field = 2.0
        tf = TransformedForcing(base=base, inverse=lambda z: 10.0**z)
        np.testing.assert_allclose(tf(0.0), 10.0**2.0, atol=1e-4)


# --- functax-facing builders and the preset bank -----------------------------
#
# These exercise sesmax_core._src.forcing_bank, which evaluates the *real*
# public functax bases (gabor_frame_grid, rbf_basis, gaussian_window_features)
# on a Domain. They confirm the (Ngrid,) -> Nx reshape, the wavenumber-law
# prior, and the separable space-time tiling, on top of the dependency-free
# core above.


def _domain_2d(ny: int = 5, nx: int = 7) -> Domain:
    """A small rectangular [0, 1]^2 domain with distinct axis sizes."""
    xmin, xmax = (0.0, 0.0), (1.0, 1.0)
    Nx = (ny, nx)
    dx = (1.0 / (ny - 1), 1.0 / (nx - 1))
    return Domain(xmin=xmin, xmax=xmax, dx=dx, Nx=Nx, Lx=(1.0, 1.0))


class TestSpatialFromGabor:
    def test_shapes_match_grid(self):
        domain = _domain_2d()
        sb = spatial_from_gabor(domain, n_scales=2, base_scale=0.25)
        ngrid = domain.coords.shape[0]
        assert sb.Phi.shape[0] == ngrid
        assert sb.std.shape == (sb.Phi.shape[1],)

    def test_prior_std_follows_wavenumber_law(self):
        from functax.basis.local import gabor_frame_grid

        domain = _domain_2d()
        amp, slope = 1.0, 4.0
        sb = spatial_from_gabor(
            domain, n_scales=2, base_scale=0.25, slope=slope, amplitude=amp
        )
        bounds = np.stack(
            [np.asarray(domain.xmin, float), np.asarray(domain.xmax, float)], axis=-1
        )
        _, _, _, k = gabor_frame_grid(
            domain.coords, bounds, n_scales=2, base_scale=0.25
        )
        expected = jnp.sqrt(amp * k ** (-slope))
        np.testing.assert_allclose(sb.prior_std(), expected, atol=1e-6)


class TestSpatialFromRBF:
    def test_shape_and_prescribed_std(self):
        domain = _domain_2d()
        centers = jnp.array([[0.2, 0.2], [0.8, 0.8]])
        widths = jnp.array([0.1, 0.1])
        sb = spatial_from_rbf(domain, centers, widths, kernel="wendland_c2", std=3.0)
        assert sb.Phi.shape == (domain.coords.shape[0], 2)
        # a scalar std is broadcast to one value per atom
        np.testing.assert_array_equal(sb.prior_std(), jnp.full((2,), 3.0))

    def test_wendland_compact_support(self):
        # A narrow Wendland atom is exactly zero at grid points beyond its width.
        domain = _domain_2d()
        centers = jnp.array([[0.0, 0.0]])
        widths = jnp.array([0.1])
        sb = spatial_from_rbf(domain, centers, widths, kernel="wendland_c2")
        # the far corner (1, 1) is well outside the 0.1 support of the (0,0) atom
        assert bool((sb.Phi[-1] == 0.0).all())


class TestGaussianWindowsInTime:
    def test_weights_shape_and_peak(self):
        gw = GaussianWindowsInTime(
            centers=jnp.array([2.0, 8.0]), widths=jnp.array([1.0, 1.0])
        )
        w = gw.weights(2.0)
        assert w.shape == (2,)
        np.testing.assert_allclose(w[0], 1.0, atol=1e-6)  # peak at its own centre
        expected = jnp.exp(-0.5 * ((2.0 - 8.0) / 1.0) ** 2)
        np.testing.assert_allclose(w[1], expected, atol=1e-6)


class TestHatInTime:
    KNOTS = jnp.array([0.0, 1.0, 3.0, 7.0])

    def _forcing(self, coeffs):
        # Two grid cells, each with its own scale, on every knot's column.
        dictionary = jnp.outer(jnp.array([1.0, 2.0]), jnp.ones(4))
        spatial = SpatialBasis.from_array(dictionary, std=jnp.ones(4))
        return BasisForcing(
            coeffs=coeffs,
            spatial=spatial,
            temporal=HatInTime(knots=self.KNOTS),
            grid_shape=(2,),
        )

    def test_weights_are_one_at_their_own_knot_and_zero_at_the_others(self):
        hats = HatInTime(knots=self.KNOTS)
        weights = jax.vmap(hats.weights)(self.KNOTS)
        np.testing.assert_allclose(weights, jnp.eye(4), atol=1e-6)

    @pytest.mark.parametrize("t", [-1.0, 0.0, 0.25, 1.0, 2.2, 6.9, 7.0, 9.0])
    def test_weights_sum_to_one(self, t):
        total = jnp.sum(HatInTime(knots=self.KNOTS).weights(t))
        np.testing.assert_allclose(total, 1.0, atol=1e-6)

    @pytest.mark.parametrize("t", [-1.0, 0.0, 0.25, 1.0, 2.2, 6.9, 7.0, 9.0])
    def test_forcing_matches_interpolating_its_coefficients(self, t):
        coeffs = jnp.array([1.0, -2.0, 0.5, 4.0])
        field = self._forcing(coeffs)(t)
        value = jnp.interp(t, self.KNOTS, coeffs)
        np.testing.assert_allclose(field, jnp.array([1.0, 2.0]) * value, rtol=1e-6)

    def test_gradient_reaches_only_the_active_coefficients(self):
        forcing = self._forcing(jnp.array([1.0, -2.0, 0.5, 4.0]))
        trainable, fixed = eqx.partition(forcing, control_filter(forcing))

        def total(candidate):
            return jnp.sum(eqx.combine(candidate, fixed)(2.0))

        gradient = eqx.filter_grad(total)(trainable).coeffs

        # At t = 2, halfway from knot 1 to knot 3, on cells scaled 1 and 2.
        expected = jnp.array([0.0, 1.5, 1.5, 0.0])
        np.testing.assert_allclose(gradient, expected, rtol=1e-6)

    def test_runs_under_jit(self):
        hats = HatInTime(knots=self.KNOTS)
        jitted = eqx.filter_jit(hats.weights)
        np.testing.assert_array_equal(jitted(2.0), hats.weights(2.0))

    def test_accepts_knots_as_a_list(self):
        hats = HatInTime(knots=[0.0, 1.0, 3.0])
        np.testing.assert_allclose(hats.weights(0.5), jnp.array([0.5, 0.5, 0.0]))

    def test_can_be_built_inside_a_trace(self):
        @jax.jit
        def weights(t):
            return HatInTime(knots=self.KNOTS).weights(t)

        np.testing.assert_allclose(weights(0.5), jnp.array([0.5, 0.5, 0.0, 0.0]))

    @pytest.mark.parametrize(
        "knots", [[0.0, 2.0, 1.0], [0.0, 1.0, 1.0], [[0.0, 1.0], [2.0, 3.0]]]
    )
    def test_rejects_knots_that_are_not_increasing(self, knots):
        with pytest.raises(ValueError, match="strictly increasing"):
            HatInTime(knots=jnp.array(knots))


class TestTileInTime:
    def test_separable_layout_and_synthesis(self):
        # 2 spatial atoms x 2 temporal windows -> 4 columns.
        phi_s = jnp.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])  # (Ngrid=3, m_s=2)
        spatial = SpatialBasis.from_array(phi_s, std=jnp.array([5.0, 7.0]))
        centers, widths = jnp.array([0.0, 10.0]), jnp.array([1.0, 1.0])
        tiled, temporal = tile_in_time(spatial, centers, widths)

        assert tiled.Phi.shape == (3, 4)
        # column p*m_s + j holds spatial atom j (temporal-major blocks)
        np.testing.assert_array_equal(tiled.Phi[:, 0], phi_s[:, 0])
        np.testing.assert_array_equal(tiled.Phi[:, 1], phi_s[:, 1])
        np.testing.assert_array_equal(tiled.Phi[:, 2], phi_s[:, 0])
        np.testing.assert_array_equal(tiled.Phi[:, 3], phi_s[:, 1])
        # std and temporal geometry line up with the tiled columns
        np.testing.assert_array_equal(tiled.std, jnp.array([5.0, 7.0, 5.0, 7.0]))
        np.testing.assert_array_equal(
            temporal.centers, jnp.array([0.0, 0.0, 10.0, 10.0])
        )

        # the BasisForcing realises eps = sum_{p,j} w_{p,j} phi_j(x) chi_p(t)
        coeffs = jnp.array([1.0, 2.0, 3.0, 4.0])
        bf = BasisForcing(
            coeffs=coeffs, spatial=tiled, temporal=temporal, grid_shape=(3, 1)
        )
        t = 0.0
        chi = temporal.weights(t)
        expected_flat = tiled.Phi @ (coeffs * chi)
        np.testing.assert_allclose(bf(t).reshape(-1), expected_flat, atol=1e-6)


# --- spectral / data-driven / wavelet builders (functax bases) ------


class TestSpatialFromFourier:
    def test_shape_and_matern_prior_decay(self):
        domain = _domain_2d(ny=8, nx=8)
        sb = spatial_from_fourier(domain, num_basis_per_dim=4, length_scale=0.3)
        assert sb.Phi.shape[0] == domain.coords.shape[0]
        assert sb.std.shape == (sb.Phi.shape[1],)
        # Matern HSGP prior: variance falls off with the eigen-wavenumber, so the
        # lowest mode carries more std than the highest.
        assert float(sb.std[0]) > float(sb.std[-1])
        assert bool(jnp.all(jnp.isfinite(sb.std)))

    def test_matern_spectral_density_matches_closed_form(self):
        import math

        omega = jnp.array([0.0, 1.0, 2.0])
        nu, ell, var, d = 1.5, 0.7, 2.0, 2
        out = matern_spectral_density(
            omega, variance=var, length_scale=ell, nu=nu, ndim=d
        )
        kappa2 = 2.0 * nu / ell**2
        alpha = nu + d / 2.0
        const = (
            var
            * 2.0**d
            * math.pi ** (d / 2.0)
            * math.gamma(alpha)
            * (2.0 * nu) ** nu
            / (math.gamma(nu) * ell ** (2.0 * nu))
        )
        expected = const * (kappa2 + omega**2) ** (-alpha)
        np.testing.assert_allclose(out, expected, rtol=1e-6)


class TestSpatialFromGraphLaplacian:
    def test_shapes_and_smoothness_prior(self):
        # ring graph over 12 nodes
        v = 12
        a = np.zeros((v, v))
        for i in range(v):
            a[i, (i + 1) % v] = 1.0
            a[(i + 1) % v, i] = 1.0
        sb = spatial_from_graph_laplacian(jnp.asarray(a), 5)
        assert sb.Phi.shape == (v, 5)
        assert sb.std.shape == (5,)
        # smoother (lower-eigenvalue) modes carry at least as much prior std
        assert bool(jnp.all(jnp.diff(sb.std) <= 1e-6))


class TestSpatialFromEOF:
    def test_orthonormal_and_prior_from_singular_values(self):
        domain = _domain_2d(ny=5, nx=7)
        ngrid = domain.coords.shape[0]
        data = jax.random.normal(jax.random.PRNGKey(7), (15, ngrid))
        sb = spatial_from_eof(data, n_modes=4)
        assert sb.Phi.shape == (ngrid, 4)
        np.testing.assert_allclose(sb.Phi.T @ sb.Phi, jnp.eye(4), atol=1e-4)
        # prior std descends with the singular spectrum
        assert bool(jnp.all(jnp.diff(sb.std) <= 1e-5))


class TestSpatialFromWavelet:
    def test_orthonormal_basis_over_grid(self):
        domain = _domain_2d(ny=8, nx=8)
        ngrid = domain.coords.shape[0]
        sb = spatial_from_wavelet(domain, wavelet="db2")
        assert sb.Phi.shape == (ngrid, ngrid)
        np.testing.assert_allclose(sb.Phi.T @ sb.Phi, jnp.eye(ngrid), atol=1e-5)

    def test_rejects_non_2d_domain(self):
        d1 = Domain(xmin=0.0, xmax=1.0, dx=0.25, Nx=8, Lx=1.0)
        with pytest.raises(ValueError):
            spatial_from_wavelet(d1)


# --- geodesic (on-sphere) and divergence-free (vector) bases ------------------


class TestSpatialFromSphericalRBF:
    def _lonlat_domain(self):
        return Domain(
            xmin=(-20.0, -10.0),
            xmax=(20.0, 10.0),
            dx=(40.0 / 5, 20.0 / 5),
            Nx=(6, 6),
            Lx=(40.0, 20.0),
        )

    def test_shape_and_finite(self):
        domain = self._lonlat_domain()
        centers = jnp.array([[0.0, 0.0], [10.0, 5.0]])
        sb = spatial_from_spherical_rbf(domain, centers, jnp.array([0.3, 0.3]))
        assert sb.Phi.shape == (domain.coords.shape[0], 2)
        assert bool(jnp.all(jnp.isfinite(sb.Phi)))

    def test_peak_near_centre(self):
        # an atom centred at an actual grid node peaks (==1) at that node.
        domain = self._lonlat_domain()
        node = domain.coords[7]  # some interior (lon, lat) node, in degrees
        sb = spatial_from_spherical_rbf(domain, node[None, :], jnp.array([0.2]))
        np.testing.assert_allclose(jnp.max(sb.Phi[:, 0]), 1.0, atol=1e-5)

    def test_rejects_non_2d_domain(self):
        d1 = Domain(xmin=0.0, xmax=1.0, dx=0.25, Nx=5, Lx=1.0)
        with pytest.raises(ValueError):
            spatial_from_spherical_rbf(d1, jnp.zeros((1, 2)), jnp.ones(1))


class TestVectorDivFreeForcing:
    def test_builder_and_field_shapes(self):
        domain = _domain_2d(ny=6, nx=6)
        ngrid = domain.coords.shape[0]
        vsb = spatial_from_divfree(domain, num_basis_per_dim=3, length_scale=2.0)
        assert vsb.Phi.shape == (ngrid, 9, 2)  # (Ngrid, m, ncomp)
        assert vsb.std.shape == (9,)
        vf = _divfree_forcing(domain, num_basis_per_dim=3, length_scale=2.0)
        assert isinstance(vf, VectorBasisForcing)
        assert vf(0.0).shape == (2, *tuple(domain.Nx))  # (ncomp, Ny, Nx)

    def test_add_vector_to_places_components(self):
        domain = _domain_2d(ny=6, nx=6)
        vf = _divfree_forcing(domain, num_basis_per_dim=3, length_scale=2.0)
        vf = eqx.tree_at(lambda f: f.coeffs, vf, jnp.ones_like(vf.coeffs))

        class UVH(eqx.Module):
            u: jnp.ndarray
            v: jnp.ndarray
            h: jnp.ndarray

        zeros = jnp.zeros(tuple(domain.Nx))
        state = UVH(u=zeros, v=zeros, h=zeros)
        term = ForcingTerm(vf, place=add_vector_to(("u", "v")))
        tendency = term(0.0, state)
        field = vf(0.0)
        np.testing.assert_allclose(tendency.u, field[0], atol=1e-6)
        np.testing.assert_allclose(tendency.v, field[1], atol=1e-6)
        # the untargeted component stays zero
        assert bool((tendency.h == 0).all())

    def test_field_is_divergence_free(self):
        # The forcing the bank builds is incompressible *analytically*: the
        # continuous field reconstructed with the same centring/box mapping the
        # builder uses has zero divergence (autodiff, not finite differences).
        from functax.basis.vector import divfree_basis

        domain = _domain_2d(ny=6, nx=6)
        vf = _divfree_forcing(domain, num_basis_per_dim=3, length_scale=2.0)
        coeffs = jnp.ones_like(vf.coeffs)
        xmin, xmax = jnp.asarray(domain.xmin), jnp.asarray(domain.xmax)
        centre = 0.5 * (xmin + xmax)
        L = tuple(float(h) for h in 0.5 * (xmax - xmin))

        def velocity(p):
            phi, _ = divfree_basis((p - centre)[None, :], 3, L)  # (1, m, 2)
            return jnp.einsum("gmc,m->gc", phi, coeffs)[0]  # (u, v)

        for p in jnp.array([[3.0, 7.0], [5.0, 5.0], [1.0, 9.0]]):
            jac = jax.jacfwd(velocity)(p)  # (2, 2): d (u, v)_i / d (x, y)_k
            div = jac[0, 0] + jac[1, 1]
            np.testing.assert_allclose(div, 0.0, atol=1e-5)

    def test_whiten_and_regularization(self):
        domain = _domain_2d(ny=6, nx=6)
        vf = _divfree_forcing(domain, num_basis_per_dim=3, length_scale=2.0)
        u = jax.random.normal(jax.random.PRNGKey(11), vf.coeffs.shape)
        whitened = vf.whiten(u)
        np.testing.assert_allclose(
            whitened.coeffs, vf.spatial.prior_std() * u, atol=1e-6
        )
        expected = 0.5 * jnp.sum((whitened.coeffs / vf.spatial.prior_std()) ** 2)
        np.testing.assert_allclose(whitened.regularization(), expected, atol=1e-5)

    def test_gradient_scoped_to_coeffs(self):
        domain = _domain_2d(ny=6, nx=6)
        vf = _divfree_forcing(domain, num_basis_per_dim=3, length_scale=2.0)
        diff, static = eqx.partition(vf, control_filter(vf))
        diff = eqx.tree_at(lambda d: d.coeffs, diff, jnp.ones_like(vf.coeffs))

        def loss(diff):
            return jnp.sum(eqx.combine(diff, static)(0.0) ** 2)

        grads = jax.grad(loss)(diff)
        assert grads.spatial.Phi is None
        assert bool(jnp.any(grads.coeffs != 0.0))


class TestForcingTermGrid:
    def test_passes_carried_grid_to_forcing(self):
        # A grid-dependent forcing reads grid.coords; ForcingTerm must hand it
        # the carried grid, not None.
        domain = _domain_2d(ny=4, nx=5)

        class GridForcing(eqx.Module):
            def __call__(self, t, grid=None):
                assert grid is not None
                return grid.coords.sum(axis=-1).reshape(tuple(grid.Nx))

        class QState(eqx.Module):
            q: jnp.ndarray

        state = QState(q=jnp.zeros(tuple(domain.Nx)))
        term = ForcingTerm(GridForcing(), place=add_to("q"), grid=domain)
        tendency = term(0.0, state)
        expected = domain.coords.sum(axis=-1).reshape(tuple(domain.Nx))
        np.testing.assert_allclose(tendency.q, expected, atol=1e-6)

    def test_default_grid_is_none(self):
        # Back-compat: with no grid carried, the forcing is called with None.
        seen = {}

        class RecordGrid(eqx.Module):
            def __call__(self, t, grid=None):
                seen["grid"] = grid
                return jnp.zeros((3, 3))

        class QState(eqx.Module):
            q: jnp.ndarray

        term = ForcingTerm(RecordGrid(), place=add_to("q"))
        term(0.0, QState(q=jnp.zeros((3, 3))))
        assert seen["grid"] is None


class TestSeparableKroneckerPrior:
    """Coefficients (K, M) with a Kronecker prior L_t ⊗ L_s on the leaf (sesmax#325)."""

    @pytest.fixture(autouse=True)
    def _float64(self):
        with jax.enable_x64(True):
            yield

    def _forcing(self, spatial, scale, K, M, grid_shape):
        from sesmax_param import OperatorGaussian, with_prior

        prior = OperatorGaussian(scale, mean=jnp.zeros((K, M)))
        return BasisForcing(
            coeffs=with_prior(jnp.zeros((K, M)), prior),
            spatial=spatial,
            temporal=HatInTime(knots=jnp.arange(float(K))),
            grid_shape=grid_shape,
        )

    def test_the_leaf_prior_is_found_by_priors(self):
        import lineax as lx

        from sesmax_param import priors

        forcing = self._forcing(
            SpatialBasis.from_array(jnp.eye(3)),
            lx.DiagonalLinearOperator(jnp.ones(6)),
            2,
            3,
            (3,),
        )
        assert list(priors(forcing)) == ["coeffs"]
        assert priors(forcing)["coeffs"].shape == (2, 3)

    def test_diagonal_factors_whiten_as_vardax_model_error_basis(self):
        import lineax as lx

        gaussx_linalg = pytest.importorskip("gaussx_linalg")
        vardax = pytest.importorskip("vardax")
        K, M, N = 3, 4, 6
        Phi = jax.random.normal(jax.random.key(0), (N, M))
        var_t = jnp.array([1.0, 0.5, 2.0])
        var_s = jnp.array([0.25, 1.0, 4.0, 0.1])
        forcing = self._forcing(
            SpatialBasis.from_array(Phi),
            gaussx_linalg.Kronecker(
                lx.DiagonalLinearOperator(jnp.sqrt(var_t)),
                lx.DiagonalLinearOperator(jnp.sqrt(var_s)),
            ),
            K,
            M,
            (N,),
        )
        prior = forcing.coeffs.prior
        # χ holds the hats at the window's times, which are the knots
        times = jnp.arange(float(K))
        reference = vardax.ModelErrorBasis(
            temporal=jax.vmap(forcing.temporal.weights)(times),
            spatial=Phi,
            temporal_variance=var_t,
            spatial_variance=var_s,
        )
        omega = jax.random.normal(jax.random.key(1), (K, M))
        coeffs = prior.decode(omega.reshape(-1))
        np.testing.assert_allclose(coeffs, reference.coefficients(omega), rtol=1e-12)
        moved = paramax.unwrap(eqx.tree_at(lambda f: f.coeffs.stored, forcing, coeffs))
        np.testing.assert_allclose(
            jax.vmap(moved)(times), reference.errors(omega), rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(
            prior.penalty(prior.whiten(coeffs)), 0.5 * jnp.sum(omega**2), rtol=1e-12
        )

    def test_a_dense_spatial_covariance_gives_the_dense_kronecker_penalty(self):
        import lineax as lx

        gaussx_linalg = pytest.importorskip("gaussx_linalg")
        K, N = 3, 5
        x = jnp.linspace(0.0, 1.0, N)
        sigma_s = jnp.exp(-jnp.abs(x[:, None] - x[None, :]) / 0.3)
        a = jax.random.normal(jax.random.key(2), (K, K))
        L_t = jnp.tril(0.3 * a, -1) + jnp.diag(1.0 + jnp.abs(jnp.diag(a)))
        L_s = jnp.linalg.cholesky(sigma_s)
        forcing = self._forcing(
            SpatialBasis.from_array(jnp.eye(N)),
            gaussx_linalg.Kronecker(
                lx.MatrixLinearOperator(L_t, lx.lower_triangular_tag),
                lx.MatrixLinearOperator(L_s, lx.lower_triangular_tag),
            ),
            K,
            N,
            (N,),
        )
        prior = forcing.coeffs.prior
        coeffs = jax.random.normal(jax.random.key(3), (K, N))
        sigma = jnp.kron(L_t @ L_t.T, sigma_s)
        expected = (
            0.5 * coeffs.reshape(-1) @ jnp.linalg.solve(sigma, coeffs.reshape(-1))
        )
        np.testing.assert_allclose(
            prior.penalty(prior.whiten(coeffs)), expected, rtol=1e-10
        )
        placed = eqx.tree_at(lambda f: f.coeffs.stored, forcing, coeffs)
        # the field at time t is Φ cᵀ b(t), here the row of c at a knot
        np.testing.assert_allclose(paramax.unwrap(placed)(1.0), coeffs[1], rtol=1e-12)
        grads = eqx.filter_grad(lambda f: jnp.sum(paramax.unwrap(f)(0.5) ** 2))(placed)
        assert grads.coeffs.stored.shape == (K, N)
        assert bool(jnp.all(grads.coeffs.stored[2] == 0.0))

    def test_separable_coefficients_need_one_column_per_spatial_atom(self):
        with pytest.raises(ValueError, match="number of spatial atoms"):
            BasisForcing(
                coeffs=jnp.zeros((2, 4)),
                spatial=SpatialBasis.from_array(jnp.eye(3)),
                temporal=ConstantInTime(m=2),
                grid_shape=(3,),
            )

    def test_a_leaf_prior_is_checked_by_its_stored_value(self):
        import lineax as lx

        from sesmax_param import OperatorGaussian, with_prior

        prior = OperatorGaussian(
            lx.DiagonalLinearOperator(jnp.ones(8)), mean=jnp.zeros((2, 4))
        )
        with pytest.raises(ValueError, match="number of spatial atoms"):
            BasisForcing(
                coeffs=with_prior(jnp.zeros((2, 4)), prior),
                spatial=SpatialBasis.from_array(jnp.eye(3)),
                temporal=ConstantInTime(m=2),
                grid_shape=(3,),
            )

    def test_diagonal_whiten_takes_a_flat_control_for_separable_coefficients(self):
        forcing = BasisForcing(
            coeffs=jnp.zeros((2, 3)),
            spatial=SpatialBasis.from_array(jnp.eye(3), std=jnp.array([1.0, 2.0, 3.0])),
            temporal=ConstantInTime(m=2),
            grid_shape=(3,),
        )
        moved = forcing.whiten(jnp.arange(6.0))
        np.testing.assert_allclose(
            moved.coeffs, jnp.array([[0.0, 2.0, 6.0], [3.0, 8.0, 15.0]])
        )
        np.testing.assert_allclose(
            moved.regularization(), 0.5 * jnp.sum(jnp.arange(6.0) ** 2)
        )
