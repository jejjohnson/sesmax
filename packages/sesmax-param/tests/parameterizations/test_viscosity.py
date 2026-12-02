"""The eddy viscosities of momentum (sesmax#265): Smagorinsky and a learned one.

Both are ``∇·(2 nu E)`` of `gridax.stress_divergence`, so the checks are the two
constraints a momentum closure must keep (no net momentum in a periodic box,
no kinetic energy added), the summation-by-parts identity behind the second,
the constant-viscosity limit, and gradients through the coefficient and the
network. The module runs in float64 (``conftest.py``).
"""

from __future__ import annotations

import equinox as eqx
import gridax
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from param_calls import Flow

from sesmax_param.parameterizations import (
    HarmonicDiffusion,
    LearnedViscosity,
    Smagorinsky,
)


N = 32
PERIODIC = gridax.BC.periodic()


def _grid() -> gridax.CartesianCGrid2D:
    return gridax.CartesianCGrid2D.from_interior(N, N, 2 * np.pi, 2 * np.pi)


def _cellular(grid, k=2):
    """``u = sin kx cos ky`` at U, ``v = -cos kx sin ky`` at V, filled periodic."""
    xu = np.broadcast_to(grid.coords("x", at="U"), grid.shape)
    yu = np.broadcast_to(grid.coords("y", at="U")[:, None], grid.shape)
    xv = np.broadcast_to(grid.coords("x", at="V"), grid.shape)
    yv = np.broadcast_to(grid.coords("y", at="V")[:, None], grid.shape)
    u = np.sin(k * xu) * np.cos(k * yu)
    v = -np.cos(k * xv) * np.sin(k * yv)
    return _fill(grid, jnp.asarray(u), jnp.asarray(v))


def _random(grid, seed=0):
    ku, kv = jax.random.split(jax.random.key(seed))
    u = jax.random.normal(ku, grid.shape)
    v = jax.random.normal(kv, grid.shape)
    return _fill(grid, u, v)


def _fill(grid, u, v):
    u = gridax.fill_ghosts(u, grid, PERIODIC, stagger="U")
    v = gridax.fill_ghosts(v, grid, PERIODIC, stagger="V")
    return Flow(u=u, v=v)


def _work(flow, tendency):
    """``∑_U u ∂ₜu + ∑_V v ∂ₜv`` over the distinct faces of the box."""
    inner = (slice(1, -1), slice(1, -1))
    return float(
        jnp.sum(flow.u[inner] * tendency.u[inner])
        + jnp.sum(flow.v[inner] * tendency.v[inner])
    )


def _dissipation(grid, flow, nu):
    """``-∑_T nu D_T² - ∑_X nu_bar D_S²`` in a periodic box, from gridax's strains."""
    inner = (slice(1, -1), slice(1, -1))
    tension = gridax.tensor_strain(flow.u, flow.v, grid)
    shear = gridax.shear_strain(flow.u, flow.v, grid)
    nu = gridax.fill_ghosts(nu, grid, PERIODIC)
    nu_x = gridax.interpolate(nu, grid, src="T", dst="X")
    return float(
        -jnp.sum(nu[inner] * tension[inner] ** 2)
        - jnp.sum(nu_x[inner] * shear[inner] ** 2)
    )


class _ConvNet(eqx.Module):
    conv: eqx.nn.Conv2d

    def __call__(self, x):
        return self.conv(x)[0]


def _learned(grid, seed=0, wall="periodic"):
    conv = eqx.nn.Conv2d(2, 1, 3, padding=1, key=jax.random.key(seed))
    return LearnedViscosity(_ConvNet(conv), grid=grid, wall=wall)


def _terms(grid):
    return {
        "smagorinsky": Smagorinsky(0.17, grid=grid, wall="periodic"),
        "learned": _learned(grid),
    }


FLOWS = {"cellular": _cellular, "random": _random}


class TestConservation:
    """No net momentum, and the energy identity, in a periodic box."""

    @pytest.mark.parametrize("flow_name", FLOWS)
    @pytest.mark.parametrize("term_name", ["smagorinsky", "learned"])
    def test_net_momentum_vanishes(self, term_name, flow_name):
        grid = _grid()
        flow = FLOWS[flow_name](grid)
        out = _terms(grid)[term_name](0.0, flow)
        scale = float(jnp.abs(out.u).max() + jnp.abs(out.v).max())
        # one rounding per face, summed over N² faces
        assert abs(float(jnp.sum(out.u[1:-1, 1:-1]))) < 1e-13 * N**2 * scale
        assert abs(float(jnp.sum(out.v[1:-1, 1:-1]))) < 1e-13 * N**2 * scale

    @pytest.mark.parametrize("flow_name", FLOWS)
    @pytest.mark.parametrize("term_name", ["smagorinsky", "learned"])
    def test_work_equals_minus_the_dissipation(self, term_name, flow_name):
        grid = _grid()
        flow = FLOWS[flow_name](grid)
        term = _terms(grid)[term_name]
        work = _work(flow, term(0.0, flow))
        dissipation = _dissipation(grid, flow, term.viscosity(flow))
        assert work < 0.0
        np.testing.assert_allclose(work, dissipation, rtol=1e-12)

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_closed_box_never_adds_energy(self, seed):
        grid = _grid()
        flow = _random(grid, seed)
        for term in (
            Smagorinsky(0.17, grid=grid),
            _learned(grid, seed, wall="closed"),
        ):
            assert _work(flow, term(0.0, flow)) < 0.0


class TestViscosity:
    """The formulas for nu."""

    def test_smagorinsky_of_a_pure_strain(self):
        # u = a x, v = -a y: D_T = 2a, D_S = 0, so nu = (C Δ)² 2a
        grid = gridax.CartesianCGrid2D.from_interior(8, 6, 4.0, 3.0)
        a, c = 0.3, 0.2
        x = np.broadcast_to(grid.coords("x", at="U"), grid.shape)
        y = np.broadcast_to(grid.coords("y", at="V")[:, None], grid.shape)
        flow = Flow(u=jnp.asarray(a * x), v=jnp.asarray(-a * y))
        nu = Smagorinsky(c, grid=grid).viscosity(flow)
        delta2 = float(grid.spacing("x")) * float(grid.spacing("y"))
        # the cells next to a wall read the wall faces as zero (no normal flow)
        np.testing.assert_allclose(nu[2:-2, 2:-2], c**2 * delta2 * 2 * a, rtol=1e-12)
        assert float(jnp.abs(nu[0]).max()) == 0.0

    def test_learned_viscosity_is_never_negative(self):
        grid = _grid()
        term = LearnedViscosity(lambda x: -1e3 * jnp.ones(x.shape[1:]), grid=grid)
        nu = term.viscosity(_random(grid))
        assert float(nu.min()) >= 0.0

    def test_a_constant_viscosity_is_the_laplacian(self):
        # nu constant: ∇·(2 nu E) = nu ∇²u, the same as gridax.diffuse in a periodic box
        grid = _grid()
        nu0 = 0.4
        raw = float(jnp.log(jnp.expm1(nu0)))  # softplus⁻¹(nu₀)
        term = LearnedViscosity(
            lambda x: jnp.full(x.shape[1:], raw), grid=grid, wall="periodic"
        )
        flow = _random(grid)
        out = term(0.0, flow)
        du = gridax.diffuse(flow.u, grid, kappa=nu0, wall="open")
        dv = gridax.diffuse(flow.v, grid, kappa=nu0, wall="open")
        np.testing.assert_allclose(out.u, du, atol=1e-12)
        np.testing.assert_allclose(out.v, dv, atol=1e-12)

    def test_a_constant_viscosity_is_harmonic_diffusion_off_the_walls(self):
        grid = _grid()
        nu0 = 0.4
        raw = float(jnp.log(jnp.expm1(nu0)))
        term = LearnedViscosity(lambda x: jnp.full(x.shape[1:], raw), grid=grid)
        flow = _random(grid)
        out = term(0.0, flow)
        ref = HarmonicDiffusion(nu0, fields=("u", "v"), grid=grid)(0.0, flow)
        inner = (slice(2, -3), slice(2, -3))
        np.testing.assert_allclose(out.u[inner], ref.u[inner], atol=1e-12)
        np.testing.assert_allclose(out.v[inner], ref.v[inner], atol=1e-12)

    def test_jit_gives_the_eager_tendency(self):
        grid = _grid()
        term, flow = Smagorinsky(0.17, grid=grid, wall="periodic"), _cellular(grid)
        eager = term(0.0, flow)
        jitted = eqx.filter_jit(lambda m, s: m(0.0, s))(term, flow)
        np.testing.assert_allclose(jitted.u, eager.u, rtol=1e-12, atol=1e-15)


class TestGradients:
    """Gradients through the coefficient, the network and the flow at rest."""

    def test_grad_through_the_coefficient(self):
        # the tendency is ∝ C², so d/dC ⟨w, ∂ₜu⟩ = (2/C) ⟨w, ∂ₜu⟩
        grid = _grid()
        flow = _random(grid)
        w = jax.random.normal(jax.random.key(7), grid.shape)

        def loss(term):
            return jnp.sum(w * term(0.0, flow).u)

        term = Smagorinsky(0.17, grid=grid, wall="periodic")
        grad = eqx.filter_grad(loss)(term)
        np.testing.assert_allclose(
            grad.coefficient, 2.0 / 0.17 * loss(term), rtol=1e-10
        )

    def test_grad_through_the_network(self):
        grid = _grid()
        flow = _random(grid)
        term = _learned(grid)

        def loss(term):
            out = term(0.0, flow)
            return jnp.sum(out.u**2) + jnp.sum(out.v**2)

        grad = eqx.filter_grad(loss)(term)
        weight = grad.network.conv.weight
        assert bool(jnp.all(jnp.isfinite(weight)))
        assert float(jnp.abs(weight).max()) > 0.0

    def test_grad_at_rest_is_finite_with_the_floor(self):
        grid = _grid()
        w = jax.random.normal(jax.random.key(3), grid.shape)
        rest = Flow(u=jnp.zeros(grid.shape), v=jnp.zeros(grid.shape))

        def loss(flow, term):
            return jnp.sum(w * term(0.0, flow).u)

        guarded = Smagorinsky(0.17, grid=grid, wall="periodic")
        g = jax.grad(loss)(rest, guarded)
        assert bool(jnp.all(jnp.isfinite(g.u)) and jnp.all(jnp.isfinite(g.v)))
        bare = Smagorinsky(0.17, grid=grid, wall="periodic", floor=0.0)
        g = jax.grad(loss)(rest, bare)
        assert not bool(jnp.all(jnp.isfinite(g.u)))


class TestChecks:
    """Bad arguments are refused with a message that says what to do."""

    def test_two_fields(self):
        with pytest.raises(ValueError, match="two velocity fields"):
            Smagorinsky(0.17, grid=_grid(), fields=("u",))

    def test_unknown_wall(self):
        with pytest.raises(ValueError, match="'closed' or 'periodic'"):
            LearnedViscosity(lambda x: x[0], grid=_grid(), wall="open")

    def test_no_mask_in_a_periodic_box(self):
        grid = _grid()
        mask = gridax.Mask2D.from_mask(np.ones(grid.shape, dtype=bool))
        with pytest.raises(ValueError, match="takes no mask"):
            Smagorinsky(0.17, grid=grid, wall="periodic", mask=mask)

    def test_negative_floor(self):
        with pytest.raises(ValueError, match="floor must be >= 0"):
            Smagorinsky(0.17, grid=_grid(), floor=-1.0)

    def test_network_shape(self):
        term = LearnedViscosity(lambda x: x, grid=_grid())
        with pytest.raises(ValueError, match="one viscosity per cell"):
            term(0.0, _random(_grid()))


class TestWallsAndLand:
    """The closed-wall closure reads the velocity as `stress_divergence` does."""

    def _island(self, n=16):
        grid = gridax.CartesianCGrid2D.from_interior(n, n, 2 * np.pi, 2 * np.pi)
        m = np.ones(grid.shape, dtype=bool)
        m[0] = m[-1] = False
        m[:, 0] = m[:, -1] = False
        m[6:10, 6:10] = False
        return grid, gridax.Mask2D.from_mask(m)

    @pytest.mark.slow
    def test_nan_on_land_is_finite_and_dry_is_zero(self):
        grid, mask = self._island()
        wu, wv = mask.wet(at="U"), mask.wet(at="V")
        u0, v0 = np.random.default_rng(0).standard_normal((2, *grid.shape))
        flow = Flow(u=jnp.where(wu, u0, jnp.nan), v=jnp.where(wv, v0, jnp.nan))
        term = Smagorinsky(0.17, grid=grid, mask=mask)
        out = term(0.0, flow)
        assert bool(jnp.isfinite(out.u).all()) and bool(jnp.isfinite(out.v).all())
        assert float(jnp.abs(jnp.where(wu, 0.0, out.u)).max()) == 0.0
        assert float(jnp.abs(jnp.where(wv, 0.0, out.v)).max()) == 0.0
        w = jax.random.normal(jax.random.key(3), grid.shape)
        g = jax.grad(lambda f: jnp.sum(w * term(0.0, f).u))(flow)
        assert bool(jnp.isfinite(g.u).all()) and bool(jnp.isfinite(g.v).all())

    def test_tendency_ignores_the_wall_faces(self):
        grid = gridax.CartesianCGrid2D.from_interior(16, 16, 2 * np.pi, 2 * np.pi)
        u, v = np.random.default_rng(1).standard_normal((2, *grid.shape))
        u0, v0 = u.copy(), v.copy()
        u0[:, [0, -2, -1]] = 0.0
        u0[[0, -1], :] = 0.0
        v0[[0, -2, -1], :] = 0.0
        v0[:, [0, -1]] = 0.0
        term = Smagorinsky(0.17, grid=grid)
        a, b = term(0.0, Flow(u=u, v=v)), term(0.0, Flow(u=u0, v=v0))
        np.testing.assert_array_equal(a.u, b.u)
        np.testing.assert_array_equal(a.v, b.v)
        np.testing.assert_array_equal(
            term.viscosity(Flow(u=u, v=v)), term.viscosity(Flow(u=u0, v=v0))
        )
