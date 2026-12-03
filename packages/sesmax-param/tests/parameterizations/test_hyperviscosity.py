"""Hyperviscosity: its eigenmode oracle, scale selectivity, and jit, vmap and grad.

On closed walls the cosine modes ``cos(mπ(i+½)/N)`` are the eigenvectors of
the no-flux Laplacian of gridax, with eigenvalue ``-(4/Δ²) sin²(mπ/2N)``
along each axis, so the tendency of order ``n`` is ``-νₙ λⁿ q`` exactly.
"""

from __future__ import annotations

import equinox as eqx
import gridax
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from param_calls import Tracer

from sesmax_core import TermModel
from sesmax_core.train import rollout
from sesmax_param.parameterizations import (
    BiharmonicDiffusion,
    HarmonicDiffusion,
    Hyperviscosity,
)


NX, NY = 32, 24
LX, LY = 32.0, 48.0


class _Damped(TermModel):
    pass


@pytest.fixture
def grid():
    return gridax.CartesianCGrid2D.from_interior(NX, NY, LX, LY)


def _cosines(n: int) -> np.ndarray:
    """``C[m, i] = cos(mπ(i+½)/n)``, the no-flux eigenvectors along one axis."""
    m = np.arange(n)[:, None]
    i = np.arange(n)[None, :]
    return np.cos(m * np.pi * (i + 0.5) / n)


def _mode(grid, m: int, l: int) -> jnp.ndarray:
    """The eigenmode ``(m, l)`` on the interior, zero on the ghost ring."""
    interior = np.outer(_cosines(NY)[l], _cosines(NX)[m])
    return jnp.zeros(grid.shape).at[1:-1, 1:-1].set(interior)


def _eigenvalue(m: int, l: int) -> float:
    """``λ = (4/Δx²) sin²(mπ/2Nx) + (4/Δy²) sin²(lπ/2Ny)``."""
    dx, dy = LX / NX, LY / NY
    return (
        4.0 / dx**2 * np.sin(m * np.pi / (2 * NX)) ** 2
        + 4.0 / dy**2 * np.sin(l * np.pi / (2 * NY)) ** 2
    )


def _spectrum(q: jnp.ndarray) -> np.ndarray:
    """The energy of each cosine mode ``(l, m)`` of the interior."""
    cy, cx = _cosines(NY), _cosines(NX)
    coeffs = cy @ np.asarray(q)[1:-1, 1:-1] @ cx.T
    norms = np.outer((cy**2).sum(axis=1), (cx**2).sum(axis=1))
    return coeffs**2 / norms


class TestOracle:
    @pytest.mark.parametrize("order", [1, 2, 3, 4])
    @pytest.mark.parametrize(("m", "l"), [(1, 0), (3, 2), (NX - 1, NY - 1)])
    def test_an_eigenmode_decays_at_nu_lambda_to_the_n(self, grid, order, m, l):
        nu = 0.7
        q = _mode(grid, m, l)
        out = Hyperviscosity(nu, fields=("q",), grid=grid, order=order)(
            0.0, Tracer(q=q)
        )
        expected = -nu * _eigenvalue(m, l) ** order * q
        np.testing.assert_allclose(out.q, expected, rtol=1e-9, atol=1e-12)

    def test_order_1_is_harmonic_and_order_2_is_biharmonic(self, grid):
        q = _mode(grid, 3, 2) + 0.5 * _mode(grid, 7, 1)
        state = Tracer(q=q)
        np.testing.assert_allclose(
            Hyperviscosity(0.3, fields=("q",), grid=grid, order=1)(0.0, state).q,
            HarmonicDiffusion(0.3, fields=("q",), grid=grid)(0.0, state).q,
            rtol=1e-12,
            atol=1e-15,
        )
        np.testing.assert_allclose(
            Hyperviscosity(0.3, fields=("q",), grid=grid, order=2)(0.0, state).q,
            BiharmonicDiffusion(0.3, fields=("q",), grid=grid)(0.0, state).q,
            rtol=1e-12,
            atol=1e-15,
        )

    def test_from_timescale_sets_the_grid_scale_rate(self, grid):
        tau = 3.0
        term = Hyperviscosity.from_timescale(tau, fields=("q",), grid=grid, order=3)
        dx, dy = LX / NX, LY / NY
        lambda_max = 4.0 / dx**2 + 4.0 / dy**2
        np.testing.assert_allclose(term.coefficient, 1.0 / (tau * lambda_max**3))
        # the shortest mode the walls allow decays at just under 1/τ
        rate = float(term.coefficient) * _eigenvalue(NX - 1, NY - 1) ** 3
        assert 0.9 / tau < rate <= 1.0 / tau

    def test_a_bad_order_or_timescale_raises(self, grid):
        with pytest.raises(ValueError, match="order must be an integer >= 1"):
            Hyperviscosity(1.0, fields=("q",), grid=grid, order=0)
        with pytest.raises(ValueError, match="timescale must be positive"):
            Hyperviscosity.from_timescale(0.0, fields=("q",), grid=grid)


class TestScaleSelective:
    def _run(self, grid, order, tau, q0):
        term = Hyperviscosity.from_timescale(tau, fields=("q",), grid=grid, order=order)
        model = _Damped(terms=term)
        # 40 steps of τ/2: the grid scale has had 20 e-folding times
        return rollout(model, Tracer(q=q0), dt=0.5 * tau, n_steps=40).q[-1]

    def _initial(self, grid):
        noise = np.random.default_rng(0).standard_normal((NY, NX))
        return jnp.zeros(grid.shape).at[1:-1, 1:-1].set(noise)

    def test_the_tail_is_damped_and_the_large_scales_kept(self, grid):
        tau = 1.0
        q0 = self._initial(grid)
        before, after = _spectrum(q0), _spectrum(self._run(grid, 3, tau, q0))
        tail = (slice(3 * NY // 4, None), slice(3 * NX // 4, None))
        large = (slice(0, NY // 8 + 1), slice(0, NX // 8 + 1))
        assert after[tail].sum() < 1e-6 * before[tail].sum()
        np.testing.assert_allclose(
            after[large].sum() / before[large].sum(), 1.0, atol=1e-3
        )

    @pytest.mark.slow
    def test_a_higher_order_keeps_more_of_the_large_scales(self, grid):
        tau = 1.0
        q0 = self._initial(grid)
        large = (slice(0, NY // 8 + 1), slice(0, NX // 8 + 1))
        before = _spectrum(q0)[large].sum()
        kept = {
            order: _spectrum(self._run(grid, order, tau, q0))[large].sum() / before
            for order in (1, 2, 3)
        }
        # same damping at the grid scale, less at the large scales as n grows
        assert kept[1] < kept[2] < kept[3]
        # harmonic loses a third of the large scales (0.62 kept when written),
        # order 3 under a thousandth
        assert kept[1] < 0.7
        assert kept[3] > 0.999


class TestTransforms:
    def _term(self, grid):
        return Hyperviscosity(0.01, fields=("q",), grid=grid, order=3)

    def test_jit_matches_eager(self, grid):
        term, state = self._term(grid), Tracer(q=_mode(grid, 5, 4))
        np.testing.assert_allclose(
            eqx.filter_jit(term)(0.0, state).q, term(0.0, state).q, rtol=1e-12
        )

    def test_vmap_over_an_ensemble(self, grid):
        term = self._term(grid)
        q = jnp.stack([_mode(grid, 1, 0), _mode(grid, 9, 7)])
        out = jax.vmap(lambda qi: term(0.0, Tracer(q=qi)).q)(q)
        for k in range(2):
            np.testing.assert_allclose(out[k], term(0.0, Tracer(q=q[k])).q)

    def test_grad_of_the_coefficient_is_the_tendency_per_unit_nu(self, grid):
        state = Tracer(q=_mode(grid, 5, 4))

        @jax.jit
        def total(nu):
            term = Hyperviscosity(nu, fields=("q",), grid=grid, order=3)
            return jnp.sum(term(0.0, state).q)

        np.testing.assert_allclose(jax.grad(total)(2.0), total(1.0), rtol=1e-9)
