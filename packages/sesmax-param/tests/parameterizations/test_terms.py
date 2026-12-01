"""The parameterizations as terms: in a model, under jit and grad, and over gridax."""

from __future__ import annotations

import equinox as eqx
import gridax
import jax
import jax.numpy as jnp
import numpy as np
import paramax
import pytest
from param_calls import Flow, Tracer

from sesmax_core import TermModel, positive
from sesmax_core.train import rollout
from sesmax_param.parameterizations import (
    BiharmonicDiffusion,
    HarmonicDiffusion,
    LinearDrag,
    Parameterization,
    QuadraticDrag,
    RayleighRelaxation,
)
from sesmax_testing import LinearSW2DState, LinearSWM2DTermModel


def _swm_with_drag(coefficient):
    base = LinearSWM2DTermModel.create(nx=8, ny=8, Lx=1e6, Ly=1e6)
    drag = LinearDrag(coefficient=coefficient, fields=("u", "v"), grid=base.grid)
    return LinearSWM2DTermModel(terms=base.terms + drag, grid=base.grid)


def _swm_state(model):
    shape = (model.grid.Ny, model.grid.Nx)
    bump = jnp.zeros(shape).at[3:6, 3:6].set(0.1)
    return LinearSW2DState(h=jnp.zeros(shape), u=bump, v=-bump)


class TestInAModel:
    def test_every_term_is_a_parameterization(self):
        grid = gridax.CartesianCGrid2D.from_interior(4, 4, 4.0, 4.0)
        terms = [
            LinearDrag(1.0),
            QuadraticDrag(1.0),
            RayleighRelaxation(1.0, fields=("q",)),
            HarmonicDiffusion(1.0, fields=("q",), grid=grid),
            BiharmonicDiffusion(1.0, fields=("q",), grid=grid),
        ]
        assert all(isinstance(term, Parameterization) for term in terms)

    def test_drag_is_a_term_of_a_term_model(self):
        model = _swm_with_drag(1e-4)
        assert isinstance(model, TermModel)
        state = _swm_state(model)
        free = LinearSWM2DTermModel.create(nx=8, ny=8, Lx=1e6, Ly=1e6)
        with_drag = model.vector_field(0.0, state)
        without = free.vector_field(0.0, state)
        np.testing.assert_allclose(
            with_drag.u[1:-1, 1:-1] - without.u[1:-1, 1:-1],
            -1e-4 * state.u[1:-1, 1:-1],
            rtol=1e-6,
            atol=1e-12,
        )

    @pytest.mark.slow
    def test_grad_reaches_a_positive_coefficient_under_jit(self):
        model = _swm_with_drag(positive(1e-4))
        state = _swm_state(model)

        @eqx.filter_jit
        @eqx.filter_grad
        def grad(model):
            end = rollout(model, state, dt=600.0, n_steps=4)
            return jnp.sum(end.u[-1] ** 2)

        drag = grad(model).terms.terms[-1]
        leaves = jax.tree.leaves(drag.coefficient)
        assert leaves and all(bool(jnp.isfinite(leaf).all()) for leaf in leaves)
        # Drag removes kinetic energy, so the loss falls as the rate grows.
        assert float(sum(jnp.sum(leaf) for leaf in leaves)) < 0.0
        unwrapped = paramax.unwrap(model).terms.terms[-1].coefficient
        np.testing.assert_allclose(unwrapped, 1e-4, rtol=1e-6)


class TestPointwise:
    def test_untouched_fields_are_zero(self):
        out = LinearDrag(2.0, fields=("u",))(0.0, Flow(u=jnp.ones(3), v=jnp.ones(3)))
        np.testing.assert_allclose(out.u, -2.0)
        np.testing.assert_array_equal(out.v, 0.0)

    def test_a_field_of_coefficients(self):
        r = jnp.array([0.0, 1.0, 2.0])
        out = LinearDrag(r)(0.0, Flow(u=jnp.ones(3), v=2.0 * jnp.ones(3)))
        np.testing.assert_allclose(out.v, -2.0 * r)

    @pytest.mark.slow
    def test_grad_of_quadratic_drag_at_rest_is_finite(self):
        drag = QuadraticDrag(coefficient=1e-3, thickness=10.0)

        def loss(u):
            out = drag(0.0, Flow(u=u, v=jnp.zeros_like(u)))
            return jnp.sum(out.u)

        g = jax.grad(loss)(jnp.zeros(4))
        assert bool(jnp.isfinite(g).all())
        np.testing.assert_allclose(g, 0.0)

    def test_a_cgrid_drag_needs_two_fields(self):
        grid = gridax.CartesianCGrid2D.from_interior(4, 4, 4.0, 4.0)
        with pytest.raises(ValueError, match="two fields"):
            LinearDrag(1.0, fields=("u",), grid=grid)
        with pytest.raises(ValueError, match="two velocity fields"):
            QuadraticDrag(1.0, fields=("u",))


class TestDiffusion:
    @pytest.fixture
    def grid(self):
        return gridax.CartesianCGrid2D.from_interior(6, 5, 6.0, 5.0)

    def _field(self, grid):
        x = np.broadcast_to(grid.coords("x"), grid.shape)
        y = np.broadcast_to(grid.coords("y")[:, None], grid.shape)
        return jnp.asarray(np.sin(x) * np.cos(0.5 * y))

    def test_harmonic_is_gridax_diffuse(self, grid):
        q = self._field(grid)
        out = HarmonicDiffusion(0.3, fields=("q",), grid=grid)(0.0, Tracer(q=q))
        np.testing.assert_array_equal(out.q, gridax.diffuse(q, grid, kappa=0.3))

    def test_biharmonic_is_gridax_biharmonic(self, grid):
        q = self._field(grid)
        out = BiharmonicDiffusion(0.3, fields=("q",), grid=grid)(0.0, Tracer(q=q))
        np.testing.assert_array_equal(out.q, gridax.biharmonic(q, grid, kappa4=0.3))

    def test_only_the_named_fields(self, grid):
        q = self._field(grid)
        term = HarmonicDiffusion(1.0, fields=("u",), grid=grid)
        out = term(0.0, Flow(u=q, v=q))
        np.testing.assert_array_equal(out.v, 0.0)

    def test_linear_in_the_coefficient(self, grid):
        q = self._field(grid)

        def total(kappa):
            term = HarmonicDiffusion(kappa, fields=("q",), grid=grid)
            return jnp.sum(term(0.0, Tracer(q=q)).q)

        np.testing.assert_allclose(jax.grad(total)(2.0), total(1.0), rtol=1e-5)
