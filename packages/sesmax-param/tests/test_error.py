"""Model error as a tendency (sesmax#264): its field, its prior, its use in a model."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sesmax_core import ForcingTerm, TermFn, TermModel, add_to
from sesmax_param import (
    Gaussian,
    ModelError,
    PiecewiseConstantInTime,
    SpatialBasis,
    bias,
    control_filter,
    priors,
    with_prior,
)
from sesmax_testing import L96State


def _two_mode_error() -> ModelError:
    spatial = SpatialBasis.from_array(
        jnp.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]), std=jnp.array([2.0, 0.5])
    )
    return ModelError(
        coeffs=jnp.array([[1.0, -1.0], [0.5, 2.0]]),
        temporal=PiecewiseConstantInTime(
            values=jnp.array([[1.0, 0.0], [1.0, 3.0]]), t0=0.0, dt=1.0
        ),
        spatial=spatial,
        temporal_std=jnp.array([1.0, 0.1]),
        grid_shape=(3,),
    )


class TestModelError:
    def test_field_is_phi_a_transpose_chi(self):
        error = _two_mode_error()
        # χ(1.5) = (1, 3)
        chi = np.array([1.0, 3.0])
        expected = np.asarray(error.spatial.Phi) @ (
            np.asarray(error.coeffs.stored).T @ chi
        )
        np.testing.assert_allclose(error(1.5), expected, rtol=1e-6)

    def test_prior_std_is_the_kronecker_product(self):
        error = _two_mode_error()
        np.testing.assert_allclose(
            error.prior_std(), [[2.0, 0.5], [0.2, 0.05]], rtol=1e-6
        )

    def test_whiten_then_regularization_is_half_the_squared_norm(self):
        u = jnp.array([[0.3, -1.2], [2.0, 0.7]])
        error = _two_mode_error().whiten(u)
        np.testing.assert_allclose(
            error.regularization(), 0.5 * jnp.sum(u**2), rtol=1e-6
        )

    def test_gradient_reaches_only_the_coefficients(self):
        error = _two_mode_error()
        control, fixed = eqx.partition(error, control_filter(error))

        def loss(control):
            return jnp.sum(eqx.combine(control, fixed)(0.5) ** 2)

        grads = jax.grad(loss)(control)
        assert grads.coeffs.stored.shape == (2, 2)
        assert bool(jnp.any(grads.coeffs.stored != 0.0))
        assert grads.spatial.Phi is None

    def test_the_prior_is_on_the_coefficient_leaf(self):
        error = _two_mode_error()
        decay = TermFn(lambda t, state, args: L96State(x=-state.x))
        model = TermModel(terms=decay + ForcingTerm(error, place=add_to("x")))
        found = priors(model)
        (path,) = found
        assert path.endswith("forcing.coeffs")
        np.testing.assert_allclose(found[path].std, [[2.0, 0.5], [0.2, 0.05]])
        np.testing.assert_array_equal(found[path].mean, 0.0)
        # the regularization reads the leaf's prior
        np.testing.assert_allclose(
            error.regularization(),
            -found[path].log_prob(error.coeffs.stored)
            + Gaussian(found[path].mean, found[path].std).log_prob(jnp.zeros((2, 2))),
            rtol=1e-5,
        )

    def test_rejects_a_leaf_prior_that_is_not_the_kronecker_product(self):
        error = _two_mode_error()
        with pytest.raises(ValueError, match="outer product"):
            ModelError(
                coeffs=with_prior(jnp.zeros((2, 2)), Gaussian(0.0, 1.0)),
                temporal=error.temporal,
                spatial=error.spatial,
                temporal_std=error.temporal_std,
                grid_shape=(3,),
            )


class TestBias:
    def test_one_constant_mode_with_zero_coefficients(self):
        spatial = SpatialBasis.from_array(jnp.eye(6, 3), std=jnp.full(3, 1e-7))
        error = bias(spatial, grid_shape=(2, 3))
        assert error.coeffs.stored.shape == (1, 3)
        np.testing.assert_array_equal(error.coeffs.stored, 0.0)
        np.testing.assert_array_equal(error.temporal.weights(123.0), [1.0])
        np.testing.assert_allclose(error.prior_std(), [[1e-7, 1e-7, 1e-7]])

    def test_is_a_tendency_in_a_term_model(self):
        # ẋ = -x + η with η = 1 everywhere: x(t) = 1 - e^{-t} from rest
        spatial = SpatialBasis.from_array(jnp.ones((4, 1)))
        error = eqx.tree_at(
            lambda e: e.coeffs.stored, bias(spatial, grid_shape=(4,)), jnp.ones((1, 1))
        )
        decay = TermFn(lambda t, state, args: L96State(x=-state.x))
        model = TermModel(terms=decay + ForcingTerm(error, place=add_to("x")))
        end = model.integrate(L96State(x=jnp.zeros(4)), 0.0, 1.0, 0.01).ys.x[-1]
        np.testing.assert_allclose(end, 1.0 - np.exp(-1.0), rtol=1e-5)


class TestPiecewiseConstantInTime:
    def test_rejects_a_step_that_is_not_positive(self):
        with pytest.raises(ValueError, match="dt must be strictly positive"):
            PiecewiseConstantInTime(values=jnp.ones((2, 1)), t0=0.0, dt=0.0)

    def test_rejects_values_that_are_not_a_matrix(self):
        with pytest.raises(ValueError, match="shape"):
            PiecewiseConstantInTime(values=jnp.ones(3), t0=0.0, dt=1.0)

    def test_holds_the_first_row_before_the_window(self):
        steps = PiecewiseConstantInTime(
            values=jnp.array([[1.0], [2.0]]), t0=0.0, dt=1.0
        )
        np.testing.assert_array_equal(steps.weights(-3.0), [1.0])
