"""Tests for ``Covariates``, the known fields from outside a model (#238)."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jaxtyping import Array, PyTree

from sesmax_core import (
    Covariates,
    InterpolatedForcing,
    Model,
    Params,
    State,
    trainable_mask,
)


TS = jnp.array([0.0, 0.5, 1.0, 1.5, 2.0])
WIND = jnp.array([0.0, 1.0, -1.0, 0.5, 2.0])


class Scalar(State):
    x: Array


class DragParams(Params):
    rate: Array


class HeldWind(Model):
    """dx/dt = -r x + u(t), with the wind record held by the model itself."""

    params: DragParams
    wind: InterpolatedForcing

    def vector_field(self, t: float, state: PyTree, args: PyTree | None = None):
        return Scalar(x=-self.params.rate * state.x + self.wind(t, None))

    def apply_boundary_conditions(self, state: PyTree) -> PyTree:
        return state


class CovariateWind(Model):
    """The same model, with the wind read from its covariates by name."""

    params: DragParams
    covariates: Covariates

    def vector_field(self, t: float, state: PyTree, args: PyTree | None = None):
        return Scalar(x=-self.params.rate * state.x + self.covariates("u", t))

    def apply_boundary_conditions(self, state: PyTree) -> PyTree:
        return state


@pytest.fixture
def wind() -> InterpolatedForcing:
    return InterpolatedForcing.from_data(TS, WIND)


def test_a_covariate_gives_the_numbers_of_the_record_held_directly(wind):
    params = DragParams(rate=jnp.asarray(0.3))
    state0 = Scalar(x=jnp.array([1.0, -1.0]))
    held = HeldWind(params=params, wind=wind)
    read = CovariateWind(params=params, covariates=Covariates({"u": wind}))
    a = held.integrate(state0, 0.0, 2.0, 0.05).ys.x
    b = read.integrate(state0, 0.0, 2.0, 0.05).ys.x
    np.testing.assert_array_equal(a, b)


def test_a_constant_field_is_returned_as_is(wind):
    depth = jnp.array([[10.0, 20.0], [30.0, 40.0]])
    covariates = Covariates({"u": wind, "depth": depth})
    np.testing.assert_array_equal(covariates("depth", 0.3), depth)
    np.testing.assert_array_equal(covariates("depth", 7.0), depth)


def test_gradients_never_reach_a_covariate(wind):
    model = CovariateWind(
        params=DragParams(rate=jnp.asarray(0.3)),
        covariates=Covariates({"u": wind, "depth": jnp.ones(2)}),
    )
    state0 = Scalar(x=jnp.array([1.0, -1.0]))

    def loss(m):
        tend = m.vector_field(0.7, state0)
        return jnp.sum(tend.x**2) + jnp.sum(m.covariates("depth", 0.7))

    grads = eqx.filter_grad(loss)(model)
    for leaf in jax.tree.leaves(eqx.filter(grads.covariates, eqx.is_array)):
        np.testing.assert_array_equal(leaf, 0.0)
    assert float(grads.params.rate) != 0.0


def test_trainable_mask_marks_every_covariate_leaf_false(wind):
    model = CovariateWind(
        params=DragParams(rate=jnp.asarray(0.3)),
        covariates=Covariates({"u": wind, "depth": jnp.ones(2)}),
    )
    mask = trainable_mask(model)
    assert mask.params.rate is True
    assert not any(jax.tree.leaves(mask.covariates))
    trainable, _ = eqx.partition(model, mask)
    assert all(leaf is None for leaf in jax.tree.leaves(trainable.covariates))


def test_step_ts_is_the_sorted_union_of_the_sample_times():
    a = InterpolatedForcing.from_data(jnp.array([0.0, 1.0, 2.0]), jnp.zeros(3))
    b = InterpolatedForcing.from_data(jnp.array([0.5, 1.0, 3.0]), jnp.zeros(3))
    covariates = Covariates({"b": b, "a": a, "depth": jnp.ones(4)})
    assert covariates.step_ts.tolist() == [0.0, 0.5, 1.0, 2.0, 3.0]
    assert Covariates({"depth": jnp.ones(4)}).step_ts.shape == (0,)


def test_reading_jits_and_vmaps_over_time(wind):
    covariates = Covariates({"u": wind})
    ts = jnp.linspace(0.0, 2.0, 9)
    batched = jax.jit(jax.vmap(lambda t: covariates("u", t)))(ts)
    np.testing.assert_allclose(batched, np.interp(ts, TS, WIND), rtol=1e-6)


def test_an_unknown_name_lists_the_names_there_are(wind):
    covariates = Covariates({"u": wind, "depth": jnp.ones(2)})
    with pytest.raises(KeyError, match=r"no covariate 'v'.*\['depth', 'u'\]"):
        covariates("v", 0.0)


def test_a_value_that_is_neither_a_record_nor_an_array_is_refused():
    with pytest.raises(TypeError, match="covariate 'u' is a str"):
        Covariates({"u": "wind.nc"})
