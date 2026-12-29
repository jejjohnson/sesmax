"""What sesmax-core takes from systemax, and what it adds to it.

The algebra of terms and the contract of a model are tested in systemax.
"""

from __future__ import annotations

import jax.numpy as jnp
import pytest
import systemax.core
from gridax import CField, StaggerMismatchError
from jaxtyping import Array

import sesmax_core


SHARED = (
    "Compose",
    "Params",
    "Scaled",
    "Sum",
    "Term",
    "TermFn",
    "as_parameter",
    "build_diffrax_terms",
    "explicit",
    "frozen",
    "implicit",
    "partition",
)


class Height(sesmax_core.State):
    h: Array | CField


@pytest.mark.parametrize("name", SHARED)
def test_a_shared_name_is_the_object_of_systemax(name):
    assert getattr(sesmax_core, name) is getattr(systemax.core, name)


@pytest.mark.parametrize("name", ["Model", "State", "TermModel"])
def test_an_extended_class_is_one_of_systemax(name):
    assert issubclass(getattr(sesmax_core, name), getattr(systemax.core, name))


def test_a_term_model_has_the_forward_model():
    """`TermModel` has two parents, and keeps what each of them adds."""
    decay = sesmax_core.TermFn(lambda t, state, args: Height(h=-state.h))
    model = sesmax_core.TermModel(terms=decay)
    assert isinstance(model, sesmax_core.Model)
    state = Height(h=jnp.array([1.0, 2.0]))
    forward = model.as_forward_model(dt=0.1, dt0=0.1)
    assert forward.step(state, 0.1).h == pytest.approx(model.step(state, 0.1).h)
    assert model.step(state, 0.1).h == pytest.approx(jnp.exp(-0.1) * state.h, rel=1e-5)


def _tendency(at):
    field = CField(jnp.array([1.0, 2.0]), ("x",), loc=at)
    return sesmax_core.TermFn(lambda t, state, args: Height(h=field))


def test_two_terms_add_on_one_point():
    total = (_tendency("T") + _tendency("T"))(0.0, None)
    assert total.h.loc == "T"
    assert total.h.data.tolist() == [2.0, 4.0]


def test_two_terms_on_different_points_do_not_add():
    with pytest.raises(StaggerMismatchError):
        (_tendency("T") + _tendency("U"))(0.0, None)


@pytest.mark.parametrize("array_first", [True, False])
def test_an_array_without_a_point_does_not_join_a_field(array_first):
    """The rule of `CField` holds on either side of the sum."""
    plain = sesmax_core.TermFn(lambda t, state, args: Height(h=jnp.ones(2)))
    pair = (plain, _tendency("U")) if array_first else (_tendency("U"), plain)
    with pytest.raises(ValueError, match="has no point"):
        (pair[0] + pair[1])(0.0, None)
