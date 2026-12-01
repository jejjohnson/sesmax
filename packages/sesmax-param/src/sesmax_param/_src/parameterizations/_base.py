"""The base class of the terms that read the state."""

from __future__ import annotations

from collections.abc import Mapping

import equinox as eqx
import jax.numpy as jnp
import jax.tree_util as jtu
from jaxtyping import Array, PyTree

from sesmax_core.terms import Term


class Parameterization(Term):
    """A term that reads the state. Its parameters are leaves, with priors.

    A parameterization is the part ``p(x; θ)`` of a right-hand side
    ``dx/dt = f(x) + p(x; θ) + u(t) + η(t)`` whose form is ours to choose:
    drag, damping, diffusion, an eddy closure or a network. It is a `Term`,
    so it adds to the resolved dynamics with ``+`` and is integrated by a
    `TermModel`, and its tendency is zero in every field it does not name.

    A coefficient with a sign is stored through
    ``Reparametrised("softplus").parameter`` (``gauss_flows_maps.reparam``); a
    `TermModel` unwraps it before the term is called.
    """


def tendency_of(state: PyTree, values: Mapping[str, Array]) -> PyTree:
    """A tendency with the state's structure, ``values`` in the named fields.

    Every other leaf is zero.

    Args:
        state: The state the tendency is of.
        values: The tendency of each named field.

    Returns:
        A pytree with the structure of ``state``.
    """
    zeros = jtu.tree_map(jnp.zeros_like, state)
    names = tuple(values)
    return eqx.tree_at(
        lambda s: [getattr(s, name) for name in names],
        zeros,
        [values[name] for name in names],
    )
