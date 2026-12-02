"""The residual of a coarse model against a fine one, the target of a closure.

For a linear restriction R from the full state x to the kept state x̄ = R x,
what is kept obeys dx̄/dt = R f(x), which still needs the full state. With a
coarse model f_c of the kept state, exactly,

    dx̄/dt = f_c(x̄) + s(x),    s(x) = R f(x) - f_c(R x),

and s is the subgrid tendency a closure is fitted to (step M2 of the
multiscale design, face 1). :func:`residual` builds s from the two models and
the restriction.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import PyTree

from sesmax_core import Model


def _tendency(
    model: Model | Callable[[PyTree], PyTree], state: PyTree, t: Any, args: Any
) -> PyTree:
    """The tendency of a ``Model`` (after its boundary conditions) or a callable."""
    if isinstance(model, Model):
        return model.vector_field(t, model.apply_boundary_conditions(state), args)
    return model(state)


class _Residual(eqx.Module):
    """s(x) = R f(x) - f_c(R x), with the models' leaves visible to transforms."""

    fine: Model | Callable[[PyTree], PyTree]
    coarse: Model | Callable[[PyTree], PyTree]
    restrict: Callable[[PyTree], PyTree]

    def __call__(
        self, state: PyTree, t: float = 0.0, args: PyTree | None = None
    ) -> PyTree:
        # x after the fine model's boundary conditions, once for f and for R
        if isinstance(self.fine, Model):
            state = self.fine.apply_boundary_conditions(state)
            fine = self.fine.vector_field(t, state, args)
        else:
            fine = self.fine(state)
        # R f(x)
        restricted = self.restrict(fine)
        # f_c(R x)
        coarse = _tendency(self.coarse, self.restrict(state), t, args)
        return jax.tree.map(jnp.subtract, restricted, coarse)


def residual(
    fine: Model | Callable[[PyTree], PyTree],
    coarse: Model | Callable[[PyTree], PyTree],
    restrict: Callable[[PyTree], PyTree],
) -> Callable[..., PyTree]:
    """The subgrid tendency s(x) = R f(x) - f_c(R x) of a coarse model.

    The difference between the restricted tendency of a fine model f and the
    tendency of a coarse model f_c at the restricted state, in the tendency
    units of the kept state. It is the target a closure c(x̄) is fitted to
    offline, and its size says how much the coarse model is missing. The
    restriction R must be linear, since it is applied to a tendency as well
    as to a state; the coarse model may be one written for the kept
    variables or R f P for a lift P.

    On the two-tier Lorenz-96 model (``Lorenz96t`` of ``sesmax_testing``),
    with the one-tier ``Lorenz96`` as the coarse model and R: (X, Y) ↦ X,
    the residual is the coupling term -(hc/b) ∑_j Y_{j,k}. The fast variables
    are stored with the fast index first, so the sum for sector k is over
    ``y.reshape(J, K)[:, k]``.

    Args:
        fine: The fine model f, a ``Model`` or a function of the full state
            that returns its tendency.
        coarse: The coarse model f_c, a ``Model`` or a function of the kept
            state that returns its tendency.
        restrict: The linear restriction R, from a full state (or tendency)
            to a kept one.

    Returns:
        A function ``s(state, t=0.0, args=None)`` of the full state that
        returns a pytree with the structure of the kept state. A ``Model``
        is called as ``vector_field(t, apply_boundary_conditions(state),
        args)``, and a fine ``Model``'s boundary conditions are applied
        once, so R restricts the same state f saw (its ghost cells filled);
        the function is an ``eqx.Module``, so ``jit``, ``vmap`` and ``grad``
        see the leaves of both models.

    Examples:
        >>> import jax.numpy as jnp
        >>> fine = lambda s: {"x": -s["x"] - s["y"].sum(0), "y": -s["y"]}
        >>> coarse = lambda s: {"x": -s["x"]}
        >>> keep_x = lambda s: {"x": s["x"]}
        >>> s = residual(fine, coarse, keep_x)
        >>> state = {"x": jnp.array([1.0, 2.0]), "y": jnp.ones((3, 2))}
        >>> s(state)["x"].tolist()
        [-3.0, -3.0]
    """
    return _Residual(fine=fine, coarse=coarse, restrict=restrict)
