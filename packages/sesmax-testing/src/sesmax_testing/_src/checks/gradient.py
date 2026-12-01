"""The gradient check: the reverse-mode gradient of a window passes the Taylor test."""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array
from pipekit_array.testing import taylor_slopes

from sesmax_testing._src.checks.case import Case, Report, float64, prepared, window_map


__all__ = ["gradient"]


def with_gradient(loss: Callable[[Array], Array]) -> Callable[[Array], Array]:
    """``loss`` whose forward-mode derivative is its reverse-mode gradient.

    A Taylor test takes ``J(x) v`` from ``jax.jvp``; through this wrapper that
    is ``∇L(x)ᵀ v`` with ``∇L`` from ``jax.grad``, so the test checks the
    gradient a minimiser uses.
    """

    @jax.custom_jvp
    def wrapped(x: Array) -> Array:
        return loss(x)

    @wrapped.defjvp
    def _(primals: tuple[Array], tangents: tuple[Array]) -> tuple[Array, Array]:
        (x,), (v,) = primals, tangents
        value, grad = jax.value_and_grad(loss)(x)
        return value, jnp.vdot(grad, v)

    return wrapped


def window_loss(case: Case, n_steps: int | None = None) -> tuple[Callable, Array]:
    """``L(x) = ½ ‖m(x)‖²`` over a window, and the flat state of the case."""
    model, state = prepared(case)
    m, point = window_map(
        model, state, case.dt, case.n_steps if n_steps is None else n_steps
    )
    return jax.jit(lambda x: 0.5 * jnp.sum(m(x) ** 2)), point


def gradient(case: Case, *, min_slope: float = 1.7, seed: int = 0) -> Report:
    """The Taylor test of the gradient of a scalar of the window.

    With ``L(x) = ½ ‖m(x)‖²``, ``m`` the map from the state at the start of a
    window of ``n_steps`` steps of ``dt`` to the state at its end, ``∇L`` from
    reverse mode and ``v`` a random direction of unit norm, the remainder

        r(ε) = |L(x + ε v) - L(x) - ε ∇L(x)ᵀ v|

    is O(ε²) when the gradient is right and O(ε) when it is wrong, so the
    slope of log r against log ε is 2 or 1
    (``pipekit_array.testing.taylor_slopes``, over its sweep of ε). The value
    is the shortfall of the smallest slope from 2, so it passes at
    ``2 - min_slope``: 0.3 by default, as an upwind or WENO flux that switches
    on a sign lowers the slope of directions that cross a switch (1.84 was
    measured on a nonlinear upwind shallow-water model), and a wrong gradient
    (slope 1) does not reach it. It runs in float64.

    Args:
        case: The case.
        min_slope: The smallest slope that passes.
        seed: The seed of ``v``.

    Returns:
        The report, checked as ``"gradient"``, with each slope in ``detail``.
    """
    with float64():
        loss, point = window_loss(case)
        slopes = taylor_slopes(with_gradient(loss), point, seed=seed)
    value = float(2.0 - np.min(slopes)) if np.all(np.isfinite(slopes)) else np.nan
    return Report(
        check="gradient",
        case=case.name,
        value=value,
        tolerance=2.0 - min_slope,
        detail={f"slope_{i}": float(s) for i, s in enumerate(slopes)},
    )
