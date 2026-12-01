"""The convergence check: the observed order of the scheme in time."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree
from pipekit_array.testing import observed_order

from sesmax_testing._src.checks.case import Case, Report, float64, prepared, window_map


__all__ = ["convergence"]

#: The levels: the step of the case halved this many times.
LEVELS = 4
#: The reference run without an exact solution: the finest level halved again
#: this many times.
FINER = 4


def convergence(
    case: Case,
    *,
    exact: Callable[[float, Any], Any] | None = None,
    solver: Any = None,
    atol: float = 0.2,
) -> Report:
    """The observed order of convergence in time, against the order of the case.

    Over the window ``T = n_steps dt``, with the steps ``Δ = dt, dt/2, dt/4,
    dt/8`` and the error ``e(Δ) = max |x_T(Δ) - x_ref|`` over every entry,

        p = log₂ e(Δ) / e(Δ/2)

    (``pipekit_array.testing.observed_order``) approaches the order of the
    scheme from the coarse end. The reference is ``exact(T, x_0)`` where an
    exact solution exists, and otherwise a run with steps ``2⁴`` times finer
    than the finest level. The value is the shortfall of the last observed
    order from ``case.order``, so a scheme better than its nominal order
    passes. It runs in float64.

    Args:
        case: The case, with its ``order``.
        exact: The exact state at ``T`` from the start, or ``None`` for a
            fine run.
        solver: The diffrax solver, or ``None`` for the model's default.
        atol: The largest shortfall that passes.

    Returns:
        The report, checked as ``"convergence"``, with each observed order in
        ``detail``.

    Raises:
        ValueError: If the case has no ``order``.
    """
    if case.order is None:
        raise ValueError(f"case {case.name!r} has no order to converge to")
    kw = {} if solver is None else {"solver": solver}
    with float64():
        model, state = prepared(case)
        flat = ravel_pytree(state)[0]
        window = case.n_steps * case.dt

        def end(level: int) -> np.ndarray:
            n = case.n_steps * 2**level
            m, _ = window_map(model, state, window / n, n, **kw)
            return np.asarray(m(flat))

        if exact is None:
            reference = end(LEVELS - 1 + FINER)
        else:
            reference = np.asarray(ravel_pytree(exact(window, state))[0])
        errors = [
            float(jnp.max(jnp.abs(end(level) - reference))) for level in range(LEVELS)
        ]
        orders = observed_order(errors)
    return Report(
        check="convergence",
        case=case.name,
        value=float(case.order - orders[-1]),
        tolerance=atol,
        detail={f"order_{i}": float(p) for i, p in enumerate(orders)},
    )
