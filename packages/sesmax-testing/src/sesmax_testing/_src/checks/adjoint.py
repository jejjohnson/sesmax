"""The adjoint check: forward and reverse mode through a window agree."""

from __future__ import annotations

import diffrax as dfx
import jax
import numpy as np
from pipekit_array.testing import adjoint_error

from sesmax_testing._src.checks.case import Case, Report, float64, prepared, window_map


__all__ = ["adjoint"]


def adjoint(case: Case, *, rtol: float = 1e-12, seed: int = 0) -> Report:
    """The dot-product test of the tangent-linear model and its adjoint.

    With ``m`` the map from the state at the start of a window of ``n_steps``
    steps of ``dt`` to the state at its end, and ``M = ∂m/∂x`` at the state of
    the case, forward mode gives ``M v`` and reverse mode ``Mᵀ w``, and

        |⟨M v, w⟩ - ⟨v, Mᵀ w⟩| / max(‖M v‖ ‖w‖, ‖v‖ ‖Mᵀ w‖)

    is near the unit round-off for any ``v`` and ``w``
    (``pipekit_array.testing.adjoint_error``). ``M`` is never formed. The two
    sides go through different code in diffrax and through every
    ``custom_vjp`` of the model: the forward side runs with
    ``diffrax.DirectAdjoint()``, which forward mode needs, and the reverse
    side with the model's default, ``RecursiveCheckpointAdjoint``. It runs in
    float64.

    Args:
        case: The case.
        rtol: The largest relative error that passes.
        seed: The seed of ``v`` and ``w``.

    Returns:
        The report, checked as ``"adjoint"``.
    """
    with float64():
        model, state = prepared(case)
        forward, point = window_map(
            model, state, case.dt, case.n_steps, adjoint=dfx.DirectAdjoint()
        )
        backward, _ = window_map(model, state, case.dt, case.n_steps)
        _, pullback = jax.vjp(backward, point)
        tangent = jax.jit(lambda v: jax.jvp(forward, (point,), (v,))[1])
        cotangent = jax.jit(lambda w: pullback(w)[0])
        size = int(point.shape[0])
        value = adjoint_error(
            lambda v: np.asarray(tangent(jax.numpy.asarray(v))),
            lambda w: np.asarray(cotangent(jax.numpy.asarray(w))),
            size,
            size,
            seed=seed,
        )
    return Report(check="adjoint", case=case.name, value=value, tolerance=rtol)
