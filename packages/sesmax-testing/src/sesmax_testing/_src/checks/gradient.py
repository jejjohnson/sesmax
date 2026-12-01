"""The gradient check: the reverse-mode gradient of a window passes the Taylor test."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.flatten_util
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array

from sesmax_testing._src.checks.case import Case, Report, float64, prepared, window_map


__all__ = ["gradient"]


def window_loss(case: Case, n_steps: int | None = None) -> tuple[Callable, Array]:
    """``L(x) = ½ ‖m(x)‖²`` over a window, and the flat state of the case."""
    model, state = prepared(case)
    m, point = window_map(
        model, state, case.dt, case.n_steps if n_steps is None else n_steps
    )
    return jax.jit(lambda x: 0.5 * jnp.sum(m(x) ** 2)), point


#: The steps ε, each a fraction of the size of every field.
STEPS = (1e-2, 5e-3, 2.5e-3, 1.25e-3)
#: A remainder within this many times the rounding of ``L`` is not judged.
FLOOR = 100.0


def field_scale(state: Any) -> Array:
    """Each entry of the flat state: the RMS of its field, times ``√D``.

    A unit direction ``v`` scaled by this moves every entry by about ``ε``
    times the RMS of its own field, so a thick layer (500 m) does not set the
    step of a velocity (0.1 m/s). A field that is zero gets 1.
    """
    size = jax.flatten_util.ravel_pytree(state)[0].size

    def scale(leaf: Array) -> Array:
        rms = float(jnp.sqrt(jnp.mean(jnp.square(leaf)))) or 1.0
        return jnp.full(jnp.shape(leaf), rms * np.sqrt(size))

    return jax.flatten_util.ravel_pytree(jax.tree.map(scale, state))[0]


def taylor_remainders(
    loss: Callable[[Array], Array], point: Array, scale: Array, seed: int
) -> tuple[np.ndarray, float]:
    """``r(ε)`` along ``scale ⊙ v`` at each of ``STEPS``, and the rounding of ``L``.

    ``∇L`` is the reverse-mode gradient of ``jax.value_and_grad``, the one a
    minimiser uses.
    """
    v = np.random.default_rng(seed).standard_normal(point.shape[0])
    direction = scale * jnp.asarray(v / np.linalg.norm(v), dtype=point.dtype)
    value, grad = jax.value_and_grad(loss)(point)
    value, slope = float(value), float(jnp.vdot(grad, direction))
    remainders = np.asarray(
        [abs(float(loss(point + e * direction)) - value - e * slope) for e in STEPS]
    )
    # the rounding of a sum of D terms, at L(x) and at the largest step
    floor = float(
        np.finfo(np.float64).eps
        * np.sqrt(point.shape[0])
        * (abs(value) + STEPS[0] * abs(slope))
    )
    return remainders, floor


def gradient(case: Case, *, min_slope: float = 1.9, seed: int = 0) -> Report:
    """The Taylor test of the gradient of a scalar of the window.

    With ``L(x) = ½ ‖m(x)‖²``, ``m`` the map from the state at the start of a
    window of ``n_steps`` steps of ``dt`` to the state at its end, ``∇L`` from
    reverse mode and ``d = s ⊙ v`` with ``v`` a random direction of unit norm
    and ``s`` the size of each entry's field (``field_scale``), the remainder

        r(ε) = |L(x + ε d) - L(x) - ε ∇L(x)ᵀ d|

    is O(ε²) when the gradient is right and O(ε) when it is wrong, so the
    slope of log r against log ε between neighbouring steps ``STEPS`` is 2 or
    1. Scaling by field moves each field in proportion to its own size; a step
    relative to ``‖x‖`` would let the thickness of a shallow-water state move
    its velocities by metres per second. A slope between two remainders below
    ``FLOOR`` times the rounding of ``L`` is not judged. The value is the
    shortfall of the smallest judged slope from 2, so it passes at
    ``2 - min_slope``: 0.1 by default. An upwind flux that switches on a sign
    lowers the slope of directions that cross a switch: the smallest slope
    measured on the nonlinear upwind shallow-water model is 1.945 (seeds 0, 1
    and 2: 1.945, 1.990, 1.982 over these steps), against exactly 2.000 on
    Lorenz-96 and the linear shallow-water toy, and a wrong gradient (slope 1)
    does not reach it. It runs in float64.

    Args:
        case: The case.
        min_slope: The smallest slope that passes.
        seed: The seed of ``v``.

    Returns:
        The report, checked as ``"gradient"``, with each slope in ``detail``.
    """
    with float64():
        loss, point = window_loss(case)
        _, state = prepared(case)
        remainders, floor = taylor_remainders(loss, point, field_scale(state), seed)
    with np.errstate(divide="ignore", invalid="ignore"):
        slopes = np.diff(np.log(remainders)) / np.diff(np.log(np.asarray(STEPS)))
    judged = (remainders[:-1] > FLOOR * floor) & (remainders[1:] > FLOOR * floor)
    if not judged.any():
        value = 0.0  # L is linear along d: nothing above the rounding
    elif np.all(np.isfinite(slopes[judged])):
        value = float(2.0 - np.min(slopes[judged]))
    else:
        value = np.nan
    return Report(
        check="gradient",
        case=case.name,
        value=value,
        tolerance=2.0 - min_slope,
        detail={f"slope_{i}": float(s) for i, s in enumerate(slopes)},
    )
