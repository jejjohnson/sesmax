"""The horizon: how long the gradient of a window agrees with a finite change."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from sesmax_testing._src.checks.case import Case, float64
from sesmax_testing._src.checks.gradient import window_loss


__all__ = ["horizon"]


def horizon(
    case: Case,
    *,
    sizes: tuple[float, ...],
    windows: tuple[int, ...] = (1, 2, 4, 8, 16),
    rtol: float = 0.01,
    seed: int = 0,
) -> dict[float, float]:
    """``t_ε``: the longest window where the gradient matches a central difference.

    In a chaotic model a difference grows like ``exp(λ t)``, and over a long
    window the gradient grows at the same rate and stops saying how a finite
    change acts. With ``L_t(x) = ½ ‖m_t(x)‖²`` over a window of length ``t``,
    ``v`` a random direction of unit norm and the central difference
    ``d_ε(t) = (L_t(x + ε v) - L_t(x - ε v)) / 2ε``, the horizon at a size
    ``ε`` is the longest window before the first one where

        |∇L_tᵀ v - d_ε(t)| / |∇L_tᵀ v| > rtol

    and 0 if the first already disagrees. A useful ``ε`` has the size of an
    analysis increment. It is a measurement of the model, with no tolerance
    on it, so it returns numbers and not a report. It runs in float64.

    Args:
        case: The case.
        sizes: The sizes ``ε`` of the change, absolute.
        windows: The lengths of the windows, in multiples of
            ``n_steps dt``, increasing.
        rtol: The relative difference ``τ`` beyond which they disagree.
        seed: The seed of ``v``.

    Returns:
        ``t_ε`` for each size, in units of time.
    """
    with float64():
        direction = None
        found = dict.fromkeys(sizes, 0.0)
        open_sizes = set(sizes)
        for multiple in windows:
            if not open_sizes:
                break
            loss, point = window_loss(case, case.n_steps * multiple)
            if direction is None:
                draw = jax.random.normal(jax.random.key(seed), point.shape)
                direction = draw / jnp.linalg.norm(draw)
            exact = float(jnp.vdot(jax.grad(loss)(point), direction))
            for size in sorted(open_sizes):
                above = float(loss(point + size * direction))
                below = float(loss(point - size * direction))
                difference = (above - below) / (2.0 * size)
                if not np.abs(exact - difference) <= rtol * np.abs(exact):
                    open_sizes.discard(size)
                else:
                    found[size] = multiple * case.n_steps * case.dt
    return found
