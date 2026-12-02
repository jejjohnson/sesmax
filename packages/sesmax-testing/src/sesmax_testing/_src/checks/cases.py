"""Ready-made cases of the toys, with what is measured about them."""

from __future__ import annotations

from functools import cache

import jax
import jax.numpy as jnp

from sesmax_core.train import rollout
from sesmax_testing._src.checks.case import Case
from sesmax_testing._src.toys.lorenz96t import L96TState, Lorenz96t


#: The number of slow variables K and of fast ones per slow variable J.
SLOW, FAST = 36, 10

#: lambda of the coarse model (the one-tier Lorenz-96 with K = 36, F = 20), per
#: unit of time: a difference of 1e-8 renormalised every 0.5 units of time,
#: Tsit5 with a step of 0.01, over 1,000 units of time. Two such runs, one
#: from the attractor of this case and one from the coarse model's own, gave
#: 4.726 each; their blocks of 100 units spread from 4.54 to 4.89 (sesmax#260,
#: re-measured in sesmax#356).
COARSE_GROWTH_RATE = 4.73


def lorenz96_two_tier(spinup: float = 1000.0, dt: float = 0.005) -> Case:
    """The two-tier Lorenz-96 model in a chaotic regime, on its attractor.

    ``K = 36`` slow variables ``X_k`` on a ring, each coupled to ``J = 10``
    fast ones ``Y_{j,k}``, which form one ring of ``J K`` as in Lorenz (1996),
    with ``h = 1``, ``b = c = 10`` and ``F = 20`` (`Lorenz96t`), after a
    spin-up of ``spinup`` units of time from a fixed state. It is the test
    model of the multiscale design: keep ``X``, drop ``Y``, and the coarse
    model is the one-tier `Lorenz96` with the same ``F``, whose residual is
    ``-(h c / b) sum_j Y_{j,k}`` in sector ``k``.

    The fast variables are stored with the fast index first: ``y`` has shape
    ``(J K,)``, ``y.reshape(J, K)[j, k]`` is ``Y_{j,k}``, and the sum over
    ``j`` for sector ``k`` is ``y.reshape(J, K)[:, k].sum()``. With that
    layout the residual in closed form equals ``R f(x) - f_c(R x)``, with
    ``R: (x, y) -> x`` and ``f_c`` the one-tier tendency.

    ``F = 20``, not the ``F = 10`` of Schneider et al. (2017), because at
    ``F = 10`` the system is close to regular: one wavenumber dominates for
    long stretches, and a coarse model with a fitted closure settles on a
    regular wave, so a closure could look good without being so (question
    SM-5 of the multiscale design).

    ``growth_rate`` holds ``COARSE_GROWTH_RATE``, the rate at which a small
    difference grows in the coarse model. Build it under
    ``jax.enable_x64(True)``, as the checks run in float64; it is cached by
    its arguments and the precision.

    Args:
        spinup: The units of time of the spin-up.
        dt: The step of the spin-up and of a run of the case.

    Returns:
        The case ``"lorenz96_two_tier"``.
    """
    return _two_tier(spinup, dt, bool(jax.config.read("jax_enable_x64")))


@cache
def _two_tier(spinup: float, dt: float, x64: bool) -> Case:
    """The case, built once per precision."""
    model = Lorenz96t.create(F=20.0, h=1.0, b=10.0, c=10.0)
    start = L96TState(
        x=jnp.sin(jnp.arange(SLOW, dtype=float)),
        y=0.01 * jnp.cos(jnp.arange(SLOW * FAST, dtype=float)),
    )
    n_steps = round(spinup / dt)
    spun = rollout(model, start, dt=dt, n_steps=n_steps, save_every=n_steps)
    state = jax.tree.map(lambda leaf: leaf[-1], spun)
    return Case(
        name="lorenz96_two_tier",
        model=model,
        state=state,
        dt=dt,
        axes=(),
        ghosts=0,
        growth_rate=COARSE_GROWTH_RATE,
    )
