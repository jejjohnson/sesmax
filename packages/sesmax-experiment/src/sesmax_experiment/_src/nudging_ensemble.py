"""Error bars for back-and-forth nudging, from runs with other starts and tracks."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Sequence

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, PRNGKeyArray, PyTree

from sesmax_experiment._src.mapping import Nudgeable, back_and_forth
from sesmax_experiment._src.problem.observations import PointObservations


__all__ = ["MappedEnsemble", "back_and_forth_ensemble"]


class MappedEnsemble(eqx.Module):
    """The maps of an ensemble of runs.

    Attributes:
        mean: The mean of the members at every step, in the structure of a state.
        std: Their standard deviation, with N − 1 in the denominator.
    """

    mean: PyTree
    std: PyTree


def back_and_forth_ensemble(
    model: Nudgeable | Sequence[Nudgeable],
    starts: PyTree,
    observations: PointObservations,
    pulls_of: Callable[[PointObservations], PyTree],
    *,
    dt: float,
    key: PRNGKeyArray,
    t0: float = 0.0,
    sweeps: int = 2,
    both_ways: bool = False,
) -> MappedEnsemble:
    """The mean and the spread of `back_and_forth` over perturbed starts and tracks.

    The member e starts from its own state and sees the tracks with a noise of its own,

        y⁽ᵉ⁾ = y + ε⁽ᵉ⁾,  ε⁽ᵉ⁾ ~ N(0, σ_ε² I),

    and the error bar is the standard deviation of the members. It holds what the noise,
    the start and, with one model per member, the edges do to the map. It does not hold
    what the model gets wrong, so compare it with the error on made-up oceans first.
    On three of 600 km and five days, with 30 members and a `CovariancePull`, the truth
    was within two standard deviations 91 to 94 % of the time (95 % if the errors were
    normal and the bars right), and 89 to 92 % with a model that lacked a strong β.
    With `gridded_pulls` it was 86 to 91 %.

    The members run one after the other, so the memory is that of one run.

    Args:
        model: The model, `Nudgeable`, or one per member, such as copies whose edges
            follow other maps.
        starts: The first guess of each member at ``t0``, on a leading axis: draws from
            the errors of the first guess, not copies of it.
        observations: The points and their ``std`` σ_ε.
        pulls_of: From the points to the pulls, such as
            ``lambda seen: pass_pulls(seen, times)``.
        dt: The length of a step.
        key: The key of the noise.
        t0: The start of the window.
        sweeps: How many forward runs.
        both_ways: Whether a member is the mean of a run forth and one back.

    Returns:
        The mean and the standard deviation of the K + 1 states.

    Raises:
        ValueError: If there are fewer than two members, or not one model for each.
    """
    count = len(jax.tree.leaves(starts)[0])
    if count < 2:
        raise ValueError(
            f"back_and_forth_ensemble: a spread takes two members or more, not {count}"
        )
    models = list(model) if isinstance(model, Sequence) else [model] * count
    if len(models) != count:
        raise ValueError(
            f"back_and_forth_ensemble: there are {len(models)} models and "
            f"{count} starts"
        )
    values = observations.values
    mean = squares = None
    for member, (each, draw) in enumerate(
        zip(models, jax.random.split(key, count), strict=True)
    ):
        noise = observations.std * jax.random.normal(draw, values.shape, values.dtype)
        pulls = pulls_of(dataclasses.replace(observations, values=values + noise))
        start = jax.tree.map(lambda leaf, member=member: leaf[member], starts)
        path = back_and_forth(
            each, start, pulls, dt=dt, t0=t0, sweeps=sweeps, both_ways=both_ways
        )
        if mean is None:
            mean, squares = path, jax.tree.map(jnp.zeros_like, path)
            continue
        # Welford's update, which keeps the digits that a sum of squares loses
        away = jax.tree.map(jnp.subtract, path, mean)
        share = 1.0 / (member + 1)
        mean = jax.tree.map(lambda m, a, share=share: m + share * a, mean, away)
        squares = jax.tree.map(
            lambda s, a, share=share: s + (1.0 - share) * a**2, squares, away
        )

    def spread(total: Array) -> Array:
        return jnp.sqrt(total / (count - 1))

    return MappedEnsemble(mean=mean, std=jax.tree.map(spread, squares))
