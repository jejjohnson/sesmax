"""The mean of the corrections of a fit, which shows what the model leaves out.

A fit with a flux after each block, or a nudging run, corrects its model all the time.
If the model is right the corrections cancel. If they keep one sign a process is
missing, and the pattern of their mean says which.
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
from diagnostix.skill import correlation
from jaxtyping import Array, Float


__all__ = ["Explained", "explained_by", "mean_correction"]


def mean_correction(
    corrections: Float[Array, "block y x"], dt: float
) -> Float[Array, "y x"]:
    """The mean rate at which a fit corrects its model.

    With the correction δx_k after the block k of length Δt, and N blocks,

        c̄ = ∑_k δx_k / (N Δt).

    The corrections are Δt F(t_k) for a fit with a flux F, whose fields `flux_series`
    gives, and the increments of `back_and_forth`. The prior of a fit, or a gain below
    one, shrinks them, so the size of the mean is a lower bound on what is missing.

    A process that moves with the eddies averages out over a long window. Take windows
    in which they move less than their size, and compare each with `explained_by`; for
    several windows of one place, average the results or join the corrections.

    Args:
        corrections: δx_k, one map per block.
        dt: Δt.

    Returns:
        c̄, in the units of the field per unit of time.

    Examples:
        >>> import jax.numpy as jnp
        >>> twice = jnp.stack([jnp.full((2, 2), 1.0), jnp.full((2, 2), 3.0)])
        >>> mean_correction(twice, 4.0).tolist()
        [[0.5, 0.5], [0.5, 0.5]]
    """
    return jnp.mean(corrections, axis=0) / dt


class Explained(NamedTuple):
    """How far the tendency of a process explains a mean correction.

    Attributes:
        correlation: The correlation of the two patterns, near one if the process is
            what the model leaves out, near zero if it has nothing to do with it, and
            near minus one if the model has too much of it.
        ratio: The standard deviation of the correction over that of the tendency.
    """

    correlation: Float[Array, ""]
    ratio: Float[Array, ""]


def explained_by(
    mean: Float[Array, "y x"], tendency: Float[Array, "y x"], *, rim: int = 0
) -> Explained:
    """Compare a mean correction with the mean tendency of a process.

    The tendency of a process that a model can switch on is the difference of two steps
    from the same state, one with it and one without, over Δt. Average it over the
    states of the fit, at the starts of the blocks that were corrected.

    A pattern of a few eddies has few independent parts, so a correlation of 0.3 can be
    chance. Look for the same sign in several windows.

    Args:
        mean: c̄ of `mean_correction`.
        tendency: The mean tendency of the process, in the same units.
        rim: How many nodes to leave out along each side, where the edges of the box
            correct the map too.

    Returns:
        The correlation of the patterns, and the size of one relative to the other.
        Neither means anything where the tendency is constant.

    Raises:
        ValueError: If the shapes differ, or the rim leaves no node.

    Examples:
        >>> import jax.numpy as jnp
        >>> drift = jnp.array([[1.0, -1.0], [2.0, 0.0]])
        >>> found = explained_by(0.5 * drift, drift)
        >>> round(float(found.correlation), 3), float(found.ratio)
        (1.0, 0.5)
    """
    if mean.shape != tendency.shape:
        raise ValueError(
            f"explained_by: the correction has the shape {mean.shape}, and the "
            f"tendency {tendency.shape}"
        )
    if rim < 0 or 2 * rim >= min(mean.shape):
        raise ValueError(f"explained_by: a rim of {rim} nodes leaves none inside")
    inside = tuple(slice(rim, size - rim) for size in mean.shape)
    correction, process = mean[inside], tendency[inside]
    return Explained(
        correlation=correlation(correction, process),
        ratio=jnp.std(correction) / jnp.std(process),
    )
