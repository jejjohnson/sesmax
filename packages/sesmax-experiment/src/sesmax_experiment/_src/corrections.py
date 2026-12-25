"""The corrections of a fit, whose mean and pattern show what the model leaves out.

A fit with a flux after each block, or a nudging run, corrects its model all the time.
If the model is right the corrections cancel. If they keep one sign a process is
missing, and the pattern of their mean says which.
"""

from __future__ import annotations

from typing import NamedTuple

import einx
import jax
import jax.numpy as jnp
from diagnostix.columns import first_crossing
from diagnostix.skill import correlation
from jaxtyping import Array, Float


__all__ = [
    "CorrectionPattern",
    "Explained",
    "correction_pattern",
    "explained_by",
    "mean_correction",
]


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


class CorrectionPattern(NamedTuple):
    """When corrections are large, how wide they are and how long they last.

    Attributes:
        early: The share of ∑_k ‖δx_k‖² in the first blocks, over the share of the
            blocks that they are. One if the corrections are as large all along; well
            above one if the fit repairs its starting map.
        uniform: The share of ∑_k ‖δx_k‖² that the mean over the box explains, from
            zero to one. Near one if the whole box rises and falls together, which QG
            can not make.
        persistence: How long a pattern lasts, in the units of ``dt``: the lag at which
            the correlation of two corrections, with their box means taken out, falls
            to 1/e. Below ``dt`` if each block has a pattern of its own.
    """

    early: Float[Array, ""]
    uniform: Float[Array, ""]
    persistence: Float[Array, ""]


def correction_pattern(
    corrections: Float[Array, "block y x"], dt: float, *, first: int = 4
) -> CorrectionPattern:
    """The pattern of the corrections, which says what part of the model to change next.

    With δx_k the correction after the block k of K, δx̄_k its mean over the box of D
    nodes, δx'_k = δx_k − δx̄_k and F the number of first blocks,

        early       = (∑_{k≤F} ‖δx_k‖² / ∑_k ‖δx_k‖²) / (F / K)
        uniform     = ∑_k D δx̄_k² / ∑_k ‖δx_k‖²
        r(l)        = mean over k of corr(δx'_k, δx'_{k+l})
        persistence = the first lag at which r falls to 1/e.

    A correlation does not see a change of size, so corrections that are large at the
    start do not count as short-lived, and the box means count in ``uniform`` alone.

    The prior of a fit sets a lifetime too. Judge the persistence against that of draws
    from the prior that went through the same fit, not against zero.

    Args:
        corrections: δx_k, one map per block, as for `mean_correction`.
        dt: Δt, the length of a block.
        first: F, how many blocks count as the start.

    Returns:
        The three numbers. ``persistence`` is linear between the lags, and the longest
        lag K − 1 if r never falls to 1/e; it is NaN if fewer than two
        corrections have a pattern.

    Raises:
        ValueError: If ``first`` is not between 1 and K − 1.

    Examples:
        The whole box rises, by less and less:

        >>> import jax.numpy as jnp
        >>> rise = jnp.array([2.0, 1.0, 1.0, 1.0])[:, None, None] * jnp.ones(
        ...     (4, 3, 3)
        ... )
        >>> found = correction_pattern(rise, dt=0.25, first=1)
        >>> round(float(found.early), 3), float(found.uniform)
        (2.286, 1.0)
    """
    blocks = corrections.shape[0]
    if not 1 <= first < blocks:
        raise ValueError(
            f"correction_pattern: first={first} must be between 1 and {blocks - 1}, "
            f"with {blocks} blocks"
        )
    # ‖δx_k‖² / D
    size = jnp.mean(corrections**2, axis=(1, 2))
    level = jnp.mean(corrections, axis=(1, 2))
    # δx'_k / ‖δx'_k‖; a map with no pattern has no correlation, and counts nowhere
    patterns = einx.rearrange(
        "block y x -> block (y x)", corrections - level[:, None, None]
    )
    # what is left of a uniform map is rounding
    square = jnp.mean(patterns**2, axis=1)
    has = square > (10 * jnp.finfo(size.dtype).eps) ** 2 * size
    norm = jnp.sqrt(patterns.shape[1] * jnp.where(has, square, 1.0))
    unit = jnp.where(has, 1.0 / norm, 0.0)[:, None] * patterns
    counts = (has[:, None] & has).astype(unit.dtype)
    # r(l), l = 0 .. K − 1, over the pairs of blocks that are l apart
    lags = jnp.arange(blocks)
    lag = jnp.abs(lags[:, None] - lags)
    total, pairs = (
        jax.ops.segment_sum(jnp.ravel(each), jnp.ravel(lag), num_segments=blocks)
        for each in (unit @ unit.T, counts)
    )
    seen = pairs > 0
    r = total / jnp.where(seen, pairs, 1.0)
    # a lag with no pair takes a value between those of its neighbours
    known = jax.lax.cummax(jnp.where(seen, lags, 0))
    r = jnp.interp(lags, known, r[known])
    # first_crossing looks for a rise
    crossing = first_crossing(-r, lags.astype(r.dtype), -jnp.exp(-1.0))
    lasts = jnp.where(jnp.any(r <= jnp.exp(-1.0)), crossing, blocks - 1.0)
    return CorrectionPattern(
        early=jnp.sum(size[:first]) / jnp.sum(size) * blocks / first,
        uniform=jnp.sum(level**2) / jnp.sum(size),
        persistence=dt * jnp.where(jnp.any(seen[1:]), lasts, jnp.nan),
    )
