"""The scales of a covariance, fitted to the points of several windows by the evidence.

One window of a few weeks says little about how fast the slow part of a field forgets,
so the evidence of many windows is added, with a prior on the scales. The fitted kernel
goes into `optimal_interpolation`, whatever it is: a Gaussian, a sum of two scales or
the wave packets of MIOST.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import kernellib as kl
import numpy as np
import optimistix as optx
from gaussx_infer import log_marginal_likelihood
from jaxtyping import Array, ArrayLike, Bool, Float, PyTree, ScalarLike

from sesmax_experiment._src.mapping import observed_covariance
from sesmax_experiment._src.problem.observations import PointObservations


__all__ = ["CovarianceFit", "SeparableParts", "fit_covariance", "log_evidence"]


class CovarianceFit(eqx.Module):
    """What `fit_covariance` finds.

    Attributes:
        scales: θ⋆, in the structure of ``start``.
        noise: s⋆, the factor on the standard deviation of the observations, one if it
            was not fitted.
        log_evidence: log p(y_w; θ⋆, s⋆) of each window, or of each series of each
            window, the windows one after the other.
        log_prior: log p(θ⋆).
        converged: Whether the minimiser met its tolerances.
        n_steps: The steps that it took.
    """

    scales: PyTree
    noise: Float[Array, ""]
    log_evidence: Float[Array, " series"]
    log_prior: Float[Array, ""]
    converged: Bool[Array, ""]
    n_steps: int


class SeparableParts(eqx.Module):
    """A covariance whose parts are each a fixed pattern times what the scales change,

        k_θ(s, s′) = ∑_j G_j(s, s′) T_j(s, s′; θ).

    For the wave packets of MIOST, G_j is what the packets of one wavelength do in
    place, and T_j their size and lifetime. Given this instead of a function,
    `fit_covariance` computes the G_j at the points of each window once and not at every
    step. It holds them all, J matrices of N × N per window.

    Calling it with θ gives the kernel k_θ, for `optimal_interpolation`.

    Attributes:
        patterns: G_j, on points (t, *place). ``kl.Constant()`` is a part without one.
        in_time: From θ to the kernels T_j, in the order of ``patterns``.

    Examples:
        >>> import jax.numpy as jnp
        >>> import kernellib as kl
        >>> parts = SeparableParts(
        ...     patterns=(kl.RBF(lengthscale=100.0).select((1, 2)),),
        ...     in_time=lambda log_days: (
        ...         kl.RBF(lengthscale=jnp.exp(log_days)).select((0,)),
        ...     ),
        ... )
        >>> points = jnp.array([[0.0, 0.0, 0.0], [7.0, 0.0, 100.0]])
        >>> print(parts(jnp.log(7.0))(points, points)[0].round(2))  # 1 and e⁻¹
        [1.   0.37]
    """

    patterns: tuple[kl.AbstractKernel, ...] = eqx.field(converter=tuple)
    in_time: Callable[[PyTree], Sequence[kl.AbstractKernel]]

    def __call__(self, scales: PyTree) -> kl.AbstractKernel:
        """k_θ."""
        pairs = zip(self.patterns, self.in_time(scales), strict=True)
        return kl.Sum(*(pattern * moving for pattern, moving in pairs))


class _Windows(eqx.Module):
    """The points of the windows, padded to one size."""

    points: Float[Array, "window point coord"]
    #: one row per series, those that a window does not have being zero
    values: Float[Array, "window series point"]
    variance: Float[Array, "window point"]
    held: Bool[Array, "window point"]
    #: which rows of the values are there
    given: Bool[Array, "window series"]
    #: G_j at the points, for a covariance in `SeparableParts`
    patterns: Float[Array, "window part point point"] | None = None


def fit_covariance(
    kernel_of: Callable[[PyTree], kl.AbstractKernel] | SeparableParts,
    start: PyTree,
    windows: Sequence[PointObservations],
    *,
    log_prior: Callable[[PyTree], Float[Array, ""]],
    values: Sequence[Float[ArrayLike, "_ _"]] | None = None,
    fit_noise: bool = True,
    solver: optx.AbstractMinimiser | None = None,
    max_steps: int = 200,
) -> CovarianceFit:
    """The scales of a covariance under which the points of several windows are likely.

    With the values y_w of the window w at the points S_w and scales θ, usually the
    logarithms of lengths, times and sizes,

        θ⋆, s⋆ = argmin −∑_w log p(y_w; θ, s) − log p(θ),
        log p(y_w; θ, s) = log N(y_w; 0, k_θ(S_w, S_w) + s² Σ_ε),

    where Σ_ε holds the squared ``std`` of the observations. The field has mean zero, as
    in `optimal_interpolation`.

    The windows are taken as independent, so leave more than the slowest time scale
    between them. Windows that are closer repeat what the others say, and the fit is
    then surer of itself than it should be, though not biased.

    A step factors one N × N matrix per window, one after the other, and a gradient
    factors each again, so the memory is that of the largest window alone. Every fourth
    point of a track is usually enough here.

    Many months sampled along the same passes, as in a twin experiment, are one window
    with a row of ``values`` per month: each adds its evidence, and one factor serves
    them all.

    Args:
        kernel_of: From θ to k_θ, a kernel on points (t, *place). Where parts of k_θ
            cost much and do not change with θ, `SeparableParts` computes them once.
        start: θ to start from, a tree of floating-point arrays or numbers. Logarithms
            keep the scales positive and make their steps alike.
        windows: The points of each window. The rows that are not ``valid`` are left
            out. The time may count from any date if the kernel is stationary.
        log_prior: log p(θ), up to a constant. A scale that the points say nothing
            about stays where this puts it.
        values: For each window an array with one series of values per row, in place of
            the ``values`` of the window. A point that is not ``valid`` is left out of
            every series. The windows may have different numbers of series.
        fit_noise: Whether to fit s, one factor for all the points; it has no prior.
            ``False`` keeps the errors as they are given.
        solver: An optimistix minimiser of the cost, which is divided by the number of
            points; ``None`` is ``optx.BFGS(rtol=1e-5, atol=1e-5)``.
        max_steps: The most steps it may take.

    Returns:
        The fit. ``kernel_of(fit.scales)`` is the kernel.

    Raises:
        ValueError: If there is no window, or ``values`` does not fit the windows.
        EquinoxRuntimeError: If the cost at the start is not finite.

    Examples:
        Values of standard deviation 2 at points too far apart to be correlated:

        >>> import jax.numpy as jnp
        >>> import kernellib as kl
        >>> import numpy as np
        >>> from sesmax_experiment.problem import PointObservations
        >>> seen = PointObservations(
        ...     values=2.0 * jnp.array([1.0, -1.0, 1.0, -1.0]),
        ...     std=0.0,
        ...     coords=100.0 * jnp.arange(4.0)[:, None],
        ...     times=jnp.zeros(4),
        ...     valid=jnp.ones(4, dtype=bool),
        ...     observable="ssh",
        ... )
        >>> fit = fit_covariance(
        ...     lambda log_std: kl.RBF(variance=jnp.exp(2.0 * log_std)),
        ...     0.0,
        ...     [seen, seen],
        ...     log_prior=lambda log_std: jnp.zeros(()),
        ...     fit_noise=False,
        ... )
        >>> round(float(jnp.exp(fit.scales)), 2)
        2.0
    """
    if not windows:
        raise ValueError("fit_covariance: give at least one window")
    start = jax.tree.map(lambda leaf: jnp.asarray(leaf, dtype=float), start)
    padded, given = _padded(windows, values, centred=kernel_of(start).is_stationary)
    # the points of each window, once per series
    seen = jnp.sum(padded.held, axis=1) * jnp.sum(padded.given, axis=1)
    count = jnp.maximum(jnp.sum(seen), 1)
    covariance_of = kernel_of
    if isinstance(kernel_of, SeparableParts):
        padded = _with_patterns(padded, kernel_of.patterns)
        covariance_of = kernel_of.in_time

    def cost(unknowns: tuple[PyTree, Array], _: Any) -> Float[Array, ""]:
        scales, log_noise = unknowns
        if not fit_noise:
            log_noise = jax.lax.stop_gradient(log_noise)
        evidence = _evidence(covariance_of(scales), padded, jnp.exp(log_noise))
        total = jnp.sum(evidence) + log_prior(scales)
        # per point, so that one tolerance suits few points and many
        return -total / count

    first = (start, jnp.zeros(()))
    solution = _minimised(
        cost,
        optx.BFGS(rtol=1e-5, atol=1e-5) if solver is None else solver,
        first,
        max_steps,
    )
    scales, log_noise = solution.value
    noise = jnp.exp(log_noise)
    return CovarianceFit(
        scales=scales,
        noise=noise,
        log_evidence=_evidence(covariance_of(scales), padded, noise)[given],
        log_prior=log_prior(scales),
        converged=solution.result == optx.RESULTS.successful,
        n_steps=int(solution.stats["num_steps"]),
    )


def log_evidence(
    kernel: kl.AbstractKernel,
    windows: Sequence[PointObservations],
    *,
    values: Sequence[Float[ArrayLike, "_ _"]] | None = None,
    noise: ScalarLike = 1.0,
) -> Float[Array, " series"]:
    """How likely the points of each window are under a covariance.

        log p(y_w) = log N(y_w; 0, k(S_w, S_w) + s² Σ_ε)

    `fit_covariance` adds them up. On windows that a fit did not see, they say which of
    two covariances is the better one.

    Args:
        kernel: k, on points (t, *place).
        windows: The points of each window. The rows that are not ``valid`` are left
            out.
        values: For each window an array with one series of values per row, in place of
            the ``values`` of the window. One factor of the covariance serves them all.
        noise: s, a factor on the standard deviation of the observations.

    Returns:
        One value per window, zero for a window without a point. With ``values``, one
        per series, those of the first window first.

    Raises:
        ValueError: If there is no window, or ``values`` does not fit the windows.

    Examples:
        >>> import jax.numpy as jnp
        >>> import kernellib as kl
        >>> from sesmax_experiment.problem import PointObservations
        >>> seen = PointObservations(
        ...     values=jnp.zeros(1),
        ...     std=0.0,
        ...     coords=jnp.zeros((1, 2)),
        ...     times=jnp.zeros(1),
        ...     valid=jnp.array([True]),
        ...     observable="ssh",
        ... )
        >>> print(log_evidence(kl.RBF(), [seen]).round(3))  # −log(2π)/2
        [-0.919]
    """
    if not windows:
        raise ValueError("log_evidence: give at least one window")
    padded, given = _padded(windows, values, centred=kernel.is_stationary)
    return _evidence(kernel, padded, jnp.asarray(noise))[given]


@eqx.filter_jit
def _evidence(
    kernel: kl.AbstractKernel | Sequence[kl.AbstractKernel],
    padded: _Windows,
    noise: Float[Array, ""],
) -> Float[Array, "window series"]:
    """log p(y_w) of each series of each window, one window after the other.

    ``kernel`` is k, or the T_j where the windows hold the patterns G_j.
    """

    def gram(window: _Windows) -> Float[Array, "point point"]:
        if window.patterns is None:
            return kernel.gram(window.points)
        # ∑_j G_j ⊙ T_j
        pairs = zip(window.patterns, kernel, strict=True)
        return sum(fixed * moving.gram(window.points) for fixed, moving in pairs)

    # a gradient keeps no matrix of a window, and builds it again
    @eqx.filter_checkpoint
    def of_one(window: _Windows) -> Float[Array, " series"]:
        covariance = observed_covariance(
            gram(window), noise**2 * window.variance, window.held
        )
        origin = jnp.zeros_like(window.variance)
        # the covariance does not depend on y, so one factor serves every series
        log_density = jax.vmap(
            lambda values: log_marginal_likelihood(origin, covariance, values)
        )(window.values)
        # a padded row counts as a standard normal at zero
        empty = jnp.sum(~window.held)
        log_density = log_density + 0.5 * empty * jnp.log(2.0 * jnp.pi)
        return jnp.where(window.given, log_density, 0.0)

    return jax.lax.map(of_one, padded)


@eqx.filter_jit
def _with_patterns(
    padded: _Windows, patterns: tuple[kl.AbstractKernel, ...]
) -> _Windows:
    """The windows with the G_j at their points."""
    grams = jax.lax.map(
        lambda points: jnp.stack([each.gram(points) for each in patterns]),
        padded.points,
    )
    return eqx.tree_at(
        lambda each: each.patterns, padded, grams, is_leaf=lambda each: each is None
    )


def _minimised(
    cost: Callable[[PyTree, Any], Float[Array, ""]],
    solver: optx.AbstractMinimiser,
    first: PyTree,
    max_steps: int,
) -> optx.Solution:
    """The minimum from ``first``, whose cost has to be finite."""
    if not jnp.isfinite(eqx.filter_jit(cost)(first, None)):
        raise eqx.EquinoxRuntimeError(
            "fit_covariance: the cost at the start is not finite. The covariance of "
            "the points is singular at this precision, or a value is not finite; "
            "larger errors, other scales or double precision help."
        )
    return optx.minimise(cost, solver, first, max_steps=max_steps, throw=False)


def _padded(
    windows: Sequence[PointObservations],
    values: Sequence[Float[ArrayLike, "_ _"]] | None,
    *,
    centred: bool,
) -> tuple[_Windows, Bool[np.ndarray, "window series"]]:
    """The valid points of each window, with rows that are not held at the end.

    Beside them, which series are there, in NumPy so that it picks rows under ``jit``.
    """
    if values is None:
        series = [np.asarray(each.values)[None] for each in windows]
    else:
        series = [np.asarray(each) for each in values]
        shapes = [each.shape for each in series]
        counts = [len(each.values) for each in windows]
        if len(shapes) != len(counts) or any(
            len(shape) != 2 or shape[1] != count
            for shape, count in zip(shapes, counts, strict=True)
        ):
            raise ValueError(
                f"values needs one array (series, point) per window, with {counts} "
                f"points, and has the shapes {shapes}"
            )
    most = max(1, *(len(each) for each in series))
    rows = [np.flatnonzero(np.asarray(each.valid)) for each in windows]
    size = max(1, *(len(each) for each in rows))

    def of_one(
        window: PointObservations, seen: np.ndarray, valid: np.ndarray
    ) -> _Windows:
        points = np.column_stack([np.asarray(window.times), np.asarray(window.coords)])[
            valid
        ]
        if centred and len(valid) > 0:
            # near the origin, where products of coordinates keep the digits of a lag
            points = points - points.mean(axis=0)
        std = np.broadcast_to(np.asarray(window.std), window.values.shape)
        empty = size - len(valid)
        return _Windows(
            points=np.pad(points, ((0, empty), (0, 0))),
            values=np.pad(seen[:, valid], ((0, most - len(seen)), (0, empty))),
            variance=np.pad(std[valid] ** 2, (0, empty)),
            held=np.arange(size) < len(valid),
            given=np.arange(most) < len(seen),
        )

    each = [of_one(*parts) for parts in zip(windows, series, rows, strict=True)]
    padded = jax.tree.map(lambda *leaves: jnp.asarray(np.stack(leaves)), *each)
    return padded, np.stack([one.given for one in each])
