"""Maps of a field from points scattered in space and time, without a gradient.

Three ways to map the tracks of altimeters: optimal interpolation in moving windows,
whose covariance is any kernellib kernel or the wave packets of MIOST; back-and-forth
nudging, which runs a model over a window both ways and pulls it to the tracks; and
the dynamic interpolation of DYMOST, which fits one map that a model carries to them.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from itertools import pairwise
from typing import Any, Protocol

import einx
import equinox as eqx
import jax
import jax.numpy as jnp
import kernellib as kl
import lineax as lx
import numpy as np
from functax.basis.local import raised_cosine
from functax.geometry import Axis, Points, RectilinearGrid, pairwise_distance
from functax.interp import Binning
from gaussx_infer import (
    PredictionCache,
    build_prediction_cache,
    linear_gaussian_update,
    predict_mean,
    predict_variance,
)
from gaussx_linalg import grid_data, masked_obs_covariance
from jax.flatten_util import ravel_pytree
from jaxtyping import Array, ArrayLike, Bool, Float, Int, PyTree, ScalarLike

from sesmax_experiment._src.problem.observations import PointObservations


__all__ = [
    "GriddedPulls",
    "Nudgeable",
    "Reversible",
    "back_and_forth",
    "blend_places",
    "blend_windows",
    "drift_covariance",
    "dynamic_interpolation",
    "geostrophic_slopes",
    "gridded_pulls",
    "optimal_interpolation",
    "unresolved_covariance",
]

# --- optimal interpolation ---


def optimal_interpolation(
    observations: PointObservations | Sequence[PointObservations],
    kernel: kl.AbstractKernel,
    places: Float[ArrayLike, "target space"] | RectilinearGrid,
    times: Float[ArrayLike, " time"],
    *,
    reach: float,
    group: int = 1,
    target_kernel: kl.AbstractKernel | None = None,
    slopes: Mapping[str, tuple[int, float]] | None = None,
    values: Float[ArrayLike, "series point"] | None = None,
    return_variance: bool = False,
) -> (
    Float[np.ndarray, "*series time target"]
    | tuple[Float[np.ndarray, "*series time target"], Float[np.ndarray, "time target"]]
):
    """Maps of a field of mean zero from the points near each time.

    With the N points S within ``reach`` of the times of a map, their values y and the
    kernel k, the covariance of the field,

        x̂(s_*) = k(s_*, S) (k(S, S) + σ_ε² I)⁻¹ y,

    the mean of a Gaussian process, solved exactly by Cholesky. It is the mean that a
    ``GPPrior`` of pyrox-gp predicts. `fit_covariance` fits the scales of the kernel
    first. Subtract a mean field from the observations if there is one. A map with no
    point near it is zero.

    The matrix and its factor are N × N, so ``reach`` sets the memory: 8000 points take
    1 GB in double precision, which this solve needs when σ_ε is small beside the
    field. In single precision, put the origin of the points near the map if the kernel
    is not stationary, because kernellib takes distances from products of coordinates.

    **One part of the field.** If k = ∑_j k_j, ``target_kernel=k_j`` maps the part j
    alone, k_j(s_*, S) (k(S, S) + σ_ε² I)⁻¹ y. The parts add up to the full map. Two
    parts with similar scales cannot be told apart, which their variance shows.

    **Currents.** A geostrophic current is a slope of the sea level, so its covariances
    are derivatives of k and it needs no scale of its own. Give the currents as sets of
    points beside the heights, and `geostrophic_slopes` as ``slopes``. The maps are of
    the height. Take what the wind does to a drifter out first.

    **Many months at the same points.** A twin experiment samples many simulated months
    along the same passes. Give them as the rows of ``values``, Y, and one factor of
    the covariance serves them all,

        X̂ = Y (k(S, S) + σ_ε² I)⁻¹ k(S, s_*).

    A month then costs two triangular solves, and the variance is the same for each.
    The passes of real satellites move from month to month, so each needs its own call.

    **On a grid.** A Gaussian is a product over its coordinates. So the map of a sum of
    Gaussians on a grid takes one matrix per axis and no matrix of all the nodes by all
    the points,

        x̂(t, y_i, x_j) = ∑_n k_y(y_i, y_n) k_t(t, t_n) c_n k_x(x_j, x_n),

    which is about 25 times faster on a grid of 100 by 100 nodes. Give ``places`` as a
    grid for that. With any other kernel it is read node by node, with the same result.

    Args:
        observations: The points, one set or several of the same field. Their
            ``observable`` is what is mapped, but for those that ``slopes`` names, and
            the rows that are not ``valid`` are left out.
        kernel: k, on points (t, *place) in the units of the observations: any kernel
            of kernellib, or a `sesmax_param.wave_packet_covariance`. The kernels
            that read the time from the last column, such as ``Advected``, need
            ``.select((1, 2, 0))``: without it they take x for the time.
        places: The points of the map, in the axis order of ``observations.coords``, or
            a grid, whose nodes the maps hold row by row.
        times: The times of the maps, increasing.
        reach: How far in time from a map a point may be; one exactly at that distance
            is left out.
        group: How many consecutive maps share one solve, with the points within
            ``reach`` of any of them. One solve per map is the classic scheme.
        target_kernel: k_j, the part of k to map; ``None`` maps the whole field.
        slopes: The observables that are a slope of the field, c ∂x/∂s_d, as the axis d
            of a place and the factor c. The kernel must be pointwise and have a slope,
            which a Matérn-1/2 does not.
        values: Y, one series of values per row at all the points, set after set, in
            place of the ``values`` of the observations. A point is there in every
            series or, where it is not ``valid``, in none.
        return_variance: Whether to return the variance of the maps too,

                var x(s_*) = k(s_*, s_*) − k(s_*, S) (k(S, S) + σ_ε² I)⁻¹ k(S, s_*).

            It holds only as far as k and σ_ε do. It keeps the N × N factor and takes a
            triangular solve per target and map, so ask for it on fewer places.

    Returns:
        The maps, one row per time; with ``return_variance``, the maps and their
        variances. With ``values`` there is one such set of maps per series, and one
        variance for all.

    Raises:
        ValueError: If ``group`` is not positive, the times do not increase, the
            places and the points have different numbers of coordinates, ``values``
            does not have a column per point, or two sets observe different things
            that ``slopes`` does not name.
        EquinoxRuntimeError: If a solve fails, as with two points at one place and
            time and no error.

    Examples:
        A field that forgets over 100 km and 7 days, seen once at the origin on day 3:

        >>> import jax.numpy as jnp
        >>> import kernellib as kl
        >>> from sesmax_experiment.problem import PointObservations
        >>> seen = PointObservations(
        ...     values=jnp.array([0.2]),
        ...     std=0.0,
        ...     coords=jnp.zeros((1, 2)),
        ...     times=jnp.array([3.0]),
        ...     valid=jnp.array([True]),
        ...     observable="ssh",
        ... )
        >>> scales = jnp.array([7.0, 100.0, 100.0])
        >>> kernel = kl.RBF(
        ...     lengthscale=scales / jnp.sqrt(2.0)
        ... )  # exp(−∑ (lag/scale)²)
        >>> places = jnp.array([[0.0, 0.0], [0.0, 100.0]])
        >>> maps, variance = optimal_interpolation(
        ...     seen, kernel, places, [3.0, 20.0], reach=7.0, return_variance=True
        ... )
        >>> print(maps.round(3))  # e⁻¹ of the value one length away
        [[0.2   0.074]
         [0.    0.   ]]
        >>> print(variance.round(3))  # 1 − e⁻² there
        [[0.    0.865]
         [1.    1.   ]]
    """
    days = np.asarray(times)
    if group < 1:
        raise ValueError(f"optimal_interpolation: group must be positive, not {group}")
    if np.any(np.diff(days) <= 0.0):
        raise ValueError("optimal_interpolation: the times must increase")
    points, values, variance, kept, with_slopes = _joined(observations, slopes, values)
    target = kernel if target_kernel is None else target_kernel
    stationary = kernel.is_stationary and target.is_stationary
    axes, gaussians = None, None
    if isinstance(places, RectilinearGrid):
        axes = tuple(jnp.asarray(axis.values, points.dtype) for axis in places.axes)
        places = grid_data(list(axes))
    targets = jnp.asarray(places, points.dtype)
    clock = np.asarray(days, points.dtype)
    if targets.shape[1] + 1 != points.shape[1] - with_slopes:
        raise ValueError(
            f"optimal_interpolation: the places have {targets.shape[1]} coordinates, "
            f"and the points {points.shape[1] - with_slopes - 1}"
        )
    if axes is not None and not with_slopes:
        gaussians = _gaussians(target, axes)
    if with_slopes:
        kernel, target = kl.DerivativeIndexed(kernel), kl.DerivativeIndexed(target)
        targets = kl.derivative_inputs(targets, dims=())

    seen, valid = np.asarray(points[:, 0]), np.asarray(kept)
    sets = [days[start : start + group] for start in range(0, len(days), group)]
    near = [
        np.flatnonzero(
            valid & (np.abs(np.subtract.outer(seen, each)).min(axis=1) < reach)
        )
        for each in sets
    ]
    # every solve has the size of the largest, so it compiles once
    padded, held = padded_rows(near)
    if stationary and valid.any():
        # near the origin, where products of coordinates keep the digits of a lag
        centre = np.asarray(points)[valid].mean(axis=0)
        if with_slopes:
            # the last column is no coordinate
            centre[-1] = 0.0
        points, targets, clock = (
            points - centre,
            targets - centre[1:],
            clock - centre[0],
        )
        if axes is not None:
            axes = tuple(
                axis - middle for axis, middle in zip(axes, centre[1:], strict=False)
            )
    shape = (len(days), len(targets))
    maps = np.zeros((*values.shape[:-1], *shape), dtype=points.dtype)
    spread = np.zeros(shape, dtype=points.dtype)
    row = 0
    for each, rows, some in zip(sets, padded, held, strict=True):
        sources, solution = points[rows], None
        if some.any():
            solution = solved(
                kernel,
                sources,
                values[..., rows],
                variance[rows],
                jnp.asarray(some),
                "optimal_interpolation",
                keep_factor=return_variance,
            )
        for offset, time in enumerate(clock[row : row + len(each)]):
            if solution is not None and gaussians is not None:
                on_grid = _read_grid(gaussians, axes, time, sources, solution.alpha)
                maps[..., row + offset, :] = einx.id("... y x -> ... (y x)", on_grid)
            elif solution is not None:
                read = _read(target, targets, time, sources, solution)
                maps[..., row + offset, :] = read
            if return_variance:
                spread[row + offset] = _spread(
                    target, targets, time, sources, solution, jnp.asarray(some)
                )
        row += len(each)
    return (maps, spread) if return_variance else maps


def geostrophic_slopes(
    f0: float, *, gravity: float = 9.81, length: float = 1.0
) -> dict[str, tuple[int, float]]:
    """The slopes of the sea level that are the currents ``"u"`` and ``"v"``.

        u = −(g/f₀) ∂x/∂y,   v = (g/f₀) ∂x/∂x_east

    Args:
        f0: f₀, the Coriolis parameter (1/s).
        gravity: g (m/s²).
        length: The metres in one unit of the places, 1000 for kilometres.

    Returns:
        For `optimal_interpolation`, the axis and the factor of each current, on places
        (y, x) and with the sea level in metres.

    Examples:
        >>> geostrophic_slopes(1e-4, gravity=10.0, length=1000.0)
        {'u': (0, -100.0), 'v': (1, 100.0)}
    """
    factor = gravity / (f0 * length)
    return {"u": (0, -factor), "v": (1, factor)}


def _joined(
    observations: PointObservations | Sequence[PointObservations],
    slopes: Mapping[str, tuple[int, float]] | None,
    series: Float[ArrayLike, "series point"] | None = None,
) -> tuple[
    Float[Array, "point coord"],
    Float[Array, "*series point"],
    Float[Array, " point"],
    Bool[Array, " point"],
    bool,
]:
    """The points (t, *place), values, variances and which count, of all the sets.

    The last value says whether there is a slope among them. The points then have the
    column of `kernellib.derivative_inputs`, the coordinate that a row is the derivative
    along, or −1. A value c ∂x/∂s is divided by c, and its error too. ``series`` stands
    in for the values, one row per series.
    """
    if isinstance(observations, PointObservations):
        observations = [observations]
    observed = [each.values for each in observations]
    if series is not None:
        ends = np.cumsum([len(each) for each in observed])
        many = jnp.asarray(series, jnp.result_type(*observed))
        if many.ndim != 2 or len(many) == 0 or many.shape[1] != ends[-1]:
            raise ValueError(
                f"optimal_interpolation: values has the shape {many.shape}, and needs "
                f"a row per series and a column for each of the {ends[-1]} points"
            )
        observed = jnp.split(many, ends[:-1], axis=1)
    named = {} if slopes is None else slopes
    sets, fields, with_slopes = [], [], False
    for each, seen in zip(observations, observed, strict=True):
        is_slope = isinstance(each.observable, str) and each.observable in named
        axis, factor = named[each.observable] if is_slope else (0, 1.0)
        if not is_slope and each.observable not in fields:
            fields.append(each.observable)
        # a row that does not count may hold anything, and still pads a solve
        valid = each.valid
        rows = jnp.concatenate([each.times[:, None], each.coords], axis=1)
        rows = jnp.where(valid[:, None], rows, 0.0)
        along = (1 + axis,) if is_slope else ()
        rows = kl.derivative_inputs(rows, dims=along, values=not is_slope)
        std = jnp.broadcast_to(each.std, each.values.shape) / factor
        sets.append((rows, seen / factor, std**2, valid))
        with_slopes = with_slopes or is_slope
    if len(fields) > 1:
        raise ValueError(
            f"optimal_interpolation: the sets observe {fields}; one solve maps one "
            "field, and `slopes` names those that are slopes of it"
        )
    # the values may have a row per series, so the points are their last axis
    each_points, each_values, *others = zip(*sets, strict=True)
    points, values = jnp.concatenate(each_points), jnp.concatenate(each_values, axis=-1)
    variance, valid = (jnp.concatenate(parts) for parts in others)
    if not with_slopes:
        points = points[:, :-1]
    return points, values, variance, valid, with_slopes


def padded_rows(
    rows: Sequence[Int[np.ndarray, " _"]],
) -> tuple[Int[np.ndarray, "set row"], Bool[np.ndarray, "set row"]]:
    """Sets of row numbers as one array, padded with the row 0, and which are held."""
    size = max((1, *(len(each) for each in rows)))
    held = np.arange(size) < np.array([len(each) for each in rows], dtype=int)[:, None]
    index = np.zeros(held.shape, dtype=int)
    if held.any():
        index[held] = np.concatenate(rows)
    return index, held


def observed_covariance(
    gram: Float[Array, "point point"],
    variance: Float[Array, " point"],
    held: Bool[Array, " point"],
) -> lx.AbstractLinearOperator:
    """k(S, S) + Σ_ε at the points held, and the identity on the rows that only pad."""
    noisy = lx.MatrixLinearOperator(
        gram + jnp.diag(variance), lx.positive_semidefinite_tag
    )
    return masked_obs_covariance(noisy, held)


@eqx.filter_jit
def solved(
    kernel: kl.AbstractKernel,
    sources: Float[Array, "source coord"],
    values: Float[Array, "*series source"],
    variance: Float[Array, " source"],
    held: Bool[Array, " source"],
    name: str,
    *,
    keep_factor: bool = False,
) -> PredictionCache:
    """The solution of (K + σ_ε² I) c = y for ``name``, zero on the rows that pad.

    With a row of values per series, a column of c per series.
    """
    covariance = observed_covariance(kernel.gram(sources), variance, held)
    seen = jnp.where(held, values, 0.0)
    if seen.ndim == 1:
        cache = build_prediction_cache(covariance, seen)
    else:
        # the covariance does not depend on y, so one factor serves every series
        cache = eqx.filter_vmap(
            lambda one: build_prediction_cache(covariance, one),
            out_axes=PredictionCache(alpha=1, operator=None, factor=None),
        )(seen)
    # without the N × N matrix, and its factor, which the mean does not need
    return PredictionCache(
        alpha=finite(cache.alpha, name),
        factor=cache.factor if keep_factor else None,
    )


def finite(solution: Array, name: str) -> Array:
    """The solution, or an error if the covariance had no Cholesky factor."""
    return eqx.error_if(
        solution,
        ~jnp.all(jnp.isfinite(solution)),
        f"{name}: the solve failed. The covariance of the points is singular at this "
        "precision, or a value is not finite; larger errors or double precision help.",
    )


@eqx.filter_jit
def _read(
    kernel: kl.AbstractKernel,
    places: Float[Array, "target space"],
    time: ScalarLike,
    sources: Float[Array, "source coord"],
    solved: PredictionCache,
) -> Float[Array, "*series target"]:
    """x̂ = K_*S c at one time."""
    read = predict_mean(solved, kernel(_at(time, places), sources))
    return read if read.ndim == 1 else einx.id("target series -> series target", read)


def _gaussians(
    kernel: kl.AbstractKernel, axes: Sequence[Float[Array, " _"]]
) -> tuple[Float[Array, "scale coord"], Float[Array, " scale"]] | None:
    """The lengths and variances of a sum of Gaussians, for a map on two axes.

    ``None`` if the kernel is another one, or the grid has not two axes.
    """
    parts = kernel.kernels if isinstance(kernel, kl.Sum) else (kernel,)
    if len(axes) != 2 or not all(type(part) is kl.RBF for part in parts):
        return None
    lengths = [jnp.broadcast_to(part.lengthscale, (3,)) for part in parts]
    return jnp.stack(lengths), jnp.stack([part.variance for part in parts])


@eqx.filter_jit
def _read_grid(
    gaussians: tuple[Float[Array, "scale coord"], Float[Array, " scale"]],
    axes: tuple[Float[Array, " y"], Float[Array, " x"]],
    time: ScalarLike,
    sources: Float[Array, "source coord"],
    solution: Float[Array, " source *columns"],
) -> Float[Array, "*columns y x"]:
    """x̂ on the nodes of a grid at one time, under a sum of Gaussians."""
    if solution.ndim == 2:
        return jax.vmap(
            lambda one: _read_grid(gaussians, axes, time, sources, one), in_axes=1
        )(solution)

    def of_one(lengths: Float[Array, " coord"], variance: Array) -> Float[Array, "y x"]:
        # k_t(t, t_n), k_y(y_i, y_n) and k_x(x_j, x_n)
        in_time, *in_place = (
            jnp.exp(
                -0.5
                * jnp.square(
                    einx.subtract("node, source -> node source", nodes, seen) / length
                )
            )
            for nodes, seen, length in zip(
                (jnp.atleast_1d(time), *axes), sources.T, lengths, strict=True
            )
        )
        # σ² k_t(t, t_n) c_n
        weights = variance * in_time[0] * solution
        north = einx.multiply("y source, source -> y source", in_place[0], weights)
        return einx.dot("y source, x source -> y x", north, in_place[1])

    parts = [of_one(*each) for each in zip(*gaussians, strict=True)]
    return jnp.sum(jnp.stack(parts), axis=0)


@eqx.filter_jit
def _spread(
    kernel: kl.AbstractKernel,
    places: Float[Array, "target space"],
    time: ScalarLike,
    sources: Float[Array, "source coord"],
    solved: PredictionCache | None,
    held: Bool[Array, " source"],
) -> Float[Array, " target"]:
    """The variance of x at one time, that of the prior without a solution."""
    targets = _at(time, places)
    prior = kernel.diag(targets)
    if solved is None:
        return prior
    # a row that pads has seen nothing
    cross = jnp.where(held, kernel(targets, sources), 0.0)
    # which rounds to below zero at a point without an error
    return jnp.maximum(predict_variance(solved, cross, prior), 0.0)


def _at(
    time: ScalarLike, places: Float[Array, "target space"]
) -> Float[Array, "target coord"]:
    """The points (t, *place) of one time."""
    when = jnp.full((len(places), 1), time, places.dtype)
    return jnp.concatenate([when, places], axis=1)


# --- windows ---


def blend_windows(
    times: Sequence[Float[ArrayLike, " time"]],
    maps: Sequence[Float[ArrayLike, "time ..."]],
) -> tuple[Float[np.ndarray, " all"], Float[np.ndarray, "all ..."]]:
    """One series from windows that overlap, each fading into the next.

    Over the overlap of two windows the weight of the first falls in a straight line
    from one to zero, and that of the second rises by as much. Outside the overlaps a
    window has the weight one.

    Args:
        times: The times of each window, increasing, in the order of the windows. Two
            windows hold the same times where they overlap.
        maps: The maps of each window, one per time.

    Returns:
        The times of all the windows, each once, and the maps at them.

    Raises:
        ValueError: If the windows are not in order, three of them overlap, or two that
            overlap do not hold the same times there.

    Examples:
        >>> import numpy as np
        >>> first, second = (
        ...     np.array([0.0, 1.0, 2.0, 3.0]),
        ...     np.array([1.0, 2.0, 3.0, 4.0]),
        ... )
        >>> days, blended = blend_windows(
        ...     [first, second], [0 * first, 1 + 0 * second]
        ... )
        >>> days.tolist(), blended.tolist()
        ([0.0, 1.0, 2.0, 3.0, 4.0], [0.0, 0.0, 0.5, 1.0, 1.0])
    """
    series = [np.asarray(each) for each in times]
    fields = [np.asarray(each) for each in maps]
    starts = np.array([each[0] for each in series])
    ends = np.array([each[-1] for each in series])
    if np.any(np.diff(starts) <= 0.0) or np.any(np.diff(ends) <= 0.0):
        raise ValueError("blend_windows: the windows must be in order")
    if np.any(starts[2:] < ends[:-2]):
        raise ValueError("blend_windows: three windows overlap")
    for index, (first, second) in enumerate(pairwise(series)):
        shared = (first[first >= starts[index + 1]], second[second <= ends[index]])
        if not np.array_equal(*shared):
            raise ValueError(
                f"blend_windows: the windows {index} and {index + 1} hold different "
                "times where they overlap"
            )
    every = np.unique(np.concatenate(series))
    precision = np.result_type(np.float32, *fields)
    total = np.zeros((len(every), *fields[0].shape[1:]), dtype=precision)
    weight = np.zeros(len(every))
    for index, (when, field) in enumerate(zip(series, fields, strict=True)):
        share = np.ones(len(when))
        if index > 0 and ends[index - 1] > starts[index]:
            length = ends[index - 1] - starts[index]
            share = np.minimum(share, (when - starts[index]) / length)
        if index + 1 < len(series) and ends[index] > starts[index + 1]:
            length = ends[index] - starts[index + 1]
            share = np.minimum(share, (ends[index] - when) / length)
        rows = np.searchsorted(every, when)
        np.add.at(total, rows, share.reshape(-1, *[1] * (field.ndim - 1)) * field)
        np.add.at(weight, rows, share)
    return every, total / weight.reshape(-1, *[1] * (total.ndim - 1))


# --- back-and-forth nudging ---


class GriddedPulls(eqx.Module):
    """What the tracks ask of the map at each step of a window.

    Attributes:
        weight: ∑ₚ Kₚ(t), the sum of the gains of the passes that pull a node, zero
            where none does. A pull is stable below two.
        target: ∑ₚ Kₚ(t) yₚ, each value under its gain, so that the pull on a map x is
            ``target − weight · x``.
    """

    weight: Float[Array, "time y x"]
    target: Float[Array, "time y x"]


def gridded_pulls(
    observations: PointObservations,
    axes: tuple[Float[ArrayLike, " y"], Float[ArrayLike, " x"]],
    times: Float[ArrayLike, " time"],
    *,
    gain: float,
    fade: float,
    taper: Callable[[Float[np.ndarray, "*r"]], Any] = raised_cosine,
) -> GriddedPulls:
    """The pulls of the points on the nodes of a grid, before and after each pass.

    A point goes to the nearest node and the nearest step. The mean yₚ of the points
    on a node at one step p pulls that node at every step t, with the gain

        Kₚ(t) = K c(|t − tₚ| / τ).

    Where the gains of the passes on a node add up to more than one, they are scaled to
    add up to one. The pull then moves the map to the mean of the passes; a larger sum
    would overshoot it, and grow without bound from two on.

    Args:
        observations: The points, whose ``coords`` are (y, x). The rows that are not
            ``valid``, or that lie more than half a cell off the grid, are left out.
        axes: The evenly spaced y and x of the nodes.
        times: The evenly spaced times of the steps.
        gain: K, the share of the misfit that one pass takes away in one step.
        fade: τ, how long before and after a pass the pull lasts.
        taper: c(r), one at zero and zero from r = 1. The default is cos²(π r / 2).

    Returns:
        The pulls at every step.

    Examples:
        >>> import jax.numpy as jnp
        >>> from sesmax_experiment.problem import PointObservations
        >>> seen = PointObservations(
        ...     values=jnp.array([0.2, 0.4]),
        ...     std=0.01,
        ...     coords=jnp.array([[0.1, 1.0], [-0.1, 0.9]]),
        ...     times=jnp.array([1.0, 1.0]),
        ...     valid=jnp.array([True, True]),
        ...     observable="ssh",
        ... )
        >>> pulls = gridded_pulls(
        ...     seen, ([0.0, 1.0], [0.0, 1.0]), [0.0, 1.0, 2.0], gain=0.5, fade=2.0
        ... )
        >>> pulls.weight[:, 0, 1].round(3).tolist()
        [0.25, 0.5, 0.25]
        >>> round(float(pulls.target[1, 0, 1] / pulls.weight[1, 0, 1]), 3)
        0.3
    """
    steps = np.asarray(times)
    points = jnp.concatenate([observations.times[:, None], observations.coords], axis=1)
    grid = RectilinearGrid(tuple(Axis(jnp.asarray(each)) for each in (steps, *axes)))
    # yₚ on each node at each step, and whether there is one
    plan = Binning("mean").plan(Points(points, valid=observations.valid), grid)
    held = (plan.counts > 0).reshape(plan.target_shape)
    mean = jnp.where(held, plan(observations.values).reshape(plan.target_shape), 0.0)
    # Kₚ(t) = K c(|t − tₚ| / τ), one row per t
    apart = np.abs(np.subtract.outer(steps, steps)) / fade
    gains = jnp.asarray(gain * taper(apart), mean.dtype)
    over_passes = "time pass, pass y x -> time y x"
    weight = einx.dot(over_passes, gains, held.astype(mean.dtype))
    target = einx.dot(over_passes, gains, mean)
    # ∑ₚ Kₚ ≤ 1
    excess = jnp.maximum(weight, 1.0)
    return GriddedPulls(weight=weight / excess, target=target / excess)


class Reversible(Protocol):
    """A model that runs both ways, such as `SeaLevelQG`."""

    def step(
        self,
        state: PyTree,
        dt: ScalarLike,
        *,
        t0: ScalarLike = 0.0,
        adjoint: Any = None,
    ) -> PyTree:
        """The state at ``t0 + dt``, from that at ``t0``."""
        ...

    def step_back(
        self, state: PyTree, dt: ScalarLike, *, t0: ScalarLike = 0.0
    ) -> PyTree:
        """The state at ``t0 − dt``, from that at ``t0``."""
        ...


class Nudgeable(Reversible, Protocol):
    """A model that runs both ways and takes a pull, such as `SeaLevelQG`."""

    def nudged(self, state: PyTree, *pull: Any) -> PyTree:
        """The state after the pull of one step.

        ``pull`` is what the pulls hold at the step, in the order of their fields:
        ``weight`` and ``target`` for `GriddedPulls`, where the pull on the map x is
        ``target − weight · x``.
        """
        ...


@eqx.filter_jit
def back_and_forth(
    model: Nudgeable,
    start: PyTree,
    pulls: PyTree,
    *,
    dt: float,
    t0: float = 0.0,
    sweeps: int = 2,
    both_ways: bool = False,
    return_increments: bool = False,
) -> PyTree:
    """Run a window forth and back under a pull to the tracks, and return the maps.

    The back-and-forth nudging of Auroux and Blum: a forward run pulled to the
    observations, a backward run from its end to the start under the same pull, and so
    on, ending on a forward run. It needs no gradient, and the backward run needs a
    model whose ``step_back`` is stable. A step runs the model and then pulls the
    state it arrives at, in both directions.

    pipekit-cycle's ``BFNCycle`` is the version for a state and a pull that do not
    depend on the time; it returns the last state alone.

    Args:
        model: The model, `Nudgeable`.
        start: The first guess of the state at ``t0``.
        pulls: The pulls at the steps t₀, t₀ + Δt, …, K + 1 of them: `gridded_pulls`, or
            `pass_pulls` where the model is a `CovariancePull`. Any tree of arrays with
            the steps on their leading axes will do that ``model.nudged`` takes.
        dt: Δt, the length of a step.
        t0: The start of the window.
        sweeps: How many forward runs.
        both_ways: Whether to run back once more from the end, and return the mean of
            the last run forth and that run back, ½ (x_forth + x_back). The run forth
            knows the passes before a time better, and the run back those after it.
        return_increments: Whether to return the pulls of the last forward run too.

    Returns:
        The K + 1 states of the last forward run, on a new leading axis. The first is
        where the last backward run ended. With ``both_ways`` they are the mean of the
        two runs. With ``return_increments``, a pair: those
        states, and what the pull of the forward run added after each step, whose
        `mean_correction` shows what the model leaves out.

    Raises:
        ValueError: If ``sweeps`` is not positive.

    References:
        Auroux, D. and Blum, J. (2008). A nudging-based data assimilation method: the
        Back and Forth Nudging (BFN) algorithm. Nonlinear Processes in Geophysics, 15.
    """
    if sweeps < 1:
        raise ValueError(f"back_and_forth: sweeps must be positive, not {sweeps}")
    fields = jax.tree.leaves(pulls)
    steps = jnp.arange(1, len(fields[0]))

    def pulled(state: PyTree, step: Any) -> PyTree:
        return model.nudged(state, *(field[step] for field in fields))

    def forth(state: PyTree, step: Any) -> tuple[PyTree, PyTree]:
        moved = model.step(state, dt, t0=t0 + (step - 1) * dt)
        state = pulled(moved, step)
        return state, (state, jax.tree.map(jnp.subtract, state, moved))

    def back(state: PyTree, step: Any) -> tuple[PyTree, PyTree]:
        moved = model.step_back(state, dt, t0=t0 + step * dt)
        state = pulled(moved, step - 1)
        return state, state

    for sweep in range(sweeps):
        end, (path, increments) = jax.lax.scan(forth, start, steps)
        if sweep + 1 < sweeps:
            start, _ = jax.lax.scan(back, end, steps, reverse=True)
    path = jax.tree.map(
        lambda first, rest: jnp.concatenate([first[None], rest]), start, path
    )
    if both_ways:
        # the step k arrives at k − 1, so reverse keeps the order of time
        _, returned = jax.lax.scan(back, end, steps, reverse=True)
        path = jax.tree.map(
            lambda one, other, last: 0.5 * (one + jnp.concatenate([other, last[None]])),
            path,
            returned,
            end,
        )
    return (path, increments) if return_increments else path


# --- dynamic interpolation ---


def unresolved_covariance(
    kernel: kl.AbstractKernel, reference: float, fade: float
) -> kl.Modulated:
    """The covariance of what a model leaves out as it runs away from one time.

    The model is trusted at the reference time t_r and less and less away from it,

        k_nr(s, s′) = √(v(t) v(t′)) k(s, s′),   v(t) = 1 − exp(−2 (t − t_r)²/τ²),

    where v is what is left of the variance when `dynamic_interpolation` fades the
    model by exp(−(t − t_r)²/τ²). A kernel with an amplitude √v is a covariance for
    every τ and every k.

    Args:
        kernel: k, the covariance of the whole field, on points (t, *place).
        reference: t_r.
        fade: τ.

    Returns:
        k_nr, on the same points.

    Examples:
        >>> import jax.numpy as jnp
        >>> import kernellib as kl
        >>> in_time = kl.RBF(lengthscale=15.0).select((0,))
        >>> left_out = unresolved_covariance(in_time, 0.0, 14.0)
        >>> print(left_out.diag(jnp.array([[0.0, 0.0], [40.0, 0.0]])).round(3))
        [0. 1.]
    """

    def share(point: Float[Array, " coord"]) -> Float[Array, ""]:
        # √v
        variance = -jnp.expm1(-2.0 * ((point[0] - reference) / fade) ** 2)
        # zero at t_r, where the root has no derivative
        away = variance > 0.0
        return jnp.where(away, jnp.sqrt(jnp.where(away, variance, 1.0)), 0.0)

    return kl.Modulated(kernel, amplitude=share)


def drift_covariance(
    kernel: kl.AbstractKernel, reference: float, before: float, after: float
) -> kl.Modulated:
    """The covariance of a model error that grows in a straight line from one time.

    A model that starts from the true map at the reference time t_r drifts away from
    the truth in both directions, with opposite signs. With τ = t − t_r,

        k_nr(s, s′) = a(τ) a(τ′) k(s, s′),   a(τ) = g₋ τ for τ < 0 and g₊ τ for τ > 0,

    so the errors on the two sides of t_r are anticorrelated, which
    `unresolved_covariance`, whose amplitude has one sign, cannot say. It is a
    covariance for every g₋, g₊ and k. The error has no bound, so it suits the few
    weeks around t_r that a fit covers.

    Args:
        kernel: k, on points (t, *place). With a variance of one, g is the growth of the
            standard deviation of the error per unit of time.
        reference: t_r.
        before: g₋, the rate before t_r, in the units of the field per unit of time.
        after: g₊, the rate after it.

    Returns:
        k_nr, on the same points.

    Examples:
        >>> import jax.numpy as jnp
        >>> import kernellib as kl
        >>> in_time = kl.RBF(lengthscale=30.0).select((0,))
        >>> drift = drift_covariance(in_time, 0.0, before=0.2, after=0.1)
        >>> points = jnp.array([[-5.0, 0.0], [5.0, 0.0]])
        >>> k = drift(points, points)
        >>> jnp.diag(k).round(3).tolist(), bool(k[0, 1] < 0.0)
        ([1.0, 0.25], True)
    """

    def amplitude(point: Float[Array, " coord"]) -> Float[Array, ""]:
        since = point[0] - reference
        return jnp.where(since < 0.0, before, after) * since

    return kl.Modulated(kernel, amplitude=amplitude)


@eqx.filter_jit
def dynamic_interpolation(
    model: Reversible,
    background: PyTree,
    modes: Float[ArrayLike, "node mode"],
    std: Float[ArrayLike, " mode"],
    read: Callable[[PyTree], Float[Array, " obs"]],
    values: Float[ArrayLike, " obs"],
    error: Float[ArrayLike, "obs obs"],
    *,
    reference: int,
    dt: float,
    fade: float,
    t0: float = 0.0,
    iterations: int = 3,
    first_guess: Float[ArrayLike, " mode"] | None = None,
    return_variance: bool = False,
) -> PyTree:
    """Fit the map at one time that a model, run both ways, carries to the points.

    The dynamic interpolation of Ubelmann et al., DYMOST. The state at the reference
    time t_r is the background plus modes, and it fades to the background away from
    t_r, because the model is right for a while only:

        x_t = x_b,t + exp(−(t − t_r)²/τ²) (M_t(x_b,r + Φ w) − x_b,t),  w ~ N(0, σ²).

    M_t is the model run from t_r to t. With h(w) the values of x at the points and J
    its Jacobian at the last w_g, each iteration is an optimal interpolation of the
    amplitudes,

        w = Σ_w Jᵀ (J Σ_w Jᵀ + Σ_e)⁻¹ (y − h(w_g) + J w_g),

    a Gauss-Newton step in the space of the N observations. It takes one run of the
    linearised model per mode, and starts at w = 0 or at ``first_guess``. The first
    guess is where the model is linearised, not a prior mean, so it does not move the
    solution: a good one saves iterations.

    One fit covers the points that the map at t_r can reach. For a larger region take
    the points and the modes around several centres, and `blend_places` their maps.

    Args:
        model: The model, `Reversible`.
        background: x_b at the times t₀, t₀ + Δt, …: K + 1 states on a leading axis.
        modes: Φ, one column per mode, on the values of a state in the order of
            ``jax.flatten_util.ravel_pytree``: the ``Phi`` of a
            `sesmax_param.SpatialBasis`.
        std: σ, the prior standard deviation of each amplitude.
        read: The values at the N points of K + 1 states on a leading axis.
        values: y.
        error: Σ_e, the covariance of y − h(w): the error of the observations plus
            `unresolved_covariance` or `drift_covariance` at the points.
        reference: The index of t_r among the K + 1 times.
        dt: Δt, the length of a step.
        fade: τ, in the unit of ``dt``.
        t0: The first time.
        iterations: How many solves.
        first_guess: The amplitudes w_g of the first iteration, such as the fit of a
            map by optimal interpolation to the modes; ``None`` is zero.
        return_variance: Whether to return the variance of the map at t_r too, the
            diagonal of Φ Σ_w|y Φᵀ with

                Σ_w|y = Σ_w − Σ_w Jᵀ (J Σ_w Jᵀ + Σ_e)⁻¹ J Σ_w

            and the J of the last iteration. It holds only as far as σ and Σ_e do, and
            says nothing of what the modes leave out.

    Returns:
        The K + 1 states x_t; the one at ``reference`` is the map to keep. With
        ``return_variance``, those states and the variances of the state at t_r.

    Raises:
        ValueError: If ``iterations`` is not positive, ``reference`` is not one of
            the times, or ``first_guess`` does not have one amplitude per mode.
        EquinoxRuntimeError: If a solve fails, as with more points than modes and no
            error.

    References:
        Ubelmann, C., Cornuelle, B. and Fu, L.-L. (2016). Dynamic mapping of along-track
        ocean altimetry: method and performance from observing system simulation
        experiments. Journal of Atmospheric and Oceanic Technology, 33(8).
    """
    if iterations < 1:
        raise ValueError(
            f"dynamic_interpolation: iterations must be positive, not {iterations}"
        )
    count = len(jax.tree.leaves(background)[0])
    if not 0 <= reference < count:
        raise ValueError(
            f"dynamic_interpolation: the reference {reference} is not one of the "
            f"{count} times"
        )
    centre, unravel = ravel_pytree(jax.tree.map(lambda x: x[reference], background))
    modes, std = jnp.asarray(modes, centre.dtype), jnp.asarray(std, centre.dtype)
    guess = jnp.zeros_like(std) if first_guess is None else jnp.asarray(first_guess)
    if guess.shape != std.shape:
        raise ValueError(
            f"dynamic_interpolation: the first guess has the shape {guess.shape}, and "
            f"there are {len(std)} modes"
        )
    observed = jnp.asarray(values)
    # the solve takes the finer precision of the points and the state
    noise = jnp.asarray(error)
    noise = noise.astype(jnp.result_type(noise, observed, centre))
    lags = dt * (jnp.arange(count) - reference) / fade
    trust = jnp.exp(-(lags**2))

    # not sesmax_core's rollout, whose clock turns a state in single precision into
    # double where the points are in double
    def later(state: PyTree, step: Any) -> tuple[PyTree, PyTree]:
        moved = model.step(state, dt, t0=t0 + step * dt)
        return moved, moved

    def earlier(state: PyTree, step: Any) -> tuple[PyTree, PyTree]:
        moved = model.step_back(state, dt, t0=t0 + step * dt)
        return moved, moved

    def states(amplitudes: Float[Array, " mode"]) -> PyTree:
        """x_t at every time."""
        start = unravel(centre + einx.dot("node mode, mode -> node", modes, amplitudes))
        _, after = jax.lax.scan(later, start, jnp.arange(reference, count - 1))
        # the step k arrives at k − 1, so reverse keeps the order of time
        steps = jnp.arange(1, reference + 1)
        _, before = jax.lax.scan(earlier, start, steps, reverse=True)

        def faded(mean: Array, first: Array, middle: Array, last: Array) -> Array:
            path = jnp.concatenate([first, middle[None], last])
            weight = trust.reshape(-1, *[1] * middle.ndim)
            return mean + weight * (path - mean)

        return jax.tree.map(faded, background, before, start, after)

    def predict(amplitudes: Float[Array, " mode"]) -> Float[Array, " obs"]:
        return read(states(amplitudes))

    def linearised(guess: Float[Array, " mode"]) -> tuple[Array, Array]:
        """J, and y − h(w_g) + J w_g, in the precision of the solve."""
        predicted, push = jax.linearize(predict, guess)
        # J, a few modes at a time, since each holds the K + 1 states. argminax's
        # incremental_dual_solve is the same step without J: a pair of products for
        # each of the N points, which are many more than the modes
        columns = jax.lax.map(push, jnp.eye(len(std), dtype=std.dtype), batch_size=16)
        seen = observed - predicted + push(guess)
        return columns.T.astype(noise.dtype), seen.astype(noise.dtype)

    spread = std.astype(noise.dtype) ** 2

    def solved(guess: Float[Array, " mode"], _: Any) -> tuple[Array, None]:
        jacobian, seen = linearised(guess)
        fitted = linear_gaussian_update(
            jnp.zeros(std.shape, noise.dtype),
            lx.DiagonalLinearOperator(spread),
            lx.MatrixLinearOperator(jacobian),
            lx.MatrixLinearOperator(noise, lx.positive_semidefinite_tag),
            seen,
        )
        mean = finite(fitted.mean, "dynamic_interpolation")
        return mean.astype(guess.dtype), None

    guess = guess.astype(std.dtype)
    if not return_variance:
        fitted, _ = jax.lax.scan(solved, guess, length=iterations)
        return states(fitted)
    # the last iteration keeps the factor of J Σ_w Jᵀ + Σ_e
    guess, _ = jax.lax.scan(solved, guess, length=iterations - 1)
    jacobian, seen = linearised(guess)
    weighted = einx.multiply("obs mode, mode -> obs mode", jacobian, spread)
    covariance = einx.dot("obs mode, other mode -> obs other", weighted, jacobian)
    cache = build_prediction_cache(
        lx.MatrixLinearOperator(covariance + noise, lx.positive_semidefinite_tag), seen
    )
    fitted = finite(predict_mean(cache, weighted.T), "dynamic_interpolation")
    fine = modes.astype(noise.dtype)
    cross = einx.dot("node mode, obs mode -> node obs", fine, weighted)
    prior = einx.dot("node mode, mode -> node", fine**2, spread)
    variance = jnp.maximum(predict_variance(cache, cross, prior), 0.0)
    return states(fitted.astype(guess.dtype)), unravel(variance.astype(centre.dtype))


def blend_places(
    centers: Float[ArrayLike, "center dim"],
    maps: Float[ArrayLike, "center place"],
    places: Float[ArrayLike, "place dim"],
    radius: float,
) -> Float[np.ndarray, " place"]:
    """One map from local ones, each fading out with the distance from its centre.

    The weight of a centre c at a place x is cos²(π r/2) at r = |x − c|/R < 1 and zero
    beyond, divided by the sum over the centres.

    Args:
        centers: The centres, in the units and the axis order of ``places``.
        maps: The map of each centre on all the places. What it holds beyond the
            radius is not used, but has to be finite.
        places: The points of the map.
        radius: R.

    Returns:
        The map.

    Raises:
        ValueError: If a place is within the radius of no centre.

    Examples:
        >>> import numpy as np
        >>> centers, places = (
        ...     np.array([[0.0], [2.0]]),
        ...     np.array([[0.0], [1.0], [2.0]]),
        ... )
        >>> maps = np.array([[1.0, 1.0, 1.0], [3.0, 3.0, 3.0]])
        >>> print(blend_places(centers, maps, places, 2.0).round(6))
        [1. 2. 3.]
    """
    apart = pairwise_distance(Points(jnp.asarray(centers)), Points(jnp.asarray(places)))
    weights = np.asarray(raised_cosine(apart / radius))
    total = weights.sum(axis=0)
    if not np.all(total > 0.0):
        raise ValueError(
            f"blend_places: {np.sum(total <= 0.0)} places are farther than {radius} "
            "from every centre"
        )
    return np.sum(weights * np.asarray(maps), axis=0) / total
