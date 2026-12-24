"""Maps of a field from points scattered in space and time, without a gradient.

Two ways to map the tracks of altimeters: optimal interpolation in moving windows,
whose covariance may be a Gaussian or the wave packets of MIOST, and back-and-forth
nudging, which runs a model over a window both ways and pulls it to the tracks.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from itertools import pairwise
from typing import Any, Protocol

import einx
import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
from functax.basis.local import raised_cosine
from functax.geometry import Axis, Points, RectilinearGrid
from functax.interp import Binning
from jaxtyping import Array, ArrayLike, Bool, Float, PyTree, ScalarLike

from sesmax_experiment._src.problem.observations import PointObservations


__all__ = [
    "GriddedPulls",
    "Nudgeable",
    "back_and_forth",
    "blend_windows",
    "gridded_pulls",
    "optimal_interpolation",
]

#: k(S, S′), the covariance of the field between points s = (t, *place).
type Covariance = Callable[
    [Float[Array, "target coord"], Float[Array, "source coord"]],
    Float[Array, "target source"],
]


# --- optimal interpolation ---


def optimal_interpolation(
    observations: PointObservations,
    covariance: Covariance,
    places: Float[ArrayLike, "target space"],
    times: Float[ArrayLike, " time"],
    *,
    reach: float,
    group: int = 1,
) -> Float[np.ndarray, "time target"]:
    """Maps of a field of mean zero from the points near each time.

    With the N points S within ``reach`` of the times of a map, their values y and the
    covariance k of the field,

        x̂(s_*) = k(s_*, S) (k(S, S) + σ_ε² I)⁻¹ y,

    the mean of a Gaussian process, solved exactly by Cholesky. Subtract a mean field
    from the observations first if there is one. A map with no point near it is zero.

    The matrix is N × N, so ``reach`` sets the memory: 8000 points take 0.5 GB in
    double precision, which this solve needs when σ_ε is small beside the field.

    Args:
        observations: The points. Their ``observable`` is what is mapped, and the rows
            that are not ``valid`` are left out.
        covariance: k(targets, sources), on points (t, *place) in the units of the
            observations: a closed form, a kernel, or a
            `sesmax_param.basis.WavePacketCovariance`.
        places: The points of the map, in the axis order of ``observations.coords``.
        times: The times of the maps, increasing.
        reach: How far in time from a map a point may be; one exactly at that distance
            is left out.
        group: How many consecutive maps share one solve, with the points within
            ``reach`` of any of them. One solve per map is the classic scheme.

    Returns:
        The maps, one row per time.

    Raises:
        ValueError: If ``group`` is not positive or the times do not increase.

    Examples:
        A field that forgets over 100 km and 7 days, seen once at the origin on day 3:

        >>> import jax.numpy as jnp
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
        >>> def covariance(a, b):
        ...     lags = (a[:, None] - b[None]) / scales
        ...     return jnp.exp(-jnp.sum(lags**2, axis=-1))
        >>> places = jnp.array([[0.0, 0.0], [0.0, 100.0]])
        >>> maps = optimal_interpolation(
        ...     seen, covariance, places, [3.0, 20.0], reach=7.0
        ... )
        >>> print(maps.round(3))  # e⁻¹ of the value one length away
        [[0.2   0.074]
         [0.    0.   ]]
    """
    days = np.asarray(times)
    if group < 1:
        raise ValueError(f"optimal_interpolation: group must be positive, not {group}")
    if np.any(np.diff(days) <= 0.0):
        raise ValueError("optimal_interpolation: the times must increase")
    seen = np.asarray(observations.times)
    valid = np.asarray(observations.valid)
    sets = [days[start : start + group] for start in range(0, len(days), group)]
    near = [
        np.flatnonzero(
            valid & (np.abs(np.subtract.outer(seen, each)).min(axis=1) < reach)
        )
        for each in sets
    ]
    # every solve has the size of the largest, so it compiles once
    size = max(1, *(len(rows) for rows in near)) if near else 1

    points = jnp.concatenate([observations.times[:, None], observations.coords], axis=1)
    variance = jnp.broadcast_to(observations.std, observations.values.shape) ** 2
    targets = jnp.asarray(places, points.dtype)
    maps = np.zeros((len(days), len(targets)), dtype=points.dtype)
    row = 0
    for each, rows in zip(sets, near, strict=True):
        if len(rows) > 0:
            held = np.arange(size) < len(rows)
            padded = np.where(held, np.resize(rows, size), 0)
            sources = points[padded]
            weights = _weights(
                covariance,
                sources,
                observations.values[padded],
                variance[padded],
                jnp.asarray(held),
            )
            for offset, time in enumerate(each):
                maps[row + offset] = _read(covariance, targets, time, sources, weights)
        row += len(each)
    return maps


@eqx.filter_jit
def _weights(
    covariance: Covariance,
    sources: Float[Array, "source coord"],
    values: Float[Array, " source"],
    variance: Float[Array, " source"],
    held: Bool[Array, " source"],
) -> Float[Array, " source"]:
    """The solution of (K + σ_ε² I) c = y, zero on the rows that only pad."""
    both = einx.multiply("a, b -> a b", held, held)
    gram = jnp.where(both, covariance(sources, sources), 0.0)
    # a row of padding is a row of the identity
    gram = gram + jnp.diag(jnp.where(held, variance, 1.0))
    operator = lx.MatrixLinearOperator(gram, lx.positive_semidefinite_tag)
    known = jnp.where(held, values, 0.0)
    return lx.linear_solve(operator, known, lx.Cholesky()).value


@eqx.filter_jit
def _read(
    covariance: Covariance,
    places: Float[Array, "target space"],
    time: ScalarLike,
    sources: Float[Array, "source coord"],
    weights: Float[Array, " source"],
) -> Float[Array, " target"]:
    """x̂ = K_*S c at one time."""
    when = jnp.full((len(places), 1), time, places.dtype)
    targets = jnp.concatenate([when, places], axis=1)
    return einx.dot(
        "target source, source -> target", covariance(targets, sources), weights
    )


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


class Nudgeable(Protocol):
    """A model that runs both ways and takes a pull, such as `SeaLevelQG`."""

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

    def nudged(
        self, state: PyTree, weight: Float[Array, "y x"], target: Float[Array, "y x"]
    ) -> PyTree:
        """The state after the pull ``target − weight · x`` on its map x."""
        ...


@eqx.filter_jit
def back_and_forth(
    model: Nudgeable,
    start: PyTree,
    pulls: GriddedPulls,
    *,
    dt: float,
    t0: float = 0.0,
    sweeps: int = 2,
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
        pulls: The pulls at the steps t₀, t₀ + Δt, …, K + 1 of them.
        dt: Δt, the length of a step.
        t0: The start of the window.
        sweeps: How many forward runs.

    Returns:
        The K + 1 states of the last forward run, on a new leading axis. The first is
        where the last backward run ended.

    Raises:
        ValueError: If ``sweeps`` is not positive.

    References:
        Auroux, D. and Blum, J. (2008). A nudging-based data assimilation method: the
        Back and Forth Nudging (BFN) algorithm. Nonlinear Processes in Geophysics, 15.
    """
    if sweeps < 1:
        raise ValueError(f"back_and_forth: sweeps must be positive, not {sweeps}")
    steps = jnp.arange(1, len(pulls.weight))

    def pulled(state: PyTree, step: Any) -> PyTree:
        return model.nudged(state, pulls.weight[step], pulls.target[step])

    def forth(state: PyTree, step: Any) -> tuple[PyTree, PyTree]:
        moved = model.step(state, dt, t0=t0 + (step - 1) * dt)
        state = pulled(moved, step)
        return state, state

    def back(state: PyTree, step: Any) -> tuple[PyTree, None]:
        moved = model.step_back(state, dt, t0=t0 + step * dt)
        return pulled(moved, step - 1), None

    for sweep in range(sweeps):
        end, path = jax.lax.scan(forth, start, steps)
        if sweep + 1 < sweeps:
            start, _ = jax.lax.scan(back, end, steps, reverse=True)
    return jax.tree.map(
        lambda first, rest: jnp.concatenate([first[None], rest]), start, path
    )
