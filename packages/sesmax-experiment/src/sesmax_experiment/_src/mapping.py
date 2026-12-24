"""Maps of a field from points scattered in space and time, without a gradient.

Three ways to map the tracks of altimeters: optimal interpolation in moving windows,
whose covariance may be a Gaussian or the wave packets of MIOST; back-and-forth
nudging, which runs a model over a window both ways and pulls it to the tracks; and
the dynamic interpolation of DYMOST, which fits one map that a model carries to them.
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
from jax.flatten_util import ravel_pytree
from jaxtyping import Array, ArrayLike, Bool, Float, PyTree, ScalarLike

from sesmax_experiment._src.problem.observations import PointObservations


__all__ = [
    "GriddedPulls",
    "Nudgeable",
    "Reversible",
    "back_and_forth",
    "blend_places",
    "blend_windows",
    "dynamic_interpolation",
    "gridded_pulls",
    "optimal_interpolation",
    "unresolved_covariance",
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


# --- dynamic interpolation ---


def unresolved_covariance(
    covariance: Covariance, reference: float, fade: float
) -> Covariance:
    """The covariance of what a model leaves out as it runs away from one time.

    The model is trusted at the reference time t_r and less and less away from it,

        k_nr(s, s′) = √(v(t) v(t′)) k(s, s′),   v(t) = 1 − exp(−2 (t − t_r)²/τ²),

    where v is what is left of the variance when `dynamic_interpolation` fades the
    model by exp(−(t − t_r)²/τ²). As a product of a covariance and an outer product it
    is a covariance for every τ and every k.

    Args:
        covariance: k, that of the whole field, on points (t, *place).
        reference: t_r.
        fade: τ.

    Returns:
        k_nr, on the same points.

    Examples:
        >>> import jax.numpy as jnp
        >>> def covariance(a, b):
        ...     return jnp.exp(-((a[:, None, 0] - b[None, :, 0]) ** 2) / 15.0**2)
        >>> left_out = unresolved_covariance(covariance, 0.0, 14.0)
        >>> points = jnp.array([[0.0, 0.0], [40.0, 0.0]])
        >>> print(jnp.diag(left_out(points, points)).round(3))
        [0. 1.]
    """

    def share(points: Float[Array, "obs coord"]) -> Float[Array, " obs"]:
        # √v
        lags = (points[:, 0] - reference) / fade
        variance = -jnp.expm1(-2.0 * lags**2)
        # zero at t_r, where the root has no derivative
        away = variance > 0.0
        return jnp.where(away, jnp.sqrt(jnp.where(away, variance, 1.0)), 0.0)

    def left_out(
        targets: Float[Array, "target coord"], sources: Float[Array, "source coord"]
    ) -> Float[Array, "target source"]:
        both = einx.multiply(
            "target, source -> target source", share(targets), share(sources)
        )
        return both * covariance(targets, sources)

    return left_out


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
    linearised model per mode, and starts at w = 0.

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
            `unresolved_covariance` at the points.
        reference: The index of t_r among the K + 1 times.
        dt: Δt, the length of a step.
        fade: τ, in the unit of ``dt``.
        t0: The first time.
        iterations: How many solves.

    Returns:
        The K + 1 states x_t; the one at ``reference`` is the map to keep.

    Raises:
        ValueError: If ``iterations`` is not positive, or ``reference`` is not one of
            the times.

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
    lags = dt * (jnp.arange(count) - reference) / fade
    trust = jnp.exp(-(lags**2))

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

    def solved(guess: Float[Array, " mode"], _: Any) -> tuple[Array, None]:
        predicted, push = jax.linearize(predict, guess)
        # J, a few modes at a time, since each holds the K + 1 states. argminax's
        # incremental_dual_solve is the same step without J: a pair of products for
        # each of the N points, which are many more than the modes
        columns = jax.lax.map(push, jnp.eye(len(std), dtype=std.dtype), batch_size=16)
        # J σ
        scaled = einx.multiply("mode obs, mode -> mode obs", columns, std)
        # J Σ_w Jᵀ + Σ_e
        total = einx.dot("mode a, mode b -> a b", scaled, scaled) + jnp.asarray(error)
        operator = lx.MatrixLinearOperator(total, lx.positive_semidefinite_tag)
        # y − h(w_g) + J w_g
        misfit = jnp.asarray(values) - predicted + push(guess)
        weights = lx.linear_solve(operator, misfit, lx.Cholesky()).value
        fitted = std * einx.dot("mode obs, obs -> mode", scaled, weights)
        return fitted.astype(guess.dtype), None

    fitted, _ = jax.lax.scan(solved, jnp.zeros_like(std), length=iterations)
    return states(fitted)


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
    middles, points = np.asarray(centers), np.asarray(places)
    square = sum(
        np.subtract.outer(middles[:, dim], points[:, dim]) ** 2
        for dim in range(points.shape[1])
    )
    weights = np.asarray(raised_cosine(np.sqrt(square) / radius))
    total = weights.sum(axis=0)
    if not np.all(total > 0.0):
        raise ValueError(
            f"blend_places: {np.sum(total <= 0.0)} places are farther than {radius} "
            "from every centre"
        )
    return np.sum(weights * np.asarray(maps), axis=0) / total
