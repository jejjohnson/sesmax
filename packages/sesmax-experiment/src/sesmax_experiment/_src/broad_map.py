"""One fit of the broad part of a field to the points of a whole ocean.

The part of the sea level that is wider than a regional map is shared by all of them.
Here it is a sum of wide shapes, whose amplitudes are fitted to averages of the points,
with the eddies as the error of an average. The system has the size of the shapes,
however many points there are, and is a sum over groups of points.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from typing import overload

import einx
import equinox as eqx
import jax
import jax.numpy as jnp
import kernellib as kl
import lineax as lx
import numpy as np
from functax.geometry import fibonacci_sphere
from gaussx_linalg import (
    cholesky,
    masked_obs_covariance,
    solve,
    solve_columns,
    symmetrize,
)
from jaxtyping import Array, ArrayLike, Bool, Float, Int
from scipy.spatial import KDTree

from sesmax_experiment._src.broad_shapes import BroadShapes
from sesmax_experiment._src.mapping import finite
from sesmax_experiment._src.problem.observations import PointObservations


__all__ = [
    "AveragedPoints",
    "BroadMap",
    "BroadSystem",
    "EddyError",
    "average_points",
    "broad_map",
    "broad_system",
]

#: How many places or times are read at once.
ROWS = 4096


# --- the averaged points ---


class AveragedPoints(eqx.Module):
    """Means of neighbouring points of tracks, ȳ_a = ∑_q w_aq y(s_aq, t_aq).

    The points of an average are summed up by a few nodes, each the mean place and time
    of some of them, so that a covariance of averages needs few pairs.

    Attributes:
        values: ȳ, the means.
        variance: That of the mean of the errors of the single points.
        nodes: The places s_aq of the nodes, (x, y, z).
        node_times: Their times t_aq.
        weights: w_aq, the share of the points that a node stands for.
    """

    values: Float[Array, " mean"]
    variance: Float[Array, " mean"]
    nodes: Float[Array, "mean node 3"]
    node_times: Float[Array, "mean node"]
    weights: Float[Array, "mean node"]


def average_points(
    observations: PointObservations,
    *,
    length: float,
    pause: float,
    gap: float | None = None,
    nodes: int = 5,
) -> AveragedPoints:
    """The means of the points of tracks over pieces of about ``length``.

    A mean is worth nearly as much to the broad part as its points, and there are fewer.
    The rows have to follow the tracks, one satellite after the other.

    Args:
        observations: The points, on places (x, y, z) from the centre of the Earth. The
            rows that are not ``valid`` are left out.
        length: The length of a piece. What is left at the end of a pass is a shorter
            one, whose larger error `EddyError` knows.
        pause: A pass ends where two rows are further apart in time than this, or the
            time runs backwards.
        gap: It also ends where they are further apart in space; ``None`` is a sixth of
            ``length``. Keep it below the width of the land between two seas.
        nodes: How many nodes stand for the points of a piece. They should lie closer
            than half the length over which the eddies forget.

    Returns:
        The means.

    Raises:
        ValueError: If the places do not have three coordinates, or no row is valid.

    Examples:
        Seven points 100 km apart along the equator, and a new pass after the fourth:

        >>> import jax.numpy as jnp
        >>> from sesmax_experiment.problem import PointObservations
        >>> angle = 100.0 / 6371.0 * jnp.arange(7.0)
        >>> seen = PointObservations(
        ...     values=jnp.array([1.0, 3.0, 5.0, 7.0, 2.0, 2.0, 5.0]),
        ...     std=0.1,
        ...     coords=6371.0
        ...     * jnp.stack([jnp.cos(angle), jnp.sin(angle), 0.0 * angle], axis=1),
        ...     times=jnp.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0]),
        ...     valid=jnp.ones(7, dtype=bool),
        ...     observable="ssh",
        ... )
        >>> means = average_points(seen, length=200.0, pause=0.1, gap=150.0)
        >>> means.values.tolist()
        [2.0, 6.0, 2.0, 5.0]
    """
    held = np.flatnonzero(np.asarray(observations.valid))
    # double, because single precision loses a step beside the way along all tracks
    places = np.asarray(observations.coords, dtype=float)
    if places.shape[1] != 3:
        raise ValueError(
            "average_points: the places need three coordinates, from the centre of the "
            f"Earth, not {places.shape[1]}"
        )
    if len(held) == 0:
        raise ValueError("average_points: no row is valid")
    places, times = places[held], np.asarray(observations.times)[held]
    std = np.broadcast_to(np.asarray(observations.std), observations.values.shape)[held]
    values = np.asarray(observations.values)[held]

    # --- cut the passes, and each into pieces ---
    step = np.linalg.norm(np.diff(places, axis=0), axis=1)
    wait = np.diff(times)
    ends = (step > (length / 6.0 if gap is None else gap)) | (wait > pause) | (wait < 0)
    begins = np.flatnonzero(np.r_[True, ends])
    pass_of = np.cumsum(np.r_[True, ends]) - 1
    way = np.r_[0.0, np.cumsum(step)]
    # a slack, because steps are a little shorter along chords than along the track
    piece = np.floor((way - way[begins][pass_of]) / length + 1e-3)
    new = np.r_[True, ends | (np.diff(piece) != 0)]
    mean_of = np.cumsum(new) - 1
    count = np.bincount(mean_of)

    # --- share the points of a piece among its nodes ---
    rank = np.arange(len(held)) - np.flatnonzero(new)[mean_of]
    node_of = rank * np.minimum(nodes, count[mean_of]) // count[mean_of]
    index = (mean_of, node_of)
    shape = (len(count), nodes)
    weights = np.zeros(shape, places.dtype)
    np.add.at(weights, index, 1.0)
    node_places = np.zeros((*shape, 3), places.dtype)
    np.add.at(node_places, index, places)
    node_times = np.zeros(shape, places.dtype)
    # from the first time, so that a long clock keeps its digits
    np.add.at(node_times, index, times - times[0])
    filled = weights > 0.0
    node_places[filled] /= weights[filled][:, None]
    node_times[filled] = times[0] + node_times[filled] / weights[filled]
    # a node without points weighs nothing, and lies on the first one
    node_places = np.where(filled[..., None], node_places, node_places[:, :1])
    node_times = np.where(filled, node_times, node_times[:, :1])

    kind = jax.dtypes.canonicalize_dtype(values.dtype)
    return AveragedPoints(
        values=jnp.asarray(np.bincount(mean_of, values) / count, kind),
        variance=jnp.asarray(np.bincount(mean_of, std**2) / count**2, kind),
        nodes=jnp.asarray(node_places, kind),
        node_times=jnp.asarray(node_times, kind),
        weights=jnp.asarray(weights / count[:, None], kind),
    )


class EddyError(eqx.Module):
    """What the broad part takes for an error: the eddies, and the noise of the points.

    Two averages see the same eddy, so their errors are correlated,

        Σ_ε,ab = ∑_qr w_aq w_br k_e(s_aq, s_br) + δ_ab σ_a²,

    with k_e the covariance of everything that is not broad. The means are sorted into
    groups, by the nearest of the centres of tiles spread over the sphere and by slabs
    of time. Inside a group every correlation counts, whichever satellites the means are
    from. Between groups it is left out.

    Attributes:
        kernel: k_e, any kernel of kernellib on points (t, x, y, z). One that is not
            stationary needs double precision, because the places are far from the
            origin.
        tile: The root of the area of a tile. Eight times the length of the eddies is
            enough.
        slab: The length of a slab, counted from time zero. Two lifetimes of the eddies
            or more: an eddy that lives through the cut counts twice, and that over a
            whole tile.
    """

    kernel: kl.AbstractKernel
    tile: float
    slab: float

    def __call__(self, means: AveragedPoints) -> Float[Array, "mean mean"]:
        """Σ_ε of one group."""
        points = jnp.concatenate([means.node_times[..., None], means.nodes], axis=-1)
        if self.kernel.is_stationary:
            # near the origin, where products of coordinates keep the digits of a lag
            points = points - points[0, 0]
        every = einx.id("mean node coord -> (mean node) coord", points)

        def of_one(one: tuple[Array, Array]) -> Float[Array, " mean"]:
            """∑_qr w_aq w_br k_e(s_aq, s_br) of one mean a with every b."""
            own, weights = one
            pairs = (weights @ self.kernel(own, every)).reshape(means.weights.shape)
            return einx.dot("mean node, mean node -> mean", pairs, means.weights)

        # a few rows at a time, because the nodes make 25 pairs per pair of means
        shared = jax.lax.map(of_one, (points, means.weights), batch_size=64)
        # A K_e Aᵀ + Σ_noise
        return symmetrize(shared) + jnp.diag(means.variance)


# --- the system ---


class BroadSystem(eqx.Module):
    """The normal equations of the amplitudes, a sum over the groups of points.

    With the prior w ~ N(0, I) of `BroadShapes`,

        (I + ∑_g Φ_gᵀ Σ_ε,g⁻¹ Φ_g) ŵ = ∑_g Φ_gᵀ Σ_ε,g⁻¹ ȳ_g .

    ``+`` joins the systems of two sets of points that count as independent.

    Attributes:
        shapes: The shapes, one or several sets.
        information: ∑_g Φ_gᵀ Σ_ε,g⁻¹ Φ_g, without the prior.
        projection: The right side.
    """

    shapes: tuple[BroadShapes, ...]
    information: Float[Array, "amplitude amplitude"]
    projection: Float[Array, " amplitude"]

    def __add__(self, other: BroadSystem) -> BroadSystem:
        """The system of both sets of points, for the same shapes."""
        if self.shapes is not other.shapes and not eqx.tree_equal(
            self.shapes, other.shapes
        ):
            raise ValueError("BroadSystem: the two systems are of different shapes")
        return BroadSystem(
            shapes=self.shapes,
            information=self.information + other.information,
            projection=self.projection + other.projection,
        )

    def solved(self) -> BroadMap:
        """The map with the amplitudes ŵ."""
        return BroadMap(
            shapes=self.shapes,
            amplitudes=_amplitudes(self.information, self.projection),
        )


def broad_system(
    means: AveragedPoints,
    shapes: BroadShapes | Sequence[BroadShapes],
    *,
    error: EddyError,
) -> BroadSystem:
    """The system of one set of averaged points, to add to those of others.

    Points that go into different calls count as independent. So cut the files where
    ``error`` cuts its slabs, at multiples of ``error.slab``: the sum is then the system
    of all the points at once, to rounding. A cut by satellite loses the eddies that two
    satellites both see, and the broad part then follows them more than it should. The
    means themselves are few, so those of all satellites over a slab fit in memory.

    Args:
        means: The averaged points, from `average_points`.
        shapes: The shapes, one set or several whose fields add up, such as a slow and
            a fast one.
        error: What the points see beside the broad part.

    Returns:
        The system.

    Raises:
        ValueError: If a point lies outside the span of the shapes.
        EquinoxRuntimeError: If the covariance of the errors of a group is singular.

    Examples:
        See `broad_map`.
    """
    parts = (shapes,) if isinstance(shapes, BroadShapes) else tuple(shapes)
    _check_span(parts, np.asarray(means.node_times), "broad_system")
    size = sum(part.size for part in parts)
    kind = means.values.dtype
    information, projection = np.zeros((size, size), kind), np.zeros(size, kind)
    # the groups are cut on the host, where a new size compiles nothing
    means = jax.tree.map(np.asarray, means)
    for rows in _groups(means, error, float(jnp.linalg.norm(parts[0].centres[0]))):
        padded, held = _padded(rows)
        group = jax.tree.map(lambda leaf, rows=padded: jnp.asarray(leaf[rows]), means)
        near = _nearby(parts, np.asarray(group.nodes).reshape(-1, 3))
        square, right = _of_group(
            parts,
            error,
            group,
            jnp.asarray(held),
            jax.tree.map(jnp.asarray, near),
        )
        # the amplitudes that the group sees, and where they are in its system
        at, kept = _columns(parts, near)
        information[np.ix_(at, at)] += np.asarray(square)[np.ix_(kept, kept)]
        projection[at] += np.asarray(right)[kept]
    return BroadSystem(
        shapes=parts,
        information=jnp.asarray(information),
        projection=jnp.asarray(projection),
    )


def _check_span(
    shapes: tuple[BroadShapes, ...], times: Float[np.ndarray, "*any"], name: str
) -> None:
    for part in shapes:
        # rounding of a clock in single precision is no error
        slack = 1e-6 * part.lifetime
        first, last = part.span
        if times.size and (times.min() < first - slack or times.max() > last + slack):
            raise ValueError(
                f"{name}: the times go from {times.min()} to {times.max()}, and the "
                f"shapes only cover {part.span}"
            )


def _groups(
    means: AveragedPoints, error: EddyError, radius: float
) -> Iterator[Int[np.ndarray, " _"]]:
    """The rows of each group, the means of one tile and one slab."""
    weights = np.asarray(means.weights)
    places = np.einsum("aq,aqd->ad", weights, np.asarray(means.nodes))
    slab = np.floor(
        np.einsum("aq,aq->a", weights, np.asarray(means.node_times)) / error.slab
    )
    count = max(1, round(4.0 * np.pi * (radius / error.tile) ** 2))
    tiles = KDTree(radius * np.asarray(fibonacci_sphere(count)[0], float))
    keys = np.stack([slab.astype(int), tiles.query(places)[1]], axis=1)
    group = np.unique(keys, axis=0, return_inverse=True)[1].ravel()
    order = np.argsort(group, kind="stable")
    yield from np.split(order, np.flatnonzero(np.diff(group[order])) + 1)


def _padded(
    index: Int[np.ndarray, " row"],
) -> tuple[Int[np.ndarray, " size"], Bool[np.ndarray, " size"]]:
    """An index padded with its first entry to a few sizes, and which are held.

    A size compiles once, which takes about a second. So they are the powers of two from
    64, and from 512 what lies halfway between them too, where the work counts for more.
    """
    size = 2 ** int(np.ceil(np.log2(max(len(index), 64))))
    if size > 512 and len(index) <= 3 * size // 4:
        size = 3 * size // 4
    held = np.arange(size) < len(index)
    return np.where(held, np.resize(index, size), index[0]), held


def _nearby(
    shapes: tuple[BroadShapes, ...], places: Float[np.ndarray, "node 3"]
) -> list[tuple[Int[np.ndarray, " size"], Bool[np.ndarray, " size"]]]:
    """The centres of each part whose bumps may reach the places, padded."""
    middle = places.mean(axis=0)
    around = np.linalg.norm(places - middle, axis=1).max()
    found = []
    for part in shapes:
        away = np.linalg.norm(np.asarray(part.centres) - middle, axis=1)
        near = np.flatnonzero(away <= part.reach + around)
        # one centre at least, whose bump is zero there
        found.append(_padded(near if len(near) else np.array([away.argmin()])))
    return found


def _columns(
    shapes: tuple[BroadShapes, ...],
    near: list[tuple[Int[np.ndarray, " size"], Bool[np.ndarray, " size"]]],
) -> tuple[Int[np.ndarray, " _"], Int[np.ndarray, " _"]]:
    """The amplitudes of the nearby bumps at every knot: their numbers in the whole
    system, and in that of the group."""
    whole, local, start, begin = [], [], 0, 0
    for part, (index, held) in zip(shapes, near, strict=True):
        knots = np.arange(len(part.knots))[:, None]
        whole.append((start + knots * len(part.centres) + index[held]).ravel())
        local.append((begin + knots * len(index) + np.flatnonzero(held)).ravel())
        start += part.size
        begin += len(part.knots) * len(index)
    return np.concatenate(whole), np.concatenate(local)


@eqx.filter_jit
def _of_group(
    shapes: tuple[BroadShapes, ...],
    error: EddyError,
    means: AveragedPoints,
    held: Bool[Array, " mean"],
    near: list[tuple[Int[Array, " size"], Bool[Array, " size"]]],
) -> tuple[Float[Array, "local local"], Float[Array, " local"]]:
    """Φᵀ Σ_ε⁻¹ Φ and Φᵀ Σ_ε⁻¹ ȳ of one group, for the bumps near it."""
    design = jnp.concatenate(
        [
            _design(part.some(*few), means)
            for part, few in zip(shapes, near, strict=True)
        ],
        axis=1,
    )
    # a row that pads has seen nothing
    seen = einx.multiply("mean, mean column -> mean column", held, design)
    values = jnp.where(held, means.values, 0.0)
    noisy = lx.MatrixLinearOperator(error(means), lx.positive_semidefinite_tag)
    # Σ_ε = L Lᵀ
    factor = cholesky(masked_obs_covariance(noisy, held))
    # L⁻¹ Φ, L⁻¹ ȳ
    white = finite(solve_columns(factor, seen), "broad_system")
    white_values = solve(factor, values)
    return white.T @ white, white.T @ white_values


def _design(shapes: BroadShapes, means: AveragedPoints) -> Float[Array, "mean column"]:
    """The averages of the bumps at every knot, std · A (Φ_t • Φ_s)."""
    count, nodes = means.weights.shape
    bumps = shapes.in_space(means.nodes.reshape(count * nodes, 3))
    in_space = einx.dot(
        "mean node, mean node shape -> mean shape",
        means.weights,
        bumps.reshape(count, nodes, -1),
    )
    # a piece of a track takes a minute, in which nothing broad changes
    middle = einx.dot("mean node, mean node -> mean", means.weights, means.node_times)
    return shapes.std * einx.multiply(
        "mean knot, mean shape -> mean (knot shape)", shapes.in_time(middle), in_space
    )


@eqx.filter_jit
def _amplitudes(
    information: Float[Array, "amplitude amplitude"],
    projection: Float[Array, " amplitude"],
) -> Float[Array, " amplitude"]:
    """ŵ, by a Cholesky factor of the precision Λ = I + ∑_g Φ_gᵀ Σ_ε,g⁻¹ Φ_g."""
    precision = information + jnp.eye(len(projection), dtype=information.dtype)
    operator = lx.MatrixLinearOperator(precision, lx.positive_semidefinite_tag)
    return finite(solve(operator, projection), "broad_map")


# --- the map ---


class BroadMap(eqx.Module):
    """The broad part of a field, b̂(s, t) = Φ(s, t) ŵ.

    Attributes:
        shapes: The shapes, one or several sets.
        amplitudes: ŵ, those of one set after the other, each with the centres of the
            first knot before those of the second.
    """

    shapes: tuple[BroadShapes, ...]
    amplitudes: Float[Array, " amplitude"]

    @overload
    def at(self, places: PointObservations) -> Float[np.ndarray, " obs"]: ...

    @overload
    def at(
        self, places: Float[ArrayLike, "place 3"], times: Float[ArrayLike, " time"]
    ) -> Float[np.ndarray, "time place"]: ...

    def at(
        self,
        places: PointObservations | Float[ArrayLike, "place 3"],
        times: Float[ArrayLike, " time"] | None = None,
    ) -> Float[np.ndarray, " obs"] | Float[np.ndarray, "time place"]:
        """The broad part at the points of tracks, or at places on several times.

        Take it from the values of the points before a regional map sees them, and add
        it to that map once. It is read a few thousand places at a time.

        Args:
            places: The points, or places (x, y, z) from the centre of the Earth.
            times: The times of the maps, for places.

        Returns:
            One value per point, zero where it is not ``valid``, or one row per time.

        Raises:
            ValueError: If a time lies outside the span of the shapes, or places come
                without times.
        """
        kind = self.amplitudes.dtype
        if isinstance(places, PointObservations):
            held = np.flatnonzero(np.asarray(places.valid))
            clock = np.asarray(places.times)[held]
            where = np.asarray(places.coords)[held]
            _check_span(self.shapes, clock, "BroadMap.at")
            read = np.zeros(places.values.shape, kind)
            for part, at_knots in zip(self.shapes, self._at_knots(where), strict=True):
                in_time = _in_chunks(_in_time, part, clock)
                read[held] += np.einsum("ik,ik->i", in_time, at_knots)
            return read
        if times is None:
            raise ValueError("BroadMap.at: places need times")
        clock = np.asarray(times, kind)
        _check_span(self.shapes, clock, "BroadMap.at")
        maps = [
            _in_chunks(_in_time, part, clock) @ at_knots.T
            for part, at_knots in zip(
                self.shapes, self._at_knots(np.asarray(places)), strict=True
            )
        ]
        return np.sum(maps, axis=0)

    def _at_knots(
        self, places: Float[np.ndarray, "place 3"]
    ) -> list[Float[np.ndarray, "place knot"]]:
        """Φ_s at the places times the amplitudes of each knot, for each set."""
        found, start = [], 0
        for part in self.shapes:
            block = self.amplitudes[start : start + part.size]
            block = block.reshape(len(part.knots), len(part.centres))
            found.append(_in_chunks(_read, part, places, block))
            start += part.size
        return found


def _in_chunks(
    function: Callable[..., Float[Array, "row knot"]],
    shapes: BroadShapes,
    rows: Float[np.ndarray, "row ..."],
    *rest: Array,
) -> Float[np.ndarray, "row knot"]:
    """``function(shapes, rows, *rest)``, some rows at a time.

    Every call has one size, so that a new number of points or maps compiles nothing.
    """
    found = [np.zeros((0, len(shapes.knots)), shapes.knots.dtype)]
    for first in range(0, len(rows), ROWS):
        some = rows[first : first + ROWS]
        full = np.concatenate([some, np.repeat(some[:1], ROWS - len(some), axis=0)])
        full = jnp.asarray(full, shapes.knots.dtype)
        found.append(np.asarray(function(shapes, full, *rest))[: len(some)])
    return np.concatenate(found)


@eqx.filter_jit
def _in_time(
    shapes: BroadShapes, times: Float[Array, " time"]
) -> Float[Array, "time knot"]:
    """Φ_t."""
    return shapes.in_time(times)


@eqx.filter_jit
def _read(
    shapes: BroadShapes,
    places: Float[Array, "place 3"],
    amplitudes: Float[Array, "knot shape"],
) -> Float[Array, "place knot"]:
    """std · Φ_s Wᵀ."""
    return shapes.std * einx.dot(
        "place shape, knot shape -> place knot", shapes.in_space(places), amplitudes
    )


def broad_map(
    means: AveragedPoints,
    shapes: BroadShapes | Sequence[BroadShapes],
    *,
    error: EddyError,
) -> BroadMap:
    """The broad part of a field, from the averaged points of a whole ocean.

    With shapes Φ, amplitudes w ~ N(0, I), averages A of the points and Σ_ε the
    covariance of the eddies and the noise in them,

        ȳ = A Φ w + ε,   (I + Φᵀ Aᵀ Σ_ε⁻¹ A Φ) ŵ = Φᵀ Aᵀ Σ_ε⁻¹ ȳ .

    It is what `optimal_interpolation` gives with ``target_kernel``, the broad part of a
    sum of covariances, but for three things: the shapes stand for the broad covariance,
    the means for the points, and the errors of two groups of means are independent.
    The system has the size of the shapes instead of that of the points.

    **Precision.** The prior keeps the eigenvalues of the system above one, and those
    of the points went up to 380 on a made-up globe, so it is well conditioned. In
    single precision the map of a belt of the globe changed by less than 0.3 mm; use
    double if the noise of the points is far below the eddies.

    **What is left out.** The eddies that two groups share, and what a mean says less
    than its points. On made-up boxes of 14° and 40 days, with eddies of 120 km and 20
    days as large as the broad part of 0.1, the map was 0.010 from the exact one (tiles
    of 1000 km, one slab), whose own error was 0.025. With slabs of 20 days it was
    0.014, and with eddies as white noise 0.055.

    **Cost.** Five satellites over 43 days, 262,000 means and 3,500 shapes (700
    centres by 5 knots), took 60 s and 1.4 GB on four cores, with tiles of 1000 km and
    one slab. The work grows with the number of points, and the size of a group cubed.

    Args:
        means: The averaged points, from `average_points`.
        shapes: The shapes, from `broad_shapes`, one set or several whose fields add up.
        error: What the points see beside the broad part. Without the eddies in it the
            broad part would follow them.

    Returns:
        The map.

    Raises:
        ValueError: If a point lies outside the span of the shapes.
        EquinoxRuntimeError: If a solve fails.

    Examples:
        A rise of 10 cm over the whole globe, seen at 200 places without eddies:

        >>> import jax.numpy as jnp
        >>> import kernellib as kl
        >>> from functax.geometry import fibonacci_sphere
        >>> from sesmax_experiment.mapping import broad_shapes
        >>> from sesmax_experiment.problem import PointObservations
        >>> places = 6371.0 * fibonacci_sphere(200)[0]
        >>> seen = PointObservations(
        ...     values=jnp.full(200, 0.1),
        ...     std=0.01,
        ...     coords=places,
        ...     times=jnp.full(200, 5.0),
        ...     valid=jnp.ones(200, dtype=bool),
        ...     observable="ssh",
        ... )
        >>> means = average_points(seen, length=300.0, pause=0.1)
        >>> shapes = broad_shapes(
        ...     std=0.1, length=4000.0, lifetime=100.0, span=(0.0, 10.0)
        ... )
        >>> eddies = kl.RBF(
        ...     lengthscale=jnp.array([10.0, 100.0, 100.0, 100.0]), variance=0.01**2
        ... )
        >>> broad = broad_map(
        ...     means, shapes, error=EddyError(eddies, tile=2000.0, slab=20.0)
        ... )
        >>> print(broad.at(places[:3], [5.0]).round(2))
        [[0.1 0.1 0.1]]
        >>> left = seen.values - broad.at(seen)  # what a regional map explains
        >>> bool(jnp.max(jnp.abs(left)) < 0.005)
        True
    """
    return broad_system(means, shapes, error=error).solved()
