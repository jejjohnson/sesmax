"""Maps of a whole period by one fit that a flow carries, a variant of DYMOST.

`dynamic_interpolation` fits each map alone, and trusts the model less and less away
from it. Here one Kalman filter and smoother runs over the period: a model carries the
map from block to block, and what it gets wrong is a smooth process in time that it
carries on as well. Without the model it is an optimal interpolation.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, NamedTuple, Protocol

import einx
import equinox as eqx
import jax
import jax.numpy as jnp
import kernellib as kl
import numpy as np
from functax.basis.fourier import fourier_basis_1d
from functax.geometry import Axis, Points, RectilinearGrid
from functax.interp import Linear
from gaussx_linalg import cholesky_logdet
from jax.scipy.linalg import cho_solve
from jax.scipy.special import gammainc
from jaxtyping import Array, Bool, Float, Int, PyTree, ScalarLike
from spectraldiffx import solve_helmholtz_2d

from sesmax_experiment._src.mapping import finite, padded_rows
from sesmax_experiment._src.problem.observations import PointObservations


__all__ = ["BoxSines", "FlowMaps", "box_sines", "flow_smoother"]


class _Steppable(Protocol):
    """A model with the ``step`` of a `sesmax_core.Model`."""

    def step(self, state: PyTree, dt: ScalarLike, *, t0: ScalarLike = 0.0) -> PyTree:
        """The state one step later."""
        ...


#: The points of a block are padded to a multiple of this.
ROUND = 8
#: From maps (map, y, x) and the steps in a call to the model around those maps.
ModelAround = Callable[[Float[Array, "map y x"], int], _Steppable]


# --- the sines ---


class BoxSines(eqx.Module):
    """Sines that vanish on the edges of a box, on its nodes and between them.

    With the edges y₀ and y₀ + H, x₀ and x₀ + W,

        φ_ij(y, x) = 2/√(HW) · sin(iπ (y − y₀)/H) · sin(jπ (x − x₀)/W),

    which are orthonormal in the box, and on its nodes. The last node of each axis is a
    ghost outside the box, as in ``SeaLevelQG``.

    Attributes:
        y: The nodes along y, evenly spaced, the ghost last.
        x: The nodes along x.
        numbers: i and j of each sine.
    """

    y: Float[Array, " y"]
    x: Float[Array, " x"]
    # plain numbers, which say what to compute
    numbers: tuple[tuple[int, int], ...] = eqx.field(static=True)

    @property
    def orders(self) -> Int[np.ndarray, "mode 2"]:
        """i and j of each sine."""
        return np.array(self.numbers)

    @property
    def sides(self) -> tuple[Float[Array, ""], Float[Array, ""]]:
        """H and W."""
        return self.y[-2] - self.y[0], self.x[-2] - self.x[0]

    @property
    def wavenumbers(self) -> Float[Array, "mode 2"]:
        """k_y and k_x of each sine, in radians per unit of length."""
        return jnp.pi * self.orders / jnp.stack(self.sides)

    @eqx.filter_jit
    def at(self, places: Float[Array, "point 2"]) -> Float[Array, "point mode"]:
        """The sines at places (y, x)."""
        along = []
        for axis, nodes in enumerate((self.y, self.x)):
            half = 0.5 * self.sides[axis]
            order = self.orders[:, axis]
            # on [−1, 1], since functax takes the width of the interval as a number
            across = (places[:, axis] - nodes[0]) / half - 1.0
            each = fourier_basis_1d(across, int(np.max(order)), 1.0)
            along.append(each[:, order - 1] / jnp.sqrt(half))
        return along[0] * along[1]

    def on_nodes(self) -> Float[Array, "node mode"]:
        """Φ, the sines on the nodes, row by row."""
        y, x = jnp.meshgrid(self.y, self.x, indexing="ij")
        return self.at(jnp.stack([y.ravel(), x.ravel()], axis=1))

    def variances(self, kernel: kl.AbstractKernel) -> Float[Array, " mode"]:
        """The variance of each amplitude under a stationary covariance in place.

        It is the spectral density of the kernel at the wavenumbers of the sine, so far
        from the edges the sum of the sines has that covariance, up to the waves that
        are left out.
        """
        return kernel.spectral_density(self.wavenumbers)


def box_sines(
    y: Float[Array, " y"], x: Float[Array, " x"], *, shortest: float
) -> BoxSines:
    """The sines of a box whose wavelength is at least ``shortest``.

    Args:
        y: The nodes along y, evenly spaced, whose last is a ghost outside the box.
        x: The nodes along x.
        shortest: The shortest wavelength 2π/√(k_y² + k_x²), in the unit of the nodes.

    Returns:
        The sines.

    Raises:
        ValueError: If the nodes cannot tell the shortest sines apart, or no sine is as
            long as ``shortest``.

    Examples:
        >>> import jax.numpy as jnp
        >>> from sesmax_experiment.mapping import box_sines
        >>> nodes = 25.0 * jnp.arange(42)
        >>> box_sines(nodes, nodes, shortest=200.0).orders.shape
        (69, 2)
    """
    sides = [float(axis[-2] - axis[0]) for axis in (y, x)]
    spacing = max(float(axis[1] - axis[0]) for axis in (y, x))
    if not shortest > 2.0 * spacing:
        raise ValueError(
            f"box_sines: a wave of {shortest} takes nodes closer than {spacing}"
        )
    orders = [np.arange(1, int(2.0 * side / shortest) + 1) for side in sides]
    pairs = np.stack(np.meshgrid(*orders, indexing="ij"), axis=-1).reshape(-1, 2)
    wavelength = 2.0 / np.hypot(*(pairs / np.array(sides)).T)
    held = pairs[wavelength >= shortest]
    if not len(held):
        raise ValueError(f"box_sines: no sine of the box is as long as {shortest}")
    numbers = tuple((int(i), int(j)) for i, j in held)
    return BoxSines(jnp.asarray(y), jnp.asarray(x), numbers)


# --- the maps ---


class FlowMaps(eqx.Module):
    """What `flow_smoother` finds, L + Φ w at each time.

    Attributes:
        sines: Φ.
        amplitudes: w at the time of each map.
        edges: L, a map with the edges of the first maps that fades into the box.
        log_evidence: log p(y) of the points that the fit used, under the model
            linearised around the last maps it was given.
        covariances: cov(w | y) at the time of each map, or ``None`` if
            `flow_smoother` ran without ``return_variance``.
    """

    sines: BoxSines
    amplitudes: Float[Array, "map mode"]
    edges: Float[Array, "map y x"]
    log_evidence: Float[Array, ""]
    covariances: Float[Array, "map mode mode"] | None = None

    @eqx.filter_jit
    def on_nodes(self) -> Float[Array, "map y x"]:
        """The maps on the nodes."""
        inside = einx.dot(
            "map mode, node mode -> map node", self.amplitudes, self.sines.on_nodes()
        )
        return self.edges + inside.reshape(self.edges.shape)

    @eqx.filter_jit
    def at(self, places: Float[Array, "place 2"]) -> Float[Array, "map place"]:
        """The maps at places (y, x) in the box: the sines there, and L on lines."""
        places = jnp.asarray(places, self.edges.dtype)
        inside = einx.dot(
            "map mode, place mode -> map place",
            self.amplitudes,
            self.sines.at(places),
        )
        return inside + _read_nodes(self.sines, places, self.edges)

    def variance_on_nodes(self) -> Float[Array, "map y x"]:
        """The variance of the maps on the nodes, diag(Φ cov(w | y) Φᵀ).

        Raises:
            ValueError: If `flow_smoother` ran without ``return_variance``.
        """
        return self._spread(self.sines.on_nodes()).reshape(self.edges.shape)

    def variance_at(self, places: Float[Array, "place 2"]) -> Float[Array, "map place"]:
        """The variance of the maps at places (y, x) in the box.

        Raises:
            ValueError: If `flow_smoother` ran without ``return_variance``.
        """
        return self._spread(self.sines.at(jnp.asarray(places, self.edges.dtype)))

    @eqx.filter_jit
    def _spread(self, sines: Float[Array, "place mode"]) -> Float[Array, "map place"]:
        if self.covariances is None:
            raise ValueError("FlowMaps: run flow_smoother with return_variance=True")

        def of_one(cov: Float[Array, "mode mode"]) -> Float[Array, " place"]:
            across = einx.dot("place mode, mode other -> place other", sines, cov)
            spread = einx.dot("place mode, place mode -> place", across, sines)
            # on the edges it is zero, up to rounding
            return jnp.maximum(spread, 0.0).astype(self.edges.dtype)

        return jax.lax.map(of_one, self.covariances)


def flow_smoother(
    model_around: ModelAround | None,
    observations: PointObservations,
    sines: BoxSines,
    first_maps: Float[Array, "map y x"],
    scales: Sequence[tuple[kl.AbstractKernel, float]],
    *,
    state_of: Callable[[Float[Array, "y x"]], PyTree] = lambda level: level,
    dt: float,
    blocks: int = 4,
    substeps: int = 6,
    repeats: int = 1,
    fade: float,
    mean: Float[Array, "y x"] | None = None,
    model_on_open_water: ModelAround | None = None,
    return_variance: bool = False,
) -> FlowMaps:
    """Maps of a period by one linear fit, in which a model carries the map.

    The map after the block b is x_b = L_b + Φ w_b. L holds the edges of the first maps
    and fades into the box, and Φ are sines that vanish on the edges. A block of the
    model, linearised around the first maps, moves the amplitudes, and its error has a
    rate v that the next blocks remember:

        w_b+1 = exp(−λ Δt) ⊙ (P_b w_b + c_b + Δt v_b) + η_w,b
        v_b+1 = exp(−λ Δt) ⊙ v_b + η_v,b.

    Without the model, P = I and c = 0, and each amplitude is a Matérn-3/2 process in
    time: the maps are then an optimal interpolation under that covariance. An error
    that is smooth in time matters. One that forgets exponentially gave maps of the Gulf
    Stream that were a third worse.

    Algorithm:
        1. L solves ∇²L = L/ℓ² inside, with the first maps on the edges.
        2. P_b is the derivative of a block around the first maps at noon between two
           of them, one matrix per pair of maps. It takes one short step of the
           linearised model per sine, raised to the power of the steps in a block.
        3. c_b is what a block of the full model makes of the first maps, beyond P_b.
        4. A Kalman filter forward and the adjoint pass of Bryson and Frazier back.
           Only w is seen and only w is carried, so the covariance of (w, v) is kept as
           three blocks, a third of the work of a filter on both.
        5. Repeat from 2 around the new maps.

    The cost grows as the cube of the number of sines, and the memory as its square: 661
    sines and 9 daily maps took 25 s on four cores, with ``repeats=1``. For more, fit
    patches that overlap and join them with `blend_places`; this function takes one
    patch.

    **Evidence.** The filter meets the points block by block, with the misfit r_b of
    each to what the blocks before it say, and Σ_y,b the covariance of that misfit:

        log p(y) = −½ ∑_b (r_bᵀ Σ_y,b⁻¹ r_b + log|Σ_y,b| + N_b log 2π).

    It is the ``log_evidence`` of the result, and says which of two settings the points
    favour, such as two deformation radii. That is fair only between runs with the same
    points, edges and maps to linearise around, so with the same ``first_maps`` and
    ``repeats=0``: a repeat runs around maps that have already seen the points.

    **Error bars.** ``return_variance`` keeps the covariance of w given all the points.
    It holds for the linearised model and the covariance it was given, no further. The
    edges L count as known, so the variance falls to zero there, and the flow around
    the first maps counts as the true one. In a prototype of the same fit, an interval
    of 90 % held 86 % of the sea level of a reanalysis of the Gulf Stream.

    Args:
        model_around: From maps x_b (with ``mean``) and a number of steps to a model
            that takes that many steps in a call, such as ``SeaLevelQG`` with the maps
            as its background. ``None`` switches the flow off.
        observations: The points: the field less ``mean``, with the places on the axes
            of the sines and the times on the clock of the model, which is zero at the
            first map. Those outside the box or the period are left out, and each counts
            at the nearest block.
        sines: Φ.
        first_maps: Maps of the field less ``mean`` on the nodes, one every ``blocks``
            blocks, such as those of `optimal_interpolation`. They give the edges.
        scales: The covariance of what the sines hold, a sum of parts: a stationary
            kernel on places (y, x) and the time τ of (1 + lag/τ) exp(−lag/τ), which is
            kernellib's ``Matern(nu=1.5, lengthscale=√3 τ)``. The parts share one rate λ
            per sine, with λ² = ∑ᵢ τᵢ⁻² σᵢ² / ∑ᵢ σᵢ².
        state_of: From a field to the state of the model, which holds one array.
        dt: Δt, the length of a block.
        blocks: The blocks from one map to the next.
        substeps: The steps of the model in a block.
        repeats: How often the model is run around the new maps after the first fit.
        fade: ℓ, how far the edges reach into the box.
        mean: A field that the model carries beside the maps, such as the mean
            topography; ``None`` is zero.
        model_on_open_water: `model_around` without its land, which a model with land
            needs. A model that gives the maps back at a coast in every block would wipe
            the sines out there, since they do not vanish on it. With this one, a sine
            stays as it is on land, and at a coast only the flow changes it.
        return_variance: Whether to find the variance of the maps too, which
            ``variance_on_nodes`` and ``variance_at`` of the result read. The filter and
            smoother then take two to three times as long, and keep a matrix of the size
            of the sines squared per map: 105 MB for 661 sines and 30 maps in double
            precision. In single precision a variance can be off by a hundredth of that
            of the prior, so use double precision where the points leave less.

    Returns:
        The maps at the times of the first maps, with the log evidence of the points.

    Raises:
        ValueError: If there are fewer than two maps, no scale, or a number of blocks,
            steps or repeats that is too small.
        EquinoxRuntimeError: If the solve of a block fails.

    References:
        Ubelmann, C., Cornuelle, B. and Fu, L.-L. (2016). Dynamic mapping of along-track
        ocean altimetry: method and performance from observing system simulation
        experiments. Journal of Atmospheric and Oceanic Technology, 33(8).
    """
    if len(first_maps) < 2 or not scales:
        raise ValueError("flow_smoother: give two maps or more, and a scale")
    if min(blocks, substeps) < 1 or repeats < 0:
        raise ValueError(
            "flow_smoother: blocks and substeps must be positive, and repeats zero or "
            f"more, not {blocks}, {substeps} and {repeats}"
        )
    maps = jnp.asarray(first_maps)
    maps = maps.astype(jnp.result_type(maps, jnp.float32))
    beside = jnp.zeros(maps.shape[1:], maps.dtype) if mean is None else mean
    edges = _faded_edges(sines, maps, fade)
    variance, rate = _amplitude_process(sines, scales)
    clock = _Clock(dt, blocks, substeps)
    seen = _by_block(observations, sines, _every_block(edges, blocks), clock)
    for run in range(repeats + 1):
        flow = None
        if model_around is not None:
            level = beside + maps
            water = model_on_open_water
            flow = _Flow(
                model=model_around(level, substeps),
                short=model_around(level, 1),
                open_water=None if water is None else water(level, 1),
            )
        fitted = _fitted(
            flow,
            seen,
            sines,
            maps,
            edges,
            beside,
            variance,
            rate,
            state_of,
            clock,
            # only the last fit is returned
            return_variance and run == repeats,
        )
        found = FlowMaps(sines, fitted.amplitudes, edges, *fitted[1:])
        maps = found.on_nodes()
    return found


class _Clock(NamedTuple):
    """Δt, the blocks from map to map, and the steps in a block."""

    dt: float
    blocks: int
    substeps: int


class _Flow(eqx.Module):
    """The model around some maps, whole blocks and single steps at a time."""

    model: Any
    short: Any
    open_water: Any


class _Seen(eqx.Module):
    """The points of each block, padded with rows of zeros."""

    sines: Float[Array, "block point mode"]
    misfit: Float[Array, "block point"]
    variance: Float[Array, "block point"]
    #: False for a row that pads
    held: Bool[Array, "block point"]


class _Fit(NamedTuple):
    """What the smoother finds: w, log p(y), and cov(w | y) at the maps if asked for."""

    amplitudes: Float[Array, "time mode"]
    log_evidence: Float[Array, ""]
    covariances: Float[Array, "map mode mode"] | None


@eqx.filter_jit
def _read_nodes(
    sines: BoxSines, places: Float[Array, "point 2"], fields: Float[Array, "*map y x"]
) -> Float[Array, "*map point"]:
    """Fields on the nodes at places, on straight lines."""
    plan = Linear().plan(
        RectilinearGrid((Axis(sines.y), Axis(sines.x))), Points(places)
    )
    return plan(fields.reshape(*fields.shape[:-2], -1))


@eqx.filter_jit
def _amplitude_process(
    sines: BoxSines, scales: Sequence[tuple[kl.AbstractKernel, float]]
) -> tuple[Float[Array, " mode"], Float[Array, " mode"]]:
    """The variance of each amplitude, and its rate λ."""
    sizes = jnp.stack([sines.variances(kernel) for kernel, _ in scales])
    # a sine far shorter than every scale has a variance that rounds to zero
    sizes = jnp.maximum(sizes, 1e-12 * jnp.max(sizes))
    variance = jnp.sum(sizes, axis=0)
    # λ² is the curvature at lag zero, so the parts add up by their variance
    lifetimes = jnp.asarray([lifetime for _, lifetime in scales], sizes.dtype)
    curvature = einx.dot("part, part mode -> mode", lifetimes**-2.0, sizes)
    return variance, jnp.sqrt(curvature / variance)


@eqx.filter_jit
def _faded_edges(
    sines: BoxSines, maps: Float[Array, "map y x"], fade: float
) -> Float[Array, "map y x"]:
    """L: ∇²L − L/ℓ² = 0 inside, and the maps on the edges and the ghosts."""
    dy, dx = sines.y[1] - sines.y[0], sines.x[1] - sines.x[0]

    def inside(level: Float[Array, "y x"]) -> Float[Array, "row column"]:
        return solve_helmholtz_2d(
            jnp.zeros_like(level[1:-2, 1:-2]),
            dx,
            dy,
            "dirichlet",
            "dirichlet",
            1.0 / fade**2,
            bc_x_values=(level[1:-2, 0], level[1:-2, -2]),
            bc_y_values=(level[0, 1:-2], level[-2, 1:-2]),
        )

    return maps.at[:, 1:-2, 1:-2].set(jax.vmap(inside)(maps))


def _every_block(
    maps: Float[Array, "map y x"], blocks: int
) -> Float[Array, "block y x"]:
    """Maps at the start of every block, on straight lines between two."""
    when = jnp.arange(blocks * (len(maps) - 1) + 1) / blocks
    before = jnp.minimum(when.astype(int), len(maps) - 2)
    share = (when - before).astype(maps.dtype)[:, None, None]
    return (1.0 - share) * maps[before] + share * maps[before + 1]


def _by_block(
    observations: PointObservations,
    sines: BoxSines,
    edges: Float[Array, "block y x"],
    clock: _Clock,
) -> _Seen:
    """The points of each block, less the edges."""
    places = np.asarray(observations.coords)
    # in blocks from the first map
    when = np.asarray(observations.times) / clock.dt
    held = np.asarray(observations.valid) & (when >= 0.0) & (when <= len(edges) - 1)
    for axis, nodes in enumerate((sines.y, sines.x)):
        held &= (places[:, axis] > nodes[0]) & (places[:, axis] < nodes[-2])
    nearest = np.round(when).astype(int)
    rows = [np.flatnonzero(held & (nearest == block)) for block in range(len(edges))]
    index, some = padded_rows(rows)
    # to a round width, so that patches with about as many points share compiled code
    spare = [(0, 0), (0, -index.shape[1] % ROUND)]
    index, some = (jnp.asarray(np.pad(each, spare)) for each in (index, some))

    std = jnp.broadcast_to(observations.std, observations.values.shape)
    # one row more for the rows that pad, which an empty set of points needs
    coords, values, variance = (
        jnp.pad(each, [(0, 1)] + [(0, 0)] * (each.ndim - 1))
        for each in (observations.coords, observations.values, std**2)
    )
    index = jnp.where(some, index, len(values) - 1)

    def of_one(edge: Array, rows: Array, some: Array) -> _Seen:
        here = coords[rows]
        return _Seen(
            sines=some[:, None] * sines.at(here),
            misfit=some * (values[rows] - _read_nodes(sines, here, edge)),
            # a row that pads sees nothing, and any error does
            variance=jnp.where(some, variance[rows], 1.0),
            held=some,
        )

    return eqx.filter_jit(jax.vmap(of_one))(edges, index, some)


@eqx.filter_jit
def _fitted(
    flow: _Flow | None,
    seen: _Seen,
    sines: BoxSines,
    maps: Float[Array, "map y x"],
    edges: Float[Array, "map y x"],
    mean: Float[Array, "y x"],
    variance: Float[Array, " mode"],
    rate: Float[Array, " mode"],
    state_of: Callable[[Float[Array, "y x"]], PyTree],
    clock: _Clock,
    with_covariance: bool,
) -> _Fit:
    """The fit at the time of each map, with the flow around ``maps``."""
    size, intervals = len(variance), len(maps) - 1
    if flow is None:
        carry = jnp.broadcast_to(
            jnp.eye(size, dtype=maps.dtype), (intervals, size, size)
        )
        shift = jnp.zeros((intervals * clock.blocks, size), maps.dtype)
    else:
        nodes = sines.on_nodes().astype(maps.dtype)
        carry = _carried(flow, nodes, sines, mean + maps, state_of, clock)
        shift = _shifted(flow, nodes, sines, maps, edges, mean, carry, state_of, clock)
    fit = _smoothed(
        carry,
        shift,
        variance,
        rate * clock.dt,
        seen,
        clock.blocks,
        with_covariance=with_covariance,
    )
    amplitudes = finite(fit.amplitudes[:: clock.blocks], "flow_smoother")
    return fit._replace(amplitudes=amplitudes.astype(maps.dtype))


def _read_amplitudes(
    sines: BoxSines, nodes: Float[Array, "node mode"], level: Float[Array, "y x"]
) -> Float[Array, " mode"]:
    """The amplitudes of a map that vanishes on the edges: Φᵀ x dy dx, no ghosts."""
    cell = (sines.y[1] - sines.y[0]) * (sines.x[1] - sines.x[0])
    inside = level.at[-1, :].set(0.0).at[:, -1].set(0.0)
    return cell * einx.dot("node mode, node -> mode", nodes, inside.ravel())


def _field_of(state: PyTree) -> Array:
    (field,) = jax.tree.leaves(state)
    return field


def _carried(
    flow: _Flow,
    nodes: Float[Array, "node mode"],
    sines: BoxSines,
    level: Float[Array, "map y x"],
    state_of: Callable[[Float[Array, "y x"]], PyTree],
    clock: _Clock,
) -> Float[Array, "interval mode mode"]:
    """P, what a block makes of each sine, on the sines, between two maps.

    A call of the model may first give nodes back to its maps, as `SeaLevelQG` does
    with the vorticity beside the edges, which takes a part R of a sine away once
    however many steps follow. The derivative of a call of one step is therefore
    I + R + A, and that of a block of n steps R + (I + A)ⁿ. A power of the whole
    derivative would take R n times, and wear the sines down.
    """
    middle = 0.5 * (level[:-1] + level[1:])
    still = jnp.eye(nodes.shape[1], dtype=level.dtype)

    def moved(model: Any, interval: Array, length: ScalarLike) -> Array:
        """The derivative of one step around the map at noon, on the sines."""
        noon = (interval + 0.5) * clock.blocks * clock.dt

        def run(start: Array) -> Array:
            return _field_of(model.step(state_of(start), length, t0=noon))

        _, push = jax.linearize(run, middle[interval])

        def column(sine: Array) -> Array:
            return _read_amplitudes(sines, nodes, push(sine.reshape(level.shape[1:])))

        columns = jax.lax.map(column, nodes.T, batch_size=32)
        return einx.rearrange("sine mode -> mode sine", columns)

    # R does not depend on the flow, and is what a step of no length leaves
    first = jnp.asarray(0)
    given_back = moved(flow.short, first, 0.0) - still
    beside_edges = given_back
    if flow.open_water is not None:
        beside_edges = moved(flow.open_water, first, 0.0) - still

    def of_one(interval: Array) -> Array:
        flown = moved(flow.short, interval, clock.dt / clock.substeps) - given_back
        return beside_edges + jnp.linalg.matrix_power(flown, clock.substeps)

    return jax.lax.map(of_one, jnp.arange(len(middle)))


def _shifted(
    flow: _Flow,
    nodes: Float[Array, "node mode"],
    sines: BoxSines,
    maps: Float[Array, "map y x"],
    edges: Float[Array, "map y x"],
    mean: Float[Array, "y x"],
    carry: Float[Array, "interval mode mode"],
    state_of: Callable[[Float[Array, "y x"]], PyTree],
    clock: _Clock,
) -> Float[Array, "block mode"]:
    """c, what a block of the model makes of the maps, beyond P."""
    edge = _every_block(edges, clock.blocks)
    held = _every_block(maps, clock.blocks) - edge

    def of_one(block: Array) -> Array:
        start = _read_amplitudes(sines, nodes, held[block])
        inside = einx.dot("node mode, mode -> node", nodes, start)
        level = mean + edge[block] + inside.reshape(mean.shape)
        state = flow.model.step(state_of(level), clock.dt, t0=block * clock.dt)
        moved = _read_amplitudes(
            sines, nodes, _field_of(state) - mean - edge[block + 1]
        )
        return moved - einx.dot(
            "mode sine, sine -> mode", carry[block // clock.blocks], start
        )

    return jax.lax.map(of_one, jnp.arange(len(edge) - 1))


def _smoothed(
    carry: Float[Array, "interval mode mode"],
    shift: Float[Array, "step mode"],
    variance: Float[Array, " mode"],
    rate: Float[Array, " mode"],
    seen: _Seen,
    blocks: int,
    *,
    with_covariance: bool = False,
) -> _Fit:
    """w at every block given the points of all of them, with a block as unit of time.

    The covariance of (w, v) is kept as Σ_w, Σ_wv and Σ_v. gaussx's
    ``bryson_frazier_smoother`` gives the same means from a filter on (w, v) together,
    which keeps two matrices of twice the size for every block.

    The covariance given all the points is Σ − Σ M Σ, with Σ that of the filter before
    it reads the block. The pass back carries M, what the points of this block and of
    the later ones tell, beside the pull that it carries for the mean:

        M_b = Hᵀ Σ_y⁻¹ H + (I − G H)ᵀ Fᵀ M_b+1 F (I − G H),    G = Σ Hᵀ Σ_y⁻¹.

    H reads w alone, so M is three blocks too. It is kept at the maps only.
    """
    kind = carry.dtype
    keep = jnp.exp(-rate)
    # at rest, and what a block without a flow would forget. With r = 2λ Δt that is
    # σ² (1 − e⁻ʳ (1 + r + r²/2)) for w, an incomplete gamma function, which keeps its
    # digits where r is small
    rest_w, rest_wv, rest_v = variance, rate * variance, 2.0 * rate**2 * variance
    added = tuple(
        jnp.diag(rest * gammainc(order, 2.0 * rate)).astype(kind)
        for order, rest in ((3.0, rest_w), (2.0, rest_wv), (1.0, rest_v))
    )
    kept = einx.multiply("mode, other -> mode other", keep, keep).astype(kind)
    zero = jnp.zeros_like(variance)
    # one step more than there are, whose result no block reads
    last = len(carry) - 1
    shift = jnp.concatenate([shift, jnp.zeros_like(shift[:1])])

    def forward(state: Any, inputs: Any) -> tuple[Any, Any]:
        level, slope, cov_w, cov_wv, cov_v = state
        block, moved_by, points = inputs
        # --- the points of the block ---
        at = points.sines.astype(kind)
        seen_w, seen_v = cov_w @ at.T, cov_wv.T @ at.T
        inner = (at @ seen_w).astype(points.misfit.dtype) + jnp.diag(points.variance)
        factor = jnp.linalg.cholesky(inner)
        misfit = points.misfit - points.sines @ level
        weights = cho_solve((factor, True), misfit)
        before = (level, cov_w, cov_wv, factor, weights)
        # a row that pads has no misfit and a variance of one, so only the count of
        # the points has to leave it out
        evidence = -0.5 * (
            misfit @ weights
            + cholesky_logdet(factor)
            + jnp.sum(points.held) * jnp.log(2.0 * jnp.pi)
        )
        level, slope = level + seen_w @ weights, slope + seen_v @ weights
        gain_w, gain_v = (
            cho_solve((factor, True), each.T).astype(kind) for each in (seen_w, seen_v)
        )
        cov_w = cov_w - seen_w @ gain_w
        cov_wv = cov_wv - seen_w @ gain_v
        cov_v = cov_v - seen_v @ gain_v
        # --- one block on ---
        flow = carry[jnp.minimum(block // blocks, last)]
        level = keep * (flow @ level + moved_by + slope)
        slope = keep * slope
        across = flow @ cov_wv
        cov_w = kept * (flow @ cov_w @ flow.T + across + across.T + cov_v) + added[0]
        cov_wv = kept * (across + cov_v) + added[1]
        cov_v = kept * cov_v + added[2]
        return (level, slope, 0.5 * (cov_w + cov_w.T), cov_wv, cov_v), (
            before,
            evidence,
        )

    def backward(state: Any, inputs: Any) -> tuple[Any, Any]:
        pull_w, pull_v = state
        block, points, (level, cov_w, cov_wv, factor, weights) = inputs
        at = points.sines
        told = at @ (cov_w @ pull_w + cov_wv @ pull_v)
        pull_w = pull_w + at.T @ (weights - cho_solve((factor, True), told))
        found = level + cov_w @ pull_w + cov_wv @ pull_v
        # --- one block back ---
        pull_w, pull_v = keep * pull_w, keep * pull_v
        pull_v = pull_w + pull_v
        flow = carry[jnp.maximum(block - 1, 0) // blocks]
        return (flow.T @ pull_w, pull_v), found

    def informed(state: Any, inputs: Any) -> tuple[Any, None]:
        """One block of the pass back for the covariance."""
        (told_w, told_wv, told_v), kept_covs = state
        block, points, (_, cov_w, cov_wv, factor, _) = inputs
        at = points.sines.astype(kind)
        # --- the points of the block: M = N + Hᵀ (K + K C K) H − U K H − (U K H)ᵀ ---
        # with N what the later blocks tell, K = Σ_y⁻¹, U = N Σ Hᵀ and C = H Σ U
        seen_w, seen_v = cov_w @ at.T, cov_wv.T @ at.T
        again_w = told_w @ seen_w + told_wv @ seen_v
        again_v = told_wv.T @ seen_w + told_v @ seen_v
        inner = seen_w.T @ again_w + seen_v.T @ again_v
        read = cho_solve((factor, True), at).astype(kind)
        cross = again_w @ read
        told_w = told_w + at.T @ read + read.T @ inner @ read - cross - cross.T
        told_wv = told_wv - read.T @ again_v.T
        # --- the covariance at a map ---

        def given_all(covs: Array) -> Array:
            half = cov_w @ told_wv @ cov_wv.T
            less = cov_w @ told_w @ cov_w + half + half.T + cov_wv @ told_v @ cov_wv.T
            return covs.at[block // blocks].set(cov_w - 0.5 * (less + less.T))

        kept_covs = jax.lax.cond(
            block % blocks == 0, given_all, lambda covs: covs, kept_covs
        )
        # --- one block back ---
        flow = carry[jnp.maximum(block - 1, 0) // blocks]
        told_w, told_wv, told_v = kept * told_w, kept * told_wv, kept * told_v
        both = told_w + told_wv
        told_v = both + told_wv.T + told_v
        told_w = flow.T @ told_w @ flow
        return ((told_w, flow.T @ both, told_v), kept_covs), None

    rest = tuple(jnp.diag(each).astype(kind) for each in (rest_w, rest_wv, rest_v))
    count = jnp.arange(len(shift))
    _, (before, evidence) = jax.lax.scan(
        forward, (zero, zero, *rest), (count, shift, seen)
    )
    _, found = jax.lax.scan(backward, (zero, zero), (count, seen, before), reverse=True)
    covariances = None
    if with_covariance:
        size = len(variance)
        start = (
            (jnp.zeros((size, size), kind),) * 3,
            jnp.zeros((len(carry) + 1, size, size), kind),
        )
        (_, covariances), _ = jax.lax.scan(
            informed, start, (count, seen, before), reverse=True
        )
    return _Fit(found, jnp.sum(evidence), covariances)
