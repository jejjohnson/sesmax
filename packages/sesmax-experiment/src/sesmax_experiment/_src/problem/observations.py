"""Observations at places and times, and the operator ``h = m ∘ L ∘ o``."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.tree_util as jtu
import numpy as np
from functax.geometry import Axis, Points, RectilinearGrid
from functax.interp import Linear, Plan, Policies, Scheme
from jaxtyping import Array, Bool, Float, PyTree

from sesmax_core.component import Observable
from sesmax_experiment._src.components import components


#: A tap on land holds NaN, and the reading drops it and renormalises the row.
POLICIES = Policies(missing="renormalise")


class PointObservations(eqx.Module):
    """``y_i`` at ``(s_i, t_i)``: observations scattered in space and time.

    Each row is one value, at a place ``coords[i]`` (in the order of the
    observable's dims, ``(y, x)`` on a C-grid) and a time ``times[i]``. A row
    with ``valid`` False carries no weight, so a set is padded to a fixed
    count and a new pass of a satellite does not compile again. The
    observation operator is ``h = m ∘ L ∘ o``: the observable ``o`` names a
    field of the model, the reading ``L`` (a functax ``scheme``, blended in
    time by ``in_time``) takes it to the places and times, and the
    ``instrument`` ``m`` takes the values read to what is measured.

    The factorisation holds only for an instrument that is linear between
    the field and its footprint, such as an altimeter, whose value at a point
    is the field read at that point. An instrument that applies a nonlinear
    map to each fine cell before it averages over its footprint does not fit,
    because the average of the map is not the map of the average. radtrax's
    ``RadianceObservationModel.forward`` is that case in its default form,
    which takes ``exp(-δτ)`` per fine pixel before the point-spread function
    and the ground-sample average. Give such an instrument to the plain
    ``Observations`` with its ``operator`` callable instead.

    Attributes:
        values: The observations ``y``, shape ``(N_y,)``.
        std: Their standard deviation ``sigma_eps``, broadcast to ``values``.
        coords: The places, shape ``(N_y, D_s)``.
        times: The times, shape ``(N_y,)``.
        valid: Which rows count, shape ``(N_y,)``.
        observable: ``o``: a name a component registers (``"ssh"``), or an
            ``Observable``.
        scheme: ``L`` in space and time, a functax scheme (``Linear()``).
        in_time: ``"linear"`` blends the two saved steps around ``t_i``;
            ``"nearest"`` takes the nearer one.
        instrument: ``m``, from the ``(N_y,)`` values read to what is
            measured, or ``None`` for the identity.
    """

    values: Float[Array, " obs"]
    std: Float[Array, "*broadcast"] = eqx.field(converter=jnp.asarray)
    coords: Float[Array, "obs space"]
    times: Float[Array, " obs"]
    valid: Bool[Array, " obs"]
    observable: str | Observable
    scheme: Scheme = eqx.field(static=True, default_factory=Linear)
    in_time: Literal["linear", "nearest"] = eqx.field(static=True, default="linear")
    instrument: Callable[[Float[Array, " obs"]], Float[Array, " obs"]] | None = None

    def __check_init__(self) -> None:
        if self.in_time not in ("linear", "nearest"):
            raise ValueError(f"in_time is 'linear' or 'nearest', not {self.in_time!r}")


def track_observations(
    tracks: Sequence[Mapping[Any, Any]],
    *,
    value: str,
    std: float,
    start: np.datetime64 | str,
    length: float,
    place: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]],
    box: tuple[tuple[float, float], tuple[float, float]],
    block: float | None = None,
    observable: str | Observable = "ssh",
    names: tuple[str, str, str] = ("time", "lon", "lat"),
) -> PointObservations:
    """Along-track values of several satellites as one set of point observations.

    A track is anything indexed by name, such as an open ``xarray.Dataset``, with one
    value per time. The points of all the tracks inside the window and the box are
    joined in the order given, and a value that is not finite is left out.

    With ``block`` each point moves to the nearest multiple of ``block``, as the
    reduced-order 4D-Var of Le Guillou et al. groups the passes: a model that saves its
    state at the end of each block is then read at a saved time. A point nearest to
    the start of the window is left out, because it sees the state before any step.

    Args:
        tracks: One track per satellite.
        value: The name of what is observed, such as ``"ssh_model"``.
        std: The standard deviation of the observation error, in the units of the value.
        start: The date of the start of the window, t = 0.
        length: The length of the window (s).
        place: From longitudes and latitudes (degrees) to the ``(y, x)`` of the grid.
        box: ``((y_min, y_max), (x_min, x_max))``, the points to keep.
        block: The length of a block (s), or ``None`` for the times as they are.
        observable: What the values are of, a name a component registers or an
            ``Observable``.
        names: The names of the time, the longitude and the latitude.

    Returns:
        The observations, with times in seconds since ``start``.

    Raises:
        ValueError: If no point is left.

    Examples:
        Two points, an hour and five hours into the day, on a plane in degrees. In
        blocks of six hours the first belongs to the start:

        >>> import numpy as np
        >>> track = {
        ...     "time": np.array(
        ...         ["2012-10-01T01", "2012-10-01T05"], "datetime64[ns]"
        ...     ),
        ...     "lon": np.array([300.0, 301.0]),
        ...     "lat": np.array([38.0, 39.0]),
        ...     "ssh": np.array([0.1, 0.2]),
        ... }
        >>> observations = track_observations(
        ...     [track],
        ...     value="ssh",
        ...     std=0.01,
        ...     start="2012-10-01",
        ...     length=86400.0,
        ...     place=lambda lon, lat: (lat, lon),
        ...     box=((33.0, 43.0), (295.0, 305.0)),
        ...     block=21600.0,
        ... )
        >>> observations.times.tolist(), observations.coords.tolist()
        ([21600.0], [[39.0, 301.0]])
    """
    origin = np.datetime64(start)
    (south, north), (west, east) = box
    kept: list[np.ndarray] = []
    for track in tracks:
        date, lon, lat, seen = (
            np.ravel(np.asarray(track[name])) for name in (*names, value)
        )
        times = (date.astype("datetime64[ns]") - origin) / np.timedelta64(1, "s")
        keep = (times >= 0.0) & (times <= length) & np.isfinite(seen)
        if block is not None:
            times = block * np.round(times / block)
        y, x = place(lon, lat)
        inside = (y >= south) & (y <= north) & (x >= west) & (x <= east)
        # a block's time may round to the start, or past the end of a partial block
        keep = keep & inside & (times > 0.0) & (times <= length)
        kept.append(np.stack([times, y, x, seen], axis=-1)[keep])
    points = np.concatenate(kept) if kept else np.zeros((0, 4))
    if len(points) == 0:
        raise ValueError("track_observations: no point is inside the window and box")
    return PointObservations(
        values=jnp.asarray(points[:, 3]),
        std=std,
        coords=jnp.asarray(points[:, 1:3]),
        times=jnp.asarray(points[:, 0]),
        valid=jnp.ones(len(points), dtype=bool),
        observable=observable,
        in_time="linear" if block is None else "nearest",
    )


def find_observable(name: str, model: PyTree) -> Observable:
    """The observable ``name`` that a registered component offers for ``model``.

    Raises:
        KeyError: If no component offers it.
    """
    offered: dict[str, Observable] = {}
    for component in components().values():
        if component.observables is not None:
            offered.update(component.observables(model))
    if name not in offered:
        raise KeyError(
            f"no component offers the observable {name!r} for a "
            f"{type(model).__name__}; offered: {sorted(offered)}"
        )
    return offered[name]


class PointReading(eqx.Module):
    """``h = m ∘ L ∘ o`` on a saved window, for one set of point observations.

    ``L`` is one functax plan over time and space: its source is the grid of
    the field's own point with the window's step times in front, so it reads
    the place and blends the two steps around each time at once. A tap on
    land holds NaN, which the plan drops while it renormalises its row; a
    row with no wet tap, outside the window or not ``valid`` has no weight.

    Attributes:
        observations: The observations.
        observable: ``o``, resolved.
        step_times: The times of the saved states, ``window.times``.
    """

    observations: PointObservations
    observable: Observable
    step_times: Float[Array, " time"]

    def _plan(
        self, state: PyTree
    ) -> tuple[Plan, Bool[Array, "*field"] | None, Bool[Array, " obs"]]:
        """The plan for the field of ``state``, its wet points and the rows' weight."""
        located = jax.eval_shape(self.observable.read, state)
        at = located.loc
        axes = tuple(Axis(self.observable.grid.coords(d, at=at)) for d in located.dims)
        source = RectilinearGrid((Axis(self.step_times), *axes))
        times = self.observations.times
        if self.observations.in_time == "nearest":
            first, last = self.step_times[0], self.step_times[-1]
            # the nearer saved time, so a snapped time is a node exactly; the
            # saved times need not be evenly spaced
            index = jnp.argmin(jnp.abs(times[:, None] - self.step_times), axis=1)
            snapped = self.step_times[index]
            times = jnp.where((times >= first) & (times <= last), snapped, times)
        places = jnp.concatenate([times[:, None], self.observations.coords], axis=1)
        plan = self.observations.scheme.plan(source, Points(places), policies=POLICIES)
        wet = None if self.observable.mask is None else self.observable.mask.wet(at=at)
        # a row is supported where reading a field of ones, NaN on land, is finite
        ones = jnp.ones((self.step_times.shape[0], *located.data.shape))
        if wet is not None:
            ones = jnp.where(wet, ones, jnp.nan)
        weight = self.observations.valid & jnp.isfinite(plan(ones.reshape(-1)))
        return plan, wet, weight

    def weight(self, state: PyTree) -> Bool[Array, " obs"]:
        """Which rows carry weight: ``valid``, inside the window and with a wet tap.

        Args:
            state: A state of the model; only its structure is read.

        Returns:
            The weight of each row, shape ``(N_y,)``.
        """
        return self._plan(state)[2]

    def __call__(self, trajectory: PyTree) -> Float[Array, " obs"]:
        """``h(x_1 .. x_T)``, NaN at the rows with no weight.

        Args:
            trajectory: The states after each step of the window, stacked
                along a leading axis.

        Returns:
            The values ``m(L o(x))`` at the observations, shape ``(N_y,)``.
        """
        first = jtu.tree_map(lambda leaf: leaf[0], trajectory)
        plan, wet, weight = self._plan(first)
        fields = jax.vmap(lambda state: self.observable.read(state).data)(trajectory)
        if wet is not None:
            fields = jnp.where(wet, fields, jnp.nan)
        read = plan(fields.reshape(-1))
        # zero, not NaN, into the instrument, so its gradient stays finite
        read = jnp.where(weight, read, 0.0)
        if self.observations.instrument is not None:
            read = self.observations.instrument(read)
        return jnp.where(weight, read, jnp.nan)


def observation_operator(
    observations: PointObservations, model: PyTree, window: PyTree
) -> PointReading:
    """``h = m ∘ L ∘ o`` on a saved window: ``(T, ...)`` in each field to ``(N_y,)``.

    The observable is looked up by name among the registered components
    (``Component.observables``) unless it is given. The plan is built from
    the coordinates of the field's own point (``grid.coords(axis, at=)``),
    the places and times of the observations and ``missing="renormalise"``,
    so land and the half-cell offset of a C-grid are handled. It is linear
    in the field, so its adjoint is the plan's.

    Args:
        observations: The observations.
        model: The model whose observable is read.
        window: The window the states are saved on, at ``window.times``.

    Returns:
        A callable from the stacked states of the window to the ``(N_y,)``
        values at the observations, NaN at a row with no weight; its
        ``weight(state)`` says which rows carry weight.

    Raises:
        KeyError: If the observable is a name no component offers.
    """
    observable = observations.observable
    if isinstance(observable, str):
        observable = find_observable(observable, model)
    return PointReading(
        observations=observations,
        observable=observable,
        step_times=window.times,
    )
