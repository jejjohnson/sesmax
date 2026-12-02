"""Observations at places and times, and the operator ``h = m ∘ L ∘ o``."""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.tree_util as jtu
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
