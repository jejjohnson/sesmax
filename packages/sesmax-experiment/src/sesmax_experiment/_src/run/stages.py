"""The stages of a chunk that are sesmax's: advance the model, ask the monitors."""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import math
import time
from collections.abc import Sequence
from typing import Any

import diffrax as dfx
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.tree_util as jtu
import numpy as np
from pipekit_ops import Operator, StatefulOperator

from sesmax_core import Model
from sesmax_experiment._src.monitor import ChunkInfo, Monitor
from sesmax_experiment._src.run.frame import ChunkFrame, RunStopped
from sesmax_experiment._src.run.timeline import Timeline


# A ratio this close above a whole number of steps is that number.
_STEP_SLACK = 1e-9


def n_steps(t0: float, t1: float, dt: float) -> int:
    """The steps of ``dt`` between two times, the last of which may be shorter.

    ``(t1 - t0) / dt`` rounded up, unless it is a whole number but for rounding.

    Args:
        t0: Start.
        t1: End.
        dt: The step, positive.

    Returns:
        At least one.
    """
    return max(1, math.ceil((t1 - t0) / dt - _STEP_SLACK))


def solver_stats(solution: dfx.Solution) -> dict[str, Any]:
    """A solution's statistics as host numbers, as far as there are any.

    For a solution of several members the counts are those of the member that
    took the most steps, and the result is successful only if every member's is.
    """
    out: dict[str, Any] = {}
    for key in ("num_steps", "num_accepted_steps", "num_rejected_steps"):
        value = (solution.stats or {}).get(key)
        if value is not None:
            with contextlib.suppress(TypeError, ValueError):
                out[key] = int(np.max(np.asarray(value)))
    with contextlib.suppress(Exception):
        successful = solution.result == dfx.RESULTS.successful
        out["result_successful"] = bool(np.all(np.asarray(successful)))
    return out


@eqx.filter_jit
def _advance_members(
    model: Model, states: Any, t0: Any, t1: Any, settings: dict[str, Any]
) -> dfx.Solution:
    """One chunk of every member, as one compiled call over the leading axis."""

    def advance(state: Any) -> dfx.Solution:
        return model.integrate(state, t0, t1, saveat=dfx.SaveAt(t1=True), **settings)

    return eqx.filter_vmap(advance)(states)


def member(state: Any, index: int) -> Any:
    """The state of one member of an ensemble's state."""
    return jtu.tree_map(lambda x: x[index], state)


class AdvanceChunk(StatefulOperator):
    """Integrate a model from one edge of a timeline to the next.

    The carried state is the index of the chunk. With a fixed ``dt`` the number of
    steps is stated (:func:`n_steps`), because ``(t1 - t0) / dt`` rounds up in some
    chunks and down in others, and the discretisation would depend on where the
    chunks fall. A ``stepsize_controller`` sets its own steps.

    With ``members`` the state holds that many members on a leading axis, and the
    chunk is mapped over it, in one compiled call.

    Args:
        model: The model.
        timeline: The times.
        dt: The step, or the first one of a ``stepsize_controller``.
        integrate_kwargs: Passed to ``Model.integrate``.
        members: The members on the leading axis of the state, or ``None`` for
            one state.
    """

    __config_mixin_auto__ = False
    forbid_in_yaml = True

    def __init__(
        self,
        model: Model,
        timeline: Timeline,
        dt: float,
        integrate_kwargs: dict[str, Any] | None = None,
        members: int | None = None,
    ) -> None:
        self.model = model
        self.timeline = timeline
        self.dt = dt
        self.integrate_kwargs = dict(integrate_kwargs or {})
        self.members = members

    def _settings(self, t0: float, t1: float) -> dict[str, Any]:
        settings = dict(self.integrate_kwargs)
        if "stepsize_controller" in settings:
            return {"dt": self.dt, **settings}
        steps = n_steps(t0, t1, self.dt)
        settings["stepsize_controller"] = dfx.StepTo(ts=jnp.linspace(t0, t1, steps + 1))
        settings["max_steps"] = steps
        return {"dt": None, **settings}

    def _apply(self, frame: ChunkFrame, index: int) -> tuple[ChunkFrame, int]:
        t0, t1 = (float(t) for t in self.timeline.edges[index : index + 2])
        start = time.perf_counter()
        settings = self._settings(t0, t1)
        if self.members is None:
            solution = self.model.integrate(
                frame.state, t0, t1, saveat=dfx.SaveAt(t1=True), **settings
            )
            last = jtu.tree_map(lambda x: x[-1], solution.ys)
        else:
            start_t, end_t = (jnp.asarray(t, jnp.result_type(float)) for t in (t0, t1))
            solution = _advance_members(
                self.model, frame.state, start_t, end_t, settings
            )
            last = jtu.tree_map(lambda x: x[:, -1], solution.ys)
        state = jax.block_until_ready(last)
        info = ChunkInfo(
            index=index,
            n_chunks=self.timeline.n_chunks,
            t0=t0,
            t1=t1,
            wall_seconds=time.perf_counter() - start,
            is_snapshot=index + 1 in self.timeline.snapshots,
            stats=solver_stats(solution),
        )
        return ChunkFrame(state=state, info=info), index + 1


@dataclasses.dataclass
class _Asked:
    """What the monitors said of one state: their numbers, and a stop if any."""

    metrics: dict[str, float] = dataclasses.field(default_factory=dict)
    messages: list[str] = dataclasses.field(default_factory=list)
    reason: str | None = None
    resumable: bool = True
    complete: bool = True


def _ask(
    monitors: Sequence[Monitor], model: Model, state: Any, info: ChunkInfo
) -> _Asked:
    """Ask every monitor; the first reason counts.

    The stop is complete only if every monitor that asks for one says the run is
    complete, and resumable only if each says complete or resumable.
    """
    asked = _Asked()
    for monitor in monitors:
        verdict = monitor.on_chunk_end(model, state, info)
        asked.metrics |= {f"{monitor.name}.{k}": v for k, v in verdict.metrics.items()}
        asked.messages += [f"[{monitor.name}] {text}" for text in verdict.messages]
        if verdict.terminate:
            asked.reason = asked.reason or f"monitor {monitor.name!r}: {verdict.reason}"
            asked.resumable = asked.resumable and (
                verdict.resumable or verdict.complete
            )
            asked.complete = asked.complete and verdict.complete
    return asked


class RunMonitors(Operator):
    """Ask every monitor about a frame, and stop the run if one wants to.

    Every monitor is asked before the run stops, so the metrics of a stopped chunk
    are complete. The first reason counts. The stop is complete only if every
    monitor that asks for one says the run is complete, and resumable only if each
    says the run is complete or resumable: one failure among them is a failure.

    With ``members`` each member has its own copy of every monitor whose
    ``per_member`` is true (the default), asked about its own state. A member that
    fails is masked: its state is held at its last good value and the others go
    on. The run stops when every member has failed, or when every member left asks
    for a resumable or complete stop. A monitor with ``per_member = False``, one
    that reads no state such as ``WatchdogMonitor``, is asked once per chunk about
    the whole ensemble. The frame records the survival fraction, the share of
    members that have not failed, as ``members.survival``; the numbers of the
    per-member monitors are not recorded.

    Args:
        model: The model the monitors see.
        monitors: The monitors.
        members: The members on the leading axis of the state, or ``None`` for
            one state.

    Raises:
        RunStopped: If a monitor asks to terminate.
    """

    __config_mixin_auto__ = False
    forbid_in_yaml = True

    def __init__(
        self, model: Model, monitors: Sequence[Monitor], members: int | None = None
    ) -> None:
        self.model = model
        self.monitors = tuple(monitors)
        self.members = members
        each = [m for m in self.monitors if getattr(m, "per_member", True)]
        self._whole = tuple(m for m in self.monitors if m not in each)
        self._each = tuple(
            tuple(copy.deepcopy(m) for m in each) for _ in range(members or 0)
        )
        self._alive = np.ones(members or 0, dtype=bool)
        self._good: Any = None

    def start(self, state0: Any, *, spec: Any = None) -> None:
        """Start the monitors, each member's with its own state."""
        if self.members is None:
            for monitor in self.monitors:
                monitor.on_run_start(self.model, state0, spec=spec)
            return
        self._good = state0
        for monitor in self._whole:
            monitor.on_run_start(self.model, state0, spec=spec)
        host = jtu.tree_map(np.asarray, state0)
        for index, monitors in enumerate(self._each):
            for monitor in monitors:
                monitor.on_run_start(self.model, member(host, index), spec=spec)

    def end(self, state: Any, *, ok: bool) -> None:
        """End the monitors, each member's with its own state."""
        if self.members is None:
            for monitor in self.monitors:
                monitor.on_run_end(self.model, state, ok=ok)
            return
        host = jtu.tree_map(np.asarray, state)
        for index, monitors in enumerate(self._each):
            for monitor in monitors:
                monitor.on_run_end(self.model, member(host, index), ok=ok)
        for monitor in self._whole:
            monitor.on_run_end(self.model, state, ok=ok)

    def _apply(self, frame: ChunkFrame) -> ChunkFrame:
        if self.members is not None:
            return self._apply_members(frame)
        asked = _ask(self.monitors, self.model, frame.state, frame.info)
        frame = dataclasses.replace(
            frame,
            metrics=dict(frame.metrics) | asked.metrics,
            messages=(*frame.messages, *asked.messages),
        )
        if asked.reason is not None:
            raise RunStopped(
                asked.reason,
                frame,
                resumable=asked.resumable,
                complete=asked.complete,
            )
        return frame

    def _apply_members(self, frame: ChunkFrame) -> ChunkFrame:
        whole = _ask(self._whole, self.model, frame.state, frame.info)
        messages = [*frame.messages, *whole.messages]
        host = jtu.tree_map(np.asarray, frame.state)
        stops: list[_Asked] = []
        failure: str | None = None
        for index in np.flatnonzero(self._alive):
            asked = _ask(self._each[index], self.model, member(host, index), frame.info)
            messages += [f"[member {index}] {text}" for text in asked.messages]
            if asked.reason is None:
                continue
            if asked.resumable:
                stops.append(asked)
                continue
            self._alive[index] = False
            failure = f"member {index} failed: {asked.reason}"
            messages.append(f"[members] {failure}")
        state = frame.state
        if not self._alive.all():
            # A failed member is held at its last good state.
            alive = jnp.asarray(self._alive)
            state = jtu.tree_map(
                lambda new, old: jnp.where(
                    alive.reshape((-1,) + (1,) * (new.ndim - 1)), new, old
                ),
                state,
                self._good,
            )
        self._good = state
        survival = float(self._alive.mean())
        frame = dataclasses.replace(
            frame,
            state=state,
            metrics=dict(frame.metrics)
            | whole.metrics
            | {"members.survival": survival},
            messages=tuple(messages),
        )
        if not self._alive.any():
            raise RunStopped(f"every member failed; the last: {failure}", frame)
        if whole.reason is not None:
            raise RunStopped(
                whole.reason,
                frame,
                resumable=whole.resumable,
                complete=whole.complete,
            )
        if len(stops) == int(self._alive.sum()):
            raise RunStopped(
                f"every member asks to stop; the first: {stops[0].reason}",
                frame,
                resumable=True,
                complete=all(asked.complete for asked in stops),
            )
        return frame
