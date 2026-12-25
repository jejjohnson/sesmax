"""Run a spec and write its artifacts: simulate, spinup and restart."""

from __future__ import annotations

import dataclasses
import json
import os
import shutil
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import equinox as eqx
import jax
import numpy as np
import paramax
from loguru import logger
from pipekit_experiment import FanoutWriter, JSONLWriter, MetricWriter
from pipekit_ops import Branch, Const, Identity, Lambda, Operator, Tap

from sesmax_core import Accumulated, Model, io
from sesmax_core.component import BuiltRun, Component
from sesmax_core.fields import values
from sesmax_core.operators import ModelOp
from sesmax_experiment._src.components import find_model
from sesmax_experiment._src.monitor import (
    BaseMonitor,
    ChunkInfo,
    Monitor,
    MonitorVerdict,
    default_monitors,
)
from sesmax_experiment._src.run.chunks import run_chunks
from sesmax_experiment._src.run.frame import ChunkFrame, RunStopped
from sesmax_experiment._src.run.schedules import at_snapshots
from sesmax_experiment._src.run.timeline import Timeline, _multiples
from sesmax_experiment._src.sim.artifacts import (
    SnapshotStore,
    code_provenance,
    flat_diagnostics,
    manifest,
    means_dataset,
    output_dataset,
    run_attrs,
    state_dataset,
    write_json,
)
from sesmax_experiment._src.sim.checkpoints import (
    DIRECTORY,
    Checkpointing,
    CheckpointStore,
    checkpoint_stage,
    remove_stale,
    resolve,
)
from sesmax_experiment._src.sim.checks import (
    asks_for_metrics,
    postflight,
    preflight,
)
from sesmax_experiment._src.sim.progress import (
    start_run_log,
    stop_run_log,
)
from sesmax_experiment._src.sim.record import HealthRecord
from sesmax_experiment._src.sim.report import chunk_line
from sesmax_experiment._src.sim.spec import (
    RunSpec,
    dump_yaml,
    load_yaml,
    stepper_kwargs,
)
from sesmax_experiment._src.sim.units import (
    field_units,
    format_time_seconds,
    format_wallclock,
)


Mode = Literal["simulate", "spinup", "restart"]
Status = Literal["finished", "stopped"]


class IntegrationDivergedError(RuntimeError):
    """A run was halted, because its state stopped making sense.

    The most common cause is a time step too large for the grid spacing and the
    fastest wave of the model.
    """


@dataclasses.dataclass(frozen=True)
class SimulationResult:
    """What a run wrote.

    Args:
        output_dir: The directory.
        status: ``"finished"``, also when a monitor ended it early as complete, or
            ``"stopped"`` if a monitor stopped it resumably.
        snapshots_path: The snapshots, or ``None`` if there are none.
        final_state_path: The final state, or ``None`` if it stopped resumably.
        metrics_path: The metrics, or ``None`` if there are none.
        checkpoint_path: The newest checkpoint, which a restart reads, or ``None``.
        wallclock_seconds: How long the integration took.
        n_steps: The steps the solver took.
        state: The last state.
    """

    output_dir: Path
    status: Status
    snapshots_path: Path | None
    final_state_path: Path | None
    metrics_path: Path | None
    checkpoint_path: Path | None
    wallclock_seconds: float
    n_steps: int
    state: Any


def build_run(
    spec: RunSpec, among: Mapping[str, Component] | None = None
) -> tuple[Component, BuiltRun]:
    """Build the model and the initial state of a spec.

    Args:
        spec: The spec.
        among: The components to look in; the installed ones by default.

    Returns:
        The component that offers the model, and the run it built.
    """
    component, build = find_model(spec.model.name, among)
    data = spec.to_dict()
    blocks = ("scenario", "model", "discretization")
    return component, build({key: data[key] for key in blocks if key in data})


def model_op(
    spec: RunSpec,
    *,
    dt: float | None = None,
    among: Mapping[str, Component] | None = None,
) -> tuple[ModelOp, Any]:
    """The model of a spec as a pipekit operator, and its initial state.

    Args:
        spec: The spec.
        dt: The step of the operator; the spec's by default.
        among: The components to look in; the installed ones by default.

    Returns:
        The operator, which advances a state by one step and drives a
        ``pipekit_cycle.Cycle``, and the state.
    """
    _, built = build_run(spec, among)
    step = spec.timestepping.dt if dt is None else dt
    return ModelOp(built.model, step), built.state0


def timeline_of(
    spec: RunSpec, *, only_final: bool = False, diagnostics_per_save: int = 1
) -> Timeline:
    """The times of a spec: a snapshot every ``save_interval``, and the end.

    A spec that writes ``output.zarr`` also ends a chunk at each of its writes,
    every ``output.every``.

    Args:
        spec: The spec.
        only_final: One snapshot, the end, beside the start.
        diagnostics_per_save: Chunks between two snapshots.

    Returns:
        The timeline.
    """
    times = spec.timestepping
    interval = times.t1 - times.t0 if only_final else times.save_interval
    # The chunks end at the writes of output.zarr too, which a spin-up has none of.
    every = None if only_final else _output_every(spec)
    chunk = interval if every is None else every
    timeline = Timeline.build(times.t0, times.t1, chunk=chunk, snapshot=interval)
    return timeline.subdivided(max(diagnostics_per_save, 1))


def _output_every(spec: RunSpec) -> float | None:
    """The cadence of ``output.zarr``, or ``None`` if the spec writes none."""
    if not spec.output.writes_output():
        return None
    every = spec.output.every
    return spec.timestepping.save_interval if every is None else float(every)


def _not_finite(state: Any) -> list[str]:
    """The fields that hold a NaN or an infinity, with how many."""
    bad = []
    for field in dataclasses.fields(state):
        array = np.asarray(values(getattr(state, field.name)))
        if count := int(np.sum(~np.isfinite(array))):
            bad.append(f"{field.name} ({count}/{array.size} non-finite)")
    return bad


def _assert_finite(frame: ChunkFrame) -> None:
    """Refuse a state that is not finite, whatever the monitors are."""
    if bad := _not_finite(frame.state):
        raise RunStopped("non-finite values in " + "; ".join(bad), frame)


def _diverged(mode: Mode, cause: Exception) -> IntegrationDivergedError:
    first = ""
    if isinstance(cause, RunStopped) and cause.frame.info.index < 0:
        first = "  The initial state was already non-finite.\n"
    return IntegrationDivergedError(
        f"{mode} integration halted: {cause}\n{first}"
        "  If the state became non-finite, the most common cause is a CFL "
        "violation: a time step too large for the grid spacing and the fastest "
        "wave. Refusing to write artifacts."
    )


@dataclasses.dataclass
class _Observers:
    """What looks at the frames of a run, beside its monitors."""

    model: Model
    units: dict[str, str]
    log: Any
    record: HealthRecord
    store: SnapshotStore | None
    steps: int = 0
    last: int = -1

    def chunk(self, frame: ChunkFrame) -> None:
        """After every chunk: the log and the record, once."""
        if frame.info.index <= self.last:
            return
        self.last = frame.info.index
        self.steps += int(frame.info.stats.get("num_steps", 0))
        self.line(frame)
        self.record(frame)

    def line(self, frame: ChunkFrame) -> None:
        """One line of the log."""
        self.log.debug(chunk_line(self.model, frame, self.units))

    def snapshot(self, frame: ChunkFrame) -> None:
        """At a snapshot, the start included."""
        _assert_finite(frame)
        if frame.info.index < 0:
            self.line(frame)
        if self.store is not None:
            self.store(frame)


def _same(frame: ChunkFrame) -> ChunkFrame:
    return frame


class _OnInner(BaseMonitor):
    """A monitor that sees the model and the state without their integrals."""

    def __init__(self, monitor: Monitor, model: Model) -> None:
        self.monitor, self.model = monitor, model
        self.name = monitor.name

    def on_run_start(self, model: Any, state0: Any, *, spec: Any) -> None:
        self.monitor.on_run_start(self.model, state0.state, spec=spec)

    def on_chunk_end(self, model: Any, state: Any, info: ChunkInfo) -> MonitorVerdict:
        return self.monitor.on_chunk_end(self.model, state.state, info)

    def on_run_end(self, model: Any, final_state: Any, *, ok: bool) -> None:
        self.monitor.on_run_end(self.model, final_state.state, ok=ok)


class _Means:
    """The means of ``output.means``: carried by the solve, written at snapshots.

    A window runs from one snapshot, or the start of the run, to the next. A
    checkpoint holds the state alone, so a run restarted between two snapshots
    starts its window at the restart.
    """

    def __init__(
        self,
        model: Model,
        state0: Any,
        names: Sequence[str],
        store: SnapshotStore,
        t0: float,
    ) -> None:
        quantities = {name: _quantity(model, state0, name) for name in names}
        self.model = Accumulated.create(model, quantities)
        self.store = store
        self.start = t0

    @staticmethod
    def inner(frame: ChunkFrame) -> ChunkFrame:
        """The frame with the model's own state."""
        return dataclasses.replace(frame, state=frame.state.state)

    def write(self, frame: ChunkFrame) -> None:
        """The means of the window that ends at a snapshot."""
        t = frame.info.t1
        if t > self.start:
            means = self.model.means(frame.state, t - self.start)
            self.store.append(means_dataset(means, time=t, start=self.start))
        self.start = t

    def reset(self, frame: ChunkFrame) -> ChunkFrame:
        """The frame with its integrals zero."""
        return dataclasses.replace(frame, state=self.model.reset(frame.state))


class _Outputs:
    """The fields and the observables of ``output.zarr``, written on their cadence.

    The writes fall at ``t0 + k every`` from the spec's start, and at its end, so a
    restart writes on the cadence of the run it continues.
    """

    def __init__(
        self,
        spec: RunSpec,
        component: Component,
        model: Model,
        state0: Any,
        store: SnapshotStore,
    ) -> None:
        output, times = spec.output, spec.timestepping
        state_fields = [field.name for field in dataclasses.fields(state0)]
        if missing := [name for name in output.fields if name not in state_fields]:
            raise ValueError(
                f"output.fields names {missing}, which are not fields of the state "
                f"({', '.join(state_fields)})"
            )
        offered = {} if component.observables is None else component.observables(model)
        if missing := [name for name in output.observables if name not in offered]:
            raise ValueError(
                f"output.observables names {missing}, which the component "
                f"{component.name!r} does not offer for a {type(model).__name__}; "
                f"offered: {sorted(offered)}"
            )
        self.fields = list(output.fields)
        self.observables = {name: offered[name] for name in output.observables}
        self.store = store
        every = _output_every(spec) or times.save_interval
        self.times = np.asarray(_multiples(times.t0, times.t1, every))
        self.close = 1e-9 * max(abs(times.t1), abs(times.t1 - times.t0), 1.0)

    def due(self, frame: ChunkFrame) -> bool:
        """Whether the end of a chunk is a write."""
        return bool(np.any(np.abs(self.times - frame.info.t1) <= self.close))

    def write(self, frame: ChunkFrame) -> None:
        """The named fields and observables of the state of a frame."""
        state = frame.state
        named: dict[str, Any] = {name: getattr(state, name) for name in self.fields}
        for name, observable in self.observables.items():
            named[name] = observable.read(state)
        self.store.append(output_dataset(named, time=frame.info.t1))

    def __call__(self, frame: ChunkFrame) -> None:
        """Write a frame if it is due."""
        if self.due(frame):
            self.write(frame)


def _quantity(model: Model, state0: Any, name: str) -> Callable[[Any], Any]:
    """A field of the state, or of the model's diagnostics, by name."""
    fields = [field.name for field in dataclasses.fields(state0)]
    if name in fields:
        return lambda state: values(getattr(state, name))
    unwrapped = paramax.unwrap(model)
    diagnostics = unwrapped.diagnose(state0)
    known = (
        [field.name for field in dataclasses.fields(diagnostics)]
        if dataclasses.is_dataclass(diagnostics)
        else []
    )
    if name in known:
        return lambda state: values(getattr(unwrapped.diagnose(state), name))
    raise ValueError(
        f"output.means names {name!r}, which is neither a field of the state "
        f"({', '.join(fields)}) nor a diagnostic of the model "
        f"({', '.join(known) or 'none'})"
    )


def _integrate(
    spec: RunSpec,
    model: Model,
    state0: Any,
    timeline: Timeline,
    *,
    mode: Mode,
    monitors: Sequence[Monitor],
    seen: _Observers,
    due: Operator | None,
    checkpoint: Callable[[ChunkFrame], Any],
    means: _Means | None = None,
    outputs: _Outputs | None = None,
) -> tuple[Any, RunStopped | None]:
    """The chunks of a run: its last state, and the stop if it was resumable.

    A complete stop is returned too: the run ended early, and is finished. With
    ``means`` the model carries its integrals, and everything but the means sees
    the model's own state. With ``outputs`` the named fields and observables are
    written at the ends of chunks on their cadence, the start included when it is
    a snapshot, and at the last state of a run that ends early.
    """
    inner = _same if means is None else means.inner

    def snapshot(frame: ChunkFrame) -> None:
        seen.snapshot(inner(frame))
        if means is not None:
            means.write(frame)
        # The start is not a chunk, so no stage sees it.
        if outputs is not None and frame.info.index < 0:
            outputs(inner(frame))

    stages: list[Operator] = [Tap(lambda frame: seen.chunk(inner(frame)))]
    if outputs is not None:
        stages.append(Tap(lambda frame: outputs(inner(frame)), name="output"))
    if due is not None:

        def write(frame: ChunkFrame) -> None:
            checkpoint(inner(frame))

        stages.append(checkpoint_stage(write, due, seen.log.warning))
    if 0 not in timeline.snapshots:
        start = float(timeline.edges[0])
        seen.log.debug(f"starting between two snapshots, at t={start:g}")
    if means is not None:
        # After a snapshot the next window starts from zero.
        stages.append(Branch(at_snapshots(), Lambda(means.reset), Identity()))
        monitors = [_OnInner(monitor, model) for monitor in monitors]
        model, state0 = means.model, means.model.init(state0)
    try:
        run = run_chunks(
            model,
            state0,
            timeline,
            dt=spec.timestepping.dt,
            monitors=monitors,
            on_snapshot=snapshot,
            stages=stages,
            spec=spec,
            **stepper_kwargs(spec.timestepping),
        )
    except RunStopped as stop:
        frame = inner(stop.frame)
        seen.chunk(frame)
        bad = _not_finite(frame.state)
        if bad or not stop.resumable:
            raise _diverged(mode, stop) from stop
        if outputs is not None and (stop.complete or outputs.due(frame)):
            # The monitors stopped it before the stage that writes it.
            outputs.write(frame)
        if stop.complete or frame.info.index + 1 == timeline.n_chunks:
            # It has reached what it was for, or its time was up as it ended:
            # there is nothing to resume, and its last state is a snapshot.
            snapshot(stop.frame)
            return frame.state, stop if stop.complete else None
        checkpoint(frame)
        return frame.state, stop
    except eqx.EquinoxRuntimeError as exc:
        # A guard inside the tendency halted the step that went wrong.
        raise _diverged(mode, exc) from exc
    return inner(run.frame).state, None


def _metrics(
    component: Component, built: BuiltRun, state: Any, run: dict[str, Any]
) -> dict[str, Any]:
    """The numbers about the final state, and about the run."""
    out: dict[str, Any] = {}
    try:
        out |= flat_diagnostics(paramax.unwrap(built.model).diagnose(state))
    except Exception as exc:
        logger.warning("model.diagnose failed: {}", exc)
    if component.evaluate is not None:
        try:
            out |= component.evaluate(built.model, state)
        except Exception as exc:
            logger.warning("the component's metrics failed: {}", exc)
    return out | run


def _clear(output_dir: Path) -> None:
    """Remove what an earlier run left, which would be taken for this one's."""
    output_dir.mkdir(parents=True, exist_ok=True)
    remove_stale(output_dir)
    if (output_dir / "final_state.zarr").exists():
        shutil.rmtree(output_dir / "final_state.zarr")
    for name in (
        "means.zarr",
        "means.partial.zarr",
        "output.zarr",
        "output.partial.zarr",
    ):
        if (output_dir / name).exists():
            shutil.rmtree(output_dir / name)
    for name in ("metrics.json", "manifest.json"):
        (output_dir / name).unlink(missing_ok=True)


def _run(
    spec: RunSpec,
    output_dir: Path,
    *,
    mode: Mode,
    built: BuiltRun,
    component: Component,
    state0: Any,
    whole: Timeline,
    timeline: Timeline,
    monitors: Sequence[Monitor] | None,
    checkpointing: Checkpointing | None,
    diagnostics_per_save: int,
    writers: Sequence[MetricWriter] = (),
    parent: dict[str, Any] | None = None,
) -> SimulationResult:
    """Integrate, and write everything a run writes."""
    model, only_final = built.model, mode == "spinup"
    logger.info("{}: {} x {}", mode, spec.scenario.name, spec.model.name)
    logger.info("output_dir={}", output_dir)
    preflight(spec, model, component)
    _clear(output_dir)

    t0, t1 = float(timeline.edges[0]), float(timeline.edges[-1])
    first_step = whole.n_chunks - timeline.n_chunks
    attrs = run_attrs(spec, mode=mode, coordinates=built.coordinates, t0=t0)
    snapshots = SnapshotStore(output_dir, attrs, layout=built.layout)
    writes_snapshots = spec.output.write_snapshots and not only_final
    writes_metrics = spec.output.write_metrics and not only_final
    means = None
    if spec.output.means and not only_final:
        store = SnapshotStore(output_dir, attrs, name="means")
        means = _Means(model, state0, spec.output.means, store, t0)
    outputs = None
    if spec.output.writes_output() and not only_final:
        store = SnapshotStore(output_dir, attrs, name="output")
        outputs = _Outputs(spec, component, model, state0, store)
    keep = checkpointing or Checkpointing(due=Const(False))
    checkpoints = CheckpointStore(
        output_dir / DIRECTORY,
        keep_last=keep.keep_last,
        keep_every=keep.keep_every,
        layout=built.layout,
    )

    def checkpoint(frame: ChunkFrame) -> None:
        _assert_finite(frame)
        step, t = first_step + frame.info.index + 1, frame.info.t1
        path = checkpoints.save(frame.state, step=step, time=t, attrs=attrs)
        run_log.log.debug(f"checkpoint at t={format_time_seconds(t)}: {path.name}")

    run_log = start_run_log(output_dir, label=f"sesmax-experiment/{mode}")
    writer = _metrics_writer(output_dir / "metrics.jsonl")
    seen = _Observers(
        model=model,
        units=field_units(
            [field.name for field in dataclasses.fields(state0)],
            component.field_units.get(spec.model.name, {}),
            nondimensional=built.coordinates == "nondimensional",
        ),
        log=run_log.log,
        record=HealthRecord(
            # never closed: the caller owns ``writers``; ``writer`` is closed below
            FanoutWriter([writer, *writers]),
            t1=t1,
            first_step=first_step,
        ),
        store=snapshots if writes_snapshots else None,
    )
    run_log.log.debug(
        f"integration starting: scenario={spec.scenario.name} "
        f"model={spec.model.name} t0={format_time_seconds(t0)} "
        f"t1={format_time_seconds(t1)} dt={spec.timestepping.dt} s "
        f"chunks={timeline.n_chunks} snapshots={len(timeline.snapshots)}"
    )
    message = "finished cleanly"
    code = code_provenance()
    try:
        start = time.perf_counter()
        state, stop = _integrate(
            spec,
            model,
            state0,
            timeline,
            mode=mode,
            monitors=default_monitors() if monitors is None else monitors,
            seen=seen,
            due=None if checkpointing is None else checkpointing.due,
            checkpoint=checkpoint,
            means=means,
            outputs=outputs,
        )
        wall_seconds = time.perf_counter() - start
        stopped = stop is not None and not stop.complete
        end = t1 if stop is None else stop.frame.info.t1
        status: Status = "stopped" if stopped else "finished"
        if stop is None:
            logger.info("integration finished in {}", format_wallclock(wall_seconds))
        elif stop.complete:
            message = f"finished early: {stop.reason}"
            logger.info(message)
        else:
            message = f"stopped, and can be resumed: {stop}"
            logger.warning(message)

        metrics_path = final_state_path = None
        wants_metrics = writes_metrics or (asks_for_metrics(spec) and not only_final)
        if wants_metrics and not stopped:
            run = {
                "wallclock_seconds": wall_seconds,
                "n_steps": seen.steps,
                "t0": t0,
                "t1": end,
                "save_interval": spec.timestepping.save_interval,
                "mode": mode,
            }
            metrics = _metrics(component, built, state, run)
            postflight(spec, metrics)
            if writes_metrics:
                metrics_path = write_json(output_dir / "metrics.json", metrics)
        snapshots_path = snapshots.finish() if writes_snapshots else None
        if means is not None and means.store.partial.exists():
            means.store.finish()
        if outputs is not None:
            outputs.store.finish()
        if not stopped:
            final_state_path = output_dir / "final_state.zarr"
            io.save_dataset(
                state_dataset(state, time=end, attrs=attrs, layout=built.layout),
                final_state_path,
                mode="w",
            )
        dump_yaml(spec, str(output_dir / "resolved.yaml"))
        describe = component.describe_numerics
        write_json(
            output_dir / "manifest.json",
            manifest(
                spec,
                code=code,
                mode=mode,
                status=status,
                reason=None if stop is None else stop.reason,
                t0=t0,
                t1=end,
                wall_seconds=wall_seconds,
                numerics={
                    **({} if describe is None else describe(model)),
                    # What ran, so the spec's block wins over the component's.
                    **spec.timestepping.stepper(),
                    **({"means": list(spec.output.means)} if means else {}),
                },
                parent=parent,
                options={
                    "diagnostics_per_save": diagnostics_per_save,
                    "checkpointing": _describe(checkpointing),
                },
            ),
        )
        logger.info("wrote {}", output_dir)
    except BaseException as exc:
        message = f"FAILED: {type(exc).__name__}: {exc}"
        raise
    finally:
        writer.close()
        stop_run_log(run_log, final_message=message)
    return SimulationResult(
        output_dir=output_dir,
        status=status,
        snapshots_path=snapshots_path,
        final_state_path=final_state_path,
        metrics_path=metrics_path,
        checkpoint_path=checkpoints.latest(),
        wallclock_seconds=wall_seconds,
        n_steps=seen.steps,
        state=state,
    )


def simulate(
    spec: RunSpec,
    output_dir: str | Path,
    *,
    diagnostics_per_save: int = 1,
    monitors: Sequence[Monitor] | None = None,
    checkpointing: Checkpointing | None = None,
    writers: Sequence[MetricWriter] = (),
    among: Mapping[str, Component] | None = None,
) -> SimulationResult:
    """Run a spec from its initial condition, and write its artifacts.

    ``run.log`` and ``metrics.jsonl``, a line of numbers per chunk, are written as
    the run goes, and snapshots are streamed to ``snapshots.partial.zarr``. A run
    that succeeds leaves ``snapshots.zarr``, ``final_state.zarr``, ``metrics.json``,
    ``resolved.yaml`` and ``manifest.json``, and ``means.zarr`` if the spec's
    ``output.means`` names quantities, and ``output.zarr`` if ``output.fields``
    or ``output.observables`` names any, on the cadence ``output.every``; one
    that fails leaves none of these. One
    that a monitor stops resumably, as ``WatchdogMonitor`` does, leaves a checkpoint
    in place of ``final_state.zarr`` and ``metrics.json``. One that a monitor ends
    early as complete, as ``SteadyStateMonitor`` does, is finished: it writes all of
    them, with its last state as the last snapshot and the reason in
    ``manifest.json``.

    Args:
        spec: The spec, with its debug block merged.
        output_dir: Where to write. Artifacts of an earlier run there are removed.
        diagnostics_per_save: Chunks between two snapshots, each a line in
            ``run.log``.
        monitors: The monitors; ``default_monitors()`` by default.
        checkpointing: When checkpoints are written, and which are kept; by default
            only where a monitor stops the run resumably.
        writers: More ``pipekit_experiment.MetricWriter`` for the lines of
            ``metrics.jsonl``, such as a :class:`TrackerWriter`; none by default.
            The caller owns them: the run writes to them and does not close them.
        among: The components to look in; the installed ones by default.

    Returns:
        What was written.

    Raises:
        AssertionFailedError: If the run fails a check of ``spec.assertions``.
        IntegrationDivergedError: If a monitor or a guard halted the run.
    """
    component, built = build_run(spec, among)
    timeline = timeline_of(
        spec,
        diagnostics_per_save=diagnostics_per_save,
    )
    return _run(
        spec,
        Path(output_dir),
        mode="simulate",
        built=built,
        component=component,
        state0=built.state0,
        whole=timeline,
        timeline=timeline,
        monitors=monitors,
        checkpointing=checkpointing,
        diagnostics_per_save=diagnostics_per_save,
        writers=writers,
    )


def spinup(
    spec: RunSpec,
    output_dir: str | Path,
    *,
    diagnostics_per_save: int = 1,
    monitors: Sequence[Monitor] | None = None,
    checkpointing: Checkpointing | None = None,
    writers: Sequence[MetricWriter] = (),
    among: Mapping[str, Component] | None = None,
) -> SimulationResult:
    """Run a spec for its final state alone, which a restart then starts from.

    Args:
        spec: The spec, with its debug block merged.
        output_dir: Where to write.
        diagnostics_per_save: Chunks of the run, each a line in ``run.log``.
        monitors: The monitors; ``default_monitors()`` by default.
        checkpointing: When checkpoints are written, and which are kept; by default
            only where a monitor stops the run resumably.
        writers: More ``pipekit_experiment.MetricWriter`` for the lines of
            ``metrics.jsonl``, such as a :class:`TrackerWriter`; none by default.
            The caller owns them: the run writes to them and does not close them.
        among: The components to look in; the installed ones by default.

    Returns:
        What was written: no snapshots and no metrics.

    Raises:
        AssertionFailedError: If the run fails a check of ``spec.assertions``.
        IntegrationDivergedError: If a monitor or a guard halted the run.
    """
    component, built = build_run(spec, among)
    timeline = timeline_of(
        spec,
        only_final=True,
        diagnostics_per_save=diagnostics_per_save,
    )
    return _run(
        spec,
        Path(output_dir),
        mode="spinup",
        built=built,
        component=component,
        state0=built.state0,
        whole=timeline,
        timeline=timeline,
        monitors=monitors,
        checkpointing=checkpointing,
        diagnostics_per_save=diagnostics_per_save,
        writers=writers,
    )


def _attr(attrs: Mapping[str, Any], name: str) -> Any:
    """An attribute of a store, in sesmax's spelling or in somax's."""
    return attrs.get(f"sesmax_{name}", attrs.get(f"somax_{name}"))


def _require_coordinates(wanted: str, attrs: Mapping[str, Any], path: Path) -> None:
    """Refuse a state in other units than the run's.

    The class of a state is the same in both, so nothing else would notice, and the
    numbers would be advanced in the wrong units. A store without a mark is older
    than nondimensional runs, so it is in SI.
    """
    found = _attr(attrs, "coordinates") or "si"
    if found != wanted:
        raise ValueError(
            f"the state in {path} is in {found} coordinates and this run is "
            f"{wanted}; its numbers would be advanced in the wrong units. Restart "
            "from a matching state, or convert it with a StateAffine built from "
            "the run's Scales."
        )


def _rest(timeline: Timeline, attrs: Mapping[str, Any]) -> Timeline:
    """What is left of a run's timeline after a checkpoint."""
    raw = _attr(attrs, "sim_t")
    if raw is None:
        return timeline
    try:
        t = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"the state to restart from has a non-numeric sim_t={raw!r}; it must be "
            "a number of seconds"
        ) from exc
    try:
        rest = timeline.after(t)
    except ValueError as exc:
        raise ValueError(
            f"the state to restart from is at t={t}, and the run ends at "
            f"t1={timeline.edges[-1]}: there is nothing left to run. Extend t1."
        ) from exc
    if rest is not timeline:
        logger.info("restart: continuing at t={}", t)
    return rest


def _describe(checkpointing: Checkpointing | None) -> dict[str, Any] | None:
    """The checkpoint settings of a run, for its manifest."""
    if checkpointing is None:
        return None
    return {
        "due": repr(checkpointing.due),
        "keep_last": checkpointing.keep_last,
        "keep_every": checkpointing.keep_every,
    }


def _manifest_of(restart_from: Path, store: Path) -> tuple[Path, dict[str, Any]] | None:
    """The directory and the manifest of the run a store belongs to, if any.

    ``restart_from`` may be the run's directory, its directory of checkpoints, a
    checkpoint or its final state.
    """
    for directory in (restart_from, store.parent, store.parent.parent):
        path = directory / "manifest.json"
        if path.is_file():
            return directory, json.loads(path.read_text())
    return None


def _parent(
    found: tuple[Path, dict[str, Any]] | None,
    store: Path,
    attrs: Mapping[str, Any],
    output_dir: Path,
) -> dict[str, Any]:
    """What a restart records of the run it continues.

    Without a manifest, the store itself is the parent, with no hash.
    """
    directory, data = found if found is not None else (store, {})
    step, t = _attr(attrs, "step"), _attr(attrs, "sim_t")
    return {
        "path": os.path.relpath(directory.resolve(), output_dir.resolve()),
        "config_sha256": data.get("config_sha256"),
        "step": None if step is None else int(step),
        "t": None if t is None else float(t),
    }


def _require_stepper(spec: RunSpec, parent: dict[str, Any] | None) -> None:
    """Refuse to continue a run with another solver or controller.

    A chunk of an adaptive stepper depends on them, so the continued run would not
    be the run it continues.
    """
    if parent is None:
        return
    numerics = parent.get("numerics") or {}
    recorded = {k: numerics[k] for k in ("solver", "controller") if k in numerics}
    wanted = spec.timestepping.stepper()
    if recorded != wanted:
        raise ValueError(
            f"the run to continue was stepped with {recorded or 'the defaults'} and "
            f"this spec asks for {wanted or 'the defaults'}; a restart continues a "
            "run with its own stepper. Change the spec's timestepping block back, "
            "or start a new run."
        )


def open_run(path: str | Path) -> Any:
    """The snapshots of a run and of the runs it continues, as one dataset.

    A restart writes its snapshots in a new directory and names the run it
    continues as ``parent`` in its manifest. This follows those links back and
    joins the snapshots in time; where two runs have a snapshot at the same time,
    the later run's is kept. A run without a manifest, or with one written before
    ``parent`` was recorded, is read alone. The chain also ends at a parent with no
    time (``parent.t`` null), as a restart from a ``final_state.zarr`` records: that
    restart starts a new window, so its parent stays in the manifest but is not
    joined.

    Args:
        path: The directory of a run.

    Returns:
        An ``xarray.Dataset`` of the snapshots of the whole chain, in time, with
        the attributes of the last run.

    Raises:
        FileNotFoundError: If the run has no ``snapshots.zarr``.
    """
    import xarray as xr

    directory = Path(path)
    parts = []
    seen: set[Path] = set()
    while directory.resolve() not in seen:
        seen.add(directory.resolve())
        store = directory / "snapshots.zarr"
        if not store.is_dir():
            if parts:
                break
            raise FileNotFoundError(f"no snapshots.zarr in {directory}")
        ds = io.load_dataset(store)
        if parts:
            # A run stored before there were layouts, continued since.
            ds = io.match_layout(ds, parts[-1])
            # The later run's snapshots win where the two overlap.
            ds = ds.isel(time=(ds["time"] < parts[-1]["time"][0]).values)
        parts.append(ds)
        manifest_path = directory / "manifest.json"
        if not manifest_path.is_file():
            break
        parent = json.loads(manifest_path.read_text()).get("parent")
        if not parent or not parent.get("path") or parent.get("t") is None:
            break
        directory = directory / parent["path"]
    if len(parts) == 1:
        return parts[0]
    joined = xr.concat(
        parts[::-1],
        dim="time",
        data_vars="minimal",
        coords="minimal",
        compat="override",
        join="override",
        combine_attrs="override",
    )
    return joined.assign_attrs(parts[0].attrs)


def _regridded(
    component: Component,
    built: BuiltRun,
    state: Any,
    found: tuple[Path, dict[str, Any]] | None,
    path: Path,
    among: Mapping[str, Component] | None,
) -> Any:
    """The state of another run on the grid of this one.

    The model it is of is built again from the ``resolved.yaml`` of its run.
    """
    if component.regrid is None:
        raise ValueError(f"the component {component.name!r} cannot regrid a state")
    resolved = None if found is None else found[0] / "resolved.yaml"
    if resolved is None or not resolved.is_file():
        raise FileNotFoundError(
            f"no resolved.yaml beside {path}, which says what grid its state is on"
        )
    _, source = build_run(load_yaml(str(resolved)), among)
    if _shapes(state) != _shapes(source.state0):
        raise ValueError(
            f"the state in {path} is not on the grid of {resolved}, the run beside it"
        )
    return component.regrid(source.model, state, built.model)


def _shapes(state: Any) -> list[tuple[int, ...]]:
    """The shapes of the fields of a state."""
    return [x.shape for x in jax.tree.leaves(state)]


def _require_shapes(state: Any, built: BuiltRun, path: Path) -> None:
    """Refuse a state whose fields have other shapes than a run's."""
    shapes, wanted = _shapes(state), _shapes(built.state0)
    if shapes != wanted:
        raise ValueError(
            f"{path} has fields of shape {shapes}, the run {wanted}; a state of "
            "another grid needs regrid=True (--regrid)"
        )


def restart(
    spec: RunSpec,
    output_dir: str | Path,
    *,
    restart_from: str | Path,
    regrid: bool = False,
    diagnostics_per_save: int = 1,
    monitors: Sequence[Monitor] | None = None,
    checkpointing: Checkpointing | None = None,
    writers: Sequence[MetricWriter] = (),
    among: Mapping[str, Component] | None = None,
) -> SimulationResult:
    """Run a spec from a saved state.

    The model is built from the spec, so a viscosity or a forcing may differ from
    the earlier run's; only the state is loaded. A state that records its time, as
    a checkpoint does, starts the run there, and the chunks and the snapshots after
    it are those of the spec's whole window. A chunk starts from the state alone, so
    with the same spec the run takes the steps it would have taken. A state without
    a time, a ``final_state.zarr``, starts the whole window. Stores written by
    somax load too.

    With ``regrid`` the state may be of a run on another grid, such as a cheap
    spin-up on a coarse one: the component moves it to the grid of this run
    (``Component.regrid``), and the run is a new one that starts the whole window
    from it, whatever time the state records. The first days are an adjustment to
    the new grid.

    Args:
        spec: The spec, with its debug block merged.
        output_dir: Where to write, not the directory of ``restart_from``.
        restart_from: A zarr store with a state, a directory of checkpoints, or the
            directory of a run. The newest complete checkpoint is taken.
        regrid: Move the state to the grid of this run. It needs the
            ``resolved.yaml`` of the run the state is of.
        diagnostics_per_save: Chunks between two snapshots.
        monitors: The monitors; ``default_monitors()`` by default.
        checkpointing: When checkpoints are written, and which are kept; by default
            only where a monitor stops the run resumably.
        writers: More ``pipekit_experiment.MetricWriter`` for the lines of
            ``metrics.jsonl``, such as a :class:`TrackerWriter`; none by default.
            The caller owns them: the run writes to them and does not close them.
        among: The components to look in; the installed ones by default.

    Returns:
        What was written. The manifest names the run it continues as ``parent``,
        which :func:`open_run` follows.

    Raises:
        FileNotFoundError: If there is no store or no complete checkpoint, or no
            ``resolved.yaml`` to regrid from.
        TypeError: If the store holds another kind of state than the model's.
        ValueError: If its units or its grid are not the run's, there is nothing
            left to run, the store is inside ``output_dir``, the run it
            continues was stepped with another solver or controller, or the
            component cannot regrid the state.
        AssertionFailedError: If the run fails a check of ``spec.assertions``.
        IntegrationDivergedError: If a monitor or a guard halted the run.
    """
    path = resolve(Path(restart_from))
    if path.resolve().is_relative_to(Path(output_dir).resolve()):
        raise ValueError(
            f"{path} is inside the output directory {output_dir}, whose artifacts "
            "this run would replace; restart into another directory"
        )
    component, built = build_run(spec, among)
    ds = io.load_dataset(path)
    expected = type(built.state0)
    recorded = ds.attrs.get("state_class")
    if recorded is not None and recorded != expected.__name__:
        raise TypeError(
            f"{path} holds a {recorded}, and {spec.scenario.name!r} x "
            f"{spec.model.name!r} needs a {expected.__name__}"
        )
    state0 = io.dataset_to_state(ds, state_class=expected)
    _require_coordinates(built.coordinates, ds.attrs, path)
    fill = not io.has_ghosts(ds)
    found = _manifest_of(Path(restart_from), path)
    if regrid:
        state0 = _regridded(component, built, state0, found, path, among)
        fill = False
    # A regridded state starts a new run, so its time does not count.
    attrs = {} if regrid else ds.attrs
    _require_shapes(state0, built, path)
    if fill:
        # A snapshot is stored without its ghosts.
        state0 = built.model.apply_boundary_conditions(state0)
    if _attr(attrs, "sim_t") is not None:
        # The store has a time, so this continues its run.
        _require_stepper(spec, None if found is None else found[1])
    whole = timeline_of(spec, diagnostics_per_save=diagnostics_per_save)
    timeline = _rest(whole, attrs)
    parent = _parent(found, path, ds.attrs, Path(output_dir))
    if regrid:
        # Without a time, open_run does not join the two.
        parent |= {"t": None, "regridded": True}
    return _run(
        spec,
        Path(output_dir),
        mode="restart",
        built=built,
        component=component,
        state0=state0,
        whole=whole,
        timeline=timeline,
        monitors=monitors,
        checkpointing=checkpointing,
        diagnostics_per_save=diagnostics_per_save,
        writers=writers,
        parent=parent,
    )


def _metrics_writer(path: Path) -> JSONLWriter:
    """The writer of ``metrics.jsonl``: one flat line a step, flushed, ``null`` for NaN.

    The file is emptied first, so a run that writes no line leaves an empty one.
    """
    path.write_text("")
    return JSONLWriter(
        path, flush_every=1, layout="flat", nonfinite="null", timestamp=False
    )
