"""A run of a model in chunks, as a pipeline of pipekit operators."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Sequence
from typing import Any

import equinox as eqx
import jax
from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec
from jaxtyping import PyTree
from pipekit_cycle import Cycle
from pipekit_ops import Branch, Operator, Sequential, Sink, opened

from sesmax_core import Model
from sesmax_experiment._src.monitor import ChunkInfo, Monitor
from sesmax_experiment._src.run.frame import ChunkFrame, RunStopped
from sesmax_experiment._src.run.schedules import at_snapshots
from sesmax_experiment._src.run.stages import AdvanceChunk, RunMonitors
from sesmax_experiment._src.run.timeline import Timeline


@dataclasses.dataclass(frozen=True)
class ChunkedRun:
    """What a run returns.

    Args:
        frame: The last frame: the final state, and what is known of the last chunk.
        snapshots: The frames at the snapshots, the start included, if no
            ``on_snapshot`` took them.
    """

    frame: ChunkFrame
    snapshots: tuple[ChunkFrame, ...]

    @property
    def state(self) -> PyTree:
        """The final state."""
        return self.frame.state


def run_chunks(
    model: Model,
    state0: PyTree,
    timeline: Timeline,
    *,
    dt: float,
    monitors: Sequence[Monitor] = (),
    on_snapshot: Callable[[ChunkFrame], Any] | None = None,
    stages: Sequence[Operator] = (),
    spec: Any = None,
    members: int | None = None,
    mesh: Mesh | None = None,
    **integrate_kwargs: Any,
) -> ChunkedRun:
    """Run a model in chunks, looking at the state between them.

    Each chunk is one compiled integration and then the same stages, in order:

    1. advance the model to the next time of the timeline;
    2. ask the monitors, which may stop the run before anything is written;
    3. at a snapshot, hand the frame to ``on_snapshot``;
    4. the other ``stages``.

    It writes nothing itself. A stage is any pipekit operator on a
    :class:`ChunkFrame`, for example a ``Branch`` of a schedule on a ``Sink``, or a
    ``Retry`` around one. The pipeline runs under ``pipekit_ops.opened``, so a
    stage with ``open`` and ``close`` is opened before the first chunk and closed
    after the last, and a ``pipekit_ops.Stop`` raised by any stage ends the run as
    a monitor's stop does: ``pipekit_ops.Deadline`` and
    ``pipekit_ops.StopOnSignal`` are stages that end it resumably.

    With ``members`` the state is an ensemble: every field has a leading axis of
    that many members, and each chunk is one compiled call mapped over it, so the
    members take the same steps. A stack of states given without ``members`` is
    taken for one state, and the model's stencils then run along the wrong axis, so
    an ensemble must say how many members it has. Each member has its own copy of
    the monitors; a member that fails is held at its last good state while the
    others go on, and each frame records the share that survive as
    ``members.survival`` and the time each member failed as ``failure_time``
    (see :class:`RunMonitors` and :func:`survival_fraction`). With a ``mesh`` the
    members are split over its devices. Build it with ``AxisType.Auto``, for example
    ``jax.make_mesh((4,), ("d",), axis_types=(AxisType.Auto,))``: with an
    ``Explicit`` axis, the default of jax 0.12, a periodic stencil along the split
    axis, diffrax's buffer of stages and the mapped integration all raise, and with
    an automatic one the compiler places the operations and the numbers are those
    of one device.

    Args:
        model: The model.
        state0: Its initial state; the boundary conditions are applied to it.
        timeline: The chunks and the snapshots.
        dt: The time step. Without a ``stepsize_controller`` each chunk takes
            ``(t1 - t0) / dt`` equal steps, rounded up.
        monitors: Asked after each chunk, and at the start and the end of the run.
        on_snapshot: Takes each snapshot, the start included. Without it the run
            keeps them in memory and returns them.
        stages: More operators on each frame.
        spec: Handed to the monitors at the start.
        members: The members on the leading axis of every field, or ``None`` for
            one state.
        mesh: A mesh of one automatic axis to split the members over, or
            ``None`` for the default device. Needs ``members``, a multiple of its
            devices.
        **integrate_kwargs: Passed to ``Model.integrate`` (``solver``,
            ``stepsize_controller``, …).

    Returns:
        The last frame, and the snapshots unless ``on_snapshot`` took them.

    Raises:
        RunStopped: If a monitor or a stage stops the run, or every member has
            failed.
        ValueError: If a field has no leading axis of ``members``, or the mesh is
            not one automatic axis whose devices divide the members.

    Examples:
        >>> import jax.numpy as jnp
        >>> from sesmax_testing import L96State, Lorenz96
        >>> from sesmax_experiment.monitor import NonFiniteMonitor
        >>> from sesmax_experiment.run import Timeline, run_chunks
        >>> model = Lorenz96.create(F=8.0)
        >>> state = L96State(x=jnp.linspace(-2.0, 2.0, 12))
        >>> run = run_chunks(
        ...     model,
        ...     state,
        ...     Timeline.build(0.0, 1.0, chunk=0.25, snapshot=0.5),
        ...     dt=0.01,
        ...     monitors=[NonFiniteMonitor()],
        ... )
        >>> [frame.info.t1 for frame in run.snapshots]
        [0.0, 0.5, 1.0]
        >>> run.frame.info.stats["num_steps"]
        25
    """
    t0 = float(timeline.edges[0])
    if members is None:
        if mesh is not None:
            raise ValueError("a mesh splits the members of an ensemble; give members=")
        state0 = model.apply_boundary_conditions(state0)
    else:
        _check_members(state0, members)
        if mesh is not None:
            state0 = jax.device_put(state0, _sharding(mesh, members))
        state0 = eqx.filter_vmap(model.apply_boundary_conditions)(state0)
    state0 = jax.block_until_ready(state0)
    first = ChunkFrame(
        state=state0,
        info=ChunkInfo(
            index=-1,
            n_chunks=timeline.n_chunks,
            t0=t0,
            t1=t0,
            wall_seconds=0.0,
            is_snapshot=0 in timeline.snapshots,
        ),
        failure_time=None if members is None else (float("nan"),) * members,
    )
    kept: list[ChunkFrame] = []
    take = kept.append if on_snapshot is None else on_snapshot
    chunk = Sequential(
        [
            AdvanceChunk(model, timeline, dt, integrate_kwargs, members=members),
            RunMonitors(model, monitors, members=members, state0=state0, spec=spec),
            Branch(at_snapshots(), Sink(take, name="on_snapshot")),
            *stages,
        ]
    )
    cycle = Cycle(step_op=chunk, n_steps=timeline.n_chunks)
    # The monitors start when the pipeline opens and end, with the state of the
    # last chunk they saw, when it closes: with ok=False after a stop, as the
    # RunStopped raised inside the block is an error.
    with opened(chunk):
        if first.info.is_snapshot:
            take(first)
        frame, _ = cycle(first, 0)
        stop = cycle.stop
        if stop is not None:
            if not isinstance(stop.carrier, ChunkFrame):
                raise TypeError(
                    f"a stage stopped the run ({stop.reason}) with a carrier of "
                    f"type {type(stop.carrier).__name__}; a Stop raised in a run "
                    "must carry the ChunkFrame the stage was given"
                ) from stop
            raise RunStopped(
                stop.reason,
                stop.carrier,
                resumable=stop.resumable,
                complete=stop.complete,
            )
    return ChunkedRun(frame=frame, snapshots=tuple(kept))


def _check_members(state: PyTree, members: int) -> None:
    """Refuse an ensemble whose fields do not all hold ``members`` members."""
    if members < 1:
        raise ValueError(f"members must be positive, got {members}")
    shapes = [x.shape for x in jax.tree.leaves(state)]
    if not all(shape[:1] == (members,) for shape in shapes):
        raise ValueError(
            f"with members={members} every field of the state needs a leading axis "
            f"of {members} members; the fields have shapes {shapes}"
        )


def _sharding(mesh: Mesh, members: int) -> NamedSharding:
    """The members split over the one automatic axis of a mesh."""
    if len(mesh.axis_names) != 1 or mesh.axis_types != (AxisType.Auto,):
        raise ValueError(
            f"the mesh must have one axis of type AxisType.Auto, got "
            f"{dict(zip(mesh.axis_names, mesh.axis_types, strict=True))}: with an "
            "Explicit axis a periodic stencil, diffrax's stages and the mapped "
            "integration raise. Build it with jax.make_mesh((n,), ('d',), "
            "axis_types=(AxisType.Auto,))"
        )
    devices = mesh.devices.size
    if members % devices:
        raise ValueError(
            f"{members} members cannot be split evenly over the {devices} devices "
            "of the mesh"
        )
    return NamedSharding(mesh, PartitionSpec(mesh.axis_names[0]))
