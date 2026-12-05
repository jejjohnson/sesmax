"""Public surface for sesmax-experiment's runs in chunks.

:func:`run_chunks` integrates a model from one time of a :class:`Timeline` to the
next, and after each chunk runs the same stages: the monitors, a sink for the
snapshots and whatever pipekit operators it is given. The schedules say when a
stage is due; they are pipekit operators, and combine with ``pipekit_ops.AnyOf``
and ``AllOf``. :func:`survival_fraction` runs an
ensemble of initial states and reports how many members stayed healthy, and when
the others failed.
"""

from __future__ import annotations

from sesmax_experiment._src.run.chunks import ChunkedRun, run_chunks
from sesmax_experiment._src.run.frame import ChunkFrame, RunStopped
from sesmax_experiment._src.run.schedules import (
    AtSnapshots,
    EveryChunks,
    EverySimSeconds,
    FrameSchedule,
    at_snapshots,
    every_chunks,
    every_sim_seconds,
    every_wall_seconds,
)
from sesmax_experiment._src.run.stages import AdvanceChunk, RunMonitors
from sesmax_experiment._src.run.survival import Survival, is_finite, survival_fraction
from sesmax_experiment._src.run.timeline import Timeline


__all__ = [
    "AdvanceChunk",
    "AtSnapshots",
    "ChunkFrame",
    "ChunkedRun",
    "EveryChunks",
    "EverySimSeconds",
    "FrameSchedule",
    "RunMonitors",
    "RunStopped",
    "Survival",
    "Timeline",
    "at_snapshots",
    "every_chunks",
    "every_sim_seconds",
    "every_wall_seconds",
    "is_finite",
    "run_chunks",
    "survival_fraction",
]
