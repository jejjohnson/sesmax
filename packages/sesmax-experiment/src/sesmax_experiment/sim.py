"""Public surface for runs described by a spec; needs the ``[sim]`` extra.

:func:`simulate`, :func:`spinup` and :func:`restart` take a :class:`RunSpec` and a
directory, find the component that offers the spec's model, run it in chunks and
write the artifacts. ``sesmax-experiment`` is the same on the command line.
:func:`open_run` reads the snapshots of a run and of the runs it continues, and
:func:`draw_run` draws them, which needs the ``[figures]`` extra as well.
:class:`TrackerWriter` sends the lines of ``metrics.jsonl`` to an experiment tracker
as well; ``MetricWriter`` is pipekit-experiment's protocol, re-exported.
"""

from __future__ import annotations


try:
    import cyclopts  # noqa: F401
    import loguru  # noqa: F401
    import xarray  # noqa: F401
    import yaml  # noqa: F401
    import zarr  # noqa: F401
except ImportError as exc:
    raise ImportError(
        "sesmax_experiment.sim needs cyclopts, loguru, pyyaml, xarray and zarr. "
        "Install them with `pip install sesmax-experiment[sim]`."
    ) from exc

from pipekit_experiment import MetricWriter

from sesmax_experiment._src.sim.app import app, main
from sesmax_experiment._src.sim.checkpoints import Checkpointing, CheckpointStore
from sesmax_experiment._src.sim.checks import check_bounded_metric, check_cfl
from sesmax_experiment._src.sim.draw import draw_run
from sesmax_experiment._src.sim.record import TrackerWriter
from sesmax_experiment._src.sim.runner import (
    IntegrationDivergedError,
    SimulationResult,
    build_run,
    model_op,
    open_run,
    restart,
    simulate,
    spinup,
    timeline_of,
)
from sesmax_experiment._src.sim.spec import (
    DebugSpec,
    ModelSpec,
    OutputSpec,
    RunSpec,
    ScenarioSpec,
    TimesteppingSpec,
    dump_yaml,
    load_yaml,
)


__all__ = [
    "CheckpointStore",
    "Checkpointing",
    "DebugSpec",
    "IntegrationDivergedError",
    "MetricWriter",
    "ModelSpec",
    "OutputSpec",
    "RunSpec",
    "ScenarioSpec",
    "SimulationResult",
    "TimesteppingSpec",
    "TrackerWriter",
    "app",
    "build_run",
    "check_bounded_metric",
    "check_cfl",
    "draw_run",
    "dump_yaml",
    "load_yaml",
    "main",
    "model_op",
    "open_run",
    "restart",
    "simulate",
    "spinup",
    "timeline_of",
]
