"""The record of a run, one line of numbers per chunk.

The writers are ``pipekit_experiment.MetricWriter``: ``write(step, metrics)`` and
``close()``, the protocol pipekit-train's loop writes through too.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from pipekit_experiment import ExperimentTracker, MetricWriter, Run

from sesmax_experiment._src.run.frame import ChunkFrame


class JsonLinesWriter:
    """Writes a line of JSON per step; a number that is not finite is ``null``.

    Each line is flushed as it is written, so the file can be read while the run
    goes. It is a ``pipekit_experiment.MetricWriter``.

    Args:
        path: The file, which is emptied.

    Examples:
        >>> import json, tempfile
        >>> from pathlib import Path
        >>> path = Path(tempfile.mkdtemp()) / "metrics.jsonl"
        >>> writer = JsonLinesWriter(path)
        >>> writer.write(1, {"t": 10.0, "cfl": float("nan")})
        >>> json.loads(path.read_text())
        {'step': 1, 't': 10.0, 'cfl': None}
        >>> writer.close()
    """

    def __init__(self, path: Path) -> None:
        self._file = path.open("w")

    def write(self, step: int, metrics: Mapping[str, float]) -> None:
        """Append one line, with the step first, and flush it."""
        values = {k: v if math.isfinite(v) else None for k, v in metrics.items()}
        self._file.write(json.dumps({"step": step, **values}) + "\n")
        self._file.flush()

    def close(self) -> None:
        """Close the file."""
        self._file.close()


class TrackerWriter:
    """Sends the numbers of each step to an experiment tracker.

    The run is opened with ``tracker.start_run(run_name, config)`` when the writer
    is made, each :meth:`write` is a ``tracker.log_metrics(run, metrics, step)``
    with the numbers as they are (a number that is not finite is passed on, not
    made ``null``), and :meth:`close` ends the run as ``"completed"``. To end it
    with another status, call :meth:`end`, or use the writer as a context manager,
    which ends the run as ``"failed"`` when the block raises. Only the first end
    reaches the tracker. A run that stops so that it can be resumed
    (``result.status == "stopped"``) is not a failure, so the caller maps the
    result to the tracker: call ``writer.end(...)`` with the status wanted, and a
    ``with`` block otherwise ends as ``"completed"``, or as ``"failed"`` on an
    exception. The run loop does not close the writers it is given; the caller
    owns them. It is a ``pipekit_experiment.MetricWriter``, so
    :func:`simulate`, :func:`spinup` and :func:`restart` take it in ``writers``.

    Args:
        tracker: A ``pipekit_experiment.ExperimentTracker``, such as an MLflow or
            a Weights & Biases adapter.
        run_name: The name of the run in the tracker.
        config: The parameters logged with the run; none by default.

    Examples:
        >>> class Tracker:
        ...     def start_run(self, name, config):
        ...         print("start", name)
        ...         return name
        ...
        ...     def log_metrics(self, run, metrics, step):
        ...         print(step, metrics)
        ...
        ...     def log_artifact(self, run, path, name): ...
        ...     def end_run(self, run, status):
        ...         print("end", status)
        >>> with TrackerWriter(Tracker(), run_name="gyre") as writer:
        ...     writer.write(1, {"t": 10.0})
        start gyre
        1 {'t': 10.0}
        end completed
    """

    def __init__(
        self,
        tracker: ExperimentTracker,
        *,
        run_name: str,
        config: Mapping[str, Any] | None = None,
    ) -> None:
        if not isinstance(tracker, ExperimentTracker):
            raise TypeError(
                f"{type(tracker).__name__} is not an ExperimentTracker: it needs "
                "start_run, log_metrics, log_artifact and end_run"
            )
        self.tracker = tracker
        self.run: Run = tracker.start_run(run_name, dict(config or {}))
        self._ended = False

    def write(self, step: int, metrics: Mapping[str, float]) -> None:
        """Log the numbers of one step to the run."""
        if self._ended:
            raise RuntimeError("the run has ended; make a new TrackerWriter")
        self.tracker.log_metrics(self.run, dict(metrics), step)

    def end(self, status: str) -> None:
        """End the run with ``status``, such as ``"completed"`` or ``"failed"``."""
        if not self._ended:
            self._ended = True
            self.tracker.end_run(self.run, status)

    def close(self) -> None:
        """End the run as ``"completed"``, unless it has ended already."""
        self.end("completed")

    def __enter__(self) -> TrackerWriter:
        """The writer itself."""
        return self

    def __exit__(self, kind: type[BaseException] | None, *_: object) -> None:
        """End the run, as ``"failed"`` if the block raised."""
        self.end("completed" if kind is None else "failed")


class Fanout:
    """Writes each step to several writers; private to the run loop.

    Args:
        writers: Where each step goes, in order.
    """

    def __init__(self, writers: Sequence[MetricWriter]) -> None:
        self._writers = tuple(writers)

    def write(self, step: int, metrics: Mapping[str, float]) -> None:
        """Hand the step to each writer."""
        for writer in self._writers:
            writer.write(step, metrics)


class HealthRecord:
    """The numbers of each chunk: its times, its speed and what the monitors saw.

    ``wall_seconds`` is the integration, ``host_seconds`` everything else since the
    chunk before: the monitors, the snapshots and the checkpoints. ``eta_seconds``
    takes the speed since the end of the first chunk, which holds the compilation.

    Args:
        writer: Where they go.
        t1: The end of the run.
        first_step: The chunks of the whole run before this one.
        clock: The clock, for tests.
    """

    def __init__(
        self,
        writer: MetricWriter,
        *,
        t1: float,
        first_step: int = 0,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._writer = writer
        self._t1 = t1
        self._first_step = first_step
        self._clock = clock
        self._last = clock()
        # The wall time and the simulation time the speed is measured from.
        self._origin: tuple[float, float] | None = None

    def __call__(self, frame: ChunkFrame) -> None:
        """Write the line of one chunk."""
        info, now = frame.info, self._clock()
        steps = info.stats.get("num_steps")
        scalars = {
            "t": info.t1,
            "wall_seconds": info.wall_seconds,
            "host_seconds": max(now - self._last - info.wall_seconds, 0.0),
        }
        if steps is not None and info.wall_seconds > 0.0:
            scalars["steps_per_second"] = steps / info.wall_seconds
        if self._origin is None:
            elapsed, advanced = now - self._last, info.t1 - info.t0
            self._origin = (now, info.t1)
        else:
            elapsed, advanced = now - self._origin[0], info.t1 - self._origin[1]
        scalars["eta_seconds"] = elapsed * (self._t1 - info.t1) / advanced
        scalars |= {k: float(v) for k, v in info.stats.items()}
        scalars |= {k: float(v) for k, v in frame.metrics.items()}
        self._writer.write(self._first_step + info.index + 1, scalars)
        self._last = now
