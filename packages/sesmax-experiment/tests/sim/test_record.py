"""The record of a run: a line of numbers per chunk."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pytest
from pipekit_experiment import Run
from run_specs import shallow_water

from sesmax_experiment._src.sim.record import HealthRecord
from sesmax_experiment._src.sim.runner import _metrics_writer
from sesmax_experiment.monitor import ChunkInfo
from sesmax_experiment.run import ChunkFrame
from sesmax_experiment.sim import MetricWriter, TrackerWriter, simulate


def _frame(index: int, t0: float, t1: float, wall: float, **metrics) -> ChunkFrame:
    info = ChunkInfo(
        index=index,
        n_chunks=4,
        t0=t0,
        t1=t1,
        wall_seconds=wall,
        is_snapshot=True,
        stats={"num_steps": 50, "result_successful": True},
    )
    return ChunkFrame(state=None, info=info, metrics=metrics)


class _Keep:
    def __init__(self) -> None:
        self.lines: list[tuple[int, dict]] = []

    def write(self, step, metrics) -> None:
        self.lines.append((step, dict(metrics)))

    def close(self) -> None: ...


def test_a_writer_is_a_protocol() -> None:
    assert isinstance(_Keep(), MetricWriter)


def test_the_speed_leaves_the_first_chunk_out() -> None:
    """It compiled: 10 s of it, against 2 s of each of the others."""
    times = iter([0.0, 10.0, 12.0, 14.0])
    writer = _Keep()
    record = HealthRecord(writer, t1=40.0, first_step=7, clock=lambda: next(times))
    record(_frame(0, 0.0, 10.0, 9.0))
    record(_frame(1, 10.0, 20.0, 1.5))
    record(_frame(2, 20.0, 30.0, 1.0, **{"monitor.x": 3}))
    assert [step for step, _ in writer.lines] == [8, 9, 10]
    first, second, third = (scalars for _, scalars in writer.lines)
    assert first["eta_seconds"] == 30.0
    assert second["eta_seconds"] == 4.0
    assert third["eta_seconds"] == 2.0
    assert (third["t"], third["wall_seconds"], third["host_seconds"]) == (30, 1, 1)
    assert third["steps_per_second"] == 50.0
    assert third["monitor.x"] == 3.0


def test_the_lines_are_json(tmp_path: Path) -> None:
    path = tmp_path / "m.jsonl"
    path.write_text("left by an earlier run\n")
    writer = _metrics_writer(path)
    assert path.read_text() == ""
    writer.write(1, {"a": 0.5, "b": np.nan, "c": -np.inf})
    # flushed as written, so the file can be read while the run goes
    assert json.loads(path.read_text()) == {"step": 1, "a": 0.5, "b": None, "c": None}
    writer.close()


def test_a_run_writes_a_line_per_chunk(tmp_path: Path) -> None:
    simulate(shallow_water(save_interval=200.0), tmp_path, diagnostics_per_save=2)
    lines = [
        json.loads(x) for x in (tmp_path / "metrics.jsonl").read_text().split("\n")[:-1]
    ]
    assert [line["step"] for line in lines] == [1, 2, 3, 4, 5, 6]
    assert [line["t"] for line in lines] == [100, 200, 300, 400, 500, 600]
    assert lines[-1]["eta_seconds"] == 0.0
    assert lines[0]["num_steps"] == 10


class _Tracker:
    """An ExperimentTracker that keeps what it is sent."""

    def __init__(self) -> None:
        self.started: list[tuple[str, dict]] = []
        self.lines: list[tuple[int, dict]] = []
        self.ended: list[str] = []

    def start_run(self, name, config) -> Run:
        self.started.append((name, config))
        return Run(run_id=name, pipeline_hash="")

    def log_metrics(self, run, metrics, step) -> None:
        self.lines.append((step, dict(metrics)))

    def log_artifact(self, run, path, name) -> None: ...

    def end_run(self, run, status) -> None:
        self.ended.append(status)


def test_the_tracker_writer_is_a_metric_writer() -> None:
    assert isinstance(TrackerWriter(_Tracker(), run_name="r"), MetricWriter)


def test_the_tracker_writer_opens_logs_and_ends_one_run() -> None:
    tracker = _Tracker()
    writer = TrackerWriter(tracker, run_name="gyre", config={"dt": 60.0})
    writer.write(1, {"t": 10.0, "cfl": np.nan})
    writer.close()
    writer.close()
    assert tracker.started == [("gyre", {"dt": 60.0})]
    assert tracker.lines[0][0] == 1
    assert np.isnan(tracker.lines[0][1]["cfl"])
    assert tracker.ended == ["completed"]
    with pytest.raises(RuntimeError, match="has ended"):
        writer.write(2, {"t": 20.0})


def test_a_failed_block_ends_the_run_as_failed() -> None:
    tracker = _Tracker()
    with pytest.raises(ValueError), TrackerWriter(tracker, run_name="r"):
        raise ValueError
    assert tracker.ended == ["failed"]


def test_an_end_with_a_status_wins_over_close() -> None:
    tracker = _Tracker()
    writer = TrackerWriter(tracker, run_name="r")
    writer.end("failed")
    writer.close()
    assert tracker.ended == ["failed"]


def test_a_tracker_without_end_run_is_refused() -> None:
    with pytest.raises(TypeError, match="not an ExperimentTracker"):
        TrackerWriter(object(), run_name="r")


def test_the_tracker_gets_the_lines_of_metrics_jsonl(tmp_path: Path) -> None:
    tracker = _Tracker()
    with TrackerWriter(tracker, run_name="sw") as writer:
        simulate(
            shallow_water(save_interval=200.0),
            tmp_path,
            diagnostics_per_save=2,
            writers=[writer],
        )
    lines = [
        json.loads(x) for x in (tmp_path / "metrics.jsonl").read_text().split("\n")[:-1]
    ]
    assert [step for step, _ in tracker.lines] == [line.pop("step") for line in lines]
    assert [metrics for _, metrics in tracker.lines] == lines
    assert tracker.ended == ["completed"]


def test_a_run_does_not_close_the_writers_it_is_given(tmp_path: Path) -> None:
    class Writer:
        def __init__(self) -> None:
            self.steps: list[int] = []
            self.closed = False

        def write(self, step: int, metrics: Mapping[str, float]) -> None:
            self.steps.append(step)

        def close(self) -> None:
            self.closed = True

    writer = Writer()
    simulate(
        shallow_water(save_interval=200.0),
        tmp_path,
        diagnostics_per_save=2,
        writers=[writer],
    )
    assert writer.steps == [1, 2, 3, 4, 5, 6]
    assert not writer.closed
