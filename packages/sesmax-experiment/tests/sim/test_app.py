"""The command line: somax's commands and arguments."""

from __future__ import annotations

import json
import os
import signal
from pathlib import Path

import pytest
from run_specs import shallow_water

from sesmax_experiment.monitor import BaseMonitor, MonitorVerdict
from sesmax_experiment.sim import DebugSpec, app, dump_yaml, load_yaml


@pytest.fixture
def config(tmp_path: Path) -> Path:
    spec = shallow_water(debug=DebugSpec(scenario={"grid": {"nx": 8, "ny": 8}}))
    path = tmp_path / "spec.yaml"
    dump_yaml(spec, str(path))
    return path


def _run(*args: object) -> None:
    app([str(a) for a in args], result_action="return_value")


@pytest.mark.slow
def test_simulate_and_restart(config: Path, tmp_path: Path) -> None:
    _run("spinup", "--config", config, "--output-dir", tmp_path / "spinup")
    state = tmp_path / "spinup" / "final_state.zarr"
    _run(
        "restart",
        "--config",
        config,
        "--from",
        state,
        "--output-dir",
        tmp_path / "prod",
    )
    _run("simulate", "--config", config, "--output-dir", tmp_path / "run", "--debug")
    assert (tmp_path / "prod" / "snapshots.zarr").is_dir()
    resolved = load_yaml(str(tmp_path / "run" / "resolved.yaml"))
    assert resolved.scenario.grid["nx"] == 8


@pytest.mark.slow
def test_diagnostics_per_save_reaches_the_run(config: Path, tmp_path: Path) -> None:
    _run(
        "simulate",
        *("--config", config, "--output-dir", tmp_path / "run"),
        *("--diagnostics-per-save", 3),
    )
    assert "chunk 3/3" in (tmp_path / "run" / "run.log").read_text()


def test_list_models(capsys: pytest.CaptureFixture[str]) -> None:
    _run("list-models")
    assert "testing:\n  - linear_swm\n  - lorenz96" in capsys.readouterr().out


def test_show_config(config: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _run("show-config", config)
    assert "name: linear_swm" in capsys.readouterr().out


def test_a_limit_of_wall_time_has_an_exit_code(config: Path, tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as stopped:
        _run(
            "simulate",
            *("--config", config, "--output-dir", tmp_path / "a"),
            *("--diagnostics-per-save", 2, "--max-wall-seconds", 0.0),
        )
    assert stopped.value.code == 75
    _run(
        "restart",
        *("--config", config, "--from", tmp_path / "a"),
        *("--output-dir", tmp_path / "b", "--diagnostics-per-save", 2),
    )
    assert (tmp_path / "b" / "final_state.zarr").is_dir()


class _Kill(BaseMonitor):
    """Sends the process a SIGTERM after the first chunk."""

    name = "kill"

    def on_chunk_end(self, model, state, info) -> MonitorVerdict:
        if info.index == 0:
            os.kill(os.getpid(), signal.SIGTERM)
        return MonitorVerdict()


@pytest.mark.slow
def test_a_signal_stops_the_command(
    config: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "sesmax_experiment._src.sim.app.default_monitors", lambda: [_Kill()]
    )
    before = signal.getsignal(signal.SIGTERM)
    with pytest.raises(SystemExit) as stopped:
        _run(
            "simulate",
            *("--config", config, "--output-dir", tmp_path / "a"),
            *("--diagnostics-per-save", 2),
        )
    assert stopped.value.code == 75
    manifest = json.loads((tmp_path / "a" / "manifest.json").read_text())
    assert manifest["status"] == "stopped"
    assert "received SIGTERM" in manifest["reason"]
    assert (tmp_path / "a" / "checkpoints" / "00000001.zarr").is_dir()
    assert signal.getsignal(signal.SIGTERM) == before


@pytest.mark.slow
def test_checkpoints_are_written_and_kept(config: Path, tmp_path: Path) -> None:
    _run(
        "simulate",
        *("--config", config, "--output-dir", tmp_path / "a"),
        *("--diagnostics-per-save", 5, "--checkpoint-every-n-chunks", 1),
        *("--checkpoint-every-seconds", 1e9, "--keep-last", 1, "--keep-every", 2),
    )
    names = sorted(p.name for p in (tmp_path / "a" / "checkpoints").iterdir())
    assert names == ["00000002.zarr", "00000004.zarr", "00000005.zarr"]


@pytest.mark.parametrize(
    "option", ["--checkpoint-every-n-chunks", "--checkpoint-every-seconds"]
)
def test_a_cadence_is_not_negative(config: Path, tmp_path: Path, option: str) -> None:
    with pytest.raises(ValueError, match=">= 0"):
        _run("simulate", "--config", config, "--output-dir", tmp_path, f"{option}=-1")
