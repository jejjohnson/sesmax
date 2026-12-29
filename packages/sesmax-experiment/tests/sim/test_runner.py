"""The runner: its artifacts, its log, its failures, and restarts.

Ported from somax 9cb19b3 (``tests/test_cli_run.py``) to the testing component. The
tests of checkpoints are in ``test_checkpoints.py``.
"""

from __future__ import annotations

import dataclasses
import json
import re
import shutil
from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jaxtyping import PyTree
from run_specs import lorenz96, shallow_water

from sesmax_core import Accumulated, Model, io
from sesmax_core.component import AssertionFailedError, BuiltRun, Component
from sesmax_experiment._src.sim import artifacts
from sesmax_experiment._src.sim.artifacts import means_dataset
from sesmax_experiment.monitor import (
    BaseMonitor,
    MonitorVerdict,
    NonFiniteMonitor,
    SteadyStateMonitor,
)
from sesmax_experiment.sim import (
    IntegrationDivergedError,
    ModelSpec,
    OutputSpec,
    RunSpec,
    ScenarioSpec,
    TimesteppingSpec,
    build_run,
    load_yaml,
    open_run,
    restart,
    simulate,
    spinup,
    timeline_of,
)
from sesmax_testing import L96State, Lorenz96


def _json(path: Path) -> dict:
    return json.loads(path.read_text())


def _last(solution):
    return jax.tree.map(lambda y: y[-1], solution.ys)


def _chunk_lines(directory: Path) -> int:
    text = (directory / "run.log").read_text()
    return sum("| chunk " in line for line in text.splitlines())


class _NaNAfter(Model):
    """A ring that becomes NaN at a time, or is so from the start."""

    t: float = eqx.field(static=True)

    def vector_field(self, t: float, state: PyTree, args: PyTree | None = None):
        return L96State(x=jnp.where(t > self.t, jnp.nan, 0.0) * state.x)

    def apply_boundary_conditions(self, state: PyTree) -> PyTree:
        return state


class _Guarded(_NaNAfter):
    """The same, with a guard inside the tendency."""

    def vector_field(self, t: float, state: PyTree, args: PyTree | None = None):
        tendency = super().vector_field(t, state, args)
        bad = jnp.any(~jnp.isfinite(tendency.x))
        return L96State(x=eqx.error_if(tendency.x, bad, "non-finite tendency"))


def _component(model: Model, **kwargs) -> dict[str, Component]:
    def build(spec) -> BuiltRun:
        start = jnp.nan if spec["scenario"]["nondim"] else 1.0
        return BuiltRun(model=model, state0=L96State(x=jnp.full(4, start)))

    return {"toys": Component(name="toys", models={"toy": build}, **kwargs)}


def _toy_spec(**nondim) -> RunSpec:
    return RunSpec(
        scenario=ScenarioSpec(name="toy", nondim=nondim),
        model=ModelSpec(name="toy"),
        timestepping=TimesteppingSpec(t0=0.0, t1=1.0, dt=0.1, save_interval=0.5),
    )


class TestSimulate:
    @pytest.mark.slow
    def test_a_stable_run_writes_every_artifact(self, tmp_path: Path) -> None:
        result = simulate(shallow_water(save_interval=200.0), tmp_path)
        assert {p.name for p in tmp_path.iterdir()} == {
            "snapshots.zarr",
            "final_state.zarr",
            "metrics.json",
            "resolved.yaml",
            "manifest.json",
            "run.log",
            "metrics.jsonl",
        }
        assert result.output_dir == tmp_path
        assert result.metrics_path is not None
        for key, value in _json(result.metrics_path).items():
            if isinstance(value, int | float):
                assert np.isfinite(value), key

    def test_the_snapshots_are_the_states_at_the_saves(self, tmp_path: Path) -> None:
        result = simulate(shallow_water(save_interval=200.0), tmp_path)
        assert result.snapshots_path is not None
        ds = io.load_dataset(result.snapshots_path)
        np.testing.assert_array_equal(ds["time"], [0.0, 200.0, 400.0, 600.0])
        last = io.load_dataset(result.final_state_path)
        np.testing.assert_array_equal(ds["h"][-1], last["h"][0])
        np.testing.assert_array_equal(last["h"][0], np.asarray(result.state.h))

    @pytest.mark.slow
    def test_the_run_is_the_model_s_own(self, tmp_path: Path) -> None:
        result = simulate(lorenz96(), tmp_path)
        model = Lorenz96.create(F=8.0)
        state = L96State(x=jnp.full(12, 8.0).at[0].add(0.01))
        for start in (0.0, 0.2):
            run = model.integrate(state, t0=start, t1=start + 0.2, dt=0.01)
            state = L96State(x=run.ys.x[-1])
        np.testing.assert_allclose(result.state.x, state.x, rtol=1e-5)
        assert result.n_steps == 40

    @pytest.mark.slow
    def test_metrics_hold_diagnostics_and_the_component_s(self, tmp_path: Path) -> None:
        result = simulate(shallow_water(), tmp_path)
        metrics = _json(tmp_path / "metrics.json")
        # A scalar keeps its name; a field gives its mean, maximum and minimum.
        assert metrics["energy"] > 0.0
        assert metrics["relative_vorticity_max"] >= metrics["relative_vorticity_mean"]
        # The component's ``evaluate``, and the run's own numbers.
        assert metrics["largest_h"] > 0.5
        assert metrics["n_steps"] == result.n_steps == 60
        assert metrics["mode"] == "simulate"
        assert (metrics["t0"], metrics["t1"]) == (0.0, 600.0)

    def test_the_manifest_has_the_commit_the_run_started_at(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A commit made while a run goes on is not the code it ran."""
        head = {"commit": "before"}

        def provenance(packages: object, *, repo: object) -> dict[str, Any]:
            return {
                "packages": {},
                "python": "",
                "git_commit": head["commit"],
                "git_dirty": False,
            }

        class Commit(BaseMonitor):
            name = "commit"

            def on_chunk_end(self, model: Any, state: Any, info: Any) -> Any:
                head["commit"] = "after"
                return super().on_chunk_end(model, state, info)

        monkeypatch.setattr(artifacts, "provenance", provenance)
        simulate(shallow_water(), tmp_path, monitors=[Commit()])
        assert head["commit"] == "after"
        assert _json(tmp_path / "manifest.json")["git_commit"] == "before"

    def test_the_manifest_says_how_to_repeat_the_run(self, tmp_path: Path) -> None:
        simulate(shallow_water(), tmp_path)
        data = _json(tmp_path / "manifest.json")
        assert data["numerics"] == {
            "model_class": "LinearShallowWater2D",
            "bc": "periodic",
        }
        assert data["versions"]["sesmax-experiment"]
        assert re.fullmatch(r"[0-9a-f]{64}", data["config_sha256"])
        assert load_yaml(str(tmp_path / "resolved.yaml")) == shallow_water()

    def test_the_config_hash_sees_every_block(self, tmp_path: Path) -> None:
        simulate(lorenz96(), tmp_path / "si")
        simulate(lorenz96(nondim=True), tmp_path / "nd")
        hashes = {
            _json(tmp_path / d / "manifest.json")["config_sha256"] for d in ("si", "nd")
        }
        assert len(hashes) == 2

    def test_outputs_can_be_switched_off(self, tmp_path: Path) -> None:
        output = OutputSpec(write_snapshots=False, write_metrics=False)
        result = simulate(shallow_water(output=output), tmp_path)
        assert result.snapshots_path is None
        assert result.metrics_path is None
        assert not (tmp_path / "snapshots.zarr").exists()
        assert not (tmp_path / "metrics.json").exists()

    @pytest.mark.slow
    def test_the_artifacts_of_an_earlier_run_are_replaced(self, tmp_path: Path) -> None:
        simulate(shallow_water(t1=600.0, save_interval=200.0), tmp_path)
        simulate(shallow_water(t1=300.0), tmp_path)
        ds = io.load_dataset(tmp_path / "snapshots.zarr")
        np.testing.assert_array_equal(ds["time"], [0.0, 300.0])

    def test_a_monitor_can_stop_it(self, tmp_path: Path) -> None:
        class Stop(BaseMonitor):
            name = "stop"

            def on_chunk_end(self, model, state, info) -> MonitorVerdict:
                return MonitorVerdict(terminate=True, reason="enough")

        with pytest.raises(IntegrationDivergedError, match="enough"):
            simulate(shallow_water(), tmp_path, monitors=[Stop()])


class TestDivergence:
    @pytest.mark.slow
    def test_a_step_too_large_raises_and_writes_nothing(self, tmp_path: Path) -> None:
        """The Courant number is about 4, which blows up within the run."""
        spec = shallow_water(t1=48 * 2000.0, dt=2000.0, nx=64, save_interval=9600.0)
        with pytest.raises(IntegrationDivergedError) as error:
            simulate(spec, tmp_path)
        assert "non-finite" in str(error.value)
        assert "CFL" in str(error.value)
        for name in ("snapshots.zarr", "final_state.zarr", "metrics.json"):
            assert not (tmp_path / name).exists()
        assert "FAILED: IntegrationDivergedError" in (tmp_path / "run.log").read_text()

    def test_a_state_that_is_not_finite_stops_the_run(self, tmp_path: Path) -> None:
        among = _component(_NaNAfter(t=0.6))
        with pytest.raises(IntegrationDivergedError, match="non-finite"):
            simulate(_toy_spec(), tmp_path, among=among)
        # The snapshots taken before are kept aside.
        ds = io.load_dataset(tmp_path / "snapshots.partial.zarr")
        np.testing.assert_array_equal(ds["time"], [0.0, 0.5])

    def test_it_is_found_without_monitors(self, tmp_path: Path) -> None:
        among = _component(_NaNAfter(t=0.6))
        with pytest.raises(IntegrationDivergedError, match=r"x \(4/4 non-finite\)"):
            simulate(_toy_spec(), tmp_path, among=among, monitors=[])

    def test_an_initial_state_that_is_not_finite_is_named(self, tmp_path: Path) -> None:
        among = _component(_NaNAfter(t=2.0))
        with pytest.raises(IntegrationDivergedError, match="initial state was already"):
            simulate(_toy_spec(start=1.0), tmp_path, among=among)

    def test_a_guard_in_the_tendency_is_the_same_error(self, tmp_path: Path) -> None:
        among = _component(_Guarded(t=0.6))
        with pytest.raises(IntegrationDivergedError, match="non-finite tendency"):
            simulate(_toy_spec(), tmp_path, among=among)

    def test_the_mode_is_in_the_message(self, tmp_path: Path) -> None:
        among = _component(_NaNAfter(t=0.6))
        with pytest.raises(IntegrationDivergedError, match="spinup integration"):
            spinup(_toy_spec(), tmp_path, among=among)


class TestRunLog:
    def test_every_run_writes_one(self, tmp_path: Path) -> None:
        simulate(shallow_water(), tmp_path)
        log = (tmp_path / "run.log").read_text()
        for part in (
            "sesmax-experiment/simulate",
            "integration starting",
            "chunk 0/1",
            "chunk 1/1",
            "finished cleanly",
        ):
            assert part in log

    def test_a_chunk_s_line_has_its_fields_and_its_energy(self, tmp_path: Path) -> None:
        simulate(shallow_water(), tmp_path)
        line = [
            x for x in (tmp_path / "run.log").read_text().splitlines() if "1/1" in x
        ]
        assert "energy=" in line[0]
        assert "h=" in line[0] or "h[" in line[0]
        assert "m/s" in line[0]

    @pytest.mark.slow
    def test_more_chunks_between_saves_give_more_lines(self, tmp_path: Path) -> None:
        simulate(shallow_water(), tmp_path / "one")
        simulate(shallow_water(), tmp_path / "four", diagnostics_per_save=4)
        assert _chunk_lines(tmp_path / "one") == 2
        assert _chunk_lines(tmp_path / "four") == 5
        times = [
            io.load_dataset(tmp_path / d / "snapshots.zarr")["time"].values
            for d in ("one", "four")
        ]
        np.testing.assert_array_equal(*times)


class TestChecks:
    def test_a_check_runs_before_the_run(self, tmp_path: Path) -> None:
        spec = shallow_water(dt=2000.0, t1=4000.0, assertions={"gravity_wave_cfl": {}})
        with pytest.raises(AssertionFailedError, match="Courant number"):
            simulate(spec, tmp_path)
        assert not (tmp_path / "run.log").exists()

    def test_its_parameters_are_the_spec_s(self, tmp_path: Path) -> None:
        spec = shallow_water(assertions={"gravity_wave_cfl": {"limit": 1e-6}})
        with pytest.raises(AssertionFailedError, match="not below 1e-06"):
            simulate(spec, tmp_path)
        spec = shallow_water(assertions={"gravity_wave_cfl": {"limit": 0.5}})
        simulate(spec, tmp_path)

    def test_an_unknown_check_is_an_error(self, tmp_path: Path) -> None:
        with pytest.raises(AssertionFailedError, match="unknown assertion"):
            simulate(shallow_water(assertions={"no_such_check": {}}), tmp_path)


def _with_regrid(regrid) -> dict[str, Component]:
    """The testing component, with a way to regrid or none."""
    component, _ = build_run(shallow_water())
    return {component.name: dataclasses.replace(component, regrid=regrid)}


def _repeated(source: Model, state: PyTree, target: Model) -> PyTree:
    """Each cell of a coarse grid, twice each way."""
    twice = jax.tree.map(
        lambda x: jnp.pad(x[1:-1, 1:-1].repeat(2, 0).repeat(2, 1), 1), state
    )
    return target.apply_boundary_conditions(twice)


def _checkpoint(directory: Path, attrs: dict, t: float = 200.0, nx: int = 16) -> Path:
    """A state with the attributes a checkpoint carries."""
    result = simulate(shallow_water(t1=t, nx=nx), directory / "stage1")
    path = directory / "checkpoint.zarr"
    io.save_dataset(io.state_to_dataset(result.state, time=t, attrs=attrs), path)
    return path


class TestRestart:
    def test_spinup_then_restart(self, tmp_path: Path) -> None:
        spun = spinup(shallow_water(), tmp_path / "spinup")
        assert {p.name for p in (tmp_path / "spinup").iterdir()} == {
            "final_state.zarr",
            "resolved.yaml",
            "manifest.json",
            "run.log",
            "metrics.jsonl",
        }
        result = restart(
            shallow_water(), tmp_path / "prod", restart_from=spun.final_state_path
        )
        assert result.snapshots_path is not None
        ds = io.load_dataset(result.snapshots_path)
        np.testing.assert_array_equal(ds["h"][0], np.asarray(spun.state.h))
        # A final state records no time, so the spec's whole window is run.
        np.testing.assert_array_equal(ds["time"], [0.0, 600.0])

    def test_a_run_in_two_parts_is_the_run(self, tmp_path: Path) -> None:
        whole = simulate(shallow_water(t1=400.0, save_interval=200.0), tmp_path / "all")
        path = _checkpoint(tmp_path, {"sesmax_sim_t": 200.0})
        second = restart(
            shallow_water(t1=400.0, save_interval=200.0),
            tmp_path / "second",
            restart_from=path,
        )
        np.testing.assert_array_equal(whole.state.h, second.state.h)

    @pytest.mark.parametrize("prefix", ["sesmax", "somax"])
    def test_the_start_moves_to_the_checkpoint(
        self, tmp_path: Path, prefix: str
    ) -> None:
        path = _checkpoint(tmp_path, {f"{prefix}_sim_t": 200.0})
        restart(
            shallow_water(save_interval=200.0), tmp_path / "next", restart_from=path
        )
        log = (tmp_path / "next" / "run.log").read_text()
        assert re.search(r"integration starting:[^\n]*\bt0=200 s\b", log)
        ds = io.load_dataset(tmp_path / "next" / "snapshots.zarr")
        np.testing.assert_array_equal(ds["time"], [200.0, 400.0, 600.0])

    @pytest.mark.slow
    def test_a_stop_before_the_first_save_writes_no_snapshots(
        self, tmp_path: Path
    ) -> None:
        # From t = 100 the first save is at t = 200, after the stop.
        path = _checkpoint(tmp_path, {"sesmax_sim_t": 100.0}, t=100.0)
        result = restart(
            shallow_water(save_interval=200.0),
            tmp_path / "next",
            restart_from=path,
            monitors=[_StopAfterFirst()],
        )
        assert result.status == "stopped" and result.snapshots_path is None
        assert not (tmp_path / "next" / "snapshots.zarr").exists()
        assert (tmp_path / "next" / "manifest.json").exists()

    def test_a_time_that_is_not_a_number_raises(self, tmp_path: Path) -> None:
        path = _checkpoint(tmp_path, {"sesmax_sim_t": "not-a-number"})
        with pytest.raises(ValueError, match="non-numeric sim_t"):
            restart(shallow_water(), tmp_path / "next", restart_from=path)

    def test_nothing_left_to_run_raises(self, tmp_path: Path) -> None:
        path = _checkpoint(tmp_path, {"sesmax_sim_t": 600.0}, t=600.0)
        with pytest.raises(ValueError, match="nothing left"):
            restart(shallow_water(), tmp_path / "next", restart_from=path)

    def test_another_model_s_state_raises(self, tmp_path: Path) -> None:
        spun = spinup(lorenz96(), tmp_path / "spinup")
        with pytest.raises(TypeError, match="holds a L96State"):
            restart(
                shallow_water(), tmp_path / "next", restart_from=spun.final_state_path
            )

    def test_a_restart_into_its_own_directory_raises(self, tmp_path: Path) -> None:
        """It would remove the state it starts from."""
        spun = spinup(shallow_water(), tmp_path)
        with pytest.raises(ValueError, match="another directory"):
            restart(shallow_water(), tmp_path, restart_from=spun.final_state_path)
        assert spun.final_state_path.is_dir()

    @pytest.mark.slow
    def test_another_grid_s_state_raises(self, tmp_path: Path) -> None:
        spun = spinup(shallow_water(nx=8), tmp_path / "spinup")
        with pytest.raises(ValueError, match="shape"):
            restart(
                shallow_water(), tmp_path / "next", restart_from=spun.final_state_path
            )

    def test_a_state_of_another_grid_is_regridded(self, tmp_path: Path) -> None:
        ours = _with_regrid(_repeated)
        path = _checkpoint(tmp_path, {"sesmax_sim_t": 200.0}, nx=8)
        # The checkpoint is outside its run, so its resolved.yaml is not found.
        with pytest.raises(FileNotFoundError, match=r"resolved\.yaml"):
            restart(
                shallow_water(),
                tmp_path / "lost",
                restart_from=path,
                regrid=True,
                among=ours,
            )
        shutil.copytree(path, tmp_path / "stage1" / "checkpoint.zarr")
        result = restart(
            shallow_water(),
            tmp_path / "next",
            restart_from=tmp_path / "stage1" / "checkpoint.zarr",
            regrid=True,
            among=ours,
        )
        start = io.load_dataset(result.snapshots_path)
        # The whole window is run, although the state records a time.
        np.testing.assert_array_equal(start["time"], [0.0, 600.0])
        coarse = io.load_dataset(path)["h"][0, 1:-1, 1:-1]
        np.testing.assert_array_equal(start["h"][0, 1:-1:2, 1:-1:2], coarse)
        parent = _json(tmp_path / "next" / "manifest.json")["parent"]
        assert parent["regridded"] is True and parent["t"] is None
        assert parent["path"] == "../stage1"
        # The two are not one run in time.
        assert open_run(tmp_path / "next").sizes["time"] == 2

    def test_a_component_that_cannot_regrid_says_so(self, tmp_path: Path) -> None:
        spun = spinup(shallow_water(nx=8), tmp_path / "spinup")
        with pytest.raises(ValueError, match="cannot regrid"):
            restart(
                shallow_water(),
                tmp_path / "next",
                restart_from=spun.final_state_path,
                regrid=True,
                among=_with_regrid(None),
            )

    @pytest.mark.parametrize("nondim", [False, True])
    def test_other_units_raise(self, tmp_path: Path, nondim: bool) -> None:
        spun = spinup(lorenz96(nondim=nondim), tmp_path / "spinup")
        with pytest.raises(ValueError, match="wrong units"):
            restart(
                lorenz96(nondim=not nondim),
                tmp_path / "next",
                restart_from=spun.final_state_path,
            )

    def test_a_store_from_somax_loads(self, tmp_path: Path) -> None:
        """somax marks the units ``somax_coordinates``."""
        result = simulate(lorenz96(nondim=True), tmp_path / "stage1")
        path = tmp_path / "final_state.zarr"
        attrs = {"somax_coordinates": "nondimensional", "somax_sim_mode": "run"}
        io.save_dataset(io.state_to_dataset(result.state, time=0.4, attrs=attrs), path)
        restart(lorenz96(nondim=True), tmp_path / "next", restart_from=path)
        with pytest.raises(ValueError, match="wrong units"):
            restart(lorenz96(), tmp_path / "si", restart_from=path)


class TestTimeline:
    """The saves are exactly ``save_interval`` apart, and the end closes them."""

    def _saves(self, t1: float, interval: float, **kwargs) -> np.ndarray:
        timeline = timeline_of(
            shallow_water(t1=t1, dt=0.1, save_interval=interval), **kwargs
        )
        return timeline.edges[sorted(timeline.snapshots)]

    def test_an_interval_that_divides_the_window(self) -> None:
        np.testing.assert_array_equal(self._saves(10.0, 1.0), np.arange(11.0))

    def test_one_that_does_not_is_closed_by_the_end(self) -> None:
        np.testing.assert_array_equal(self._saves(10.0, 6.0), [0.0, 6.0, 10.0])

    def test_months_of_a_year(self) -> None:
        year, month = 365.25 * 86400.0, 30 * 86400.0
        saves = self._saves(year, month)
        np.testing.assert_array_equal(saves[:13], month * np.arange(13))
        assert saves.shape == (14,) and saves[-1] == year

    def test_only_the_final_state(self) -> None:
        np.testing.assert_array_equal(
            self._saves(10.0, 1.0, only_final=True), [0.0, 10.0]
        )

    def test_chunks_between_the_saves(self) -> None:
        timeline = timeline_of(
            shallow_water(t1=10.0, dt=0.1, save_interval=6.0), diagnostics_per_save=2
        )
        np.testing.assert_array_equal(timeline.edges, [0.0, 3.0, 6.0, 8.0, 10.0])
        assert sorted(timeline.snapshots) == [0, 2, 4]


class _StopAfterFirst(BaseMonitor):
    """Stops a run resumably after its first chunk."""

    name = "stop_after_first"

    def on_chunk_end(self, model, state, info) -> MonitorVerdict:
        due = info.index == 0
        return MonitorVerdict(
            terminate=due, reason="enough" if due else None, resumable=True
        )


PID = {"kind": "pid", "rtol": 1e-6, "atol": 1e-9}


def _adaptive(**controller) -> RunSpec:
    spec = lorenz96()
    spec.timestepping = dataclasses.replace(
        spec.timestepping, solver="tsit5", controller=PID | controller
    )
    return spec


class TestStepper:
    @pytest.mark.slow
    def test_the_spec_s_stepper_runs_and_is_recorded(self, tmp_path: Path) -> None:
        result = simulate(_adaptive(), tmp_path)
        assert result.status == "finished"
        numerics = _json(tmp_path / "manifest.json")["numerics"]
        assert numerics["solver"] == "tsit5"
        assert numerics["controller"] == PID
        # An adaptive step is not the fixed one: 40 steps of 0.01 to t = 0.4.
        assert result.n_steps != 40

    def test_a_spec_without_it_records_nothing(self, tmp_path: Path) -> None:
        simulate(lorenz96(), tmp_path)
        numerics = _json(tmp_path / "manifest.json")["numerics"]
        assert "solver" not in numerics and "controller" not in numerics

    @pytest.mark.slow
    def test_a_restart_keeps_the_stepper(self, tmp_path: Path) -> None:
        first = simulate(_adaptive(), tmp_path / "first", monitors=[_StopAfterFirst()])
        assert first.status == "stopped"
        with pytest.raises(ValueError, match="continues a run with its own stepper"):
            restart(
                _adaptive(rtol=1e-5),
                tmp_path / "other",
                restart_from=tmp_path / "first",
                monitors=[],
            )
        rest = restart(
            _adaptive(), tmp_path / "rest", restart_from=tmp_path / "first", monitors=[]
        )
        assert rest.status == "finished"


class _Complete(BaseMonitor):
    """Says the run is complete after every chunk."""

    name = "complete"

    def on_chunk_end(self, model, state, info) -> MonitorVerdict:
        return MonitorVerdict(terminate=True, reason="done", complete=True)


class TestEndEarly:
    @pytest.mark.slow
    def test_a_settled_run_ends_early_and_is_finished(self, tmp_path: Path) -> None:
        """Lorenz-96 with F = 0.5 decays to its fixed point x = F."""
        spec = lorenz96()
        spec.model.params["F"] = 0.5
        spec.timestepping = TimesteppingSpec(
            t0=0.0, t1=100.0, dt=0.01, save_interval=1.0
        )
        monitor = SteadyStateMonitor(rtol=1e-8, patience=3)
        result = simulate(spec, tmp_path, monitors=[NonFiniteMonitor(), monitor])
        assert result.status == "finished"
        manifest = _json(tmp_path / "manifest.json")
        assert manifest["status"] == "finished"
        assert "steady_state" in manifest["reason"]
        assert manifest["t1"] < 100.0
        assert result.final_state_path is not None and result.metrics_path is not None
        assert _json(result.metrics_path)["t1"] == manifest["t1"]
        final = io.load_dataset(result.final_state_path)
        np.testing.assert_allclose(final["x"][0], 0.5, atol=1e-3)
        # The last state is the last snapshot, at the time the run ended.
        ds = io.load_dataset(tmp_path / "snapshots.zarr")
        assert float(ds["time"][-1]) == manifest["t1"]
        np.testing.assert_array_equal(ds["x"][-1], final["x"][0])

    @pytest.mark.slow
    def test_a_state_that_is_not_finite_is_still_a_failure(
        self, tmp_path: Path
    ) -> None:
        among = _component(_NaNAfter(t=0.0))
        with pytest.raises(IntegrationDivergedError, match="non-finite"):
            simulate(_toy_spec(), tmp_path, among=among, monitors=[_Complete()])
        assert not (tmp_path / "final_state.zarr").exists()


class TestOutput:
    """``output.zarr``: the named fields and observables on their own cadence."""

    def _spec(self, **output) -> RunSpec:
        return shallow_water(save_interval=600.0, output=OutputSpec(**output))

    @pytest.mark.slow
    def test_it_holds_only_the_names_at_every(self, tmp_path: Path) -> None:
        result = simulate(
            self._spec(fields=["h"], observables=["ssh"], every=200.0), tmp_path
        )
        ds = io.load_dataset(tmp_path / "output.zarr")
        assert set(ds.data_vars) == {"h", "ssh"}
        np.testing.assert_array_equal(ds["time"], [0.0, 200.0, 400.0, 600.0])
        # The snapshots keep their own cadence.
        snapshots = io.load_dataset(tmp_path / "snapshots.zarr")
        np.testing.assert_array_equal(snapshots["time"], [0.0, 600.0])
        assert ds.attrs["save_interval"] == snapshots.attrs["save_interval"]
        # The observable of the testing component is the height at T.
        assert ds["ssh"].attrs["cfield_loc"] == "T"
        np.testing.assert_array_equal(ds["ssh"][-1], np.asarray(result.state.h))
        np.testing.assert_array_equal(ds["h"][0], snapshots["h"][0])
        np.testing.assert_array_equal(ds["h"][-1], snapshots["h"][-1])

    @pytest.mark.slow
    def test_the_cadence_need_not_divide_the_snapshots(self, tmp_path: Path) -> None:
        spec = shallow_water(
            save_interval=200.0, output=OutputSpec(fields=["u"], every=250.0)
        )
        simulate(spec, tmp_path)
        ds = io.load_dataset(tmp_path / "output.zarr")
        np.testing.assert_array_equal(ds["time"], [0.0, 250.0, 500.0, 600.0])
        snapshots = io.load_dataset(tmp_path / "snapshots.zarr")
        np.testing.assert_array_equal(snapshots["time"], [0.0, 200.0, 400.0, 600.0])

    def test_every_defaults_to_the_snapshots(self) -> None:
        timeline = timeline_of(
            shallow_water(save_interval=200.0, output=OutputSpec(fields=["h"]))
        )
        assert timeline.edges.tolist() == [0.0, 200.0, 400.0, 600.0]

    def test_a_spinup_cuts_no_chunks_for_it(self) -> None:
        spec = self._spec(fields=["h"], every=200.0)
        assert timeline_of(spec, only_final=True).edges.tolist() == [0.0, 600.0]

    @pytest.mark.slow
    def test_a_restart_keeps_the_cadence_of_its_run(self, tmp_path: Path) -> None:
        # From t = 100, between two writes, the next is at t = 150, not at 250.
        path = _checkpoint(tmp_path, {"sesmax_sim_t": 100.0}, t=100.0)
        spec = self._spec(fields=["h"], every=150.0)
        restart(spec, tmp_path / "next", restart_from=path)
        ds = io.load_dataset(tmp_path / "next" / "output.zarr")
        np.testing.assert_array_equal(ds["time"], [150.0, 300.0, 450.0, 600.0])

    def test_a_time_since_1970_does_not_widen_a_write(self, tmp_path: Path) -> None:
        """A billionth of 1.75e9 s is longer than the chunks, not than the run."""
        t0 = 1.75e9
        spec = dataclasses.replace(
            lorenz96(output=OutputSpec(fields=["x"], every=0.2)),
            timestepping=TimesteppingSpec(
                t0=t0, t1=t0 + 0.4, dt=0.01, save_interval=0.1
            ),
        )
        with jax.enable_x64(True):
            simulate(spec, tmp_path)
        ds = io.load_dataset(tmp_path / "output.zarr")
        np.testing.assert_allclose(ds["time"] - t0, [0.0, 0.2, 0.4], atol=1e-6)

    @pytest.mark.parametrize(
        ("output", "match"),
        [
            ({"fields": ["eta"]}, r"output.fields names \['eta'\]"),
            ({"observables": ["sst"]}, "does not offer"),
        ],
    )
    def test_an_unknown_name_is_refused(
        self, tmp_path: Path, output: dict, match: str
    ) -> None:
        with pytest.raises(ValueError, match=match):
            simulate(self._spec(**output), tmp_path)


class TestMeans:
    def _spec(self, **output) -> RunSpec:
        return lorenz96(output=OutputSpec(means=["x", "energy"], **output))

    @pytest.mark.slow
    def test_the_means_of_each_window_are_written(self, tmp_path: Path) -> None:
        plain = simulate(lorenz96(), tmp_path / "plain")
        result = simulate(self._spec(), tmp_path / "means")
        # The integrals do not enter the model: the state is the same, bit for bit.
        np.testing.assert_array_equal(result.state.x, plain.state.x)
        ds = io.load_dataset(tmp_path / "means" / "means.zarr")
        np.testing.assert_allclose(ds["time"], [0.2, 0.4])
        np.testing.assert_allclose(ds["window_start"], [0.0, 0.2])
        assert ds["x"].shape == (2, 12) and ds["energy"].shape == (2,)
        # The second window is independent of the first: its integral restarts.
        model = Lorenz96.create(F=8.0)
        bar = Accumulated.create(model, {"x": lambda s: s.x})
        snapshots = io.load_dataset(tmp_path / "plain" / "snapshots.zarr")
        start = L96State(x=jnp.asarray(snapshots["x"][1].values))
        end = bar.integrate(bar.init(start), 0.2, 0.4, 0.01)
        np.testing.assert_allclose(
            ds["x"][1], bar.means(_last(end), 0.2)["x"], rtol=1e-5, atol=1e-6
        )
        numerics = _json(tmp_path / "means" / "manifest.json")["numerics"]
        assert numerics["means"] == ["x", "energy"]

    @pytest.mark.slow
    def test_chunks_give_the_same_means(self, tmp_path: Path) -> None:
        simulate(self._spec(), tmp_path / "one")
        simulate(self._spec(), tmp_path / "four", diagnostics_per_save=4)
        one = io.load_dataset(tmp_path / "one" / "means.zarr")
        four = io.load_dataset(tmp_path / "four" / "means.zarr")
        for name in ("x", "energy"):
            np.testing.assert_allclose(four[name], one[name], rtol=1e-5, atol=1e-6)

    def test_means_of_one_rank_and_other_sizes_get_their_own_dims(self) -> None:
        ds = means_dataset(
            {
                "h": np.zeros((18, 18)),  # with its ghost ring
                "q": np.ones((16, 16)),  # the interior
                "u": np.ones((16, 16)),
                "energy": np.ones(3),  # one per layer
                "x": np.ones(16),
            },
            time=1.0,
            start=0.0,
        )
        assert ds["h"].dims == ("time", "h_y", "h_x")
        assert ds["q"].dims == ("time", "q_y", "q_x")
        assert ds["energy"].dims == ("time", "energy_x")
        assert ds["x"].dims == ("time", "x_x")
        # Alone, a grid's means share the names of a state.
        same = means_dataset(
            {"q": np.ones((16, 16)), "u": np.ones((16, 16))}, time=1.0, start=0.0
        )
        assert same["q"].dims == same["u"].dims == ("time", "y", "x")

    def test_an_unknown_quantity_is_refused(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="neither a field of the state"):
            simulate(lorenz96(output=OutputSpec(means=["ssh"])), tmp_path)
