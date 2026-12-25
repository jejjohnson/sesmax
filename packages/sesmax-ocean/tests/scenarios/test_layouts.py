"""What a run stores says where its numbers are: coordinates, units, and no ghosts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import jax
import numpy as np
import pytest
import xarray as xr

from sesmax_core import io
from sesmax_core.component import BuiltRun
from sesmax_ocean._src.swm._shared import POINTS
from sesmax_ocean.basins import placeholder_bundle, write_bundle
from sesmax_ocean.scenarios import build_ocean_run


# The bundles are made up, and small.
pytestmark = pytest.mark.filterwarnings("ignore:.*is a placeholder:UserWarning")

NX, NY, LX, LY = 12, 8, 1.2e6, 8.0e5
BOX = {
    "name": "double_gyre",
    "grid": {"Lx": LX, "Ly": LY},
    "forcing": {"wind_amplitude": 1.0e-12},
}
GRID = {"kind": "grid", "nx": NX, "ny": NY}
LAYERS = {"H": [400.0, 1100.0], "g_prime": [9.81, 0.025]}


def _box(model: str, *, layered: bool = False, **params: Any) -> BuiltRun:
    params = {"lateral_viscosity": 2.0e4, **params}
    block: dict[str, Any] = {"name": model, "params": params}
    if layered:
        block["stratification"] = LAYERS
    return build_ocean_run({"scenario": BOX, "model": block, "discretization": GRID})


def _basin(tmp_path: Path, name: str, model: dict[str, Any], **blocks: Any) -> BuiltRun:
    bundle = placeholder_bundle(name, nx=24, ny=12)
    path = write_bundle(bundle, tmp_path / f"{name}.zarr")
    scenario = {"name": name, "grid": {"bundle": str(path), "bottom": "flat"}}
    return build_ocean_run({"scenario": scenario, "model": model, **blocks})


def _state(run: BuiltRun, steps: int = 3, dt: float = 600.0) -> Any:
    """A state that has moved."""
    sol = run.model.integrate(run.state0, t0=0.0, t1=steps * dt, dt=dt)
    return jax.tree.map(lambda x: x[-1], sol.ys)


def _written(run: BuiltRun, state: Any, tmp_path: Path) -> xr.Dataset:
    """A snapshot, through a store."""
    assert run.layout is not None
    ds = io.apply_layout(io.state_to_dataset(state, time=1.0), run.layout, ghosts=False)
    io.save_dataset(ds, tmp_path / "s.zarr")
    return io.load_dataset(tmp_path / "s.zarr")


def test_a_box_of_shallow_water_keeps_its_faces_apart(tmp_path: Path) -> None:
    run = _box("nonlinear_swm", bc="wall")
    ds = _written(run, run.state0, tmp_path)
    assert ds["thickness"].dims == ("time", "y", "x")
    assert ds["zonal_velocity"].dims == ("time", "y", "x_u")
    assert ds["meridional_velocity"].dims == ("time", "y_v", "x")
    points = {name: ds[name].attrs["stagger"] for name in POINTS}
    assert points == {name: point.lower() for name, point in POINTS.items()}
    units = [ds[name].attrs["units"] for name in POINTS]
    assert units == ["m", "m s-1", "m s-1"]
    # the centres of the cells, and the walls among the faces
    np.testing.assert_allclose(ds["x"], (np.arange(NX) + 0.5) * LX / NX, rtol=1e-6)
    np.testing.assert_allclose(ds["x_u"], np.arange(NX + 1) * LX / NX, rtol=1e-6)
    np.testing.assert_allclose(ds["y_v"], np.arange(NY + 1) * LY / NY, rtol=1e-6)
    assert ds["x"].attrs["units"] == "m"
    # a number of seconds, not a timedelta
    assert ds["time"].dtype == np.float64
    assert ds["time"].attrs["units"] == "s"
    assert ds.attrs["sesmax_io_version"] == 1


def test_layered_qg_is_on_the_corners(tmp_path: Path) -> None:
    run = _box("multilayer_qg", layered=True)
    ds = _written(run, run.state0, tmp_path)
    q = ds["potential_vorticity"]
    assert q.dims == ("time", "layer", "y", "x")
    assert q.shape == (1, 2, NY + 1, NX + 1)
    assert (q.attrs["stagger"], q.attrs["units"]) == ("q", "s-1")
    assert ds["layer"].values.tolist() == [1, 2]
    np.testing.assert_allclose(ds["x"][[0, -1]], [0.0, LX], rtol=1e-6)


@pytest.mark.parametrize(
    ("model", "layered", "params"),
    [
        ("barotropic_qg", False, {}),
        ("multilayer_qg", True, {}),
        ("reparam_multilayer_qg", True, {}),
        ("nonlinear_swm", False, {"bc": "wall"}),
        ("nonlinear_swm", False, {"bc": "periodic"}),
        ("multilayer_nonlinear_swm", True, {"bc": "wall"}),
    ],
)
def test_a_state_is_read_back_from_a_snapshot_without_ghosts(
    model: str, layered: bool, params: dict[str, Any], tmp_path: Path
) -> None:
    with jax.enable_x64(True):
        run = _box(model, layered=layered, **params)
        state = _state(run)
        ds = _written(run, state, tmp_path)
        back = run.model.apply_boundary_conditions(io.dataset_to_state(ds, type(state)))
        filled = run.model.apply_boundary_conditions(state)
    for wanted, got in zip(jax.tree.leaves(filled), jax.tree.leaves(back), strict=True):
        np.testing.assert_array_equal(got, wanted)


def test_a_real_basin_has_longitudes_and_latitudes(tmp_path: Path) -> None:
    run = _basin(
        tmp_path, "med_sea", {"name": "nonlinear_swm", "params": {"bc": "wall"}}
    )
    bundle = placeholder_bundle("med_sea", nx=24, ny=12)
    ds = _written(run, run.state0, tmp_path)
    np.testing.assert_allclose(ds["lon"], bundle["lon"][0], rtol=1e-5)
    np.testing.assert_allclose(ds["lat"], bundle["lat"][:, 0], rtol=1e-5)
    np.testing.assert_allclose(ds["lat_v"][[0, -1]], bundle.attrs["lat_bounds"])
    assert ds["lat"].attrs["units"] == "degrees_north"
    np.testing.assert_array_equal(ds["wet"], bundle["mask"])


@pytest.mark.filterwarnings("ignore:spherical_qg does not hold:UserWarning")
def test_a_band_of_the_sphere_is_on_longitudes_and_latitudes(tmp_path: Path) -> None:
    run = _basin(tmp_path, "southern_ocean", {"name": "spherical_qg"})
    bundle = placeholder_bundle("southern_ocean", nx=24, ny=12)
    ds = _written(run, run.state0, tmp_path)
    assert ds["potential_vorticity"].dims == ("time", "lat", "lon")
    assert ds["potential_vorticity"].attrs["stagger"] == "t"
    np.testing.assert_allclose(ds["lon"], bundle["lon"][0], rtol=1e-5)
    np.testing.assert_allclose(ds["lat"], bundle["lat"][:, 0], rtol=1e-5)


def test_a_mesh_has_its_vertices_and_its_triangles(tmp_path: Path) -> None:
    pytest.importorskip("meshax")
    model = {"name": "multilayer_qg", "stratification": LAYERS}
    mesh = {"kind": "mesh", "coast": 1.5e5}
    run = _basin(tmp_path, "med_sea", model, discretization=mesh)
    ds = _written(run, run.state0, tmp_path)
    q = ds["potential_vorticity"]
    assert q.dims == ("time", "layer", "vertex")
    assert ds["x"].dims == ds["lon"].dims == ("vertex",)
    west, east = placeholder_bundle("med_sea").attrs["lon_bounds"]
    # the coast is evened out, by less than a tenth of an edge
    assert west - 0.1 < float(ds["lon"].min()) < float(ds["lon"].max()) < east + 0.1
    assert ds["triangles"].dims == ("triangle", "corner")
    assert int(ds["triangles"].max()) == ds.sizes["vertex"] - 1
    assert ds["mesh"].attrs["cf_role"] == "mesh_topology"
    back = io.dataset_to_state(ds, type(run.state0))
    np.testing.assert_array_equal(
        back.potential_vorticity, run.state0.potential_vorticity
    )


def test_a_dimensionless_run_has_no_units(tmp_path: Path) -> None:
    scenario = {
        "name": "double_gyre",
        "nondim": {
            "rossby": 0.02,
            "beta_hat": 50.0,
            "munk": 0.05,
            "stommel": 0.02,
            "check_resolution": False,
        },
    }
    spec = {
        "scenario": scenario,
        "model": {"name": "barotropic_qg"},
        "discretization": GRID,
    }
    run = build_ocean_run(spec)
    ds = _written(run, run.state0, tmp_path)
    for name in ("potential_vorticity", "x", "y", "time"):
        assert ds[name].attrs["units"] == "-"


@pytest.mark.integration
def test_a_run_is_continued_from_what_it_stored(tmp_path: Path) -> None:
    """From a checkpoint, from a snapshot, and after a run with the older layout."""
    sim = pytest.importorskip("sesmax_experiment.sim")
    every_chunks = pytest.importorskip("sesmax_experiment.run").every_chunks
    model = {
        "name": "nonlinear_swm",
        "params": {"lateral_viscosity": 2.0e4, "bc": "wall"},
    }
    times = {"t0": 0.0, "t1": 1200.0, "dt": 100.0, "save_interval": 400.0}
    blocks = {"scenario": BOX, "model": model, "discretization": GRID}
    spec = sim.RunSpec.from_dict({**blocks, "timestepping": times})
    first, second = tmp_path / "first", tmp_path / "second"
    each = sim.Checkpointing(every_chunks(1), keep_last=5)
    whole = sim.simulate(spec, first, checkpointing=each)
    checkpoint = first / "checkpoints" / "00000001.zarr"
    again = sim.restart(spec, second, restart_from=checkpoint)
    for wanted, got in zip(
        jax.tree.leaves(whole.state), jax.tree.leaves(again.state), strict=True
    ):
        np.testing.assert_array_equal(got, wanted)
    new = sim.open_run(second).load()
    assert new["time"].values.tolist() == [0.0, 400.0, 800.0, 1200.0]
    assert new["zonal_velocity"].shape == (4, NY, NX + 1)

    # the parent as it was stored before there were layouts
    stored = io.load_dataset(first / "snapshots.zarr").load()
    states = [io.dataset_to_state(stored, time_index=i) for i in range(4)]
    old = xr.concat(
        [io.state_to_dataset(s, time=400.0 * i) for i, s in enumerate(states)], "time"
    )
    io.save_dataset(old, first / "snapshots.zarr")
    xr.testing.assert_equal(sim.open_run(second).load(), new)


@pytest.mark.integration
def test_a_snapshot_starts_the_run_that_the_final_state_does(tmp_path: Path) -> None:
    """The ghosts are filled once: a second projection would smooth the flow again."""
    sim = pytest.importorskip("sesmax_experiment.sim")
    model = {
        "name": "reparam_multilayer_qg",
        "params": {"lateral_viscosity": 2.0e4},
        "stratification": LAYERS,
    }
    times = {"t0": 0.0, "t1": 400.0, "dt": 100.0, "save_interval": 400.0}
    blocks = {"scenario": BOX, "model": model, "discretization": GRID}
    spec = sim.RunSpec.from_dict({**blocks, "timestepping": times})
    sim.simulate(spec, tmp_path / "first")
    starts = [
        sim.restart(
            spec, tmp_path / name, restart_from=tmp_path / "first" / f"{name}.zarr"
        ).state
        for name in ("snapshots", "final_state")
    ]
    for wanted, got in zip(*map(jax.tree.leaves, starts), strict=True):
        np.testing.assert_array_equal(got, wanted)
