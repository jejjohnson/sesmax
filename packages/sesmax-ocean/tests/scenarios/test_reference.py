"""The run configs start where their reference does, and run the same first chunk.

The reference is ``tests/reference/configs.npz``, on a coarser grid than the configs
have.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import jax
import numpy as np
import pytest
import yaml
from equality import compute_chunk, float64, load
from reference import CONFIG_DIRECTORY, CONFIGS, assert_matches_reference, config_spec

from sesmax_core.fields import values
from sesmax_ocean.basins import placeholder_bundle, write_bundle
from sesmax_ocean.scenarios import build_ocean_run


#: The configs of the real basins.
BASIN_CONFIGS = (
    "gulf_stream_bc_qg",
    "gulf_stream_bc_qg_mesh",
    "med_sea_bc_qg",
    "med_sea_bc_qg_mesh",
    "north_atlantic_bc_qg",
    "north_atlantic_bc_qg_mesh",
    "southern_ocean_swm",
)


def test_every_config_is_compared() -> None:
    stems = {path.stem for path in CONFIG_DIRECTORY.glob("*.yaml")}
    # a mesh depends on Qhull's triangles: tests/qg/test_mesh.py holds that model to
    # the one on a grid instead; and a real basin needs its bundle, which git does
    # not hold: test_a_config_of_a_real_basin_runs has a placeholder
    assert stems == set(CONFIGS) | {"doublegyre_bt_qg_mesh"} | set(BASIN_CONFIGS)


@pytest.mark.parametrize("name", list(CONFIGS))
def test_a_config_matches_its_reference(name: str) -> None:
    expected = load("configs")[name]
    spec = config_spec(name)
    with float64():
        run = build_ocean_run(spec)
        end = compute_chunk(run.model, run.state0, spec["timestepping"]["dt"])
        for kind, state in (("init", run.state0), ("end", end)):
            for field in dataclasses.fields(state):
                assert_matches_reference(
                    values(getattr(state, field.name)),
                    expected[kind][field.name],
                    f"{name}/{kind}/{field.name}",
                )


@pytest.mark.slow
@pytest.mark.filterwarnings("ignore:.*is a placeholder:UserWarning")
@pytest.mark.parametrize("name", BASIN_CONFIGS)
def test_a_config_of_a_real_basin_runs(name: str, tmp_path: Path) -> None:
    """On a small placeholder, because git does not hold the bundles."""
    spec = yaml.safe_load((CONFIG_DIRECTORY / f"{name}.yaml").read_text("utf-8"))
    scenario = spec["scenario"]
    bundle = placeholder_bundle(scenario["name"], nx=24, ny=12)
    path = write_bundle(bundle, tmp_path / f"{scenario['name']}.zarr")
    scenario["grid"]["bundle"] = str(path)
    if "discretization" in spec:
        pytest.importorskip("meshax")
        spec["discretization"] = {"kind": "mesh", "coast": 1.5e5}
    run = build_ocean_run(spec)
    end = compute_chunk(run.model, run.state0, spec["timestepping"]["dt"])
    start, leaves = (
        [values(leaf) for leaf in jax.tree.leaves(state)] for state in (run.state0, end)
    )
    assert all(np.isfinite(leaf).all() for leaf in leaves)
    # the wind has set the water in motion
    assert not all(map(np.array_equal, start, leaves))
