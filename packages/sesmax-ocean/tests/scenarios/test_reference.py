"""The run configs start where their reference does, and run the same first chunk.

The reference is ``tests/reference/configs.npz``, on a coarser grid than the configs
have.
"""

from __future__ import annotations

import dataclasses

import pytest
from equality import compute_chunk, float64, load
from reference import CONFIG_DIRECTORY, CONFIGS, assert_matches_reference, config_spec

from sesmax_core.fields import values
from sesmax_ocean.scenarios import build_ocean_run


def test_every_config_is_compared() -> None:
    stems = {path.stem for path in CONFIG_DIRECTORY.glob("*.yaml")}
    # a mesh depends on Qhull's triangles: tests/qg/test_mesh.py holds that model to
    # the one on a grid instead; and the North Atlantic needs its bundle, which git
    # does not hold: tests/qg/test_coast.py has the model with a coast
    assert stems == set(CONFIGS) | {
        "doublegyre_bt_qg_mesh",
        "north_atlantic_bc_qg",
        "north_atlantic_bc_qg_mesh",
    }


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
