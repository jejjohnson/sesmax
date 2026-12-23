"""A run spec whose discretization is a mesh."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from sesmax_ocean.errors import ConfigurationError, GeometryError
from sesmax_ocean.qg import BarotropicMeshQG
from sesmax_ocean.scenarios import (
    IncompatiblePairError,
    build_ocean_run,
    build_scenario,
    check_compatible,
)


def _spec(grid: dict[str, Any] | None = None, **mesh: Any) -> dict[str, Any]:
    return {
        "scenario": {
            "name": "double_gyre",
            "grid": {"Lx": 1.0e6, "Ly": 8.0e5} if grid is None else grid,
            "forcing": {"wind_amplitude": 1.0e-12},
        },
        "model": {"name": "barotropic_qg", "params": {"lateral_viscosity": 500.0}},
        "discretization": {"kind": "mesh", "coast": 2.0e5, **mesh},
    }


def test_a_mesh_makes_a_run() -> None:
    run = build_ocean_run(_spec())
    assert isinstance(run.model, BarotropicMeshQG)
    assert run.coordinates == "si"
    vertices = run.model.mesh.vertices
    assert run.state0.potential_vorticity.shape == (len(vertices),)
    np.testing.assert_allclose(vertices.max(axis=0), [1.0e6, 8.0e5])
    assert float(run.model.params.lateral_viscosity) == pytest.approx(500.0)
    assert float(run.model.params.wind_amplitude) == pytest.approx(1.0e-12)
    # the southern half of a double gyre is spun up by a negative curl
    south = vertices[:, 1] < 3.9e5
    assert np.all(np.asarray(run.model.wind_forcing)[south] <= 0.0)


def test_the_coastline_is_the_scenario_s() -> None:
    area = {}
    corners = [[0.0, 0.0], [1.0e6, 0.0], [0.0, 1.0e6]]
    as_array = np.array(corners)
    for name, grid in {
        "box": {"coastline": "box"},
        "ellipse": {"coastline": "ellipse"},
        "corners": {"coastline": corners},
        "array": {"coastline": as_array},
    }.items():
        run = build_ocean_run(_spec(grid, coast=1.0e5))
        area[name] = float(run.model.geometry.cell_area.sum()) / 1.0e12
    assert area["box"] == pytest.approx(1.0)
    assert area["ellipse"] == pytest.approx(np.pi / 4, rel=0.01)
    assert area["corners"] == area["array"] == pytest.approx(0.5)


def test_the_size_of_a_basin_of_corners_is_theirs() -> None:
    grid = {"coastline": [[0, 0], [4.0e5, 0], [0, 3.0e5]]}
    geometry = build_scenario({"name": "double_gyre", "grid": grid}).geometry
    assert (geometry.Lx, geometry.Ly, geometry.nx) == (4.0e5, 3.0e5, None)
    with pytest.raises(GeometryError, match="no cells"):
        _ = geometry.cells


@pytest.mark.parametrize(
    ("scenario", "model", "message"),
    [
        ("decaying_turbulence", "barotropic_qg", "random start"),
        ("double_gyre", "nonlinear_swm", r"runs on \['grid'\] only"),
        ("southern_ocean", "spherical_qg", r"runs on \['grid'\] only"),
        ("southern_ocean", "multilayer_qg", "needs spherical"),
    ],
)
def test_what_does_not_run_on_a_mesh(scenario: str, model: str, message: str) -> None:
    with pytest.raises(IncompatiblePairError, match=message):
        check_compatible(scenario, model, "mesh")


@pytest.mark.parametrize(
    ("grid", "mesh", "message"),
    [
        (None, {"nx": 16}, "unknown key.*nx"),
        ({"nx": 16, "ny": 16}, {}, "the discretization is a mesh"),
        ({"coastline": "round"}, {}, "'box', 'ellipse' or a list"),
        ({"coastline": [[0, 0], [1, 0, 2]]}, {}, "'box', 'ellipse' or a list"),
        ({"coastline": [[0, 0], [1, 0], [0, 1]], "Lx": 1.0}, {}, "leave out.*Lx"),
    ],
)
def test_a_wrong_mesh_is_refused(
    grid: dict[str, Any] | None, mesh: dict[str, Any], message: str
) -> None:
    with pytest.raises(ConfigurationError, match=message):
        build_ocean_run(_spec(grid, **mesh))


def test_a_mesh_needs_its_spacing() -> None:
    spec = _spec()
    del spec["discretization"]["coast"]
    with pytest.raises(ConfigurationError, match="needs coast"):
        build_ocean_run(spec)


def test_a_mesh_has_no_dimensionless_form() -> None:
    spec = _spec()
    spec["scenario"]["nondim"] = {"rossby": 0.02, "beta_hat": 50.0, "munk": 0.05}
    with pytest.raises(ConfigurationError, match="on a grid only"):
        build_ocean_run(spec)


def test_a_mesh_starts_at_rest() -> None:
    spec = _spec()
    spec["scenario"]["initial_condition"] = {"type": "random_vorticity"}
    with pytest.raises(NotImplementedError, match="random_vorticity"):
        build_ocean_run(spec)


def test_a_grid_does_not_follow_a_coastline() -> None:
    spec = _spec({"coastline": "ellipse"})
    spec["discretization"] = {"nx": 16, "ny": 16}
    with pytest.raises(GeometryError, match="does not follow a coastline"):
        build_ocean_run(spec)
