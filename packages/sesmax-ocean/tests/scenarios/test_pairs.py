"""Which scenario goes with which model, and the run the two make."""

from __future__ import annotations

from typing import Any

import equinox as eqx
import pytest

from sesmax_ocean._src.scenarios.pairs import _refuse_dimensional, why_not
from sesmax_ocean.errors import ConfigurationError
from sesmax_ocean.scenarios import (
    MODELS,
    SCENARIOS,
    Geometry,
    IncompatiblePairError,
    ModelEntry,
    Scenario,
    build_ocean_run,
    check_compatible,
    compatible_models,
    get_model,
)


PLANE = {
    "barotropic_qg",
    "multilayer_nonlinear_swm",
    "multilayer_qg",
    "nonlinear_swm",
    "reparam_multilayer_qg",
}
SPHERE = {"spherical_qg", "spherical_swm"}
PAIRS = {
    "decaying_turbulence": {"barotropic_qg"},
    "double_gyre": PLANE,
    "global_ocean": set(),
    "gulf_stream": PLANE,
    "med_sea": PLANE,
    "north_atlantic": PLANE,
    "southern_ocean": SPHERE,
}


def _spec(**blocks: Any) -> dict[str, Any]:
    scenario = {"name": "double_gyre", "grid": {"nx": 64, "ny": 64, "Lx": 1, "Ly": 1}}
    nondim = {"rossby": 0.02, "beta_hat": 50.0, "munk": 0.05}
    return {
        "scenario": {**scenario, "nondim": nondim, **blocks},
        "model": {"name": "barotropic_qg"},
    }


def test_the_models_are_somax_s() -> None:
    """All but the linear shallow-water model, which is the testing component's."""
    assert set(MODELS) == PLANE | SPHERE
    for name, entry in MODELS.items():
        assert entry.name == name
        assert entry.coordinates == ("spherical" if name in SPHERE else "cartesian")
        assert entry.masks


@pytest.mark.parametrize("scenario", list(SCENARIOS))
def test_the_pairs(scenario: str) -> None:
    assert set(compatible_models(scenario)) == PAIRS[scenario]
    for model in MODELS:
        if model in PAIRS[scenario]:
            check_compatible(scenario, model)
        else:
            with pytest.raises(IncompatiblePairError, match=f"{scenario}.*{model}"):
                check_compatible(scenario, model)


def test_the_reason_is_in_the_message() -> None:
    with pytest.raises(IncompatiblePairError, match="needs cartesian coordinates"):
        check_compatible("double_gyre", "spherical_qg")
    with pytest.raises(IncompatiblePairError, match="needs spherical coordinates"):
        check_compatible("southern_ocean", "nonlinear_swm")
    with pytest.raises(IncompatiblePairError, match="reaches a pole"):
        check_compatible("global_ocean", "spherical_swm")


def test_a_model_without_masks_takes_no_land() -> None:
    open_water = ModelEntry("open", "cartesian", False, build=lambda *a: None)
    assert why_not(SCENARIOS["double_gyre"], open_water) is None
    assert "land" in (why_not(SCENARIOS["med_sea"], open_water) or "")


def test_an_unknown_name_is_an_error() -> None:
    with pytest.raises(KeyError, match="no_such_scenario"):
        check_compatible("no_such_scenario", "barotropic_qg")
    with pytest.raises(KeyError, match=r"barotropic_qg.*spherical_swm"):
        get_model("no_such_model")


def test_a_run_of_a_pair_that_does_not_go_is_refused() -> None:
    spec = _spec()
    spec["model"]["name"] = "spherical_qg"
    with pytest.raises(IncompatiblePairError):
        build_ocean_run(spec)


def test_a_refused_pair_is_a_configuration_error() -> None:
    assert issubclass(IncompatiblePairError, ConfigurationError)
    assert issubclass(IncompatiblePairError, ValueError)


def test_dimensionless_numbers_make_a_dimensionless_run() -> None:
    run = build_ocean_run(_spec(forcing={"wind_profile": "single"}))
    assert run.coordinates == "nondimensional"
    assert run.model.consts.coriolis_parameter == pytest.approx(50.0)
    assert float(run.model.params.lateral_viscosity) == pytest.approx(0.05**3 * 50.0)
    assert build_ocean_run(_spec(nondim={})).coordinates == "si"


def test_the_shape_of_a_dimensionless_basin_is_the_geometry_s() -> None:
    spec = _spec(grid={"nx": 64, "ny": 32, "Lx": 1.0, "Ly": 0.5})
    grid = build_ocean_run(spec).model.grid
    assert float(grid.spacing("y")) == pytest.approx(float(grid.spacing("x")))
    spec["scenario"]["nondim"]["aspect"] = 1.0
    with pytest.raises(ValueError, match="contradicts"):
        build_ocean_run(spec)


@pytest.mark.parametrize(
    ("blocks", "message"),
    [
        ({"nondim": {"rosby": 0.02}}, "rosby"),
        ({"nondim": {"rossby": 0.02}}, "beta_hat.*munk"),
        ({"forcing": {"wind_amplitude": 1.0}}, "wind_amplitude"),
    ],
)
def test_a_wrong_dimensionless_block_is_refused(
    blocks: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        build_ocean_run(_spec(**blocks))


@pytest.mark.parametrize(
    "block", [{"params": {"lateral_viscosity": 1.0}}, {"stratification": {"H": [1.0]}}]
)
def test_dimensionless_numbers_go_with_no_others(block: dict[str, Any]) -> None:
    spec = _spec()
    spec["model"].update(block)
    with pytest.raises(ValueError, match="cannot be combined"):
        build_ocean_run(spec)


def test_a_model_without_dimensionless_numbers_refuses_them() -> None:
    spec = _spec()
    spec["model"]["name"] = "nonlinear_swm"
    with pytest.raises(ValueError, match="not built from dimensionless numbers"):
        build_ocean_run(spec)


SCHEMED = {
    "multilayer_nonlinear_swm",
    "multilayer_qg",
    "nonlinear_swm",
    "reparam_multilayer_qg",
    "spherical_qg",
    "spherical_swm",
}


def _gridded(model: str, **discretization: Any) -> dict[str, Any]:
    return {
        "scenario": {"name": "double_gyre", "grid": {"Lx": 1.0e6, "Ly": 8.0e5}},
        "model": {"name": model, "params": {"lateral_viscosity": 500.0}},
        "discretization": discretization,
    }


def test_every_model_runs_on_a_grid() -> None:
    for name, entry in MODELS.items():
        options = ("nx", "ny", "scheme") if name in SCHEMED else ("nx", "ny")
        kinds = {"grid": options}
        if name in {"barotropic_qg", "multilayer_qg"}:
            kinds["mesh"] = ("coast", "offshore", "band")
        assert dict(entry.discretizations) == kinds
        assert (entry.build_on_mesh is not None) == ("mesh" in kinds)
        hash(entry)


def test_the_grid_in_its_old_places_makes_the_same_run() -> None:
    new = _gridded("nonlinear_swm", kind="grid", nx=16, ny=12, scheme="weno5")
    old = _gridded("nonlinear_swm")
    del old["discretization"]
    old["scenario"]["grid"] |= {"nx": 16, "ny": 12}
    old["model"]["params"]["method"] = "weno5"
    runs = [build_ocean_run(spec) for spec in (new, old)]
    assert "WENO" in repr(runs[0].model.scheme)
    assert runs[0].state0.thickness.shape == (14, 18)
    assert eqx.tree_equal(runs[0].model, runs[1].model)
    assert eqx.tree_equal(runs[0].state0, runs[1].state0)


def test_an_unknown_discretization_is_an_error() -> None:
    with pytest.raises(KeyError, match=r"unknown discretization 'cubes'.*grid.*mesh"):
        build_ocean_run(_gridded("barotropic_qg", kind="cubes", nx=16, ny=16))


def test_a_model_is_refused_a_discretization_it_does_not_run_on() -> None:
    meshed = ModelEntry(
        "meshed", "cartesian", True, lambda *a: None, discretizations={"mesh": ()}
    )
    assert "runs on ['mesh'] only" in (why_not(SCENARIOS["double_gyre"], meshed) or "")


@pytest.mark.parametrize(
    ("discretization", "message"),
    [
        ({"nx": 16, "ny": 16, "scheme": "weno5"}, "'barotropic_qg' reads no.*scheme"),
        ({"nx": 16}, "missing the cells.*ny.*discretization"),
        ({}, "missing the cells.*nx.*ny.*discretization"),
    ],
)
def test_a_wrong_grid_is_refused(discretization: dict[str, Any], message: str) -> None:
    with pytest.raises(ConfigurationError, match=message):
        build_ocean_run(_gridded("barotropic_qg", **discretization))


def test_a_grid_given_twice_is_refused() -> None:
    spec = _gridded("barotropic_qg", nx=16, ny=16)
    spec["scenario"]["grid"]["nx"] = 16
    with pytest.raises(ConfigurationError, match="the same setting"):
        build_ocean_run(spec)


def test_dimensionless_numbers_go_with_no_scheme() -> None:
    """The dimensionless factory would drop it."""
    numbers = {"rossby": 0.1, "lamb": 10.0}
    spec = {
        "scenario": {"name": "southern_ocean", "nondim": numbers},
        "model": {"name": "spherical_swm"},
    }
    bounds = {"lon_bounds": (0.0, 360.0), "lat_bounds": (-60.0, -30.0)}
    band = Scenario("band", Geometry("spherical_cap", 16, 8, **bounds))
    _refuse_dimensional(spec, band)
    spec["discretization"] = {"scheme": "weno5"}
    with pytest.raises(ConfigurationError, match=r"discretization\.scheme"):
        _refuse_dimensional(spec, band)
