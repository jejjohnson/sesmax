"""The scenarios on real basins, which read a bundle."""

from __future__ import annotations

import dataclasses
import warnings
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sesmax_ocean.basins import BASINS, placeholder_bundle, read_bundle, write_bundle
from sesmax_ocean.scenarios import (
    ForcingFields,
    Scenario,
    build_ocean_run,
    build_scenario,
    compatible_models,
    get_model,
)


NX, NY = 24, 16
RHO = 1025.0
LAYERS = {"H": [500.0, 3500.0], "g_prime": [9.81, 0.025]}
LAYERED = {"multilayer_nonlinear_swm", "multilayer_qg", "reparam_multilayer_qg"}
PERIODIC = {"multilayer_nonlinear_swm", "nonlinear_swm"}
#: These say that they get the coast wrong, which one test looks for.
LEAKY = {"barotropic_qg", "multilayer_qg", "reparam_multilayer_qg", "spherical_qg"}
pytestmark = pytest.mark.filterwarnings("ignore:.*the land of a real:UserWarning")
PAIRS = [(basin, model) for basin in BASINS for model in compatible_models(basin)]


@pytest.fixture(scope="module")
def stores(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A small bundle of every basin, with no word that it is a placeholder."""
    folder = tmp_path_factory.mktemp("basin")
    for name in BASINS:
        bundle = placeholder_bundle(name, nx=NX, ny=NY)
        bundle.attrs["source"] = "a test"
        write_bundle(bundle, folder / f"{name}.zarr")
    return folder


def _block(stores: Path, name: str, **blocks: Any) -> dict[str, Any]:
    grid = {"bundle": str(stores / f"{name}.zarr"), "bottom": "flat"}
    return {"name": name, "grid": grid | blocks.pop("grid", {}), **blocks}


def _model(name: str, **params: Any) -> dict[str, Any]:
    params = ({"bc": "wall"} if name in PERIODIC else {}) | params
    return {
        "name": name,
        "params": params,
        **({"stratification": LAYERS} if name in LAYERED else {}),
    }


@pytest.mark.parametrize("name", list(BASINS))
def test_a_scenario_is_its_bundle(name: str, stores: Path) -> None:
    built = build_scenario(_block(stores, name, grid={"bottom": "real"}))
    bundle = read_bundle(stores / f"{name}.zarr")
    geometry = built.geometry
    assert (geometry.ny, geometry.nx) == (NY, NX)
    assert geometry.kind == BASINS[name].geometry_kind
    assert geometry.lon_bounds == BASINS[name].lon_bounds
    assert geometry.lat_bounds == BASINS[name].lat_bounds
    assert geometry.Lx == bundle.attrs.get("Lx_m")
    np.testing.assert_array_equal(geometry.mask, bundle.mask)
    np.testing.assert_array_equal(geometry.bathymetry, bundle.bathymetry)
    np.testing.assert_array_equal(built.forcing.tau_x, bundle.tau_x)
    np.testing.assert_array_equal(built.forcing.tau_y, bundle.tau_y)
    assert built.forcing.wind_units == "Pa"
    assert built.forcing.heat is None


def test_the_mean_depth_is_that_of_the_water(stores: Path) -> None:
    plane = build_scenario(_block(stores, "med_sea")).geometry
    bundle = read_bundle(stores / "med_sea.zarr")
    depth = np.asarray(bundle.bathymetry, dtype=float)
    assert plane.bathymetry is None
    assert plane.mean_depth == pytest.approx(depth[depth > 0].mean())
    # on the sphere, by the area of the cells
    band = build_scenario(_block(stores, "southern_ocean")).geometry
    bundle = read_bundle(stores / "southern_ocean.zarr")
    depth = np.asarray(bundle.bathymetry, dtype=float)
    area = np.cos(np.deg2rad(np.asarray(bundle.lat))) * (depth > 0)
    assert band.mean_depth == pytest.approx((area * depth).sum() / area.sum())


@pytest.mark.parametrize("name", ["gulf_stream", "med_sea", "north_atlantic"])
def test_the_coriolis_parameter_is_right_at_the_reference_latitude(
    name: str, stores: Path
) -> None:
    """The models hold f₀ in the middle of the domain, which is another latitude."""
    built = build_scenario(_block(stores, name))
    bundle = read_bundle(stores / f"{name}.zarr")
    y, lat = bundle["y"].values, bundle["lat"].values[:, 0]
    f = built.constants.coriolis_parameter + built.constants.coriolis_gradient * (
        y - built.geometry.Ly / 2.0
    )
    at_reference = np.interp(bundle.attrs["ref_lat_deg"], lat, f)
    # the interpolation between 16 rows is good to some 1e-4
    assert at_reference == pytest.approx(bundle.attrs["f0"], rel=1e-3)
    if name == "north_atlantic":
        # the middle is at 48° N, and the reference at 40° N
        assert built.constants.coriolis_parameter > 1.15 * bundle.attrs["f0"]


def test_a_reference_latitude_off_the_grid_is_no_trouble(
    stores: Path, tmp_path: Path
) -> None:
    """f in the middle is the tangent from 50° N, 7 % above the true one there.

    Held at the northern edge instead, it would be 17 % above.
    """
    bundle = read_bundle(stores / "gulf_stream.zarr")
    stretch = np.cos(np.deg2rad(50.0)) / np.cos(np.deg2rad(35.0))
    bundle.attrs |= {"ref_lat_deg": 50.0, "f0": 1.1172e-4, "beta": 1.4714e-11}
    bundle.attrs |= {key: bundle.attrs[key] * stretch for key in ("Lx_m", "Ly_m")}
    bundle = bundle.assign_coords(x=bundle.x * stretch, y=bundle.y * stretch)
    grid = {"bundle": write_bundle(bundle, tmp_path / "b.zarr")}
    built = build_scenario(_block(stores, "gulf_stream", grid=grid))
    middle = 2.0 * 7.292115e-5 * np.sin(np.arctan(np.sinh(0.5 * (0.45088 + 0.88137))))
    assert built.constants.coriolis_parameter == pytest.approx(middle, rel=0.08)


@pytest.mark.parametrize(("basin", "name"), PAIRS)
def test_the_wind_moves_the_water_and_not_the_land(
    basin: str, name: str, stores: Path
) -> None:
    run = build_ocean_run({"scenario": _block(stores, basin), "model": _model(name)})
    tendency = run.model.vector_field(0.0, run.state0)
    moved = [np.abs(np.asarray(leaf)) for leaf in jax.tree.leaves(tendency)]
    assert max(field.max() for field in moved) > 0.0
    wet = np.asarray(run.model.mask.wet(at="T"))
    for field in moved:
        assert np.isfinite(field).all()
        # a point is still if no cell around it is wet
        near = wet | np.roll(wet, -1, 0) | np.roll(wet, -1, 1)
        near |= np.roll(wet, (-1, -1), (0, 1))
        assert field[..., ~near].max(initial=0.0) == 0.0


@pytest.mark.parametrize("name", ["nonlinear_swm", "spherical_swm"])
def test_a_stress_accelerates_one_layer_by_its_depth(name: str, stores: Path) -> None:
    """∂ₜu = τ / (ρ₀ H), with the mean depth of the basin or the spec's."""
    basin = "southern_ocean" if name == "spherical_swm" else "gulf_stream"
    block = _block(stores, basin)
    scenario = build_scenario(block)
    given: list[tuple[dict[str, float], float | None]] = [
        ({}, scenario.geometry.mean_depth),
        ({"mean_depth": 50.0}, 50.0),
    ]
    for params, depth in given:
        model, _ = get_model(name).build(scenario, _model(name, **params))
        assert float(model.consts.mean_depth) == pytest.approx(depth)
        tau = np.asarray(read_bundle(block["grid"]["bundle"]).tau_x)
        # on the U-points, the mean of the cells on either side
        on_u = 0.5 * (tau[:, 1:] + tau[:, :-1]) / (RHO * depth)
        wet = np.asarray(model.mask.wet(at="U"))[1:-1, 1:-2]
        built = np.asarray(model.wind_stress_x)[1:-1, 1:-2]
        np.testing.assert_allclose(built[wet], on_u[wet], rtol=1e-5)
        assert np.abs(built[wet]).max() > 0.0


def _uniform_sea(stores: Path, name: str) -> Scenario:
    """The basin with no land, and τˣ = −0.1 cos(π y / L_y)."""
    scenario = build_scenario(_block(stores, name))
    rows = (jnp.arange(NY) + 0.5) / NY
    tau = jnp.broadcast_to(-0.1 * jnp.cos(jnp.pi * rows)[:, None], (NY, NX))
    return dataclasses.replace(
        scenario,
        geometry=dataclasses.replace(scenario.geometry, mask=None),
        forcing=ForcingFields(tau_x=tau, tau_y=0.0 * tau, wind_units="Pa"),
    )


def test_a_quasi_geostrophic_model_takes_the_curl(stores: Path) -> None:
    """F = −∂ᵧτˣ / (ρ₀ H) = −0.1 (π / L_y) sin(π y / L_y) / (ρ₀ H)."""
    scenario = _uniform_sea(stores, "gulf_stream")
    Ly, depth = scenario.geometry.Ly, scenario.geometry.mean_depth
    # the model has q at y = j Δy
    y = np.arange(1, NY) * Ly / NY
    curl = -0.1 * np.pi / Ly * np.sin(np.pi * y / Ly) / RHO
    for name, thickness in (("barotropic_qg", depth), ("multilayer_qg", 500.0)):
        model, state = get_model(name).build(scenario, _model(name))
        forced = np.asarray(model.wind(0.0, state).potential_vorticity)
        top = forced[0] if name == "multilayer_qg" else forced
        np.testing.assert_allclose(top[1:NY, 5], curl / thickness, rtol=5e-3)


def test_the_curl_on_the_sphere_has_its_metric(stores: Path) -> None:
    """F = −∂_φ(τˣ cos φ) / (R cos φ ρ₀ H), away from the walls."""
    scenario = _uniform_sea(stores, "southern_ocean")
    south, north = np.deg2rad(scenario.geometry.lat_bounds)
    lat = south + (north - south) * (np.arange(NY) + 0.5) / NY
    phase = np.pi * (lat - south) / (north - south)
    slope = 0.1 * np.pi / (north - south) * np.sin(phase) * np.cos(lat)
    slope += 0.1 * np.cos(phase) * np.sin(lat)
    curl = -slope / (6.371e6 * np.cos(lat) * RHO * scenario.geometry.mean_depth)
    model, _ = get_model("spherical_qg").build(scenario, _model("spherical_qg"))
    forced = np.asarray(model.wind_forcing)[2:-2, 1:-1]
    np.testing.assert_allclose(forced[:, 5], curl[1:-1], atol=0.03 * np.abs(curl).max())
    # the same at every longitude, across the seam too
    np.testing.assert_allclose(
        forced, np.broadcast_to(forced[:, :1], forced.shape), rtol=1e-4
    )


@pytest.mark.parametrize(("basin", "name"), PAIRS)
def test_a_model_that_does_not_see_the_coast_says_so(
    basin: str, name: str, stores: Path
) -> None:
    spec = {"scenario": _block(stores, basin), "model": _model(name)}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        build_ocean_run(spec)
    said = any("the land of a real" in str(warning.message) for warning in caught)
    assert said is (name in LEAKY)


def test_an_amplitude_multiplies_the_wind(stores: Path) -> None:
    block = _block(stores, "med_sea", forcing={"wind_amplitude": 2.0})
    run = build_ocean_run({"scenario": block, "model": _model("nonlinear_swm")})
    assert float(run.model.params.wind_amplitude) == 2.0


@pytest.mark.parametrize(("basin", "name"), PAIRS)
def test_a_real_bottom_is_refused_until_a_model_has_one(
    basin: str, name: str, stores: Path
) -> None:
    """Rather than a run that looks as if it had the depths."""
    block = _block(stores, basin, grid={"bottom": "real"})
    with pytest.raises(NotImplementedError, match="bottom='flat'"):
        build_ocean_run({"scenario": block, "model": _model(name)})


@pytest.mark.parametrize("name", ["barotropic_qg", "spherical_qg"])
def test_a_stress_needs_a_depth(name: str, stores: Path) -> None:
    basin = "southern_ocean" if name == "spherical_qg" else "med_sea"
    scenario = build_scenario(_block(stores, basin))
    geometry = dataclasses.replace(scenario.geometry, mean_depth=None)
    with pytest.raises(ValueError, match="needs the depth"):
        get_model(name).build(
            dataclasses.replace(scenario, geometry=geometry), _model(name)
        )


@pytest.mark.parametrize(
    "blocks",
    [
        {"grid": {"nx": 32}},
        {"grid": {"bottom": "sloping"}},
        {"consts": {"coriolis_parameter": 1.0e-4}},
        {"forcing": {"wind_profile": "single"}},
        {"initial_condition": {"type": "jet"}},
    ],
    ids=str,
)
def test_a_block_that_is_not_the_basin_s_is_refused(
    blocks: dict[str, Any], stores: Path
) -> None:
    with pytest.raises(ValueError, match="med_sea: scenario"):
        build_scenario(_block(stores, "med_sea", **blocks))


def test_the_bundle_of_another_basin_is_refused(stores: Path) -> None:
    grid = {"bundle": str(stores / "gulf_stream.zarr")}
    with pytest.raises(ValueError, match="bundle of 'gulf_stream', not of 'med_sea'"):
        build_scenario(_block(stores, "med_sea", grid=grid))


def test_a_missing_bundle_says_where_to_get_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It is looked for where the command ``sesmax-ocean data`` writes it."""
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError, match="sesmax-ocean data fetch med_sea"):
        build_scenario({"name": "med_sea"})
    path = Path("data") / "basin" / "med_sea.zarr"
    write_bundle(placeholder_bundle("med_sea", nx=NX, ny=NY), path)
    with pytest.warns(UserWarning, match="made up"):
        assert build_scenario({"name": "med_sea"}).geometry.nx == NX


def test_a_real_bundle_warns_of_nothing(stores: Path) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        build_scenario(_block(stores, "med_sea"))
