"""The scenarios on real basins, which read a bundle."""

from __future__ import annotations

import dataclasses
import warnings
from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sesmax_ocean.basins import BASINS, placeholder_bundle, read_bundle, write_bundle
from sesmax_ocean.meshes import coastlines
from sesmax_ocean.scenarios import (
    ForcingFields,
    Scenario,
    build_ocean_run,
    build_scenario,
    compatible_models,
    get_model,
)
from sesmax_ocean.swm import ThinLayers


NX, NY = 24, 16
RHO = 1025.0
LAYERS = {"H": [500.0, 3500.0], "g_prime": [9.81, 0.025]}
#: The shelf of the placeholder is shallower than this upper layer.
THICK = {"H": [1000.0, 3000.0], "g_prime": [9.81, 0.025]}
LAYERED = {"multilayer_nonlinear_swm", "multilayer_qg", "reparam_multilayer_qg"}
PERIODIC = {"multilayer_nonlinear_swm", "nonlinear_swm"}
#: This one says that it gets the coast wrong, which one test looks for.
LEAKY = {"spherical_qg"}
#: These have a flat bottom.
FLAT = {"barotropic_qg", "multilayer_qg", "reparam_multilayer_qg", "spherical_qg"}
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


@pytest.mark.parametrize(
    ("basin", "name"), [(basin, name) for basin, name in PAIRS if name in FLAT]
)
def test_a_real_bottom_is_refused_by_a_model_without_one(
    basin: str, name: str, stores: Path
) -> None:
    """Rather than a run that looks as if it had the depths."""
    block = _block(stores, basin, grid={"bottom": "real"})
    with pytest.raises(NotImplementedError, match="bottom='flat'"):
        build_ocean_run({"scenario": block, "model": _model(name)})


@pytest.mark.parametrize("mean_depth", [None, 5000.0])
@pytest.mark.parametrize("name", ["nonlinear_swm", "spherical_swm"])
def test_one_layer_is_as_deep_as_the_bundle(
    name: str, mean_depth: float | None, stores: Path
) -> None:
    """Whatever depth the seabed is counted from; and without wind it lies still."""
    basin = "southern_ocean" if name == "spherical_swm" else "gulf_stream"
    params = {} if mean_depth is None else {"mean_depth": mean_depth}
    with jax.enable_x64(True):
        scenario = build_scenario(_block(stores, basin, grid={"bottom": "real"}))
        calm = dataclasses.replace(scenario, forcing=ForcingFields())
        model, state = get_model(name).build(calm, _model(name, **params))
        tendency = model.vector_field(0.0, model.apply_boundary_conditions(state))
    depth = np.asarray(scenario.geometry.bathymetry)
    wet = np.asarray(scenario.geometry.mask) > 0.5
    thickness = np.asarray(state.thickness)[1:-1, 1:-1]
    np.testing.assert_allclose(thickness[wet], depth[wet], rtol=1e-6)
    for leaf in jax.tree.leaves(tendency):
        assert np.abs(np.asarray(leaf)).max() < 1e-14


@pytest.mark.parametrize("name", ["nonlinear_swm", "spherical_swm"])
def test_a_stress_accelerates_the_shelf_by_its_own_depth(
    name: str, stores: Path
) -> None:
    """∂ₜu = τ / (ρ₀ h̄), with h̄ the mean of the cells beside the face."""
    basin = "southern_ocean" if name == "spherical_swm" else "gulf_stream"
    scenario = build_scenario(_block(stores, basin, grid={"bottom": "real"}))
    model, _ = get_model(name).build(scenario, _model(name))
    bundle = read_bundle(stores / f"{basin}.zarr")
    for tau, built, point, axis in (
        (bundle.tau_x, model.wind_stress_x, "U", 1),
        (bundle.tau_y, model.wind_stress_y, "V", 0),
    ):
        inner = (slice(1, -1), slice(1, -2)) if axis else (slice(1, -2), slice(1, -1))
        wet = np.asarray(model.mask.wet(at=point))[inner]

        def beside(field: Any, axis: int = axis) -> np.ndarray:
            field = np.moveaxis(np.asarray(field, dtype=float), axis, 0)
            return np.moveaxis(0.5 * (field[1:] + field[:-1]), 0, axis)

        expected = beside(tau)[wet] / (RHO * beside(bundle.bathymetry)[wet])
        got = np.asarray(built)[inner][wet]
        np.testing.assert_allclose(got, expected, rtol=1e-4)


def test_a_stress_on_a_single_layer_of_the_layered_model_is_the_same(
    stores: Path,
) -> None:
    """The top layer is the lowest one, so its wind feels the shelf as well."""
    scenario = build_scenario(_block(stores, "gulf_stream", grid={"bottom": "real"}))
    single = {"stratification": {"H": [4000.0], "g_prime": [9.81]}}
    pushed = []
    for spec in (
        _model("nonlinear_swm", mean_depth=4000.0),
        _model("multilayer_nonlinear_swm") | single,
    ):
        name = spec["name"]
        model, state = get_model(name).build(scenario, spec)
        wind = model.wind(0.0, state)
        pushed.append(np.asarray(wind.zonal_velocity).reshape(NY + 2, NX + 2))
    assert np.abs(pushed[0]).max() > 0.0
    np.testing.assert_allclose(pushed[1], pushed[0], rtol=1e-5)


def test_layers_thin_out_over_a_shelf_shallower_than_the_upper_ones(
    stores: Path,
) -> None:
    """The shelf of the placeholder is 517.5 m deep, and the upper layer 1000 m."""
    name = "multilayer_nonlinear_swm"
    with jax.enable_x64(True):
        scenario = build_scenario(
            _block(stores, "gulf_stream", grid={"bottom": "real"})
        )
        calm = dataclasses.replace(scenario, forcing=ForcingFields())
        thick = _model(name) | {"stratification": THICK}
        model, state = get_model(name).build(calm, thick)
        assert eqx.tree_equal(model.thin_layers, ThinLayers())
        vector_field = eqx.filter_jit(model.vector_field)
        tendency = vector_field(0.0, model.apply_boundary_conditions(state))
        for leaf in jax.tree.leaves(tendency):
            assert float(jnp.abs(leaf).max()) < 1e-12
    depth = np.asarray(scenario.geometry.bathymetry)
    wet = np.asarray(scenario.geometry.mask) > 0.5
    thickness = np.asarray(state.thickness)[:, 1:-1, 1:-1]
    assert thickness[:, wet].min() > 0.0
    assert thickness[1][wet].min() < 5.0
    # the surface is flat to 1 mm
    np.testing.assert_allclose(thickness.sum(axis=0)[wet], depth[wet], atol=1e-3)


def test_a_run_spec_sets_the_thin_layers(stores: Path) -> None:
    name = "multilayer_nonlinear_swm"
    scenario = build_scenario(_block(stores, "gulf_stream", grid={"bottom": "real"}))
    asked = _model(name, thin_layers={"thickness": 5, "contact_depth": 30})
    model, _ = get_model(name).build(scenario, asked | {"stratification": THICK})
    expected = ThinLayers(thickness=5.0, contact_depth=30.0)
    assert eqx.tree_equal(model.thin_layers, expected)


def test_layers_that_all_have_room_do_not_thin_out(stores: Path) -> None:
    name = "multilayer_nonlinear_swm"
    scenario = build_scenario(_block(stores, "gulf_stream", grid={"bottom": "real"}))
    # these upper layers are 500 m
    model, state = get_model(name).build(scenario, _model(name))
    assert model.thin_layers is None
    depth = np.asarray(scenario.geometry.bathymetry)
    wet = np.asarray(scenario.geometry.mask) > 0.5
    total = np.asarray(state.thickness).sum(axis=0)[1:-1, 1:-1]
    np.testing.assert_allclose(total[wet], depth[wet], rtol=1e-6)
    np.testing.assert_allclose(state.thickness[0], 500.0)
    assert np.isfinite(np.asarray(model.vector_field(0.0, state).thickness)).all()


def test_a_depth_that_is_not_one_is_refused(stores: Path) -> None:
    scenario = build_scenario(_block(stores, "med_sea", grid={"bottom": "real"}))
    depth = scenario.geometry.bathymetry
    for wrong, message in ((-depth, "not positive"), (depth[1:], "has shape")):
        geometry = dataclasses.replace(scenario.geometry, bathymetry=wrong)
        with pytest.raises(ValueError, match=message):
            get_model("nonlinear_swm").build(
                dataclasses.replace(scenario, geometry=geometry),
                _model("nonlinear_swm"),
            )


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


def test_the_cells_of_a_basin_are_its_bundle_s(stores: Path) -> None:
    spec = {
        "scenario": _block(stores, "med_sea"),
        "model": _model("nonlinear_swm"),
        "discretization": {"kind": "grid", "scheme": "weno5"},
    }
    assert build_ocean_run(spec).state0.thickness.shape == (NY + 2, NX + 2)
    spec["discretization"]["nx"] = 32
    with pytest.raises(ValueError, match="cells of its bundle"):
        build_ocean_run(spec)


def test_the_bundle_of_another_basin_is_refused(stores: Path) -> None:
    grid = {"bundle": str(stores / "gulf_stream.zarr")}
    with pytest.raises(ValueError, match="bundle of 'gulf_stream', not of 'med_sea'"):
        build_scenario(_block(stores, "med_sea", grid=grid))


def test_the_coast_moves_out_to_a_depth(stores: Path) -> None:
    """What is shallower is land, but for a bank, and a lake is no part of it."""
    bundle = read_bundle(stores / "med_sea.zarr")
    depth = np.full((NY, NX), 1000.0, dtype=np.float32)
    depth[:, :4] = 100.0  # a shelf
    depth[8:11, 10:13] = 100.0  # an island of nine cells
    depth[3, 15] = 100.0  # a bank of one
    depth[:, 20] = 100.0  # and a sill, with a small sea behind it
    bundle["bathymetry"].values = depth
    bundle["mask"].values = np.ones((NY, NX), dtype=np.int8)
    path = write_bundle(bundle, stores / "banks" / "med_sea.zarr")
    grid = {"bundle": str(path), "bottom": "real", "coast_depth": 250.0}
    geometry = build_scenario(_block(stores, "med_sea", grid=grid)).geometry
    wet = np.ones((NY, NX), dtype=bool)
    wet[:, :4] = wet[8:11, 10:13] = wet[:, 20:] = False
    np.testing.assert_array_equal(np.asarray(geometry.mask) > 0.5, wet)
    assert geometry.bathymetry is not None
    assert float(geometry.bathymetry[3, 15]) == 250.0
    assert not np.asarray(geometry.bathymetry)[~wet].any()
    with pytest.raises(ValueError, match="no water is so deep"):
        build_scenario(_block(stores, "med_sea", grid=grid | {"coast_depth": 1e4}))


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


@pytest.mark.parametrize("coast_depth", [None, 250.0])
def test_a_steep_coast_is_the_side_of_the_cells(
    coast_depth: float | None, tmp_path: Path
) -> None:
    """Land is at depth zero in a bundle, which says nothing of where the coast is."""
    bundle = placeholder_bundle("north_atlantic", nx=NX, ny=NY)
    bundle.attrs["source"] = "a test"
    wet = np.ones((NY, NX), dtype=bool)
    # a wall one cell wide, from the south to the middle
    wet[: NY // 2, NX // 2] = False
    bundle["mask"].values[:] = wet
    bundle["bathymetry"].values[:] = np.where(wet, 4000.0, 0.0)
    path = write_bundle(bundle, tmp_path / "north_atlantic.zarr")
    grid = {"bundle": path, "bottom": "flat"}
    if coast_depth is not None:
        grid["coast_depth"] = coast_depth
    geometry = build_scenario({"name": "north_atlantic", "grid": grid}).geometry
    line, islands = coastlines(
        geometry.height, Lx=geometry.Lx, Ly=geometry.Ly, coast=3.0e4
    )
    assert islands == ()
    x, y = line.T / [[geometry.Lx / NX], [geometry.Ly / NY]]
    wall = x[(y > 2.0) & (y < NY / 2 - 2.0) & (np.abs(x - NX / 2 - 0.5) < 2.0)]
    west, east = wall[wall < NX / 2 + 0.5], wall[wall > NX / 2 + 0.5]
    # to a pixel, 7.5 km of cells of 280 km
    np.testing.assert_allclose(west, NX / 2, atol=0.05)
    np.testing.assert_allclose(east, NX / 2 + 1.0, atol=0.05)


@pytest.mark.parametrize("model", ["barotropic_qg", "multilayer_qg"])
def test_a_basin_on_a_mesh(model: str, tmp_path: Path) -> None:
    """Its coast is where the depth crosses that of the coast, its wind the bundle's."""
    bundle = placeholder_bundle("north_atlantic", nx=NX, ny=NY)
    bundle.attrs["source"] = "a test"
    Lx, Ly = bundle.attrs["Lx_m"], bundle.attrs["Ly_m"]
    # a plain with a round island, 1000 m deep, and land in the west
    x, y = np.meshgrid((np.arange(NX) + 0.5) / NX, (np.arange(NY) + 0.5) / NY)
    depth = 5000.0 * np.minimum(x - 0.2, 4.0 * (np.hypot(x - 0.6, y - 0.5) - 0.1))
    wet = depth > 0.0
    bundle["mask"].values[:] = wet
    bundle["bathymetry"].values[:] = np.where(wet, depth, 0.0)
    # curl(τ) = −0.2 Pa / L_y, and no wind on land
    bundle["tau_x"].values[:] = np.where(wet, 0.2 * y, 0.0)
    bundle["tau_y"].values[:] = 0.0
    path = write_bundle(bundle, tmp_path / "north_atlantic.zarr")
    run = build_ocean_run(
        {
            "scenario": {
                "name": "north_atlantic",
                "grid": {"bundle": path, "bottom": "flat", "coast_depth": 250.0},
            },
            "model": _model(model),
            "discretization": {"kind": "mesh", "coast": 3.0e5},
        }
    )
    mesh = run.model.mesh
    assert mesh.euler_characteristic == 0
    assert run.state0.potential_vorticity.shape[-1] == mesh.n_vertices
    # the coast in the west, off the corners, at a depth of 250 m
    x, y = mesh.vertices[~mesh.interior].T
    west = (x < 0.35 * Lx) & (np.abs(y - 0.5 * Ly) < 0.25 * Ly)
    np.testing.assert_allclose(x[west] / Lx, 0.25, atol=0.02)
    # far from the coasts, where the nearest sea is the point itself
    x, y = mesh.vertices.T
    inside = (x > 0.8 * Lx) & (x < 0.95 * Lx) & (np.abs(y - 0.5 * Ly) < 0.3 * Ly)
    column = 1.0 if model == "multilayer_qg" else float(depth[depth >= 250.0].mean())
    curl = np.asarray(run.model.wind_forcing)[inside]
    np.testing.assert_allclose(curl, -0.2 / Ly / (RHO * column), rtol=0.05)
