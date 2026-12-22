"""The bundles of the basins."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from sesmax_ocean.basins import (
    BASINS,
    placeholder_bundle,
    read_bundle,
    write_bundle,
)
from sesmax_ocean.errors import BundleError
from sesmax_ocean.scenarios import SCENARIOS


@pytest.mark.parametrize("name", list(BASINS))
def test_a_basin_has_its_geometry(name: str) -> None:
    basin = BASINS[name]
    assert basin.geometry_kind == SCENARIOS[name].geometry_kind
    assert basin.lon_bounds[0] < basin.lon_bounds[1]
    assert basin.lat_bounds[0] < basin.lat_bounds[1]
    on_a_plane = basin.geometry_kind == "real_basin"
    assert (basin.ref_lat is not None) is on_a_plane


@pytest.mark.parametrize("name", list(BASINS))
def test_a_bundle_is_written_and_read(name: str, tmp_path: Path) -> None:
    path = write_bundle(placeholder_bundle(name, nx=32, ny=16), tmp_path / "b.zarr")
    read = read_bundle(path)
    assert set(read.data_vars) == {"bathymetry", "mask", "tau_x", "tau_y", "heat"}
    plane = {"x", "y"} if BASINS[name].ref_lat is not None else set()
    assert set(read.coords) == {"lon", "lat"} | plane
    assert read.mask.shape == (16, 32)
    assert read.attrs["basin_name"] == name
    assert read.attrs["geometry_kind"] == BASINS[name].geometry_kind
    assert "placeholder" in read.attrs["source"]
    wet = np.asarray(read.mask) == 1
    assert 0 < wet.sum() < wet.size
    depth = np.asarray(read.bathymetry)
    assert depth[wet].min() >= 20.0
    for field in (read.bathymetry, read.tau_x, read.tau_y):
        np.testing.assert_array_equal(np.asarray(field)[~wet], 0.0)


def test_a_basin_on_a_plane_is_a_mercator_map() -> None:
    """The numbers of ``xrops.geom.mercator_local_grid`` and ``f_beta_plane``."""
    bundle = placeholder_bundle("med_sea")
    assert bundle.attrs["Lx_m"] == pytest.approx(3.72397e6, rel=1e-5)
    assert bundle.attrs["Ly_m"] == pytest.approx(1.79214e6, rel=1e-5)
    assert bundle.attrs["f0"] == pytest.approx(8.979e-5, rel=1e-3)
    assert bundle.attrs["beta"] == pytest.approx(1.804e-11, rel=1e-3)
    # a cell is as long in y as in x on the ground: Δφ = cos φ Δλ (Δy / Δx)
    lat = np.deg2rad(np.asarray(bundle.lat, dtype=float)[:, 0])
    step = np.deg2rad(42.5) / 128 * (bundle.attrs["Ly_m"] / 64)
    step = step / (bundle.attrs["Lx_m"] / 128)
    np.testing.assert_allclose(
        np.diff(lat), step * np.cos(0.5 * (lat[1:] + lat[:-1])), rtol=1e-3
    )


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda b: b.attrs.update(basin_layout_version="0.1.0"), "version 0.1.0"),
        (lambda b: b.attrs.pop("basin_layout_version"), "version None"),
        (lambda b: b.attrs.pop("f0"), "no attribute 'f0'"),
        (lambda b: b.__delitem__("tau_y"), "no 'tau_y'"),
        (lambda b: b.tau_x.attrs.update(units="N"), "'tau_x' is in 'N', not 'Pa'"),
        (lambda b: b.tau_x.values.fill(np.nan), "'tau_x' is not finite"),
        (lambda b: b.mask.values.fill(0), "'mask' is not one on water"),
        (lambda b: b.bathymetry.values.fill(-1.0), "'bathymetry' is not positive"),
    ],
)
def test_another_layout_is_refused(
    change: Callable[[xr.Dataset], object], message: str, tmp_path: Path
) -> None:
    bundle = placeholder_bundle("med_sea", nx=16, ny=8)
    change(bundle)
    path = write_bundle(bundle, tmp_path / "b.zarr")
    with pytest.raises(BundleError, match=message):
        read_bundle(path)


def test_a_field_on_other_axes_is_refused(tmp_path: Path) -> None:
    turned = placeholder_bundle("med_sea", nx=16, ny=8).transpose("x", "y")
    with pytest.raises(BundleError, match="is on"):
        read_bundle(write_bundle(turned, tmp_path / "b.zarr"))


def test_a_later_layout_of_the_same_kind_is_read(tmp_path: Path) -> None:
    bundle = placeholder_bundle("med_sea", nx=16, ny=8)
    bundle.attrs["basin_layout_version"] = "1.3.0"
    assert read_bundle(write_bundle(bundle, tmp_path / "b.zarr")).sizes["x"] == 16


def test_there_has_to_be_a_store(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="no basin bundle"):
        read_bundle(tmp_path / "b.zarr")


def test_the_shelf_deepens_by_a_step_per_cell() -> None:
    bundle = placeholder_bundle("southern_ocean", nx=4, ny=40, min_depth=100.0)
    column = np.asarray(bundle.bathymetry)[:, 0]
    steps = np.diff(column[np.flatnonzero(column)[0] :])
    np.testing.assert_allclose(steps[:7], 3900.0 / 8.0)
    np.testing.assert_allclose(steps[7:], 0.0)
    assert column.max() == 4000.0


def test_a_bundle_has_its_basin_s_grid_by_default() -> None:
    assert placeholder_bundle("med_sea").mask.shape == (64, 128)


def test_a_wrong_bundle_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown basin"):
        placeholder_bundle("no_such_basin")
    with pytest.raises(ValueError, match="must be > 0"):
        placeholder_bundle("med_sea", nx=0)


def test_a_bundle_replaces_a_bundle(tmp_path: Path) -> None:
    path = tmp_path / "b.zarr"
    write_bundle(placeholder_bundle("med_sea", nx=16, ny=8), path)
    write_bundle(placeholder_bundle("med_sea", nx=8, ny=8), path)
    assert xr.open_zarr(path, consolidated=False).mask.shape == (8, 8)


@pytest.mark.parametrize("name", ["bundles", "looks_like.zarr"])
def test_nothing_but_a_bundle_is_replaced(name: str, tmp_path: Path) -> None:
    """A path that is one directory short would lose every bundle in it."""
    other = tmp_path / name
    other.mkdir()
    (other / "kept.txt").write_text("kept")
    with pytest.raises(ValueError, match=r"Zarr store|'\.zarr' store"):
        write_bundle(placeholder_bundle("med_sea", nx=8, ny=8), other)
    assert (other / "kept.txt").read_text() == "kept"
