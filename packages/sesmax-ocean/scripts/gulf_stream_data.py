# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "copernicusmarine>=2.5",
#   "gsw>=3.6",
#   "scipy>=1.14",
#   "xarray>=2025.1",
#   "zarr>=3.1.6",
# ]
# ///
"""Gather what a hindcast of the Gulf Stream starts from and is scored against.

    uv run --script scripts/gulf_stream_data.py --starts 2019-02-01 2019-03-01 \\
        --days 60 --out data/hindcast/gulf_stream.zarr

For each start day: the daily sea level that followed (DUACS maps of absolute dynamic
topography, 0.125°), and the streamfunction of the three layers of the model from the
temperature, salinity and sea level of the GLORYS12 reanalysis (0.083°) on that day.
With them, the streamfunction of the 1993-2016 mean of the reanalysis and the mean sea
level of DUACS. All are on the nodes of a Mercator box, 80° to 45°W and 30° to 47°N.
With ``--before 10`` the maps begin ten days earlier, and the streamfunction of that day
is there too, which ``gulf_stream_fit.py`` needs.

Both are analyses made after the fact: the maps of a day use the satellite passes of the
days around it, those that follow included, and the reanalysis was fitted to them. A
forecast made on the day would start from less.

Both products are those of the Copernicus Marine Service, which needs a free account:
set COPERNICUSMARINE_SERVICE_USERNAME and COPERNICUSMARINE_SERVICE_PASSWORD.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise
from pathlib import Path

import copernicusmarine
import gsw
import numpy as np
import xarray as xr
from scipy.interpolate import RectBivariateSpline
from scipy.ndimage import distance_transform_edt, gaussian_filter


SEA_LEVEL = "cmems_obs-sl_glo_phy-ssh_my_allsat-l4-duacs-0.125deg_P1D"
REANALYSIS = "cmems_mod_glo_phy_my_0.083deg_P1D-m"
CLIMATOLOGY = "cmems_mod_glo_phy_my_0.083deg-climatology_P1M-m"
#: What is read, wider than the box, so that the splines have data around it.
REGION = {
    "minimum_longitude": -83.0,
    "maximum_longitude": -41.0,
    "minimum_latitude": 26.0,
    "maximum_latitude": 51.0,
}
WEST, EAST, SOUTH, NORTH = -79.9, -45.0, 30.0, 47.0
MIDDLE = 38.5  # the latitude of f₀, and the one the box is true to scale at
RADIUS, ROTATION, GRAVITY, DENSITY = 6.371e6, 7.2921e-5, 9.81, 1027.0
LAYERS = (400.0, 1100.0, 2600.0)  # m, as in configs/north_atlantic_bc_qg.yaml
COAST = 250.0  # m, the depth where the water of the model ends


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--starts", nargs="+", required=True, help="YYYY-MM-DD")
    parser.add_argument("--days", type=int, default=60)
    parser.add_argument("--before", type=int, default=0, help="days before a start")
    parser.add_argument("--cell", type=float, default=20.0, help="km, at 38.5°N")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    box = nodes(args.cell * 1e3)
    f0 = box.attrs["coriolis_parameter"]
    with ThreadPoolExecutor(4) as pool:
        firsts = [shifted(day, -args.before) for day in args.starts]
        length = args.before + args.days
        sea_levels = list(pool.map(lambda day: sea_level(day, length), firsts))
        oceans = list(pool.map(reanalysis, args.starts))
        earlier = list(pool.map(reanalysis, firsts)) if args.before else oceans
    mean = climatology()

    starts = []
    for observed, ocean, past in zip(sea_levels, oceans, earlier, strict=True):
        maps = np.stack([on_nodes(day, box) for day in observed["adt"]])
        starts.append(
            {
                "ssh": (("day", "y", "x"), maps),
                "psi": (("layer", "y", "x"), layer_pressure(ocean, box) / f0),
                "psi_before": (("layer", "y", "x"), layer_pressure(past, box) / f0),
                "zos": (("y", "x"), on_nodes(ocean["zos"], box)),
            }
        )
    out = xr.concat([xr.Dataset(start) for start in starts], dim="start")
    out = out.assign_coords(
        start=np.array(args.starts, dtype="datetime64[ns]"),
        day=np.arange(-args.before, args.days + 1),
        **box.coords,
    )
    out["mean_psi"] = (("layer", "y", "x"), layer_pressure(mean, box) / f0)
    # the mean of DUACS is its topography less its anomaly, the same every day
    first = sea_levels[0].isel(time=0)
    out["mean_ssh"] = (("y", "x"), on_nodes(first["adt"] - first["sla"], box))
    # water deeper than the coast, by the levels the reanalysis has
    level = oceans[0]["thetao"].sel(depth=COAST, method="nearest").notnull()
    spline = RectBivariateSpline(
        level["latitude"], level["longitude"], level, kx=1, ky=1
    )
    out["wet"] = (("y", "x"), (spline(box["lat"], box["lon"]) > 0.5).astype("float32"))
    out.attrs = {
        **box.attrs,
        "source": "E.U. Copernicus Marine Service Information; "
        "doi:10.48670/moi-00148 (sea level), doi:10.48670/moi-00021 (GLORYS12V1)",
    }
    out.astype("float32").to_zarr(args.out, mode="w", zarr_format=3, consolidated=False)


def nodes(side: float) -> xr.Dataset:
    """The nodes 0 … N of a box of square cells, and the ghost node of the model."""
    scale = RADIUS * np.cos(np.radians(MIDDLE))  # m per radian of the Mercator plane
    south, north = np.arctanh(np.sin(np.radians([SOUTH, NORTH])))
    nx = int(scale * np.radians(EAST - WEST) / side) // 2 * 2
    ny = int(scale * (north - south) / side) // 2 * 2
    lon = WEST + np.degrees(np.arange(nx + 2) * side / scale)
    lat = np.degrees(np.arcsin(np.tanh(south + np.arange(ny + 2) * side / scale)))
    attrs = {
        "nx": nx,
        "ny": ny,
        "side": side,
        "coriolis_parameter": 2 * ROTATION * np.sin(np.radians(MIDDLE)),
        "coriolis_gradient": 2 * ROTATION * np.cos(np.radians(MIDDLE)) / RADIUS,
    }
    return xr.Dataset(coords={"lon": ("x", lon), "lat": ("y", lat)}, attrs=attrs)


def sea_level(start: str, days: int) -> xr.Dataset:
    return copernicusmarine.open_dataset(
        dataset_id=SEA_LEVEL,
        variables=["adt", "sla"],
        start_datetime=start,
        end_datetime=shifted(start, days),
        **REGION,
    ).load()


def shifted(day: str, days: int) -> str:
    return str(np.datetime64(day) + np.timedelta64(days, "D"))


def reanalysis(day: str) -> xr.Dataset:
    data = copernicusmarine.open_dataset(
        dataset_id=REANALYSIS,
        variables=["thetao", "so", "zos"],
        start_datetime=day,
        end_datetime=day,
        service="arco-geo-series",  # whole maps of one day
        **REGION,
    )
    return data.squeeze("time", drop=True).load()


def climatology() -> xr.Dataset:
    data = copernicusmarine.open_dataset(
        dataset_id=CLIMATOLOGY, variables=["thetao", "so", "zos"], **REGION
    )
    return data[["thetao", "so", "zos"]].mean("time").load()


def layer_pressure(ocean: xr.Dataset, box: xr.Dataset) -> np.ndarray:
    """The pressure anomaly over the reference density (m²/s²), averaged over a layer.

    It is g η plus the integral, from z to the surface, of g times the density anomaly
    over the reference density. The anomaly is the departure from the mean of the
    region at that depth; below the sea floor it is that of the nearest water.
    """
    ocean = ocean.sel(depth=slice(0, sum(LAYERS) + 500.0))
    depth = ocean["depth"].values
    pressure = gsw.p_from_z(-depth, MIDDLE)[:, None, None]
    salinity = gsw.SA_from_SP(ocean["so"].values, pressure, -60.0, MIDDLE)
    temperature = gsw.CT_from_pt(salinity, ocean["thetao"].values)
    density = gsw.rho(salinity, temperature, pressure)
    anomaly = np.stack([filled(level - np.nanmean(level)) for level in density])

    anomaly = np.concatenate([anomaly[:1], anomaly])
    depth = np.concatenate([[0.0], depth])
    slabs = 0.5 * (anomaly[1:] + anomaly[:-1]) * np.diff(depth)[:, None, None]
    weight = np.concatenate([np.zeros_like(slabs[:1]), np.cumsum(slabs, axis=0)])
    column = xr.DataArray(
        GRAVITY * filled(ocean["zos"].values) + GRAVITY / DENSITY * weight,
        dims=("depth", "latitude", "longitude"),
        coords={
            "depth": depth,
            "latitude": ocean["latitude"],
            "longitude": ocean["longitude"],
        },
    )
    tops = np.cumsum((0.0, *LAYERS))
    return np.stack(
        [
            on_nodes(
                column.interp(depth=np.linspace(top, base, 60)).mean(
                    "depth", skipna=False
                ),
                box,
            )
            for top, base in pairwise(tops)
        ]
    )


def on_nodes(field: xr.DataArray, box: xr.Dataset) -> np.ndarray:
    """A map on the nodes of the box, by a cubic spline, which has a Laplacian."""
    spline = RectBivariateSpline(
        field["latitude"], field["longitude"], filled(field.values)
    )
    return spline(box["lat"], box["lon"])


def filled(field: np.ndarray) -> np.ndarray:
    """``field`` with the nearest water on land, smoothed there."""
    land = ~np.isfinite(field)
    nearest = distance_transform_edt(land, return_distances=False, return_indices=True)
    field = field[tuple(nearest)].astype(float)
    smooth = field
    for _ in range(60):
        smooth = np.where(land, gaussian_filter(smooth, 2.0), field)
    return smooth


if __name__ == "__main__":
    main()
