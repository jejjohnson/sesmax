# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "netcdf4>=1.7",
#   "xrtoolz-ops[image] @ git+https://github.com/jejjohnson/geotoolz@954769b1f9fe9c25bfb450e834f33715cbd4f86d#subdirectory=packages/xrtoolz-ops",
#   "zarr>=3.1.6",
# ]
#
# [tool.uv]
# # The libraries pin one another at different tags; these are the newest.
# override-dependencies = [
#   "geophysix @ git+https://github.com/jejjohnson/geophysix@v0.0.14",
#   "gridax @ git+https://github.com/jejjohnson/gridax@gridax-v0.4.7#subdirectory=packages/gridax",
#   "pipekit-array[compat,numpy] @ git+https://github.com/jejjohnson/pipekit@pipekit-ops-v0.4.4#subdirectory=packages/pipekit-array",
#   "pipekit-ops @ git+https://github.com/jejjohnson/pipekit@pipekit-ops-v0.4.4#subdirectory=packages/pipekit-ops",
# ]
# ///
"""Build the bundle of a real basin: its coast, its depth and its mean wind.

    uv run --script scripts/real_basin.py north_atlantic --lon -80 0 --lat 10 70 \\
        --ref-lat 40 --cells 256 256 --out data/basin/north_atlantic.zarr

The depth and the coast are ETOPO1's (1 arc-minute; NOAA NCEI), and the wind stress is
the mean of QuikSCAT's monthly means of November 1999 to October 2009 (NOAA
CoastWatch). Both come from the ERDDAP server of NOAA CoastWatch, which asks for no
account. No model reads a heat flux, so it is zero.

It runs in an environment of its own, because ``xrops.ocn.build_basin_bundle``
(geotoolz) and sesmax pin other versions of the same libraries.
"""

from __future__ import annotations

import argparse
import tempfile
import urllib.request
from pathlib import Path

import xarray as xr
from geocontracts import BBox
from xrops.geom import mercator_local_grid
from xrops.ocn import build_basin_bundle


SERVER = "https://coastwatch.pfeg.noaa.gov/erddap/griddap"
#: Whole years, so that every month counts the same.
FIRST, LAST = "1999-11-01", "2009-10-31"
#: How far the data reach past the basin (degrees).
MARGIN = 2.0
#: The least share of the months a cell must have. Ice leaves gaps, and the months
#: beside a gap are spoilt: means of up to 1.2 Pa along Greenland and Labrador.
COMPLETE = 0.9


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("name")
    parser.add_argument("--lon", type=float, nargs=2, required=True)
    parser.add_argument("--lat", type=float, nargs=2, required=True)
    parser.add_argument("--ref-lat", type=float, required=True)
    parser.add_argument("--cells", type=int, nargs=2, required=True, help="nx ny")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    (west, east), (south, north) = args.lon, args.lat
    nx, ny = args.cells
    grid = mercator_local_grid(
        BBox(west, east, south, north), ref_lat=args.ref_lat, nx=nx, ny=ny
    )
    box = (
        f"[({south - MARGIN}):({north + MARGIN})][({west - MARGIN}):({east + MARGIN})]"
    )
    with tempfile.TemporaryDirectory() as folder:
        bundle = build_basin_bundle(
            depth(box, Path(folder)), wind(box, Path(folder)), grid, name=args.name
        )
    bundle.to_zarr(args.out, mode="w", zarr_format=3, consolidated=False)


def depth(box: str, folder: Path) -> xr.Dataset:
    """The depth of the sea (m), zero on land."""
    altitude = _fetch(f"etopo180.nc?altitude{box}", folder / "depth.nc")["altitude"]
    below = (-altitude.astype("float64")).clip(min=0.0)
    return xr.Dataset(
        {"bathymetry": below.assign_attrs(units="m", positive="down")},
        attrs={"title": "ETOPO1 ice surface, NOAA NCEI, doi:10.7289/V5C8276M"},
    )


def wind(box: str, folder: Path) -> xr.Dataset:
    """The mean wind stress (Pa) of the twelve calendar months.

    A cell with ice in some winters has no value, so the bundle takes the nearest one
    that is clear all year.
    """
    query = f"[({FIRST}):({LAST})][(0.0)]{box}"
    months = _fetch(
        f"erdQSstressmday_LonPM180.nc?taux{query},tauy{query}", folder / "wind.nc"
    ).squeeze("altitude", drop=True)
    months = months.where(months["taux"].notnull().mean("time") >= COMPLETE)
    mean = months.groupby("time.month").mean().mean("month")
    mean = mean.rename(taux="tau_x", tauy="tau_y")
    return mean.assign(qnet=xr.zeros_like(mean["tau_x"])).assign_attrs(
        title=f"QuikSCAT mean wind stress, {FIRST} to {LAST}, NOAA CoastWatch; "
        "no heat flux"
    )


def _fetch(query: str, path: Path) -> xr.Dataset:
    """A subset of the server, in memory."""
    url = f"{SERVER}/{query}".replace("[", "%5B").replace("]", "%5D")
    with urllib.request.urlopen(url, timeout=600) as answer:
        path.write_bytes(answer.read())
    with xr.open_dataset(path) as data:
        return data.load()


if __name__ == "__main__":
    main()
