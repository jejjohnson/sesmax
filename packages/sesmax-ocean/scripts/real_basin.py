# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "netcdf4>=1.7",
#   "numpy",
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

With ``--ref-lat`` the basin is on a plane, a Mercator map true at that latitude.
Without it, it is a band of the sphere on longitudes and latitudes, which may go all
the way round.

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

import numpy as np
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
#: On a band of the sphere every third point of ETOPO1, 3 arc-minutes, is enough for its
#: coarse cells, and all of them are too many to download.
STRIDE_ON_SPHERE = 3


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("name")
    parser.add_argument("--lon", type=float, nargs=2, required=True)
    parser.add_argument("--lat", type=float, nargs=2, required=True)
    parser.add_argument("--ref-lat", type=float, help="on a plane")
    parser.add_argument("--cells", type=int, nargs=2, required=True, help="nx ny")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    (west, east), (south, north) = args.lon, args.lat
    nx, ny = args.cells
    if args.ref_lat is None:
        grid = _band((west, east), (south, north), nx, ny)
    else:
        grid = mercator_local_grid(
            BBox(west, east, south, north), ref_lat=args.ref_lat, nx=nx, ny=ny
        )
    stride = STRIDE_ON_SPHERE if args.ref_lat is None else 1
    latitudes = (south - MARGIN, north + MARGIN)
    around = east - west >= 360.0
    longitudes = (west, east) if around else (west - MARGIN, east + MARGIN)
    with tempfile.TemporaryDirectory() as folder:
        bundle = build_basin_bundle(
            depth(latitudes, longitudes, Path(folder), stride=stride),
            wind(latitudes, longitudes, Path(folder)),
            grid,
            name=args.name,
        )
    bundle.to_zarr(args.out, mode="w", zarr_format=3, consolidated=False)


def _band(
    longitudes: tuple[float, float], latitudes: tuple[float, float], nx: int, ny: int
) -> xr.Dataset:
    """The centres of the cells of a band of the sphere."""
    (west, east), (south, north) = longitudes, latitudes
    lon = west + (east - west) * (np.arange(nx) + 0.5) / nx
    lat = south + (north - south) * (np.arange(ny) + 0.5) / ny
    return xr.Dataset(coords={"lon": lon, "lat": lat})


def depth(
    latitudes: tuple[float, float],
    longitudes: tuple[float, float],
    folder: Path,
    *,
    stride: int = 1,
) -> xr.Dataset:
    """The depth of the sea (m), zero on land."""
    altitude = _fetch(
        "etopo180.nc?altitude{box}", latitudes, longitudes, folder, stride=stride
    )["altitude"]
    below = (-altitude.astype("float64")).clip(min=0.0)
    return xr.Dataset(
        {"bathymetry": below.assign_attrs(units="m", positive="down")},
        attrs={"title": "ETOPO1 ice surface, NOAA NCEI, doi:10.7289/V5C8276M"},
    )


def wind(
    latitudes: tuple[float, float], longitudes: tuple[float, float], folder: Path
) -> xr.Dataset:
    """The mean wind stress (Pa) of the twelve calendar months.

    A cell with ice in some winters has no value, so the bundle takes the nearest one
    that is clear all year.
    """
    query = f"[({FIRST}):({LAST})][(0.0)]{{box}}"
    months = _fetch(
        f"erdQSstressmday_LonPM180.nc?taux{query},tauy{query}",
        latitudes,
        longitudes,
        folder,
    ).squeeze("altitude", drop=True)
    months = months.where(months["taux"].notnull().mean("time") >= COMPLETE)
    mean = months.groupby("time.month").mean().mean("month")
    mean = mean.rename(taux="tau_x", tauy="tau_y")
    return mean.assign(qnet=xr.zeros_like(mean["tau_x"])).assign_attrs(
        title=f"QuikSCAT mean wind stress, {FIRST} to {LAST}, NOAA CoastWatch; "
        "no heat flux"
    )


def _fetch(
    query: str,
    latitudes: tuple[float, float],
    longitudes: tuple[float, float],
    folder: Path,
    *,
    stride: int = 1,
) -> xr.Dataset:
    """A box of the server, in memory; ``{box}`` in ``query`` is where it goes.

    The server has the longitudes from -180 to 180 degrees, and a box may not cross
    them unless it goes all the way round. It then starts at its western side.
    """
    south, north = latitudes
    west, east = longitudes
    around = east - west >= 360.0
    meridians = f"[0:{stride}:last]" if around else f"[({west}):{stride}:({east})]"
    box = f"[({south}):{stride}:({north})]{meridians}"
    url = f"{SERVER}/{query.format(box=box)}".replace("[", "%5B").replace("]", "%5D")
    path = folder / "answer.nc"
    with urllib.request.urlopen(url, timeout=600) as answer:
        path.write_bytes(answer.read())
    with xr.open_dataset(path) as data:
        loaded = data.load()
    return _from(loaded, west) if around else loaded


def _from(data: xr.Dataset, west: float) -> xr.Dataset:
    """A field of the whole circle, once around from ``west``."""
    lon = west + (data["longitude"] - west) % 360.0
    # -180 and 180 are one meridian
    return (
        data.assign_coords(longitude=lon)
        .sortby("longitude")
        .drop_duplicates("longitude")
    )


if __name__ == "__main__":
    main()
