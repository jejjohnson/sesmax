"""The bundle of a basin: its mask, its depth and its forcing, on one grid.

Moved from somax 9cb19b3: ``scripts/data/build_basin.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from geophysix.earth import SPHERE
from geophysix.rotation import beta, coriolis
from jaxtyping import Bool, Float

from sesmax_core import Covariates
from sesmax_ocean import __version__
from sesmax_ocean._src.errors import BundleError, GeometryError, UnknownNameError


try:
    import xarray as xr
# The extra is installed for tests.
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "sesmax_ocean.basins needs xarray and zarr: pip install 'sesmax-ocean[data]'"
    ) from exc


#: The version of the layout of a bundle, which ``xrops.ocn.build_basin_bundle``
#: (geotoolz) owns. A bundle with the same first number can be read.
LAYOUT_VERSION = "1.0.0"


@dataclass(frozen=True)
class Basin:
    """A basin, the grid of its bundle and the strength of its wind.

    Attributes:
        nx: Cells in longitude.
        ny: Cells in latitude.
        lon_bounds: Longitudes (degrees).
        lat_bounds: Latitudes (degrees).
        geometry_kind: ``"real_basin"`` on a plane, ``"spherical_cap"`` on a band.
        ref_lat: Latitude of true scale of the Mercator map (degrees), on a plane.
        tau0: Amplitude τ₀ of the wind stress of the placeholder (Pa).

    Examples:
        >>> from sesmax_ocean._src.basins.bundle import BASINS
        >>> basin = BASINS["med_sea"]
        >>> basin.geometry_kind, basin.lon_bounds[0] < basin.lon_bounds[1]
        ('real_basin', True)
    """

    nx: int
    ny: int
    lon_bounds: tuple[float, float]
    lat_bounds: tuple[float, float]
    geometry_kind: Literal["real_basin", "spherical_cap"] = "real_basin"
    ref_lat: float | None = None
    tau0: float = 0.1


#: The basins, by name.
BASINS: dict[str, Basin] = {
    "gulf_stream": Basin(256, 128, (-82.0, -40.0), (25.0, 45.0), ref_lat=35.0),
    "med_sea": Basin(128, 64, (-6.0, 36.5), (30.0, 46.0), ref_lat=38.0, tau0=0.05),
    "north_atlantic": Basin(256, 256, (-80.0, 0.0), (10.0, 70.0), ref_lat=40.0),
    "southern_ocean": Basin(
        360, 90, (0.0, 360.0), (-70.0, -30.0), "spherical_cap", tau0=0.15
    ),
}

_ATTRS = {
    "bathymetry": {"long_name": "bathymetry", "units": "m", "positive": "down"},
    "mask": {
        "long_name": "wet/dry mask",
        "units": "1",
        "flag_values": [0, 1],
        "flag_meanings": "land ocean",
    },
    "tau_x": {"long_name": "eastward surface wind stress", "units": "Pa"},
    "tau_y": {"long_name": "northward surface wind stress", "units": "Pa"},
    "heat": {
        "long_name": "net surface heat flux",
        "units": "W m-2",
        "positive": "down",
    },
    "lon": {"long_name": "longitude", "units": "degrees_east"},
    "lat": {"long_name": "latitude", "units": "degrees_north"},
}
_PLANE_ATTRS = {
    "x": {"long_name": "distance east of the corner", "units": "m"},
    "y": {"long_name": "distance north of the corner", "units": "m"},
}


def placeholder_bundle(
    name: str,
    *,
    nx: int | None = None,
    ny: int | None = None,
    min_depth: float = 20.0,
) -> xr.Dataset:
    """A made-up bundle of a basin, with the layout of a real one.

    Its coasts, its depths and its wind are simple shapes that only resemble the
    basin. ``xrops.ocn.build_basin_bundle`` (geotoolz) makes the real one, from
    GEBCO and ERA5.

    Args:
        name: One of ``BASINS``.
        nx: Cells in longitude; the basin's by default.
        ny: Cells in latitude; the basin's by default.
        min_depth: The smallest depth of a wet cell (m).

    Returns:
        ``bathymetry``, ``mask``, ``tau_x``, ``tau_y`` and ``heat`` on ``(y, x)``,
        with the coordinates ``lon`` and ``lat``. On a plane the cells are uniform
        in metres on a Mercator map, with ``x`` and ``y`` (m) from the south-west
        corner, and the attributes ``f0`` and ``beta`` at ``ref_lat_deg``.

    Raises:
        ValueError: If there is no such basin, or a number of cells is not positive.

    Examples:
        >>> from sesmax_ocean.basins import placeholder_bundle
        >>> bundle = placeholder_bundle("med_sea", nx=16, ny=8)
        >>> bundle["mask"].shape, sorted(bundle.data_vars)
        ((8, 16), ['bathymetry', 'heat', 'mask', 'tau_x', 'tau_y'])
    """
    if name not in BASINS:
        raise UnknownNameError(f"unknown basin {name!r}; known: {sorted(BASINS)}")
    basin = BASINS[name]
    nx = basin.nx if nx is None else nx
    ny = basin.ny if ny is None else ny
    if nx <= 0 or ny <= 0:
        raise GeometryError(f"nx and ny must be > 0, got {nx} and {ny}")
    eastward = _centres(*basin.lon_bounds, nx)
    if basin.ref_lat is None:
        northward, plane, axes = _centres(*basin.lat_bounds, ny), {}, {}
    else:
        northward, plane, axes = _mercator(basin, basin.ref_lat, nx, ny)
    lon, lat = np.meshgrid(eastward, northward)
    wet = _wet(name, lon, lat)
    south, north = basin.lat_bounds
    stress = -basin.tau0 * np.cos(np.pi * (lat - south) / (north - south))
    fields = {
        "bathymetry": _depth(wet, min_depth=min_depth),
        "mask": wet.astype(np.int8),
        "tau_x": np.where(wet, stress, 0.0),
        "tau_y": np.zeros_like(lon),
        "heat": np.zeros_like(lon),
    }
    attrs = {
        "title": f"basin bundle: {name}",
        "source": "placeholder: made-up coasts, depths and wind",
        "history": f"sesmax-ocean {__version__}: {nx=}, {ny=}, {min_depth=}",
        "Conventions": "CF-1.10",
        "basin_layout_version": LAYOUT_VERSION,
        "basin_name": name,
        "geometry_kind": basin.geometry_kind,
        "lon_bounds": list(basin.lon_bounds),
        "lat_bounds": list(basin.lat_bounds),
        **plane,
    }
    bundle = xr.Dataset(
        {key: (("y", "x"), _single(value)) for key, value in fields.items()},
        coords={
            "lon": (("y", "x"), _single(lon)),
            "lat": (("y", "x"), _single(lat)),
            **{key: (key, values) for key, values in axes.items()},
        },
        attrs=attrs,
    )
    for key, described in (_ATTRS | (_PLANE_ATTRS if axes else {})).items():
        bundle[key].attrs.update(described)
    return bundle


#: The fields of a bundle, which are also the names of its covariates.
_FIELDS = ("bathymetry", "heat", "mask", "tau_x", "tau_y")


def bundle_covariates(bundle: xr.Dataset) -> Covariates:
    """The fields of a bundle as covariates, under the names of its variables.

    The names are those of the covariates of a scenario
    (``Scenario.covariates``), each field in the bundle's own units on its
    ``(y, x)`` grid: ``tau_x`` and ``tau_y`` (Pa), ``heat`` (W/m², positive
    down), ``mask`` (one on water) and ``bathymetry`` (m, positive down). A
    scenario's wind is in the units of the model's wind term instead, which
    ``WindStress2D`` and ``WindCurl2D`` (`sesmax_param.forcing`) make from a
    stress.

    Args:
        bundle: A bundle, as `placeholder_bundle` makes or a store holds.

    Returns:
        A constant field per variable of the bundle.

    Raises:
        ValueError: If the bundle lacks one of the fields.

    Examples:
        >>> from sesmax_ocean.basins import bundle_covariates, placeholder_bundle
        >>> covariates = bundle_covariates(
        ...     placeholder_bundle("med_sea", nx=16, ny=8)
        ... )
        >>> covariates.names
        ('bathymetry', 'heat', 'mask', 'tau_x', 'tau_y')
        >>> covariates("tau_x", 0.0).shape
        (8, 16)
    """
    if missing := sorted(set(_FIELDS) - set(bundle.data_vars)):
        raise BundleError(f"the bundle has no {missing}")
    return Covariates({name: np.asarray(bundle[name].values) for name in _FIELDS})


def write_bundle(bundle: xr.Dataset, path: Path) -> Path:
    """Write a bundle as a Zarr store, in place of one that is there.

    Args:
        bundle: The bundle.
        path: Where to; it ends in ``.zarr``.

    Returns:
        The absolute path.

    Raises:
        BundleError: If the path does not end in ``.zarr``, or holds something else
            than a Zarr store, which would be lost.

    Examples:
        >>> import tempfile
        >>> from pathlib import Path
        >>> from sesmax_ocean.basins import placeholder_bundle
        >>> from sesmax_ocean._src.basins.bundle import write_bundle
        >>> bundle = placeholder_bundle("med_sea", nx=8, ny=4)
        >>> with tempfile.TemporaryDirectory() as folder:
        ...     path = write_bundle(bundle, Path(folder) / "med_sea.zarr")
        ...     (path / "zarr.json").is_file()
        True

        Only a ``.zarr`` store is written:

        >>> write_bundle(
        ...     bundle, Path("med_sea.nc")
        ... )  # doctest: +IGNORE_EXCEPTION_DETAIL
        Traceback (most recent call last):
        ...
        BundleError: a bundle is a '.zarr' store, not med_sea.nc
    """
    path = Path(path)
    if path.suffix != ".zarr":
        raise BundleError(f"a bundle is a '.zarr' store, not {path}")
    if path.exists() and not (path / "zarr.json").is_file():
        raise BundleError(f"not a Zarr store, so it is not replaced: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    # Consolidated metadata is no part of Zarr 3.
    bundle.to_zarr(path, mode="w", zarr_format=3, consolidated=False)
    return path.resolve()


def read_bundle(path: Path | str) -> xr.Dataset:
    """Read a bundle from its Zarr store into memory, and check its layout.

    It reads the stores of ``xrops.ocn.build_basin_bundle`` (geotoolz) and those of
    `write_bundle`.

    Args:
        path: The store.

    Returns:
        The bundle.

    Raises:
        FileNotFoundError: If there is no store.
        BundleError: If it has another layout; the message lists what is wrong.

    Examples:
        >>> import tempfile
        >>> from pathlib import Path
        >>> from sesmax_ocean.basins import (
        ...     placeholder_bundle,
        ...     read_bundle,
        ...     write_bundle,
        ... )
        >>> with tempfile.TemporaryDirectory() as folder:
        ...     path = write_bundle(
        ...         placeholder_bundle("med_sea", nx=8, ny=4),
        ...         Path(folder) / "med_sea.zarr",
        ...     )
        ...     read_bundle(path).attrs["geometry_kind"]
        'real_basin'
    """
    path = Path(path)
    if not (path / "zarr.json").is_file():
        raise FileNotFoundError(f"no basin bundle at {path}")
    with xr.open_zarr(path, consolidated=False) as store:
        bundle = store.load()
    _check_layout(bundle, str(path))
    return bundle


def _check_layout(bundle: xr.Dataset, where: str) -> None:
    """What a scenario reads of a bundle is there, in its units and finite.

    Raises:
        BundleError: If it is not.
    """
    version = str(bundle.attrs.get("basin_layout_version"))
    if version.split(".")[0] != LAYOUT_VERSION.split(".")[0]:
        raise BundleError(
            f"{where} has layout version {version}, and this reader is for "
            f"{LAYOUT_VERSION}; build it again"
        )
    plane = bundle.attrs.get("geometry_kind") == "real_basin"
    attrs = ["basin_name", "geometry_kind", "lon_bounds", "lat_bounds"]
    attrs += ["Lx_m", "Ly_m", "ref_lat_deg", "f0", "beta"] if plane else []
    wrong = [f"no attribute {key!r}" for key in attrs if key not in bundle.attrs]
    dims: dict[str, tuple[str, ...]] = dict.fromkeys(
        (*_FIELDS, "lon", "lat"), ("y", "x")
    )
    dims |= {"x": ("x",), "y": ("y",)} if plane else {}
    for key, expected in dims.items():
        if key not in bundle.variables:
            wrong.append(f"no {key!r}")
        elif bundle[key].dims != expected:
            wrong.append(f"{key!r} is on {bundle[key].dims}, not {expected}")
        elif not np.isfinite(bundle[key].values).all():
            wrong.append(f"{key!r} is not finite everywhere")
        elif key in _FIELDS and bundle[key].attrs.get("units") != _ATTRS[key]["units"]:
            units = bundle[key].attrs.get("units")
            wrong.append(f"{key!r} is in {units!r}, not {_ATTRS[key]['units']!r}")
    if not wrong:
        mask, depth = bundle["mask"].values, bundle["bathymetry"].values
        if not np.isin(mask, (0, 1)).all() or not mask.any():
            wrong.append("'mask' is not one on water and zero on land")
        elif not np.where(mask == 1, depth > 0.0, depth == 0.0).all():
            wrong.append("'bathymetry' is not positive on water and zero on land")
    if wrong:
        raise BundleError(f"{where} is no basin bundle: {'; '.join(wrong)}")


def _mercator(
    basin: Basin, ref_lat: float, nx: int, ny: int
) -> tuple[Float[np.ndarray, " ny"], dict[str, Any], dict[str, np.ndarray]]:
    """The latitudes, the attributes and the axes of a basin on a Mercator map.

    x = R cos φ₀ (λ − λ_west) and y = R cos φ₀ (ψ(φ) − ψ(φ_south)), with
    ψ(φ) = asinh(tan φ), as ``xrops.geom.mercator_local_grid`` has them.
    """
    # R cos φ₀
    scale = SPHERE.semi_major * np.cos(np.deg2rad(ref_lat))
    west, east = np.deg2rad(basin.lon_bounds)
    # ψ = asinh(tan φ)
    south, north = np.arcsinh(np.tan(np.deg2rad(basin.lat_bounds)))
    # φ = atan(sinh ψ)
    lat = np.rad2deg(np.arctan(np.sinh(_centres(south, north, ny))))
    Lx, Ly = float(scale * (east - west)), float(scale * (north - south))
    attrs = {
        "projection": "mercator",
        "Lx_m": Lx,
        "Ly_m": Ly,
        "ref_lat_deg": ref_lat,
        "f0": float(coriolis(ref_lat, earth=SPHERE)),
        "beta": float(beta(ref_lat, earth=SPHERE)),
    }
    return lat, attrs, {"x": _centres(0.0, Lx, nx), "y": _centres(0.0, Ly, ny)}


def _centres(low: float, high: float, n: int) -> Float[np.ndarray, " n"]:
    return low + (high - low) * (np.arange(n) + 0.5) / n


def _single(field: np.ndarray) -> np.ndarray:
    """Single precision, as bundles are; the mask keeps its type."""
    return field if field.dtype == np.int8 else field.astype(np.float32)


def _wet(
    name: str, lon: Float[np.ndarray, "ny nx"], lat: Float[np.ndarray, "ny nx"]
) -> Bool[np.ndarray, "ny nx"]:
    """Where a basin is wet, roughly."""
    match name:
        case "med_sea":
            # Coasts of Africa and Europe, and Italy.
            sea = (lat >= 31.0) & (lat <= 45.0)
            italy = (lon >= 7.0) & (lon <= 18.0) & (lat >= 36.0) & (lat <= 44.5)
            around = ((lon - 13.0) / 6.0) ** 2 + ((lat - 40.0) / 3.5) ** 2 < 1.0
            return sea & ~(italy & ~around)
        case "gulf_stream":
            # A coast that runs to the north-east.
            return lon > -82.0 + 0.8 * (lat - 25.0)
        case "north_atlantic":
            # The Americas, Europe with Africa, and Greenland.
            west, east = -80.0 + 0.6 * (lat - 10.0), -20.0 + 0.4 * (lat - 10.0)
            greenland = (lon > -55.0) & (lon < -20.0) & (lat > 60.0)
            return (lon > west) & (lon < east) & ~greenland
        case _:
            # Antarctica, and its peninsula.
            peninsula = (lon > 280.0) & (lon < 305.0) & (lat < -62.0)
            return (lat > -66.0) & ~peninsula


def _depth(
    wet: Bool[np.ndarray, "ny nx"],
    *,
    min_depth: float,
    abyss: float = 4000.0,
    shelf: int = 8,
) -> Float[np.ndarray, "ny nx"]:
    """A flat bottom, with a shelf of some cells along the coast; zero on land."""
    # How many steps to the nearest land, one wave of neighbours after another. The
    # edges repeat, so they bring in no land of their own.
    steps = np.full(wet.shape, shelf)
    reached = ~wet
    for step in range(shelf):
        steps[reached & (steps == shelf)] = step
        near = np.pad(reached, 1, mode="edge")
        reached = reached | near[:-2, 1:-1] | near[2:, 1:-1]
        reached = reached | near[1:-1, :-2] | near[1:-1, 2:]
    depth = min_depth + (abyss - min_depth) * steps / shelf
    return np.where(wet, depth, 0.0)
