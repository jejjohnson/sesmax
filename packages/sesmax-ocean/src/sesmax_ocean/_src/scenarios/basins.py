"""The scenarios on real basins: the coast, the wind and the depth of a bundle."""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import jax.numpy as jnp
import numpy as np
from geophysix.rotation import beta_plane
from gridax.solvers import wet_components

from sesmax_ocean._src.basins.mercator import northing
from sesmax_ocean._src.errors import BundleError, ConfigurationError
from sesmax_ocean._src.scenarios.blocks import known, read
from sesmax_ocean._src.scenarios.types import (
    Constants,
    ForcingFields,
    Geometry,
    InitialCondition,
    Scenario,
)


if TYPE_CHECKING:
    import xarray as xr


#: The least cells of an island, and of a basin, that ``coast_depth`` leaves; the
#: ``min_area_cells`` of ``xrops.ocn.build_basin_bundle``.
_MIN_CELLS = 4


def real_basin(name: str, params: Mapping[str, Any]) -> Scenario:
    """A real basin at rest, driven by the wind of its bundle.

    The bundle has the grid, the coast, the depth and the wind stress, and f₀ and β
    on a plane. Its heat flux is left out, because no model has a temperature.

    Args:
        name: The basin, the ``basin_name`` of the bundle.
        params: The ``scenario`` block of a run spec: ``grid`` with ``bundle``, the
            Zarr store (``data/basin/<name>.zarr`` unless given), ``bottom``,
            ``"real"`` or ``"flat"`` (``"real"`` unless given), and ``coast_depth``,
            the depth (m) the coast is moved out to, for a model with no shelves
            (the coast of the bundle unless given); ``consts`` with any
            of ``reference_density`` and ``gravity``; ``forcing`` with
            ``wind_amplitude``, which multiplies the wind of the bundle; and
            ``initial_condition``, ``"at_rest"``. The shallow-water models take a real
            bottom. With a flat one, which the quasi-geostrophic models need, the
            scenario has no depth but its mean.

    Returns:
        The scenario.

    Raises:
        FileNotFoundError: If there is no bundle.
        ImportError: If the ``[data]`` extra is not installed.
        BundleError: If the bundle has another layout, or is another basin's.
        ConfigurationError: If a key or a value is not known.

    Examples:
        >>> import tempfile, warnings
        >>> from pathlib import Path
        >>> from sesmax_ocean.basins import placeholder_bundle, write_bundle
        >>> from sesmax_ocean.scenarios import build_scenario
        >>> with tempfile.TemporaryDirectory() as folder, warnings.catch_warnings():
        ...     warnings.simplefilter("ignore")  # the bundle is a placeholder
        ...     path = write_bundle(
        ...         placeholder_bundle("med_sea", nx=16, ny=8),
        ...         Path(folder) / "med_sea.zarr",
        ...     )
        ...     sea = build_scenario(
        ...         {"name": "med_sea", "grid": {"bundle": path, "bottom": "flat"}}
        ...     )
        >>> sea.geometry.mask.shape, sea.forcing.wind_units, sea.geometry.bathymetry
        ((8, 16), 'Pa', None)
    """
    # The [data] extra, which a scenario of a box does without.
    from sesmax_ocean._src.basins.bundle import read_bundle

    where = f"{name}: scenario"
    if {"nx", "ny"} & set(params.get("grid", {})):
        raise ConfigurationError(
            f"{where}: a real basin has the cells of its bundle; give no nx or ny"
        )
    grid = read(
        f"{where}.grid",
        params.get("grid", {}),
        {"bundle": Path, "bottom": str, "coast_depth": float},
    )
    bottom = grid.get("bottom", "real")
    if bottom not in ("real", "flat"):
        raise ConfigurationError(
            f"{where}.grid.bottom={bottom!r}; it is 'real' or 'flat'"
        )
    consts = read(
        f"{where}.consts",
        params.get("consts", {}),
        {"reference_density": float, "gravity": float},
    )
    forcing = read(
        f"{where}.forcing", params.get("forcing", {}), {"wind_amplitude": float}
    )
    initial = params.get("initial_condition", {})
    known(f"{where}.initial_condition", initial, ("type",))
    if (kind := initial.get("type", "at_rest")) != "at_rest":
        raise ConfigurationError(
            f"{where}.initial_condition.type={kind!r}; a real basin starts at rest"
        )

    path = grid.get("bundle", Path("data") / "basin" / f"{name}.zarr")
    try:
        bundle = read_bundle(path)
    except FileNotFoundError as error:
        raise FileNotFoundError(
            f"{error}; make one with xrops.ocn.build_basin_bundle (geotoolz) and "
            "name it in scenario.grid.bundle, or get it from your DVC remote with "
            f"'sesmax-ocean data fetch {name}'"
        ) from error
    if bundle.attrs["basin_name"] != name:
        raise BundleError(
            f"{path} is the bundle of {bundle.attrs['basin_name']!r}, not of {name!r}"
        )
    if str(bundle.attrs.get("source", "")).startswith("placeholder"):
        warnings.warn(
            f"{path} is a placeholder: its coast, depth and wind are made up",
            stacklevel=2,
        )
    depth, relief = bundle["bathymetry"].values.astype(float), 1.0
    if "coast_depth" in grid:
        bundle = _coast_at(f"{where}.grid", bundle, grid["coast_depth"])
        depth -= grid["coast_depth"]
        relief = max(relief, grid["coast_depth"])
    # The mask decides which side a cell is on, by a metre at least. Land is at depth
    # zero in a bundle, however high, so no water counts as deeper than land is high:
    # beside deep water the coast is the side of the cell.
    height = np.where(
        bundle["mask"].values == 1,
        np.clip(depth, 1.0, relief),
        np.clip(depth, -relief, -1.0),
    )
    return Scenario(
        name=name,
        geometry=replace(_geometry(bundle, flat=bottom == "flat"), height=height),
        constants=Constants(**_beta_plane(bundle), **consts),
        forcing=ForcingFields(
            tau_x=jnp.asarray(bundle["tau_x"].values),
            tau_y=jnp.asarray(bundle["tau_y"].values),
            wind_units="Pa",
        ),
        initial_condition=InitialCondition("at_rest"),
        forcing_params=forcing,
    )


def _coast_at(where: str, bundle: xr.Dataset, depth: float) -> xr.Dataset:
    """``bundle`` with its coast along the isobath ``depth``.

    Shallower water becomes land. Of what is left only the largest body of water
    stays, and a bank of fewer than ``_MIN_CELLS`` cells is water ``depth`` deep.

    Raises:
        ConfigurationError: If no water is that deep.
    """
    bathymetry = bundle["bathymetry"].values
    wet = (bundle["mask"].values == 1) & (bathymetry >= depth)
    if not wet.any():
        raise ConfigurationError(f"{where}.coast_depth={depth!r}; no water is so deep")
    # numbered from one; the first size is no piece's
    bodies, sizes = map(np.asarray, wet_components(wet))
    wet = bodies == 1 + np.argmax(sizes[1:])
    lands, sizes = map(np.asarray, wet_components(~wet))
    small = np.flatnonzero(sizes[1:] < _MIN_CELLS) + 1
    # not a cell of dry land, where the bundle has no wind
    wet |= np.isin(lands, small) & (bundle["mask"].values == 1)
    deep = np.where(wet, np.maximum(bathymetry, depth), 0.0)
    return bundle.assign(
        mask=bundle["mask"].copy(data=wet.astype(np.int8)),
        bathymetry=bundle["bathymetry"].copy(data=deep.astype(bathymetry.dtype)),
    )


def _geometry(bundle: xr.Dataset, *, flat: bool) -> Geometry:
    """The domain of a bundle, with the mean depth of the cells of its model."""
    attrs = bundle.attrs
    plane = attrs["geometry_kind"] == "real_basin"
    mask, depth = bundle["mask"].values, bundle["bathymetry"].values
    # the cells of a model on a plane are equal, those of a band go as cos φ
    area = mask if plane else mask * np.cos(np.deg2rad(bundle["lat"].values))
    ny, nx = mask.shape
    return Geometry(
        kind=attrs["geometry_kind"],
        nx=nx,
        ny=ny,
        Lx=float(attrs["Lx_m"]) if plane else None,
        Ly=float(attrs["Ly_m"]) if plane else None,
        lon_bounds=(float(attrs["lon_bounds"][0]), float(attrs["lon_bounds"][1])),
        lat_bounds=(float(attrs["lat_bounds"][0]), float(attrs["lat_bounds"][1])),
        mask=jnp.asarray(mask, dtype=float),
        bathymetry=None if flat else jnp.asarray(depth),
        mean_depth=float(np.average(depth.astype(float), weights=area)),
    )


def _beta_plane(bundle: xr.Dataset) -> dict[str, float]:
    """f₀ and β of a bundle on a plane; nothing on a band, where f is the sphere's.

    The models hold f₀ in the middle of the domain, y = L_y / 2, and the bundle at
    its reference latitude, which the Mercator map puts elsewhere:
    f₀(middle) = f₀ + β (L_y / 2 − y_ref), with y_ref / L_y the share of the map
    south of it, in ψ(φ) = asinh(tan φ). For the North Atlantic that is 800 km.
    """
    attrs = bundle.attrs
    if attrs["geometry_kind"] != "real_basin":
        return {}
    latitudes = np.array([*attrs["lat_bounds"], attrs["ref_lat_deg"]])
    south, north, middle = northing(latitudes)
    length, beta = float(attrs["Ly_m"]), float(attrs["beta"])
    reference = length * (middle - south) / (north - south)
    f0 = beta_plane(length / 2.0, f0=float(attrs["f0"]), beta=beta, y0=reference)
    return {"coriolis_parameter": float(f0), "coriolis_gradient": beta}
