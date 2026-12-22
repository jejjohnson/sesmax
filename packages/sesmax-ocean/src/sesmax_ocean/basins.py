"""Public surface for the data of real basins; needs the ``[data]`` extra.

A bundle is the mask, the depth and the forcing of a basin on one grid, as a Zarr
store. geotoolz makes it from GEBCO and ERA5 (``xrops.ocn.build_basin_bundle``),
:func:`read_bundle` reads it and checks its layout, and the scenarios
``gulf_stream``, ``med_sea``, ``north_atlantic`` and ``southern_ocean`` run on it.
``BASINS`` holds the basins, :func:`placeholder_bundle` makes a stand-in with the
layout of a real bundle, and :func:`bundle_covariates` hands its fields to a model
as covariates. The command ``sesmax-ocean data`` builds and
fetches them with DVC.
"""

from __future__ import annotations

from sesmax_ocean._src.basins.bundle import (
    BASINS as BASINS,
    Basin,
    bundle_covariates,
    placeholder_bundle,
    read_bundle,
    write_bundle,
)


__all__ = [
    "Basin",
    "bundle_covariates",
    "placeholder_bundle",
    "read_bundle",
    "write_bundle",
]
