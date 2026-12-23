"""The builders of the models on the sphere.

Moved from somax 9cb19b3: ``somax/_src/cli/models_registry/spherical_swm.py`` and
``spherical_qg.py``.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import jax.numpy as jnp
import numpy as np
from gridax import (
    BC,
    Dirichlet,
    Mask2D,
    Neumann,
    Periodic,
    SphericalCGrid2D,
    apply_mask,
    curl,
    embed,
    fill_ghosts,
    interpolate,
)
from jaxtyping import Array, Float

from sesmax_core import Model, State
from sesmax_ocean._src.errors import ConfigurationError, GeometryError
from sesmax_ocean._src.scenarios.blocks import (
    has_ghosts,
    known,
    model_params,
    no_layers,
    over_the_seabed,
    read,
    refuse_unread,
    scheme,
    seabed_height,
    starts_from,
    stress_column,
    wind_profile,
)
from sesmax_ocean._src.scenarios.types import ModelEntry, Scenario
from sesmax_ocean._src.spherical.qg import SphericalQG, SphericalQGState
from sesmax_ocean._src.spherical.swm import SphericalSWM, SphericalSWMState


_FRICTION = {"lateral_viscosity": float, "bottom_drag": float, "method": scheme}
_WITH_SCHEME = {"grid": ("nx", "ny", "scheme")}
# The ring of a scenario's field, as the models fill h and u.
_FIELD_BC = BC(x=Periodic(), y=Neumann())
# The faces normal to a wall lie on it, so they need no ring in latitude.
_FACE_BC = {"U": _FIELD_BC, "V": BC(x=Periodic())}
# The curl of a stress is zero on the walls.
_CORNER_BC = BC(x=Periodic(), y=Dirichlet(0.0))


def _with_ghosts(
    name: str, field: Any, scenario: Scenario
) -> Float[np.ndarray, "Ny Nx"]:
    """A field of the interior cells with its ghost ring, as the models fill it.

    It wraps in longitude and repeats the edge row in latitude. A field that has its
    ring already is left alone.

    Raises:
        ValueError: If the field has another shape.
    """
    array = np.asarray(field)
    if has_ghosts(name, array.shape, scenario):
        return array
    geometry = scenario.geometry
    grid = SphericalCGrid2D.from_interior(
        geometry.nx, geometry.ny, geometry.lon_bounds, geometry.lat_bounds
    )
    return np.asarray(fill_ghosts(embed(array, grid), grid, _FIELD_BC))


def _band(name: str, scenario: Scenario, *, seabed: bool = False) -> dict[str, Any]:
    """The grid and the mask of a scenario, as arguments of ``create``.

    Args:
        name: The model.
        scenario: The scenario.
        seabed: Whether the model has a seabed.

    Raises:
        ValueError: If the geometry has no bounds.
        NotImplementedError: If the scenario has a field no builder here reads.
    """
    geometry = scenario.geometry
    if geometry.lon_bounds is None or geometry.lat_bounds is None:
        raise GeometryError(
            f"{name} requires a spherical geometry, with lon_bounds and lat_bounds; "
            f"got kind={geometry.kind!r}"
        )
    refuse_unread(name, scenario, seabed=seabed)
    mask = None
    if geometry.mask is not None:
        wet = _with_ghosts(f"{name}: geometry.mask", geometry.mask, scenario) > 0.5
        mask = Mask2D.from_mask(wet)
    return {
        "nx": geometry.nx,
        "ny": geometry.ny,
        "lon_range": geometry.lon_bounds,
        "lat_range": geometry.lat_bounds,
        "mask": mask,
    }


def _wind(
    name: str, scenario: Scenario, names: Mapping[str, str], *, depth: float | None
) -> dict[str, Any]:
    """The wind of a scenario: its own fields, or else a profile of the model.

    A field carries its own magnitude, so the amplitude that multiplies it is one
    unless the scenario gives it.

    Args:
        name: The model.
        scenario: The scenario.
        names: ``field of ForcingFields -> argument of create``.
        depth: The depth H (m) a stress in Pa is spread over, as τ / (ρ₀ H).

    Returns:
        Arguments of ``create``.

    Raises:
        ValueError: If the scenario has a stress in Pa and no depth.
    """
    column = stress_column(name, scenario, depth)
    fields = {
        argument: jnp.asarray(_with_ghosts(f"{name}: forcing.{field}", value, scenario))
        / column
        for field, argument in names.items()
        if (value := getattr(scenario.forcing, field)) is not None
    }
    if not fields:
        return dict(scenario.forcing_params)
    # A component the scenario has no field of is zero, not the profile's.
    alone = {"wind_profile": "none"}
    return {"wind_amplitude": 1.0, **scenario.forcing_params, **fields, **alone}


def _on_faces(
    name: str, scenario: Scenario
) -> tuple[SphericalCGrid2D, Float[Array, "Ny Nx"], Float[Array, "Ny Nx"]]:
    """The grid, and the stress of a scenario on it: τˣ at U and τʸ at V."""
    geometry = scenario.geometry
    grid = SphericalCGrid2D.from_interior(
        geometry.nx, geometry.ny, geometry.lon_bounds, geometry.lat_bounds
    )

    def on_face(field: str, point: str) -> Float[Array, "Ny Nx"]:
        value = getattr(scenario.forcing, field)
        if value is None:
            return jnp.zeros(grid.shape)
        stress = _with_ghosts(f"{name}: forcing.{field}", value, scenario)
        moved = interpolate(jnp.asarray(stress), grid, src="T", dst=point)
        return fill_ghosts(moved, grid, _FACE_BC[point], stagger=point)

    return grid, on_face("tau_x", "U"), on_face("tau_y", "V")


def _curl(
    name: str, scenario: Scenario, band: Mapping[str, Any]
) -> Float[Array, "Ny Nx"]:
    """The curl of the stress of a scenario at the T-points (Pa/m).

    It is formed on the corners, as gridax's ``curl`` does, and is zero on those
    next to land, where the stress has no curl to speak of. A T-point has the mean
    of its four corners.
    """
    mask = band["mask"]
    grid, zonal, meridional = _on_faces(name, scenario)
    corners = curl(zonal, meridional, grid, mask=mask)
    corners = fill_ghosts(corners, grid, _CORNER_BC, stagger="X")
    return interpolate(corners, grid, src="X", dst="T", mask=mask)


def _numbers(
    name: str, scenario: Scenario, nondim: Mapping[str, Any], allowed: set[str]
) -> dict[str, Any]:
    """The arguments of ``from_nondimensional``."""
    known(f"{name}: scenario.nondim", nondim, allowed)
    if "rossby" not in nondim:
        raise ConfigurationError(f"{name}: scenario.nondim requires 'rossby'")
    starts_from(name, scenario, "at_rest")
    if scenario.forcing.tau_x is not None or scenario.forcing.tau_y is not None:
        raise NotImplementedError(
            f"{name}: a dimensionless run has no wind of a scenario's own"
        )
    return {**_band(name, scenario), **wind_profile(scenario), **nondim}


def _resting_layer(model: SphericalSWM) -> SphericalSWMState:
    """A state at rest, dry on land: what stands there would count as mass."""
    depth = jnp.full((model.grid.Ny, model.grid.Nx), model.consts.mean_depth)
    if model.seabed is not None:
        # h = H − b
        depth = depth - model.seabed
    if model.mask is not None:
        depth = apply_mask(depth, model.mask, at="T")
    return SphericalSWMState(
        thickness=depth,
        zonal_velocity=jnp.zeros_like(depth),
        meridional_velocity=jnp.zeros_like(depth),
    )


def _no_vorticity(model: SphericalQG) -> SphericalQGState:
    return SphericalQGState(
        potential_vorticity=jnp.zeros((model.grid.Ny, model.grid.Nx))
    )


def _spherical_swm(scenario: Scenario, spec: Mapping[str, Any]) -> tuple[Model, State]:
    name = "spherical_swm"
    starts_from(name, scenario, "at_rest")
    # One layer: its depth is a parameter, or the stratification block's.
    params = model_params(name, spec, {"mean_depth": float, **_FRICTION})
    depth = read(
        f"{name}: model.stratification",
        spec.get("stratification", {}),
        {"mean_depth": float},
    )
    # the bundle's mean depth, unless the spec gives one
    numbers = {"mean_depth": scenario.geometry.mean_depth or 1000.0, **depth, **params}
    if scenario.forcing.wind_units == "Pa":
        _, zonal, meridional = _on_faces(name, scenario)
        forcing = replace(scenario.forcing, tau_x=zonal, tau_y=meridional)
        scenario = replace(scenario, forcing=forcing)
    names = {"tau_x": "wind_stress_x", "tau_y": "wind_stress_y"}
    seabed = None
    if scenario.geometry.bathymetry is not None:
        # b = H − d; the model fills the ghost ring
        height = seabed_height(name, scenario, numbers["mean_depth"])
        seabed = jnp.pad(jnp.asarray(height), 1)
    model = SphericalSWM.create(
        **_band(name, scenario, seabed=True),
        seabed=seabed,
        **_wind(name, scenario, names, depth=numbers["mean_depth"]),
        g=scenario.constants.gravity,
        **numbers,
    )
    model = over_the_seabed(model, scenario, numbers["mean_depth"])
    return model, _resting_layer(model)


def _spherical_swm_nondimensional(
    scenario: Scenario, nondim: Mapping[str, Any]
) -> tuple[Model, State]:
    name = "spherical_swm"
    stratification = {"burger", "froude", "lamb"}
    if not stratification & set(nondim):
        raise ConfigurationError(
            f"{name}: scenario.nondim requires one of {sorted(stratification)}"
        )
    others = {"rossby", "ekman", "ekman_lateral", "wind_hat", "check_resolution"}
    numbers = _numbers(name, scenario, nondim, stratification | others)
    model, _ = SphericalSWM.from_nondimensional(**numbers)
    return model, _resting_layer(model)


def _spherical_qg(scenario: Scenario, spec: Mapping[str, Any]) -> tuple[Model, State]:
    name = "spherical_qg"
    no_layers(name, spec)
    starts_from(name, scenario, "at_rest")
    stress = scenario.forcing.wind_units == "Pa"
    if scenario.forcing.tau_y is not None and not stress:
        raise ConfigurationError(
            "spherical_qg is forced by the curl of the wind stress, one field, which "
            "a scenario gives as 'tau_x'; it has no use for 'tau_y'"
        )
    readers = {**_FRICTION, "cg_tol": float, "cg_max_steps": int}
    params = model_params(name, spec, readers)
    band = _band(name, scenario)
    if stress and band["mask"] is not None:
        warnings.warn(
            f"{name} does not hold the streamfunction constant along a coast, so the "
            "land of a real basin makes vorticity beside it; spherical_swm stops at "
            "the coast",
            stacklevel=2,
        )
    if stress:
        # the curl of a stress stands in for the curl a scenario gives as tau_x
        forcing = replace(
            scenario.forcing, tau_x=_curl(name, scenario, band), tau_y=None
        )
        scenario = replace(scenario, forcing=forcing)
    depth = scenario.geometry.mean_depth
    model = SphericalQG.create(
        **band,
        **_wind(name, scenario, {"tau_x": "wind_forcing"}, depth=depth),
        **params,
    )
    return model, _no_vorticity(model)


def _spherical_qg_nondimensional(
    scenario: Scenario, nondim: Mapping[str, Any]
) -> tuple[Model, State]:
    allowed = {"rossby", "ekman", "ekman_lateral", "wind_hat"}
    numbers = _numbers("spherical_qg", scenario, nondim, allowed)
    model, _ = SphericalQG.from_nondimensional(**numbers)
    return model, _no_vorticity(model)


#: The models on the sphere.
SPHERICAL = (
    ModelEntry(
        "spherical_qg",
        "spherical",
        True,
        _spherical_qg,
        _spherical_qg_nondimensional,
        _WITH_SCHEME,
    ),
    ModelEntry(
        "spherical_swm",
        "spherical",
        True,
        _spherical_swm,
        _spherical_swm_nondimensional,
        _WITH_SCHEME,
    ),
)
