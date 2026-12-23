"""The builders of the models on a plane.

Moved from somax 9cb19b3: ``somax/_src/cli/models_registry/``.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Mapping
from typing import Any

import einx
import equinox as eqx
import jax.numpy as jnp
import numpy as np
from gridax import CartesianAGrid2D, Mask2D, curl as grid_curl
from gridax.schemes import Scheme
from jaxtyping import Array, Float

from sesmax_core import Model, State
from sesmax_ocean._src.errors import ConfigurationError, GeometryError
from sesmax_ocean._src.initial_conditions import (
    gaussian_blob,
    random_vorticity,
    zonal_jet,
)
from sesmax_ocean._src.meshes import basin_mesh, coastlines
from sesmax_ocean._src.qg.baroclinic import BaroclinicQG, BaroclinicQGState
from sesmax_ocean._src.qg.barotropic import BarotropicQG, BarotropicQGState
from sesmax_ocean._src.qg.mesh import (
    BaroclinicMeshQG,
    BaroclinicMeshQGState,
    BarotropicMeshQG,
    BarotropicMeshQGState,
)
from sesmax_ocean._src.qg.reparameterized import ReparameterizedQG
from sesmax_ocean._src.scenarios.blocks import (
    has_ghosts,
    initial_params,
    known,
    layers,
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
from sesmax_ocean._src.scenarios.types import (
    WITH_BOTH,
    WITH_MESH,
    WITH_SCHEME,
    ModelEntry,
    Scenario,
)
from sesmax_ocean._src.swm.multilayer import (
    MultilayerShallowWater2D,
    MultilayerSW2DState,
)
from sesmax_ocean._src.swm.nonlinear_2d import (
    NonlinearShallowWater2D,
    NonlinearSW2DState,
)
from sesmax_ocean._src.swm.thin_layers import ThinLayers
from sesmax_param.forcing import WindCurl2D


_FRICTION: dict[str, Callable[[Any], Any]] = {
    "lateral_viscosity": float,
    "bottom_drag": float,
}
_SHALLOW_WATER = {**_FRICTION, "bc": str, "method": scheme}


def _vorticity_scheme(name: str) -> Scheme | None:
    """The scheme of a name, or ``None`` for ``"arakawa"``, Arakawa's Jacobian."""
    return None if name == "arakawa" else scheme(name)


def _with_ghosts(
    name: str, scenario: Scenario, key: str, *, ring: str
) -> Float[Array, "Ny Nx"]:
    """The covariate ``key`` of a scenario on every point of the array.

    A field of the interior cells gets a ring of ghost cells: the edge values
    repeated for ``ring="edge"``, zero (land) for ``ring="land"``. A field that
    has its ring already is left alone.

    Raises:
        ValueError: If the field has another shape.
    """
    array = jnp.asarray(scenario.covariates()(key, 0.0))
    if has_ghosts(f"{name}: {key}", array.shape, scenario):
        return array
    return jnp.pad(array, 1, mode="edge") if ring == "edge" else jnp.pad(array, 1)


def _box(
    name: str, scenario: Scenario, *, reference: float | None = None
) -> dict[str, Any]:
    """The arguments every builder here takes from a scenario.

    The mask of the geometry, one on water, becomes the model's ``Mask2D``; a
    mask of the interior cells has land on its ghost ring, so it needs walls, not
    periodic faces (see ``_closed``). A wind of the
    scenario's own makes ``wind_amplitude`` one unless the scenario gives it. The
    depths of the geometry become the ``seabed`` of a model that has one.

    Args:
        name: The model.
        scenario: The scenario.
        reference: The depth H (m) a model counts its seabed from, or ``None`` for
            a model with a flat bottom.

    Raises:
        ValueError: If the geometry has no lengths.
        NotImplementedError: If the scenario has a field no builder here reads.
    """
    geometry = scenario.geometry
    if geometry.Lx is None or geometry.Ly is None:
        raise GeometryError(
            f"{name} requires a Cartesian geometry, with Lx and Ly; got "
            f"kind={geometry.kind!r}"
        )
    if geometry.coastline is not None:
        raise GeometryError(
            f"{name}: a grid does not follow a coastline; use discretization.kind="
            "'mesh', or leave out scenario.grid.coastline for the whole box"
        )
    if geometry.nx is None or geometry.ny is None:
        raise ConfigurationError(
            f"{name}: missing the cells ['nx', 'ny'], which discretization gives"
        )
    names = scenario.covariates().names
    refuse_unread(name, scenario, seabed=reference is not None)
    box = {
        "nx": geometry.nx,
        "ny": geometry.ny,
        "Lx": geometry.Lx,
        "Ly": geometry.Ly,
        "coriolis_parameter": scenario.constants.coriolis_parameter,
        "coriolis_gradient": scenario.constants.coriolis_gradient,
    }
    if "tau_x" in names or "tau_y" in names:
        box["wind_amplitude"] = 1.0
    box |= scenario.forcing_params
    if "mask" in names:
        wet = _with_ghosts(name, scenario, "mask", ring="land") > 0.5
        box["mask"] = Mask2D.from_mask(wet)
    if reference is not None and "bathymetry" in names:
        # b = H − d; the model fills the ghost ring
        box["seabed"] = jnp.pad(
            jnp.asarray(seabed_height(name, scenario, reference)), 1
        )
    return box


def _warn_of_the_coast(name: str, scenario: Scenario) -> None:
    """Say that a quasi-geostrophic model on a plane does not see a real coast.

    Its inversion solves for ψ on the whole rectangle, with ψ = 0 on the outer walls
    only, so ψ is not constant along the coast and the flow it carries crosses land.
    """
    if scenario.geometry.kind == "real_basin":
        warnings.warn(
            f"{name} inverts the vorticity on the whole rectangle, so its flow "
            "crosses the land of a real basin; multilayer_qg and the shallow-water "
            "models stop at the coast",
            stacklevel=2,
        )


def _with_wind(
    name: str,
    model: Any,
    scenario: Scenario,
    names: Mapping[str, tuple[str, str]],
    *,
    depth: float | None = 1.0,
) -> Any:
    """``model`` with the wind fields of a scenario in place of its pattern.

    The fields are on the T-points; each is moved to the points of the term it
    forces, the mean of the two T-points around a U-point or a V-point (gridax's
    ``interpolate``), and is zero on the dry points there, so the wind drives no
    flow on land. A curl at the T-points stays there. A component the scenario
    has no field of is zero, not the profile's. A stress in Pa is divided by
    ρ₀ H, and a model that is forced by a curl takes the stress's.

    Args:
        name: The model, for the messages.
        model: The model, built with its idealised pattern.
        scenario: The scenario.
        names: ``covariate -> (attribute of the model, its point)``.
        depth: The depth H (m) a stress in Pa is spread over; one for a model whose
            wind term divides by the depth of its top layer itself.

    Raises:
        ValueError: If the scenario has a wind field the model has no use for, or
            a stress in Pa and no depth.
    """
    given = set(scenario.covariates().names) & {"tau_x", "tau_y"}
    if not given:
        return model
    stress = scenario.forcing.wind_units == "Pa"
    column = stress_column(name, scenario, depth)
    if stress and names == _CURL_WIND:
        zeros = jnp.zeros((model.grid.Ny, model.grid.Nx))
        tau_x, tau_y = (
            _with_ghosts(name, scenario, key, ring="edge") if key in given else zeros
            for key in ("tau_x", "tau_y")
        )
        # F = curl(τ) / (ρ₀ H) on the corners x = i Δx, where the model has q. A
        # corner next to land is zero, where the stress has no curl to speak of.
        curl = WindCurl2D(model.grid, model.mask, rho0=1.0)(tau_x, tau_y, H=column)
        return eqx.tree_at(lambda m: m.wind_forcing, model, curl)
    if extra := sorted(given - set(names)):
        raise ConfigurationError(
            f"{name} is forced by the curl of the wind stress, one field, which a "
            f"scenario gives as 'tau_x'; it has no use for {extra}"
        )

    def at(key: str, point: str) -> Float[Array, "Ny Nx"]:
        """The field ``key`` at ``point``, zero on its dry points."""
        field = _with_ghosts(name, scenario, key, ring="edge")
        if stress:
            # τ / (ρ₀ H)
            field = field / column
        if point != "T":
            return model.ops.interpolate(field, src="T", dst=point)
        return field if model.mask is None else field * model.mask.wet(at="T")

    fields = tuple(
        at(key, point) if key in given else jnp.zeros_like(getattr(model, attribute))
        for key, (attribute, point) in names.items()
    )
    return eqx.tree_at(
        lambda m: tuple(getattr(m, attribute) for attribute, _ in names.values()),
        model,
        fields,
    )


def _closed(name: str, model: Any) -> Any:
    """``model``, if it has no mask or walls around it.

    Raises:
        ValueError: If it has a mask and periodic faces, which the land of the
            mask's ghost ring would close.
    """
    if model.mask is not None and model.bc_type == "periodic":
        raise ConfigurationError(
            f"{name}: a scenario's mask needs walls, model.params.bc='wall'; with "
            "bc='periodic' its ring of land would close the periodic faces"
        )
    return model


_FACE_WIND = {"tau_x": ("wind_stress_x", "U"), "tau_y": ("wind_stress_y", "V")}
_CURL_WIND = {"tau_x": ("wind_forcing", "T")}


def _jet(
    name: str, scenario: Scenario, model: Any, box: Mapping[str, Any], *, speed: float
) -> tuple[Float[Array, "Ny Nx"], Float[Array, "Ny Nx"]]:
    """A Gaussian jet along the middle of the basin, and the wave that breaks it."""
    del box
    number = initial_params(
        name,
        scenario,
        {"jet_speed": speed, "jet_width": 5.0e4, "perturbation": 0.01},
    )
    return zonal_jet(
        model.grid,
        speed=number["jet_speed"],
        width=number["jet_width"],
        perturbation=number["perturbation"],
    )


def _nonlinear_swm(scenario: Scenario, spec: Mapping[str, Any]) -> tuple[Model, State]:
    name = "nonlinear_swm"
    no_layers(name, spec)
    params = model_params(name, spec, {"mean_depth": float, **_SHALLOW_WATER})
    mean_depth = params.setdefault("mean_depth", scenario.geometry.mean_depth or 1000.0)
    box = _box(name, scenario, reference=mean_depth)
    model = NonlinearShallowWater2D.create(
        **box, g=scenario.constants.gravity, **params
    )
    model = _closed(name, model)
    model = _with_wind(name, model, scenario, _FACE_WIND, depth=mean_depth)
    model = over_the_seabed(model, scenario, mean_depth)
    rest = jnp.zeros((model.grid.Ny, model.grid.Nx))
    match starts_from(name, scenario, "at_rest", "jet", "gaussian_eddy"):
        case "at_rest":
            h, u, v = rest + mean_depth, rest, rest
        case "jet":
            u, v = _jet(name, scenario, model, box, speed=1.0)
            h = rest + mean_depth
        case _:
            Lx, Ly = box["Lx"], box["Ly"]
            number = initial_params(
                name,
                scenario,
                {"amplitude": 1.0, "sigma": 5.0e4, "x0": Lx / 2.0, "y0": Ly / 2.0},
            )
            h = gaussian_blob(
                model.grid,
                H0=mean_depth,
                amplitude=number["amplitude"],
                center=(number["x0"], number["y0"]),
                width=number["sigma"],
            )
            u, v = rest, rest
    if model.seabed is not None:
        # h = H + η − b
        h = h - model.seabed
    return model, NonlinearSW2DState(
        thickness=h, zonal_velocity=u, meridional_velocity=v
    )


def _thin_layers(name: str) -> Callable[[Mapping[str, Any]], ThinLayers]:
    """The reader of ``model.params.thin_layers``, a block of its numbers."""

    def reader(block: Mapping[str, Any]) -> ThinLayers:
        numbers = read(
            f"{name}: model.params.thin_layers",
            block,
            {"thickness": float, "contact_depth": float, "friction": float},
        )
        return ThinLayers(**numbers)

    return reader


def _multilayer_nonlinear_swm(
    scenario: Scenario, spec: Mapping[str, Any]
) -> tuple[Model, State]:
    name = "multilayer_nonlinear_swm"
    H, g_prime = layers(name, spec.get("stratification", {}))
    box = _box(name, scenario, reference=sum(H))
    params = model_params(
        name, spec, {**_SHALLOW_WATER, "thin_layers": _thin_layers(name)}
    )
    if "seabed" in box and bool((box["seabed"] >= H[-1]).any()):
        # water no deeper than the upper layers, where the lower ones have to vanish
        params.setdefault("thin_layers", ThinLayers())
    model = MultilayerShallowWater2D.create(
        **box,
        g=scenario.constants.gravity,
        num_layers=len(H),
        H=H,
        g_prime=g_prime,
        **params,
    )
    model = _closed(name, model)
    model = _with_wind(name, model, scenario, _FACE_WIND)
    if len(H) == 1 and model.thin_layers is None:
        # the layer the wind drives is the one on the seabed
        model = over_the_seabed(model, scenario, H[0])
    state = model.at_rest()
    if starts_from(name, scenario, "at_rest", "jet") == "jet":
        # The jets of two layers are opposite, which makes a vertical shear.
        jet, wave = _jet(name, scenario, model, box, speed=0.5)
        signs = jnp.asarray([1.0, -1.0])[jnp.arange(len(H)) % 2]
        u = einx.multiply("layer, y x -> layer y x", signs, jet)
        v = einx.id("y x -> layer y x", wave, layer=len(H))
        state = MultilayerSW2DState(
            thickness=state.thickness, zonal_velocity=u, meridional_velocity=v
        )
    return model, state


def _multilayer_qg(scenario: Scenario, spec: Mapping[str, Any]) -> tuple[Model, State]:
    name = "multilayer_qg"
    H, g_prime = layers(name, spec.get("stratification", {}))
    starts_from(name, scenario, "at_rest")
    model = BaroclinicQG.create(
        **_box(name, scenario),
        num_layers=len(H),
        H=H,
        g_prime=g_prime,
        **model_params(
            name,
            spec,
            {
                **_FRICTION,
                "poisson_bc": str,
                "method": _vorticity_scheme,
                "keep_volume": bool,
            },
        ),
    )
    model = _with_wind(name, model, scenario, _CURL_WIND)
    q = jnp.zeros((len(H), model.grid.Ny, model.grid.Nx))
    return model, BaroclinicQGState(potential_vorticity=q)


def _reparam_multilayer_qg(
    scenario: Scenario, spec: Mapping[str, Any]
) -> tuple[Model, State]:
    name = "reparam_multilayer_qg"
    H, g_prime = layers(name, spec.get("stratification", {}))
    starts_from(name, scenario, "at_rest")
    _warn_of_the_coast(name, scenario)
    model = ReparameterizedQG.create(
        **_box(name, scenario),
        g=scenario.constants.gravity,
        num_layers=len(H),
        H=H,
        g_prime=g_prime,
        **model_params(name, spec, {**_SHALLOW_WATER, "poisson_bc": str}),
    )
    # The shallow-water model inside applies the wind.
    swm = _with_wind(name, model.swm, scenario, _FACE_WIND)
    if swm is not model.swm:
        model = eqx.tree_at(lambda m: m.swm, model, swm)
    return model, model.swm.at_rest()


def _barotropic_qg(scenario: Scenario, spec: Mapping[str, Any]) -> tuple[Model, State]:
    name = "barotropic_qg"
    no_layers(name, spec)
    kind = starts_from(name, scenario, "at_rest", "random_vorticity")
    _warn_of_the_coast(name, scenario)
    model = BarotropicQG.create(
        **_box(name, scenario), **model_params(name, spec, _FRICTION)
    )
    model = _with_wind(
        name, model, scenario, _CURL_WIND, depth=scenario.geometry.mean_depth
    )
    if kind == "random_vorticity":
        return model, BarotropicQGState(
            potential_vorticity=_random_vorticity(name, scenario, model)
        )
    return model, _no_vorticity(model)


def _mesh_box(
    name: str, scenario: Scenario, options: Mapping[str, Any]
) -> dict[str, Any]:
    """The arguments that every builder of a model on a mesh takes from a scenario.

    The coast is the line of the scenario, that of the depth of a real basin with its
    islands, or the sides of the box.

    Raises:
        ConfigurationError: If a box has cells, or the mesh no spacing.
    """
    refuse_unread(name, scenario, seabed=False)
    geometry = scenario.geometry
    if geometry.height is None and not (geometry.nx is None and geometry.ny is None):
        raise ConfigurationError(
            f"{name}: scenario.grid has cells, nx and ny, and the discretization is a "
            "mesh; give its spacing in discretization.coast instead"
        )
    spacing = read("discretization", options, dict.fromkeys(WITH_MESH["mesh"], float))
    if "coast" not in spacing:
        raise ConfigurationError(
            "discretization: a mesh needs coast, the length of an edge near the coast "
            "in metres"
        )
    Lx, Ly = geometry.Lx, geometry.Ly
    coastline, islands = geometry.coastline, ()
    if geometry.height is not None:
        coastline, islands = coastlines(
            geometry.height, Lx=Lx, Ly=Ly, coast=spacing["coast"]
        )
    elif coastline is None:
        coastline = np.array([[0.0, 0.0], [Lx, 0.0], [Lx, Ly], [0.0, Ly]])
    wind = {} if scenario.forcing.tau_x is None else {"wind_amplitude": 1.0}
    return {
        "mesh": basin_mesh(coastline, **spacing, islands=islands),
        "coriolis_parameter": scenario.constants.coriolis_parameter,
        "coriolis_gradient": scenario.constants.coriolis_gradient,
        **wind,
        **scenario.forcing_params,
    }


def _with_wind_on_mesh(
    name: str, model: Any, scenario: Scenario, *, depth: float | None
) -> Any:
    """``model`` with the curl of the stress of a real basin in place of its pattern.

    The stress on land, where a bundle has none, is that of the nearest sea, so the
    coast makes no curl. The curl is taken on the cells of the bundle and read between
    them at the vertices.
    """
    from scipy.ndimage import distance_transform_edt, map_coordinates

    forcing, geometry = scenario.forcing, scenario.geometry
    if forcing.tau_x is None or forcing.tau_y is None:
        return model
    dry = np.asarray(geometry.mask) < 0.5
    nearest = distance_transform_edt(dry, return_distances=False, return_indices=True)
    tau_x, tau_y = (
        np.asarray(tau, dtype=float)[tuple(nearest)]
        for tau in (forcing.tau_x, forcing.tau_y)
    )
    ny, nx = geometry.cells
    assert geometry.Lx is not None and geometry.Ly is not None
    dx, dy = geometry.Lx / nx, geometry.Ly / ny
    # F = (∂ₓτʸ − ∂ᵧτˣ) / (ρ₀ H)
    cells = CartesianAGrid2D.from_interior(nx, ny, geometry.Lx, geometry.Ly)
    curl = np.asarray(grid_curl(tau_x, tau_y, cells))
    curl = curl / stress_column(name, scenario, depth)
    x, y = einx.id("vertex dim -> dim vertex", np.asarray(model.mesh.vertices))
    at_vertices = map_coordinates(
        curl, [y / dy - 0.5, x / dx - 0.5], order=1, mode="nearest"
    )
    return eqx.tree_at(
        lambda m: m.wind_forcing,
        model,
        jnp.asarray(at_vertices, model.wind_forcing.dtype),
    )


def _barotropic_qg_on_mesh(
    scenario: Scenario, spec: Mapping[str, Any], options: Mapping[str, Any]
) -> tuple[Model, State]:
    name = "barotropic_qg"
    no_layers(name, spec)
    starts_from(name, scenario, "at_rest")
    model = BarotropicMeshQG.create(
        **_mesh_box(name, scenario, options), **model_params(name, spec, _FRICTION)
    )
    model = _with_wind_on_mesh(
        name, model, scenario, depth=scenario.geometry.mean_depth
    )
    q = jnp.zeros_like(model.y_offset)
    return model, BarotropicMeshQGState(potential_vorticity=q)


def _multilayer_qg_on_mesh(
    scenario: Scenario, spec: Mapping[str, Any], options: Mapping[str, Any]
) -> tuple[Model, State]:
    name = "multilayer_qg"
    H, g_prime = layers(name, spec.get("stratification", {}))
    starts_from(name, scenario, "at_rest")
    model = BaroclinicMeshQG.create(
        **_mesh_box(name, scenario, options),
        H=H,
        g_prime=g_prime,
        **model_params(name, spec, {**_FRICTION, "keep_volume": bool}),
    )
    # the wind term divides by the depth of the top layer
    model = _with_wind_on_mesh(name, model, scenario, depth=1.0)
    q = jnp.zeros((len(H), model.mesh.n_vertices), model.y_offset.dtype)
    return model, BaroclinicMeshQGState(potential_vorticity=q)


def _random_vorticity(
    name: str, scenario: Scenario, model: Any
) -> Float[Array, "Ny Nx"]:
    """A vorticity of random phases with a ring spectrum, zero on the walls.

    The field is a sine series ``sum a_mn sin(m pi x / Lx) sin(n pi y / Ly)``,
    which vanishes on the walls at the corners ``0`` and ``N``. Each ``a_mn`` is
    a standard normal draw of the generator ``seed`` times the envelope
    ``exp(-(K - k_peak)**2 / (2 k_width**2))`` of the mode number
    ``K = sqrt(m**2 + n**2)``, and the field is scaled to the root mean square
    ``amplitude`` (1/s) over the interior.
    """
    number = initial_params(
        name,
        scenario,
        {"amplitude": 1.0e-5, "k_peak": 6.0, "k_width": 2.0, "seed": 0.0},
    )
    return random_vorticity(
        model.grid,
        amplitude=number["amplitude"],
        k_peak=number["k_peak"],
        k_width=number["k_width"],
        seed=int(number["seed"]),
    )


def _no_vorticity(model: BarotropicQG) -> BarotropicQGState:
    return BarotropicQGState(
        potential_vorticity=jnp.zeros((model.grid.Ny, model.grid.Nx))
    )


#: The keys of ``scenario.nondim``, and the arguments they are. ``munk`` and
#: ``stommel`` read better in a file than ``delta_M`` and ``delta_S``.
_NONDIM = {
    "rossby": "rossby",
    "beta_hat": "beta_hat",
    "munk": "delta_M",
    "stommel": "delta_S",
    "inertial": "delta_I",
    "aspect": "aspect",
    "check_resolution": "check_resolution",
}


def _barotropic_qg_nondimensional(
    scenario: Scenario, nondim: Mapping[str, Any]
) -> tuple[Model, State]:
    name = "barotropic_qg"
    known(f"{name}: scenario.nondim", nondim, _NONDIM)
    if missing := sorted({"rossby", "beta_hat", "munk"} - set(nondim)):
        raise ConfigurationError(
            f"{name}: scenario.nondim missing required key(s) {missing}"
        )
    starts_from(name, scenario, "at_rest")
    if {"tau_x", "tau_y"} & set(scenario.covariates().names):
        raise NotImplementedError(
            f"{name}: a dimensionless run has no wind of a scenario's own"
        )
    box = _box(name, scenario)
    numbers = {_NONDIM[key]: value for key, value in nondim.items()}
    # The shape of the basin is the geometry's; a second one has to agree.
    aspect = box["Ly"] / box["Lx"]
    if abs(numbers.setdefault("aspect", aspect) - aspect) > 1e-9 * max(1.0, aspect):
        raise ConfigurationError(
            f"{name}: scenario.nondim.aspect={numbers['aspect']!r} contradicts the "
            f"geometry, whose Ly / Lx is {aspect!r}"
        )
    mask = {"mask": box["mask"]} if "mask" in box else {}
    model, _ = BarotropicQG.from_nondimensional(
        nx=box["nx"], ny=box["ny"], **wind_profile(scenario), **mask, **numbers
    )
    return model, _no_vorticity(model)


#: The models on a plane.
CARTESIAN = (
    ModelEntry(
        "barotropic_qg",
        "cartesian",
        True,
        _barotropic_qg,
        _barotropic_qg_nondimensional,
        discretizations=WITH_MESH,
        build_on_mesh=_barotropic_qg_on_mesh,
    ),
    ModelEntry(
        "multilayer_nonlinear_swm",
        "cartesian",
        True,
        _multilayer_nonlinear_swm,
        discretizations=WITH_SCHEME,
    ),
    ModelEntry(
        "multilayer_qg",
        "cartesian",
        True,
        _multilayer_qg,
        discretizations=WITH_BOTH,
        build_on_mesh=_multilayer_qg_on_mesh,
    ),
    ModelEntry(
        "nonlinear_swm",
        "cartesian",
        True,
        _nonlinear_swm,
        discretizations=WITH_SCHEME,
    ),
    ModelEntry(
        "reparam_multilayer_qg",
        "cartesian",
        True,
        _reparam_multilayer_qg,
        discretizations=WITH_SCHEME,
    ),
)
