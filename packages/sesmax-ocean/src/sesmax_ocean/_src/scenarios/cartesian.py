"""The builders of the models on a plane.

Moved from somax 9cb19b3: ``somax/_src/cli/models_registry/``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from gridax import Mask2D
from jaxtyping import Array, Float

from sesmax_core import Model, State
from sesmax_ocean._src.qg.baroclinic import BaroclinicQG, BaroclinicQGState
from sesmax_ocean._src.qg.barotropic import BarotropicQG, BarotropicQGState
from sesmax_ocean._src.qg.reparameterized import ReparameterizedQG
from sesmax_ocean._src.scenarios.blocks import (
    initial_params,
    known,
    layers,
    model_params,
    no_layers,
    scheme,
    starts_from,
    wind_profile,
)
from sesmax_ocean._src.scenarios.types import ModelEntry, Scenario
from sesmax_ocean._src.swm.multilayer import (
    MultilayerShallowWater2D,
    MultilayerSW2DState,
)
from sesmax_ocean._src.swm.nonlinear_2d import (
    NonlinearShallowWater2D,
    NonlinearSW2DState,
)


_FRICTION: dict[str, Callable[[Any], Any]] = {
    "lateral_viscosity": float,
    "bottom_drag": float,
}
_SHALLOW_WATER = {**_FRICTION, "bc": str, "method": scheme}


#: The covariates of a scenario that no builder here reads, and where they are.
_UNREAD = {"bathymetry": "geometry.bathymetry", "heat": "forcing.heat"}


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
    ny, nx = scenario.geometry.ny, scenario.geometry.nx
    if array.shape == (ny + 2, nx + 2):
        return array
    if array.shape != (ny, nx):
        raise ValueError(
            f"{name}: {key} has shape {array.shape}; expected the interior "
            f"{(ny, nx)} or the grid with its ghost ring {(ny + 2, nx + 2)}"
        )
    return jnp.pad(array, 1, mode="edge") if ring == "edge" else jnp.pad(array, 1)


def _box(name: str, scenario: Scenario) -> dict[str, Any]:
    """The arguments every builder here takes from a scenario.

    The mask of the geometry, one on water, becomes the model's ``Mask2D``; a
    mask of the interior cells has land on its ghost ring, so it needs walls, not
    periodic faces (see ``_closed``). A wind of the
    scenario's own makes ``wind_amplitude`` one unless the scenario gives it.

    Raises:
        ValueError: If the geometry has no lengths.
        NotImplementedError: If the scenario has a field no builder here reads.
    """
    geometry = scenario.geometry
    if geometry.Lx is None or geometry.Ly is None:
        raise ValueError(
            f"{name} requires a Cartesian geometry, with Lx and Ly; got "
            f"kind={geometry.kind!r}"
        )
    names = scenario.covariates().names
    if unread := [where for key, where in _UNREAD.items() if key in names]:
        raise NotImplementedError(f"{name} reads no {unread} of a scenario yet")
    box = {
        "nx": geometry.nx,
        "ny": geometry.ny,
        "Lx": geometry.Lx,
        "Ly": geometry.Ly,
        "f0": scenario.constants.f0,
        "beta": scenario.constants.beta,
    }
    if "tau_x" in names or "tau_y" in names:
        box["wind_amplitude"] = 1.0
    box |= scenario.forcing_params
    if "mask" in names:
        wet = _with_ghosts(name, scenario, "mask", ring="land") > 0.5
        box["mask"] = Mask2D.from_mask(wet)
    return box


def _with_wind(
    name: str, model: Any, scenario: Scenario, names: Mapping[str, tuple[str, str]]
) -> Any:
    """``model`` with the wind fields of a scenario in place of its pattern.

    The fields are on the T-points; each is moved to the points of the term it
    forces, the mean of the two T-points around a U-point or a V-point (gridax's
    ``interpolate``), and is zero on the dry points there, so the wind drives no
    flow on land. A curl at the T-points stays there. A component the scenario
    has no field of is zero, not the profile's.

    Args:
        name: The model, for the messages.
        model: The model, built with its idealised pattern.
        scenario: The scenario.
        names: ``covariate -> (attribute of the model, its point)``.

    Raises:
        ValueError: If the scenario has a wind field the model has no use for.
    """
    given = set(scenario.covariates().names) & {"tau_x", "tau_y"}
    if not given:
        return model
    if extra := sorted(given - set(names)):
        raise ValueError(
            f"{name} is forced by the curl of the wind stress, one field, which a "
            f"scenario gives as 'tau_x'; it has no use for {extra}"
        )

    def at(key: str, point: str) -> Float[Array, "Ny Nx"]:
        """The field ``key`` at ``point``, zero on its dry points."""
        field = _with_ghosts(name, scenario, key, ring="edge")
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
        raise ValueError(
            f"{name}: a scenario's mask needs walls, model.params.bc='wall'; with "
            "bc='periodic' its ring of land would close the periodic faces"
        )
    return model


_FACE_WIND = {"tau_x": ("wind_stress_x", "U"), "tau_y": ("wind_stress_y", "V")}
_CURL_WIND = {"tau_x": ("wind_forcing", "T")}


def _points(model: Any) -> tuple[Float[Array, "Ny Nx"], Float[Array, "Ny Nx"]]:
    """``x`` and ``y``, ``i Δx`` and ``j Δy``, on every point of the array."""
    x = jnp.arange(model.grid.Nx) * model.grid.spacing("x")
    y = jnp.arange(model.grid.Ny) * model.grid.spacing("y")
    return tuple(jnp.meshgrid(x, y))


def _jet(
    name: str, scenario: Scenario, model: Any, box: Mapping[str, Any], *, speed: float
) -> tuple[Float[Array, "Ny Nx"], Float[Array, "Ny Nx"]]:
    """A Gaussian jet along the middle of the basin, and the wave that breaks it."""
    number = initial_params(
        name,
        scenario,
        {"jet_speed": speed, "jet_width": 5.0e4, "perturbation": 0.01},
    )
    Lx, Ly = box["Lx"], box["Ly"]
    X, Y = _points(model)
    profile = jnp.exp(-0.5 * ((Y - Ly / 2.0) / number["jet_width"]) ** 2)
    wave = number["perturbation"] * jnp.sin(4.0 * jnp.pi * X / Lx) * profile
    return number["jet_speed"] * profile, wave


def _nonlinear_swm(scenario: Scenario, spec: Mapping[str, Any]) -> tuple[Model, State]:
    name = "nonlinear_swm"
    no_layers(name, spec)
    params = model_params(name, spec, {"H0": float, **_SHALLOW_WATER})
    H0 = params.setdefault("H0", 1000.0)
    box = _box(name, scenario)
    model = NonlinearShallowWater2D.create(**box, g=scenario.constants.g, **params)
    model = _closed(name, model)
    model = _with_wind(name, model, scenario, _FACE_WIND)
    rest = jnp.zeros((model.grid.Ny, model.grid.Nx))
    match starts_from(name, scenario, "at_rest", "jet", "gaussian_eddy"):
        case "at_rest":
            h, u, v = rest + H0, rest, rest
        case "jet":
            u, v = _jet(name, scenario, model, box, speed=1.0)
            h = rest + H0
        case _:
            Lx, Ly = box["Lx"], box["Ly"]
            number = initial_params(
                name,
                scenario,
                {"amplitude": 1.0, "sigma": 5.0e4, "x0": Lx / 2.0, "y0": Ly / 2.0},
            )
            X, Y = _points(model)
            distance = ((X - number["x0"]) / number["sigma"]) ** 2
            distance = distance + ((Y - number["y0"]) / number["sigma"]) ** 2
            h, u, v = H0 + number["amplitude"] * jnp.exp(-0.5 * distance), rest, rest
    return model, NonlinearSW2DState(h=h, u=u, v=v)


def _resting_layers(model: Any) -> MultilayerSW2DState:
    shape = (model.consts.n_layers, model.grid.Ny, model.grid.Nx)
    h = jnp.broadcast_to(model.strat.H[:, None, None], shape)
    return MultilayerSW2DState(h=h, u=jnp.zeros(shape), v=jnp.zeros(shape))


def _multilayer_nonlinear_swm(
    scenario: Scenario, spec: Mapping[str, Any]
) -> tuple[Model, State]:
    name = "multilayer_nonlinear_swm"
    H, g_prime = layers(name, spec.get("stratification", {}))
    box = _box(name, scenario)
    model = MultilayerShallowWater2D.create(
        **box,
        g=scenario.constants.g,
        n_layers=len(H),
        H=H,
        g_prime=g_prime,
        **model_params(name, spec, _SHALLOW_WATER),
    )
    model = _closed(name, model)
    model = _with_wind(name, model, scenario, _FACE_WIND)
    state = _resting_layers(model)
    if starts_from(name, scenario, "at_rest", "jet") == "jet":
        # The jets of two layers are opposite, which makes a vertical shear.
        jet, wave = _jet(name, scenario, model, box, speed=0.5)
        signs = jnp.asarray([1.0, -1.0])[jnp.arange(len(H)) % 2]
        u = signs[:, None, None] * jet
        v = jnp.broadcast_to(wave, u.shape)
        state = MultilayerSW2DState(h=state.h, u=u, v=v)
    return model, state


def _multilayer_qg(scenario: Scenario, spec: Mapping[str, Any]) -> tuple[Model, State]:
    name = "multilayer_qg"
    H, g_prime = layers(name, spec.get("stratification", {}))
    starts_from(name, scenario, "at_rest")
    model = BaroclinicQG.create(
        **_box(name, scenario),
        n_layers=len(H),
        H=H,
        g_prime=g_prime,
        **model_params(name, spec, {**_FRICTION, "poisson_bc": str}),
    )
    model = _with_wind(name, model, scenario, _CURL_WIND)
    q = jnp.zeros((len(H), model.grid.Ny, model.grid.Nx))
    return model, BaroclinicQGState(q=q)


def _reparam_multilayer_qg(
    scenario: Scenario, spec: Mapping[str, Any]
) -> tuple[Model, State]:
    name = "reparam_multilayer_qg"
    H, g_prime = layers(name, spec.get("stratification", {}))
    starts_from(name, scenario, "at_rest")
    model = ReparameterizedQG.create(
        **_box(name, scenario),
        g=scenario.constants.g,
        n_layers=len(H),
        H=H,
        g_prime=g_prime,
        **model_params(name, spec, {**_SHALLOW_WATER, "poisson_bc": str}),
    )
    # The shallow-water model inside applies the wind.
    swm = _with_wind(name, model.swm, scenario, _FACE_WIND)
    if swm is not model.swm:
        model = eqx.tree_at(lambda m: m.swm, model, swm)
    return model, _resting_layers(model)


def _barotropic_qg(scenario: Scenario, spec: Mapping[str, Any]) -> tuple[Model, State]:
    name = "barotropic_qg"
    no_layers(name, spec)
    kind = starts_from(name, scenario, "at_rest", "random_vorticity")
    model = BarotropicQG.create(
        **_box(name, scenario), **model_params(name, spec, _FRICTION)
    )
    model = _with_wind(name, model, scenario, _CURL_WIND)
    if kind == "random_vorticity":
        return model, BarotropicQGState(q=_random_vorticity(name, scenario, model))
    return model, _no_vorticity(model)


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
    nx, ny = model.grid.Nx - 2, model.grid.Ny - 2
    rng = np.random.default_rng(int(number["seed"]))
    m, n = np.arange(1, nx), np.arange(1, ny)
    K = np.hypot(m[None, :], n[:, None])
    envelope = np.exp(-0.5 * ((K - number["k_peak"]) / number["k_width"]) ** 2)
    coefficients = envelope * rng.standard_normal(K.shape)
    # sin(m pi i / nx) on the points i = 0, ..., nx + 1 of the array.
    sin_x = np.sin(np.pi * np.outer(m, np.arange(nx + 2)) / nx)
    sin_y = np.sin(np.pi * np.outer(n, np.arange(ny + 2)) / ny)
    q = sin_y.T @ coefficients @ sin_x
    rms = np.sqrt(np.mean(q[1:-1, 1:-1] ** 2))
    return jnp.asarray(number["amplitude"] * q / rms)


def _no_vorticity(model: BarotropicQG) -> BarotropicQGState:
    return BarotropicQGState(q=jnp.zeros((model.grid.Ny, model.grid.Nx)))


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
        raise ValueError(f"{name}: scenario.nondim missing required key(s) {missing}")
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
        raise ValueError(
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
    ),
    ModelEntry(
        "multilayer_nonlinear_swm", "cartesian", True, _multilayer_nonlinear_swm
    ),
    ModelEntry("multilayer_qg", "cartesian", True, _multilayer_qg),
    ModelEntry("nonlinear_swm", "cartesian", True, _nonlinear_swm),
    ModelEntry("reparam_multilayer_qg", "cartesian", True, _reparam_multilayer_qg),
)
