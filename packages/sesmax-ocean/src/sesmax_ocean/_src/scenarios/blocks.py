"""Reading the blocks of a run spec: a key that is not known is an error.

A misspelt ``wind_amplitude`` or ``lateral_viscosity`` would otherwise leave the
default in place, and the run would be another one than was asked for.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from functax.filter import gaussian_filter
from gridax import avg_xfwd_yfwd_2d, interpolate
from gridax.schemes import TVD, WENO, Scheme, Upwind
from jaxtyping import Array, Float

from sesmax_ocean._src.errors import (
    ConfigurationError,
    GeometryError,
    UnknownNameError,
)
from sesmax_ocean._src.scenarios.types import Scenario


#: The schemes of the face values, under the names somax's configs use.
SCHEMES: dict[str, Scheme] = {
    "upwind1": Upwind(1),
    "upwind2": Upwind(2),
    "upwind3": Upwind(3),
    "weno3": WENO(3),
    "weno5": WENO(5),
    "weno7": WENO(7),
    "weno9": WENO(9),
    "wenoz5": WENO(5, variant="z"),
    "wenoz7": WENO(7, variant="z"),
    "wenoz9": WENO(9, variant="z"),
    "minmod": TVD("minmod"),
    "van_leer": TVD("van_leer"),
    "superbee": TVD("superbee"),
    "mc": TVD("mc"),
}


def scheme(name: str) -> Scheme:
    """The scheme of a name.

    Raises:
        UnknownNameError: If there is none.

    Examples:
        >>> from sesmax_ocean._src.scenarios.blocks import scheme
        >>> scheme("weno5") == scheme("weno5")
        True
        >>> scheme("weno4")  # doctest: +IGNORE_EXCEPTION_DETAIL
        Traceback (most recent call last):
        ...
        UnknownNameError: unknown scheme 'weno4'
    """
    if name not in SCHEMES:
        raise UnknownNameError(f"unknown scheme {name!r}; known: {sorted(SCHEMES)}")
    return SCHEMES[name]


def known(where: str, block: Mapping[str, Any], allowed: Iterable[str]) -> None:
    """Every key of ``block`` is one of ``allowed``.

    Raises:
        ConfigurationError: If one is not.

    Examples:
        >>> from sesmax_ocean._src.scenarios.blocks import known
        >>> known("demo", {"nx": 32}, ("nx", "ny"))
        >>> known(
        ...     "demo", {"nz": 4}, ("nx", "ny")
        ... )  # doctest: +IGNORE_EXCEPTION_DETAIL
        Traceback (most recent call last):
        ...
        ConfigurationError: demo: unknown key(s) ['nz']
    """
    if unknown := sorted(set(block) - set(allowed)):
        raise ConfigurationError(
            f"{where}: unknown key(s) {unknown}; supported: {sorted(allowed)}"
        )


def read(
    where: str, block: Mapping[str, Any], readers: Mapping[str, Callable[[Any], Any]]
) -> dict[str, Any]:
    """The values of ``block``, each through the reader of its key.

    Raises:
        ConfigurationError: If a key has no reader.

    Examples:
        >>> from sesmax_ocean._src.scenarios.blocks import read
        >>> read("demo", {"nx": "32"}, {"nx": int, "ny": int})
        {'nx': 32}
    """
    known(where, block, readers)
    return {key: readers[key](value) for key, value in block.items()}


def model_params(
    name: str, model: Mapping[str, Any], readers: Mapping[str, Callable[[Any], Any]]
) -> dict[str, Any]:
    """The ``model.params`` of a run spec, as arguments of the model's ``create``.

    A ``method`` is passed on as ``scheme``.

    Examples:
        >>> from sesmax_ocean._src.scenarios.blocks import model_params
        >>> spec = {"params": {"method": "weno5", "nu": "100"}}
        >>> model_params("demo", spec, {"method": str, "nu": float})
        {'nu': 100.0, 'scheme': 'weno5'}
    """
    params = read(f"{name}: model.params", model.get("params", {}), readers)
    if "method" in params:
        params["scheme"] = params.pop("method")
    return params


def initial_params(
    name: str, scenario: Scenario, defaults: Mapping[str, float]
) -> dict[str, float]:
    """The numbers of an initial condition, with the defaults of those not given.

    Examples:
        >>> from sesmax_ocean._src.scenarios.scenarios import double_gyre
        >>> from sesmax_ocean._src.scenarios.blocks import initial_params
        >>> jet = {"type": "jet", "params": {"jet_speed": 2}}
        >>> scenario = double_gyre(
        ...     {"grid": {"nx": 8, "ny": 8}, "initial_condition": jet}
        ... )
        >>> initial_params("demo", scenario, {"jet_speed": 1.0, "width": 0.1})
        {'jet_speed': 2.0, 'width': 0.1}
    """
    given = read(
        f"{name}: scenario.initial_condition.params",
        scenario.initial_condition.params,
        dict.fromkeys(defaults, float),
    )
    return {**defaults, **given}


def starts_from(name: str, scenario: Scenario, *kinds: str) -> str:
    """The initial condition of a scenario, if it is one of ``kinds``.

    Raises:
        NotImplementedError: If it is another one.

    Examples:
        >>> from sesmax_ocean._src.scenarios.scenarios import double_gyre
        >>> from sesmax_ocean._src.scenarios.blocks import starts_from
        >>> scenario = double_gyre({"grid": {"nx": 8, "ny": 8}})
        >>> starts_from("demo", scenario, "at_rest", "jet")
        'at_rest'
        >>> starts_from(
        ...     "demo", scenario, "jet"
        ... )  # doctest: +IGNORE_EXCEPTION_DETAIL
        Traceback (most recent call last):
        ...
        NotImplementedError: demo: initial_condition.type='at_rest' is not supported
    """
    kind = scenario.initial_condition.kind
    if kind not in kinds:
        raise NotImplementedError(
            f"{name}: initial_condition.type={kind!r} is not supported, only {kinds}"
        )
    if kind == "at_rest":
        initial_params(name, scenario, {})
    return kind


def wind_profile(scenario: Scenario) -> dict[str, Any]:
    """The wind profile a scenario names, as an argument; its amplitude is not read.

    Examples:
        >>> from sesmax_ocean._src.scenarios.scenarios import double_gyre
        >>> from sesmax_ocean._src.scenarios.blocks import wind_profile
        >>> forcing = {"wind_amplitude": 0.1, "wind_profile": "sin"}
        >>> scenario = double_gyre({"grid": {"nx": 8, "ny": 8}, "forcing": forcing})
        >>> wind_profile(scenario)
        {'wind_profile': 'sin'}
    """
    forcing = scenario.forcing_params
    return {key: value for key, value in forcing.items() if key == "wind_profile"}


def stress_column(name: str, scenario: Scenario, depth: float | None) -> float:
    """ρ₀ H (kg/m²), which divides a wind stress in Pa; one for any other wind.

    Args:
        name: The model, for the message.
        scenario: The scenario.
        depth: The depth H (m) the stress is spread over.

    Raises:
        GeometryError: If the wind is a stress in Pa and there is no depth.

    Examples:
        >>> from sesmax_ocean._src.scenarios.blocks import stress_column
        >>> from sesmax_ocean.scenarios import ForcingFields, Geometry, Scenario
        >>> box = Geometry(kind="rectangular", nx=8, ny=8, Lx=1e6, Ly=1e6)
        >>> stress = Scenario("box", box, forcing=ForcingFields(wind_units="Pa"))
        >>> stress_column("demo", stress, 100.0)
        102500.0
        >>> stress_column("demo", Scenario("box", box), 100.0)
        1.0
    """
    if scenario.forcing.wind_units != "Pa":
        return 1.0
    if depth is None:
        raise GeometryError(
            f"{name}: a wind stress in Pa needs the depth it drives, "
            "geometry.mean_depth"
        )
    return scenario.constants.reference_density * depth


def has_ghosts(label: str, shape: tuple[int, ...], scenario: Scenario) -> bool:
    """Whether a field of a scenario has its ghost ring, by its shape.

    Raises:
        GeometryError: If it is neither the interior nor the grid with its ring.

    Examples:
        >>> from sesmax_ocean._src.scenarios.blocks import has_ghosts
        >>> from sesmax_ocean.scenarios import Geometry, Scenario
        >>> box = Scenario("box", Geometry(kind="rectangular", nx=8, ny=4))
        >>> has_ghosts("demo", (4, 8), box), has_ghosts("demo", (6, 10), box)
        (False, True)
    """
    ny, nx = scenario.geometry.cells
    if shape not in ((ny, nx), (ny + 2, nx + 2)):
        raise GeometryError(
            f"{label} has shape {shape}; expected the interior {(ny, nx)} or the grid "
            f"with its ghost ring {(ny + 2, nx + 2)}"
        )
    return shape != (ny, nx)


def refuse_unread(name: str, scenario: Scenario, *, seabed: bool) -> None:
    """Refuse a field of a scenario that a model does not read, rather than drop it.

    Args:
        name: The model.
        scenario: The scenario.
        seabed: Whether the model has a seabed.

    Raises:
        NotImplementedError: If the scenario has a heat flux, or a depth the model
            does not read.

    Examples:
        >>> from sesmax_ocean._src.scenarios.blocks import refuse_unread
        >>> from sesmax_ocean.scenarios import Geometry, Scenario
        >>> box = Geometry(kind="rectangular", nx=8, ny=8, Lx=1e6, Ly=1e6)
        >>> refuse_unread("demo", Scenario("box", box), seabed=False)
    """
    if scenario.forcing.heat is not None:
        raise NotImplementedError(
            f"{name} reads no forcing.heat of a scenario; no model has a temperature"
        )
    if scenario.geometry.bathymetry is not None and not seabed:
        raise NotImplementedError(
            f"{name} reads no geometry.bathymetry of a scenario; it has a flat bottom, "
            "which a real basin takes with scenario.grid.bottom='flat'. The "
            "shallow-water models have a seabed, and multilayer_qg on a grid has one "
            "with model.params.seabed_smoothing (m)"
        )


def _inside(name: str, scenario: Scenario, key: str) -> np.ndarray:
    """A field of the geometry on the cells, without a ghost ring."""
    field = np.asarray(getattr(scenario.geometry, key), dtype=float)
    ringed = has_ghosts(f"{name}: geometry.{key}", field.shape, scenario)
    return field[1:-1, 1:-1] if ringed else field


def _water(name: str, scenario: Scenario) -> np.ndarray:
    """Whether each cell is water."""
    if scenario.geometry.mask is None:
        return np.full(scenario.geometry.cells, True)
    return _inside(name, scenario, "mask") > 0.5


def seabed_height(name: str, scenario: Scenario, reference: float) -> np.ndarray:
    """b = H − d, the height of the seabed of a scenario on its interior cells (m).

    Land has b = 0, so the layer that a model on a plane has there keeps its
    thickness; nothing reads it.

    Args:
        name: The model, for the message.
        scenario: The scenario, with ``geometry.bathymetry``, its depth d.
        reference: The depth H (m) the model counts b from, which moves no water:
            at rest it is H − b = d thick.

    Raises:
        GeometryError: If the depth has another shape than the interior, or is not
            positive on water.

    Examples:
        >>> import jax.numpy as jnp
        >>> from sesmax_ocean._src.scenarios.blocks import seabed_height
        >>> from sesmax_ocean.scenarios import Geometry, Scenario
        >>> channel = Geometry(
        ...     kind="rectangular",
        ...     nx=3,
        ...     ny=1,
        ...     mask=jnp.array([[1.0, 1.0, 0.0]]),
        ...     bathymetry=jnp.array([[4000.0, 100.0, 0.0]]),
        ... )
        >>> seabed_height("demo", Scenario("box", channel), 4000.0).tolist()
        [[0.0, 3900.0, 0.0]]
    """
    depth = _inside(name, scenario, "bathymetry")
    wet = _water(name, scenario)
    if not (depth[wet] > 0.0).all():
        raise GeometryError(f"{name}: geometry.bathymetry is not positive on water")
    return np.where(wet, reference - depth, 0.0)


def seabed_of_the_bottom_layer(
    name: str, scenario: Scenario, H: Sequence[float], *, smoothing: float
) -> np.ndarray:
    """The height of the seabed above the base of the bottom layer of a QG model (m).

    QG takes the seabed to lie inside the bottom layer and to be gentle. So b = Σ H − d
    is cut at the top of that layer, then smoothed by a Gaussian over the water alone,
    which also carries it on under the land.

    Args:
        name: The model, for the message.
        scenario: The scenario, with ``geometry.bathymetry``.
        H: The depths of the layers (m), top to bottom.
        smoothing: The width of the Gaussian at half its height (m), 0 for none.

    Returns:
        b at the nodes of ψ, the north-eastern corners of the cells, on the whole array.

    Raises:
        ConfigurationError: If ``smoothing`` is negative.
        GeometryError: As in `seabed_height`.

    Examples:
        A floor 100 m above the base of a layer of 3000 m, everywhere:

        >>> import jax.numpy as jnp
        >>> from sesmax_ocean._src.scenarios.blocks import (
        ...     seabed_of_the_bottom_layer,
        ... )
        >>> from sesmax_ocean.scenarios import Geometry, Scenario
        >>> box = Geometry(
        ...     kind="rectangular",
        ...     nx=4,
        ...     ny=4,
        ...     Lx=4e4,
        ...     Ly=4e4,
        ...     bathymetry=jnp.full((4, 4), 3900.0),
        ... )
        >>> floor = seabed_of_the_bottom_layer(
        ...     "demo", Scenario("box", box), (1000.0, 3000.0), smoothing=2e4
        ... )
        >>> floor.shape, float(floor.min().round(6)), float(floor.max().round(6))
        ((6, 6), 100.0, 100.0)
    """
    if smoothing < 0.0:
        raise ConfigurationError(
            f"{name}: model.params.seabed_smoothing is a width in m, not {smoothing}"
        )
    geometry = scenario.geometry
    ny, nx = geometry.cells
    height = np.minimum(seabed_height(name, scenario, sum(H)), H[-1])
    water = _water(name, scenario)
    # the box of the model has checked them
    assert geometry.Lx is not None and geometry.Ly is not None
    # the standard deviation of a Gaussian of that width, in cells
    width = smoothing / math.sqrt(8.0 * math.log(2.0))
    sigma = (width * ny / geometry.Ly, width * nx / geometry.Lx)
    if smoothing > 0.0:
        # NaN on the land that no water is near
        height = gaussian_filter(height, sigma, boundary="nearest", mask=water)
        water = np.isfinite(height)

    def on_the_nodes(cells: np.ndarray) -> np.ndarray:
        # the mean of the four cells around a node
        return np.asarray(avg_xfwd_yfwd_2d(np.pad(cells, 2, mode="edge")))

    # over the cells that have a floor, so that land makes no step beside a coast
    share = on_the_nodes(1.0 * water)
    total = on_the_nodes(np.where(water, height, 0.0))
    floor = np.divide(total, share, out=np.zeros_like(total), where=share > 0.0)
    # the rounding of a mean can lift a shelf above the layer
    return np.minimum(floor, H[-1])


def over_the_seabed(model: Any, scenario: Scenario, depth: float) -> Any:
    """A model of one layer, with a stress in Pa spread over the depth at rest.

    ``stress_column`` divides it by ρ₀ H, which is right over a flat bottom. Over a
    seabed the water at rest is H − b thick, so τ / (ρ₀ H) becomes τ / (ρ₀ (H − b)̄),
    with the mean of the two cells beside a face, as in the volume flux. On a shelf
    that is a wind forty times stronger than the mean depth would give.

    Args:
        model: The model, with its ``wind_stress_x`` at U and ``wind_stress_y`` at V.
        scenario: The scenario.
        depth: The depth H (m) the seabed is counted from.

    Returns:
        The model, the same one if it has no seabed or no stress in Pa.

    Examples:
        In water half as deep as H the same stress pushes twice as hard:

        >>> import jax.numpy as jnp
        >>> from sesmax_ocean._src.scenarios.blocks import over_the_seabed
        >>> from sesmax_ocean.scenarios import ForcingFields, Geometry, Scenario
        >>> from sesmax_ocean.swm import NonlinearShallowWater2D
        >>> box = Geometry(kind="rectangular", nx=8, ny=8, Lx=1e6, Ly=1e6)
        >>> blowing = Scenario("box", box, forcing=ForcingFields(wind_units="Pa"))
        >>> model = NonlinearShallowWater2D.create(
        ...     nx=8, ny=8, mean_depth=100.0, seabed=jnp.full((10, 10), 50.0)
        ... )
        >>> spread = over_the_seabed(model, blowing, 100.0)
        >>> ratio = spread.wind_stress_x[4, 4] / model.wind_stress_x[4, 4]
        >>> float(ratio)
        2.0
    """
    if model.seabed is None or scenario.forcing.wind_units != "Pa":
        return model
    at_rest = depth - model.seabed

    def spread(stress: Float[Array, "Ny Nx"], point: str) -> Float[Array, "Ny Nx"]:
        # (H − b)̄ at the face; gridax leaves the ghost ring at zero
        beside = interpolate(at_rest, model.grid, src="T", dst=point)
        inside = beside > 0.0
        return jnp.where(
            inside, stress * depth / jnp.where(inside, beside, 1.0), stress
        )

    return eqx.tree_at(
        lambda m: (m.wind_stress_x, m.wind_stress_y),
        model,
        (spread(model.wind_stress_x, "U"), spread(model.wind_stress_y, "V")),
    )


def layers(
    name: str, stratification: Mapping[str, Any]
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """The thicknesses and the reduced gravities of a layered model.

    Args:
        name: The model, for the message.
        stratification: The ``model.stratification`` block.

    Returns:
        ``H`` (m) and ``g_prime`` (m/s²), one of each per layer.

    Raises:
        ConfigurationError: If one is missing, or they differ in length.

    Examples:
        >>> from sesmax_ocean._src.scenarios.blocks import layers
        >>> layers("demo", {"H": [500, 4500], "g_prime": [9.81, 0.02]})
        ((500.0, 4500.0), (9.81, 0.02))
        >>> layers("demo", {"H": [500, 4500]})  # doctest: +IGNORE_EXCEPTION_DETAIL
        Traceback (most recent call last):
        ...
        ConfigurationError: demo: model.stratification missing required key(s)
    """
    where = f"{name}: model.stratification"
    block = read(where, stratification, dict.fromkeys(("H", "g_prime"), _floats))
    if missing := sorted({"H", "g_prime"} - set(block)):
        raise ConfigurationError(f"{where} missing required key(s) {missing}")
    H, g_prime = block["H"], block["g_prime"]
    if len(H) != len(g_prime):
        raise ConfigurationError(
            f"{where}: {len(H)} thicknesses and {len(g_prime)} reduced gravities; "
            "both must match the number of layers"
        )
    return H, g_prime


def _floats(values: Iterable[Any]) -> tuple[float, ...]:
    return tuple(float(value) for value in values)


def no_layers(name: str, model: Mapping[str, Any]) -> None:
    """A one-layer model is given no stratification.

    Raises:
        ConfigurationError: If it is.

    Examples:
        >>> from sesmax_ocean._src.scenarios.blocks import no_layers
        >>> no_layers("demo", {"params": {}})
        >>> layered = {"stratification": {"H": [500]}}
        >>> no_layers("demo", layered)  # doctest: +IGNORE_EXCEPTION_DETAIL
        Traceback (most recent call last):
        ...
        ConfigurationError: demo has one layer
    """
    if model.get("stratification"):
        raise ConfigurationError(
            f"{name} has one layer: it reads no model.stratification"
        )
