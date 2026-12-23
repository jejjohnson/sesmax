"""What a scenario hands to a model, and the two registry entries.

A *scenario* is what we simulate: the geometry, the constants, the forcing and the
shape of the initial condition. A *model* is the equations, on its state. The
*discretization* is how the domain is cut up. The builder of a model on a grid reads
a scenario built on the cells of that grid and the ``model`` block of a run spec;
the builder of a model on a mesh reads a scenario with a coastline and no cells, or a
real basin, whose coast it draws from the depth.

Moved from somax 9cb19b3: ``somax/_src/cli/scenarios/_types.py`` and
``somax/_src/cli/models_registry/_types.py``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal

import numpy as np
from jaxtyping import Array, Float

from sesmax_core import Covariates, Model, State
from sesmax_ocean._src.errors import GeometryError


_EMPTY: Mapping[str, Any] = MappingProxyType({})

GeometryKind = Literal["rectangular", "spherical_cap", "real_basin"]
Coordinates = Literal["cartesian", "spherical"]
DiscretizationKind = Literal["grid", "mesh"]
InitialConditionKind = Literal["at_rest", "jet", "gaussian_eddy", "random_vorticity"]


@dataclass(frozen=True)
class Geometry:
    """The domain of a scenario.

    Attributes:
        kind: ``"rectangular"`` for a box, ``"real_basin"`` for a Cartesian basin
            with coasts, ``"spherical_cap"`` for a band of the sphere.
        nx: Interior cells in x, or ``None`` where the domain is not cut into the
            cells of a grid.
        ny: Interior cells in y, or ``None``.
        Lx: Length L_x in x (m), for a Cartesian geometry.
        Ly: Length L_y in y (m), for a Cartesian geometry.
        lon_bounds: Longitudes (degrees), for a spherical geometry.
        lat_bounds: Latitudes (degrees), for a spherical geometry.
        mask: The wet cells, one on water, on the interior T-points.
        bathymetry: The depth (m), positive down, on the interior T-points.
        mean_depth: The mean depth of the water (m), for a model of one layer: all
            of it over a flat bottom, and what a seabed is counted from.
        coastline: The corners of the coast in order (m), for a domain that a mesh
            cuts up; ``None`` for the whole box.
        height: How much deeper than the coast the bottom is (m), positive in the sea
            and negative on land, on the interior T-points. A mesh draws the coast of
            a real basin where it crosses zero.

    Examples:
        >>> from sesmax_ocean.scenarios import Geometry
        >>> box = Geometry(kind="rectangular", nx=32, ny=16, Lx=2e6, Ly=1e6)
        >>> box.kind, box.mask is None
        ('rectangular', True)
    """

    kind: GeometryKind
    nx: int | None = None
    ny: int | None = None
    Lx: float | None = None
    Ly: float | None = None
    lon_bounds: tuple[float, float] | None = None
    lat_bounds: tuple[float, float] | None = None
    mask: Float[Array, "y x"] | None = None
    bathymetry: Float[Array, "y x"] | None = None
    mean_depth: float | None = None
    coastline: Float[np.ndarray, "corner 2"] | None = None
    height: Float[np.ndarray, "y x"] | None = None

    @property
    def cells(self) -> tuple[int, int]:
        """The interior cells ``(ny, nx)`` of the grid.

        Raises:
            GeometryError: If the domain is not cut into cells.
        """
        if self.nx is None or self.ny is None:
            raise GeometryError(
                "the domain has no cells: give nx and ny in discretization"
            )
        return self.ny, self.nx


@dataclass(frozen=True)
class Constants:
    """The constants of a basin.

    Attributes:
        coriolis_parameter: The reference Coriolis parameter f₀ (1/s).
        coriolis_gradient: β = ∂ᵧf, the meridional gradient of f (1/(m s)).
        reference_density: The reference density ρ₀ (kg/m³).
        gravity: The gravitational acceleration g (m/s²).

    Examples:
        >>> from sesmax_ocean.scenarios import Constants
        >>> (
        ...     Constants(coriolis_parameter=7e-5).coriolis_parameter,
        ...     Constants().gravity,
        ... )
        (7e-05, 9.81)
    """

    coriolis_parameter: float = 1.0e-4
    coriolis_gradient: float = 1.6e-11
    reference_density: float = 1025.0
    gravity: float = 9.81


@dataclass(frozen=True)
class ForcingFields:
    """Forcing fields computed ahead of the run, on the interior T-points.

    A builder takes ``tau_x`` and ``tau_y`` as the model's own wind pattern, in
    the units of its wind term, in place of the idealised ``wind_profile``,
    averaged from the T-points onto the U-points and the V-points; a
    quasi-geostrophic model takes ``tau_x`` alone, as the curl it is forced by,
    on the T-points. Either is zero on the dry points of a mask.
    ``wind_amplitude`` multiplies them and is one unless the scenario gives it.

    A wind product is a stress in Pa instead, ``wind_units="Pa"``. A builder then
    divides it by ρ₀ and the depth of the layer it drives, and a quasi-geostrophic
    model takes the curl of ``tau_x`` and ``tau_y``.

    Attributes:
        tau_x: The zonal wind stress τˣ.
        tau_y: The meridional wind stress τʸ.
        heat: The surface heat flux.
        wind_units: ``"model"`` for the units of the model's wind term, or
            ``"Pa"`` for a stress.

    Examples:
        >>> import jax.numpy as jnp
        >>> from sesmax_ocean.scenarios import ForcingFields
        >>> forcing = ForcingFields(tau_x=jnp.full((4, 8), 0.1))
        >>> forcing.tau_x.shape, forcing.tau_y is None
        ((4, 8), True)
    """

    tau_x: Float[Array, "y x"] | None = None
    tau_y: Float[Array, "y x"] | None = None
    heat: Float[Array, "y x"] | None = None
    wind_units: Literal["model", "Pa"] = "model"


@dataclass(frozen=True)
class InitialCondition:
    """The shape of an initial condition, which a model turns into a state.

    Attributes:
        kind: The shape; every model knows ``"at_rest"``.
        params: The numbers of the shape, such as ``jet_speed``.

    Examples:
        >>> from sesmax_ocean.scenarios import InitialCondition
        >>> InitialCondition().kind
        'at_rest'
        >>> InitialCondition(kind="jet", params={"jet_speed": 0.5}).params[
        ...     "jet_speed"
        ... ]
        0.5
    """

    kind: InitialConditionKind = "at_rest"
    params: Mapping[str, Any] = _EMPTY


@dataclass(frozen=True)
class Scenario:
    """Everything a model needs from a scenario.

    Attributes:
        name: The name of the scenario.
        geometry: The domain.
        constants: The constants of the basin.
        forcing: Forcing fields computed ahead of the run.
        initial_condition: The shape of the initial state.
        forcing_params: Numbers and names the model's own wind reads
            (``wind_amplitude``, ``wind_profile``); copied, and read-only.

    Examples:
        The forcing numbers are copied, and read-only:

        >>> from sesmax_ocean.scenarios import Geometry, Scenario
        >>> box = Geometry(kind="rectangular", nx=8, ny=8, Lx=1e6, Ly=1e6)
        >>> scenario = Scenario("box", box, forcing_params={"wind_amplitude": 0.1})
        >>> scenario.forcing_params["wind_amplitude"]
        0.1
        >>> scenario.forcing_params["wind_amplitude"] = 1.0
        Traceback (most recent call last):
        ...
        TypeError: 'mappingproxy' object does not support item assignment
    """

    name: str
    geometry: Geometry
    constants: Constants = field(default_factory=Constants)
    forcing: ForcingFields = field(default_factory=ForcingFields)
    initial_condition: InitialCondition = field(default_factory=InitialCondition)
    forcing_params: Mapping[str, Any] = _EMPTY

    def __post_init__(self) -> None:
        frozen = MappingProxyType(dict(self.forcing_params))
        object.__setattr__(self, "forcing_params", frozen)

    def covariates(self) -> Covariates:
        """The known fields of the scenario, as covariates.

        The ``tau_x``, ``tau_y`` and ``heat`` of its forcing and the ``mask``
        and ``bathymetry`` of its geometry, each under that name, in its own
        units and on the interior T-points (or with their ghost ring, if given
        so); a field that is not given is left out. The builders of the models
        on a plane read their wind and mask from here.

        Returns:
            Constant fields on the interior T-points.

        Examples:
            >>> import jax.numpy as jnp
            >>> from sesmax_ocean.scenarios import ForcingFields, Geometry, Scenario
            >>> wind = jnp.full((4, 8), 0.1)
            >>> scenario = Scenario(
            ...     name="box",
            ...     geometry=Geometry(kind="rectangular", nx=8, ny=4, Lx=8e5, Ly=4e5),
            ...     forcing=ForcingFields(tau_x=wind, tau_y=0.0 * wind),
            ... )
            >>> scenario.covariates().names
            ('tau_x', 'tau_y')
        """
        geometry, forcing = self.geometry, self.forcing
        fields = {
            "tau_x": forcing.tau_x,
            "tau_y": forcing.tau_y,
            "heat": forcing.heat,
            "mask": geometry.mask,
            "bathymetry": geometry.bathymetry,
        }
        given = {name: value for name, value in fields.items() if value is not None}
        return Covariates(given)


@dataclass(frozen=True)
class ScenarioEntry:
    """A scenario that can be asked for.

    Attributes:
        name: Its name in a run spec.
        geometry_kind: The kind of its geometry, known before it is built.
        build: Builds it from the ``scenario`` block of a run spec, or ``None``
            while it waits for data.
        needs: What it waits for, if it cannot be built yet.

    Examples:
        >>> from sesmax_ocean.scenarios import get_scenario
        >>> entry = get_scenario("double_gyre")
        >>> entry.geometry_kind, entry.build is not None
        ('rectangular', True)
    """

    name: str
    geometry_kind: GeometryKind
    build: Callable[[Mapping[str, Any]], Scenario] | None = field(
        default=None, repr=False
    )
    needs: str = ""


#: The discretizations of a model that runs on a mesh as well.
WITH_MESH: Mapping[DiscretizationKind, tuple[str, ...]] = MappingProxyType(
    {"grid": ("nx", "ny"), "mesh": ("coast", "offshore", "band")}
)

#: The discretizations of a model that runs on a mesh and, on a grid, takes a scheme.
WITH_BOTH: Mapping[DiscretizationKind, tuple[str, ...]] = MappingProxyType(
    {"grid": ("nx", "ny", "scheme"), "mesh": ("coast", "offshore", "band")}
)

#: The discretizations of a model whose face values take a scheme.
WITH_SCHEME: Mapping[DiscretizationKind, tuple[str, ...]] = MappingProxyType(
    {"grid": ("nx", "ny", "scheme")}
)


@dataclass(frozen=True)
class ModelEntry:
    """A model that can be asked for.

    Attributes:
        name: Its name in a run spec.
        coordinates: The coordinates of its grid.
        masks: Whether it runs on a domain with land.
        build: Builds the model and its initial state from a scenario and the
            ``model`` block of a run spec.
        from_nondimensional: The same from a scenario and its ``nondim`` block, or
            ``None`` if the model is not built from dimensionless numbers.
        discretizations: ``kind -> options``, the kinds of discretization it runs on
            and what it reads of each.
        build_on_mesh: The same as ``build`` on a mesh, from the options of the
            discretization as well, or ``None`` if the model runs on a grid only.

    Examples:
        >>> from sesmax_ocean.scenarios import get_model
        >>> entry = get_model("barotropic_qg")
        >>> entry.coordinates, entry.masks
        ('cartesian', True)
        >>> dict(entry.discretizations)
        {'grid': ('nx', 'ny'), 'mesh': ('coast', 'offshore', 'band')}
    """

    name: str
    coordinates: Coordinates
    masks: bool
    build: Callable[[Scenario, Mapping[str, Any]], tuple[Model, State]] = field(
        repr=False
    )
    from_nondimensional: (
        Callable[[Scenario, Mapping[str, Any]], tuple[Model, State]] | None
    ) = field(default=None, repr=False)
    discretizations: Mapping[DiscretizationKind, tuple[str, ...]] = field(
        default_factory=lambda: MappingProxyType({"grid": ("nx", "ny")}), hash=False
    )
    build_on_mesh: (
        Callable[[Scenario, Mapping[str, Any], Mapping[str, Any]], tuple[Model, State]]
        | None
    ) = field(default=None, repr=False)
