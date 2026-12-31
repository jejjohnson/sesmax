"""What an ocean model shows: sea-surface height and surface velocity."""

from __future__ import annotations

from collections.abc import Callable

import einx
import jax.numpy as jnp
import paramax
from geophysix.constants import STANDARD
from gridax import CartesianCGrid2D, CField, ssh_to_streamfn
from jaxtyping import Array, Float, PyTree

from sesmax_core import Model
from sesmax_core.component import Observable
from sesmax_core.fields import values
from sesmax_ocean._src.qg.baroclinic import BaroclinicQG
from sesmax_ocean._src.qg.barotropic import BarotropicQG
from sesmax_ocean._src.qg.mixed_layer import MixedLayerQG
from sesmax_ocean._src.qg.periodic import PeriodicBaroclinicQG
from sesmax_ocean._src.qg.reparameterized import ReparameterizedQG
from sesmax_ocean._src.qg.sea_level import SeaLevelQG
from sesmax_ocean._src.spherical.qg import SphericalQG
from sesmax_ocean._src.spherical.swm import SphericalSWM
from sesmax_ocean._src.swm._shared import above_seabed
from sesmax_ocean._src.swm.multilayer import MultilayerShallowWater2D
from sesmax_ocean._src.swm.nonlinear_2d import NonlinearShallowWater2D


__all__ = ["ocean_observables"]

_DIMS = ("y", "x")
#: A reading of a state: one surface field on the grid.
Read = Callable[[PyTree], Float[Array, "y x"]]
_SHALLOW_WATER = (
    NonlinearShallowWater2D,
    MultilayerShallowWater2D,
    ReparameterizedQG,
    SphericalSWM,
)


def _located(read: Read, loc: str) -> Callable[[PyTree], CField]:
    """``read``, with its result placed on the point ``loc``."""

    def located(state: PyTree) -> CField:
        return CField(read(state), dims=_DIMS, loc=loc)

    return located


def _quasi_geostrophic(model: Model) -> dict[str, Callable[[PyTree], CField]]:
    """η = f ψ₁ / g at T, and u = −∂ᵧψ₁, v = ∂ₓψ₁ where they are computed."""
    # A prior on a leaf (sesmax_param.with_prior) wraps it, so the constants are
    # read from the unwrapped model.
    unwrapped = paramax.unwrap(model)
    layered = isinstance(model, BaroclinicQG)
    # The barotropic and spherical models are rigid-lid and carry no gravity: the
    # height is the one a free surface at standard gravity would have.
    gravity = unwrapped.strat.g_prime[0] if layered else STANDARD.standard_gravity
    if isinstance(model, SphericalQG):
        coriolis = unwrapped.f_field
    else:
        coriolis = unwrapped.consts.coriolis_parameter

    def top(field: Float[Array, "*layer y x"]) -> Float[Array, "y x"]:
        return field[0] if layered else field

    if isinstance(model, SphericalQG):

        def streamfunction(state: PyTree) -> Float[Array, "y x"]:
            # ψ from q, by the inversion of the PV
            return unwrapped.invert_pv(values(state.potential_vorticity))

        def ssh(state: PyTree) -> Float[Array, "y x"]:
            # η = f ψ / g
            return coriolis * streamfunction(state) / gravity

        def zonal_velocity(state: PyTree) -> Float[Array, "y x"]:
            # u = −∂ᵧψ at U
            velocities = unwrapped.velocities(streamfunction(state))
            return velocities[0]

        def meridional_velocity(state: PyTree) -> Float[Array, "y x"]:
            # v = ∂ₓψ at V
            velocities = unwrapped.velocities(streamfunction(state))
            return velocities[1]

        return {
            "ssh": _located(ssh, "T"),
            "u": _located(zonal_velocity, "U"),
            "v": _located(meridional_velocity, "V"),
        }

    def ssh(state: PyTree) -> Float[Array, "y x"]:
        # ψ from q, by the inversion of the PV
        streamfunction = unwrapped._invert_pv(values(state.potential_vorticity))
        # η = f ψ₁ / g
        return coriolis * top(streamfunction) / gravity

    def zonal_velocity(state: PyTree) -> Float[Array, "y x"]:
        # u₁ = −∂ᵧψ₁
        return top(unwrapped.diagnose(state).zonal_velocity)

    def meridional_velocity(state: PyTree) -> Float[Array, "y x"]:
        # v₁ = ∂ₓψ₁
        return top(unwrapped.diagnose(state).meridional_velocity)

    # diagnose takes u = -∂ᵧψ with a y-difference from T to V, and v = ∂ₓψ with an
    # x-difference from T to U, so those are their points.
    return {
        "ssh": _located(ssh, "T"),
        "u": _located(zonal_velocity, "V"),
        "v": _located(meridional_velocity, "U"),
    }


def _shallow_water(model: Model) -> dict[str, Callable[[PyTree], CField]]:
    """η = b + Σₖ hₖ − Σₖ Hₖ at T, and the top layer's u at U and v at V."""
    layered = isinstance(model, MultilayerShallowWater2D | ReparameterizedQG)
    # A prior on a leaf wraps it, so the rest depth is read unwrapped.
    unwrapped = paramax.unwrap(model)
    swm = unwrapped.swm if isinstance(model, ReparameterizedQG) else unwrapped
    # Σₖ Hₖ
    rest_depth = einx.sum("[layer]", swm.strat.H) if layered else swm.consts.mean_depth

    def ssh(state: PyTree) -> Float[Array, "y x"]:
        thickness = values(state.thickness)
        # Σₖ hₖ
        depth = einx.sum("[layer] y x", thickness) if layered else thickness
        # η = b + Σₖ hₖ − Σₖ Hₖ
        return above_seabed(depth, swm.seabed) - rest_depth

    def top(name: str) -> Read:
        def read(state: PyTree) -> Float[Array, "y x"]:
            field = values(getattr(state, name))
            return field[0] if layered else field

        return read

    return {
        "ssh": _located(ssh, "T"),
        "u": _located(top("zonal_velocity"), "U"),
        "v": _located(top("meridional_velocity"), "V"),
    }


def _sea_level(model: SeaLevelQG) -> dict[str, Callable[[PyTree], CField]]:
    """η and T at T, the state, and u = −(g/f) ∂ᵧη at V and v = (g/f) ∂ₓη at U."""
    box = paramax.unwrap(model.box)
    # f₀ / f at T, one without maps
    factor = 1.0 if model.maps is None else model.maps.speed_factor

    def velocity(
        state: PyTree,
    ) -> tuple[Float[Array, "y x"], Float[Array, "y x"]]:
        # ψ = g η / f₀
        streamfunction = ssh_to_streamfn(
            values(state.sea_level),
            box.consts.coriolis_parameter,
            box.strat.g_prime[0],
        )
        # water crosses the edges, so the slopes along them count too, unlike in
        # `geostrophic_velocity`, whose box has walls. A face next to land is dry
        rise = (streamfunction[1:] - streamfunction[:-1]) / box.grid.spacing("y")
        climb = (streamfunction[:, 1:] - streamfunction[:, :-1]) / box.grid.spacing("x")
        # the last faces lie beyond the ghost nodes, and take the value before them
        zonal = -jnp.pad(rise, ((0, 1), (0, 0)), "edge")
        meridional = jnp.pad(climb, ((0, 0), (0, 1)), "edge")
        # f is that of the row of nodes south of a V point, half a cell away
        return factor * zonal, factor * meridional

    reads = {
        "ssh": _located(lambda state: values(state.sea_level), "T"),
        "u": _located(lambda state: velocity(state)[0], "V"),
        "v": _located(lambda state: velocity(state)[1], "U"),
    }
    if model.temperature_background is not None:
        reads["sst"] = _located(lambda state: values(state.temperature), "T")
    return reads


def _periodic(model: PeriodicBaroclinicQG) -> dict[str, Observable]:
    """η = f₀ ψ₁ / g, u and v at the nodes, with the first row and column once more.

    So a point between the last node and the end of the box, where it starts again, has
    a value on each side.
    """
    unwrapped = paramax.unwrap(model)
    box = unwrapped.grid

    def wrapped(name: str, factor: Float[Array, ""] | float) -> Read:
        def read(state: PyTree) -> Float[Array, "y x"]:
            top = getattr(unwrapped.diagnose(state), name)[0]
            return factor * jnp.pad(top, ((0, 1), (0, 1)), "wrap")

        return read

    # the T-points of a C-grid with its ghost ring: the nodes 0 … N, from x = 0 to L
    nodes = CartesianCGrid2D.from_interior(
        box.Nx - 1, box.Ny - 1, box.Lx - box.dx, box.Ly - box.dy
    )
    # η = f₀ ψ₁ / g
    height = unwrapped.consts.coriolis_parameter / unwrapped.strat.g_prime[0]
    reads = {
        "ssh": wrapped("streamfunction", height),
        "u": wrapped("zonal_velocity", 1.0),
        "v": wrapped("meridional_velocity", 1.0),
    }
    return {
        name: Observable(read=_located(read, "T"), grid=nodes)
        for name, read in reads.items()
    }


def ocean_observables(model: Model | SeaLevelQG) -> dict[str, Observable]:
    """What an ocean model shows: sea-surface height and surface velocity.

    Each is an ``Observable``: a reading of the state as a located field, with
    the model's grid and mask, so an experiment can read it along a track.

    - ``"ssh"``, the sea-surface height η at T: η = f ψ₁ / g after the inversion
      in quasi-geostrophy, η = b + Σₖ hₖ − Σₖ Hₖ in shallow water, over
      a seabed of height b.
    - ``"u"``, the eastward surface velocity: u₁ = −∂ᵧψ₁, or u₁ at U.
    - ``"v"``, the northward surface velocity: v₁ = ∂ₓψ₁, or v₁ at V.

    The subscript 1 is the top layer. The height is the anomaly about the
    model's rest, as the design recommends for SO-6: an altimeter product's
    mean dynamic topography enters as a covariate, outside the model. In the
    layered QG model ``g`` is the surface's ``strat.g_prime[0]``; the
    barotropic and spherical QG models are rigid-lid and carry no gravity, so
    their height is the one a free surface would have at standard gravity
    (geophysix's ``STANDARD.standard_gravity``). On the sphere f is the field
    f = 2Ω sin φ, with Ω the rotation rate and φ the latitude. The Cartesian QG
    velocities sit where ``diagnose`` puts them: u from a y-difference of ψ at V,
    v from an x-difference at U; the spherical ones at U and V. `SeaLevelQG` has the
    height as its state, and its velocities are the slopes of it, placed as in the
    other Cartesian QG models. With a temperature it shows ``"sst"`` too, the anomaly T
    (K) at T, and `MixedLayerQG` shows the temperature of its slab.
    `PeriodicBaroclinicQG` shows its departure from the background current, all three at
    its nodes, up to the far edges where the box starts again.

    Args:
        model: The model. One that is not the ocean's, or runs on a mesh, shows
            nothing.

    Returns:
        ``{"ssh": ..., "u": ..., "v": ...}`` or an empty dict.

    Examples:
        >>> import jax.numpy as jnp
        >>> from sesmax_ocean.observables import ocean_observables
        >>> from sesmax_ocean.swm import NonlinearShallowWater2D, NonlinearSW2DState
        >>> model = NonlinearShallowWater2D.create(nx=4, ny=4, mean_depth=100.0)
        >>> rest = jnp.zeros((6, 6))
        >>> state = NonlinearSW2DState(
        ...     thickness=rest + 101.0,
        ...     zonal_velocity=rest,
        ...     meridional_velocity=rest,
        ... )
        >>> ssh = ocean_observables(model)["ssh"].read(state)
        >>> ssh.loc, float(ssh.data.max())
        ('T', 1.0)

        A quasi-geostrophic model shows the velocities where it computes them:

        >>> from sesmax_ocean.qg import BarotropicQG
        >>> observables = ocean_observables(BarotropicQG.create(nx=4, ny=4))
        >>> {
        ...     name: observable.grid.shape
        ...     for name, observable in observables.items()
        ... }
        {'ssh': (6, 6), 'u': (6, 6), 'v': (6, 6)}

        A model of another component shows nothing:

        >>> from sesmax_testing import LinearShallowWater2D
        >>> ocean_observables(LinearShallowWater2D.create(nx=4, ny=4))
        {}
    """
    if isinstance(model, PeriodicBaroclinicQG):
        return _periodic(model)
    if isinstance(model, BarotropicQG | BaroclinicQG | SphericalQG):
        reads = _quasi_geostrophic(model)
    elif isinstance(model, _SHALLOW_WATER):
        reads = _shallow_water(model)
    elif isinstance(model, SeaLevelQG):
        reads = _sea_level(model)
    else:
        return {}
    grid_owner = model.swm if isinstance(model, ReparameterizedQG) else model
    observables = {
        name: Observable(read=read, grid=grid_owner.grid, mask=grid_owner.mask)
        for name, read in reads.items()
    }
    if isinstance(model, MixedLayerQG):
        # only the nodes of water have a temperature: a coast must not be read as 0 K
        observables["sst"] = Observable(
            read=_located(lambda state: values(state.temperature), "T"),
            grid=model.grid,
            mask=model._nodes,
        )
    return observables
