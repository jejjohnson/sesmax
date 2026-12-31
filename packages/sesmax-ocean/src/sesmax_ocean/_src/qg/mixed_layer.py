"""Layered QG under a mixed layer, driven by the wind and the air of a reanalysis.

The wind acts on the water through a bulk formula, so the stress can feel the current
under it and the temperature of the surface. That temperature is the one of a slab of
water, which the currents, the Ekman drift and the air change (Hogg et al., 2009).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import fields
from typing import ClassVar

import equinox as eqx
import jax.numpy as jnp
import numpy as np
import paramax
from geophysix.seawater import LINEAR_EOS
from gridax import (
    BC,
    CField,
    Mask2D,
    advect,
    diffuse,
    divergence,
)
from gridax.schemes import Upwind
from gridax.stencils import (
    avg_x_fwd_2d,
    avg_xbwd_yfwd_2d,
    avg_xfwd_ybwd_2d,
    avg_y_fwd_2d,
)
from jaxtyping import Array, Float, PyTree

from sesmax_core import Term, TermFn, as_parameter
from sesmax_core.fields import each, placed, values
from sesmax_core.forcing import ForcingProtocol
from sesmax_ocean._src.errors import ConfigurationError
from sesmax_ocean._src.qg.baroclinic import BaroclinicQG, BaroclinicQGState
from sesmax_ocean._src.qg.geostrophic import geostrophic_velocity, velocity_around_nodes
from sesmax_param.forcing import bulk_wind_stress


__all__ = ["MixedLayerQG", "MixedLayerQGState"]


# an average of gridax, from an array with a ring to the points inside it
Stencil = Callable[[Float[Array, "..."]], Float[Array, "..."]]


class MixedLayerQGState(BaroclinicQGState):
    """The state of `MixedLayerQG`: the PV, and the temperature of the mixed layer.

    Attributes:
        potential_vorticity: The PV anomaly qₖ of each layer, as in `BaroclinicQGState`.
        temperature: T (K or °C, as the air's) at the nodes of ψ, zero on land and on
            the coasts.

    Examples:
        One temperature on top of all the layers:

        >>> import jax.numpy as jnp
        >>> from sesmax_ocean.qg import MixedLayerQGState
        >>> state = MixedLayerQGState(jnp.zeros((3, 4, 4)), jnp.full((4, 4), 290.0))
        >>> state.potential_vorticity.shape, state.temperature.shape
        ((3, 4, 4), (4, 4))
    """

    scale_kinds: ClassVar[dict[str, str]] = {
        **BaroclinicQGState.scale_kinds,
        "temperature": "tracer",
    }

    temperature: Float[Array, "y x"] | CField


class MixedLayerQG(BaroclinicQG):
    """`BaroclinicQG` under a slab of water that exchanges heat and momentum with air.

    With U the wind at 10 m, u the geostrophic current of the top layer and T the
    temperature of the slab, the stress on the water is

        τ = ρₐ C (1 + s (T − Tₐ)) ‖U − r u‖ (U − r u),

    and its curl over ρ₀ H₁ takes the place of the wind of the `BaroclinicQG`. With
    r = 1 the wind takes energy from the eddies, as it does in the ocean; with r = 0 it
    does not see them. The factor 1 + s (T − Tₐ) stays above 0.1. The slab follows

        ∂ₜT = −(u + u_E) · ∇T + [Q + λ (Tₐ − T)] / (ρ₀ c h) + K ∇²T,

    where u_E = τ × ẑ / (ρ₀ f h) is the Ekman drift, with f the one of the place,
    f₀ + βy. Nothing crosses a coast.

    For the heat flux Q_r of a reanalysis whose surface was at T_r, give
    Q = Q_r − λ (Tₐ − T_r). The slab then gets Q_r − λ (T − T_r), the flux of the
    reanalysis corrected for its own temperature (Barnier et al., 1995). That draws T
    towards T_r over ρ₀ c h / λ, some two months for 50 m, so T holds a part of the
    observations.

    T changes the flow through s alone. The density of the layers does not feel it, and
    no water passes from the slab to the layers below: the depth h is constant, and the
    water that wells up into the slab has its temperature.

    Attributes:
        wind_velocity: U(t) (m/s) at the nodes, of shape (2, y, x), east then north.
        air_temperature: Tₐ(t) at the nodes.
        heat_flux: Q(t) (W/m²) at the nodes, into the water, or ``None`` for none.
        drag_coefficient: C, a leaf.
        current_feedback: r, a leaf.
        temperature_feedback: s (1/K), a leaf.
        heat_exchange: λ (W/m²/K), a leaf.
        mixed_layer_depth: h (m), a leaf.
        temperature_diffusivity: K (m²/s), a leaf.
        air_density: ρₐ (kg/m³).
        water_density: ρ₀ (kg/m³).
        heat_capacity: c (J/kg/K) of the water.

    Examples:
        A steady wind to the east over water that is warmer than the air:

        >>> import jax.numpy as jnp
        >>> from sesmax_core.forcing import ConstantForcing
        >>> from sesmax_ocean.qg import BaroclinicQG, MixedLayerQG
        >>> box = BaroclinicQG.create(nx=8, ny=8)
        >>> wind = jnp.zeros((2, 10, 10)).at[0].set(10.0)
        >>> model = MixedLayerQG.around(
        ...     box,
        ...     ConstantForcing(wind),
        ...     ConstantForcing(jnp.full((10, 10), 280.0)),
        ... )
        >>> state = model.at_rest(290.0)
        >>> warming = model.vector_field(0.0, state).temperature[4, 4]
        >>> round(float(warming) * 86400, 3)  # K a day
        -0.148

    References:
        Barnier, B., Siefridt, L. and Marchesiello, P. (1995), Thermal forcing for a
        global ocean circulation model using a three-year climatology of ECMWF analyses,
        Journal of Marine Systems 6, 363-380.

        Hogg, A. McC., Dewar, W. K., Berloff, P., Kravtsov, S. and Hutchinson, D. K.
        (2009), The effects of mesoscale ocean-atmosphere coupling on the large-scale
        ocean circulation, Journal of Climate 22, 4066-4082.
    """

    wind_velocity: ForcingProtocol = eqx.field(kw_only=True)
    air_temperature: ForcingProtocol = eqx.field(kw_only=True)
    heat_flux: ForcingProtocol | None = eqx.field(default=None, kw_only=True)
    drag_coefficient: Float[Array, ""] = eqx.field(
        converter=as_parameter, default=1.3e-3, kw_only=True
    )
    current_feedback: Float[Array, ""] = eqx.field(
        converter=as_parameter, default=1.0, kw_only=True
    )
    temperature_feedback: Float[Array, ""] = eqx.field(
        converter=as_parameter, default=0.0, kw_only=True
    )
    heat_exchange: Float[Array, ""] = eqx.field(
        converter=as_parameter, default=35.0, kw_only=True
    )
    mixed_layer_depth: Float[Array, ""] = eqx.field(
        converter=as_parameter, default=50.0, kw_only=True
    )
    temperature_diffusivity: Float[Array, ""] = eqx.field(
        converter=as_parameter, default=0.0, kw_only=True
    )
    air_density: float = eqx.field(static=True, default=1.2, kw_only=True)
    water_density: float = eqx.field(
        static=True, default=LINEAR_EOS.reference_density, kw_only=True
    )
    heat_capacity: float = eqx.field(static=True, default=3990.0, kw_only=True)
    #: The nodes of water, as the wet cells of a grid.
    _nodes: Mask2D = eqx.field(kw_only=True, repr=False)

    @classmethod
    def around(
        cls,
        model: BaroclinicQG,
        wind_velocity: ForcingProtocol,
        air_temperature: ForcingProtocol,
        heat_flux: ForcingProtocol | None = None,
        **settings: float | Float[Array, ""],
    ) -> MixedLayerQG:
        """``model`` under a mixed layer, which takes the place of its wind.

        Args:
            model: A model in a closed box, with its coast and friction, and maps of f
                and c or none.
            wind_velocity: U(t) (m/s) at the nodes, of shape (2, y, x), such as an
                `InterpolatedForcing` of a reanalysis.
            air_temperature: Tₐ(t) at the nodes. It, the flux and T may be NaN on land
                and on the coasts, and not on the water.
            heat_flux: Q(t) (W/m²) at the nodes, without the exchange λ (Tₐ − T).
            **settings: Any other attribute of the class, such as
                ``mixed_layer_depth``.

        Raises:
            ConfigurationError: If ``model`` is of another class, or f₀ + βy is zero
                somewhere, where there is no Ekman drift.
        """
        if type(model) is not BaroclinicQG:
            raise ConfigurationError(
                f"MixedLayerQG is for a BaroclinicQG, not a {type(model).__name__}"
            )
        plain = paramax.unwrap(model)
        reference = float(plain.consts.coriolis_parameter)
        if not (reference * np.asarray(_coriolis(plain)) > 0.0).all():
            raise ConfigurationError("a mixed layer needs an f of one sign in the box")
        return cls(
            **{item.name: getattr(model, item.name) for item in fields(model)},
            wind_velocity=wind_velocity,
            air_temperature=air_temperature,
            heat_flux=heat_flux,
            **settings,
            _nodes=Mask2D.from_mask(np.asarray(model.waters.free)),
        )

    def state_of(
        self,
        potential_vorticity: Float[Array, "layer y x"] | CField,
        temperature: float | Float[Array, "y x"],
    ) -> MixedLayerQGState:
        """The state of a PV, such as that of a run without a mixed layer, and a T.

        Args:
            potential_vorticity: The PV anomaly of each layer.
            temperature: T, one number or a field.
        """
        slab = jnp.broadcast_to(temperature, self.grid.shape).astype(
            values(potential_vorticity).dtype
        )
        return self.apply_boundary_conditions(
            MixedLayerQGState(potential_vorticity=potential_vorticity, temperature=slab)
        )

    def at_rest(self, temperature: float | Float[Array, "y x"]) -> MixedLayerQGState:
        """No flow, under a slab of this temperature."""
        rest = jnp.zeros((self.consts.num_layers, *self.grid.shape))
        return self.state_of(rest, temperature)

    def apply_boundary_conditions(self, state: PyTree) -> MixedLayerQGState:
        """The conditions of `BaroclinicQG` on q, and T = 0 on land and the coasts."""
        flow = super().apply_boundary_conditions(state)
        slab = values(state.temperature)
        return MixedLayerQGState(
            potential_vorticity=flow.potential_vorticity,
            temperature=placed(self._on_water(slab), state.temperature, "T"),
        )

    def dynamics(
        self, t: float, state: PyTree, args: PyTree | None = None
    ) -> MixedLayerQGState:
        """The advection of the total PV, which leaves the slab as it is."""
        flow = super().dynamics(t, state, args)
        return MixedLayerQGState(
            potential_vorticity=flow.potential_vorticity,
            temperature=each(jnp.zeros_like, state.temperature),
        )

    @property
    def wind(self) -> Term:
        """The curl of the stress on the top layer, and the whole tendency of T."""
        return TermFn(self.surface)

    def surface(
        self, t: float, state: PyTree, args: PyTree | None = None
    ) -> MixedLayerQGState:
        """The tendency of the top layer by the stress, and that of the slab."""
        q, slab = values(state.potential_vorticity), values(state.temperature)
        top = self._top(q)
        stress = self._stress(t, top, slab)
        # ẑ · ∇ × τ / (ρ₀ H₁), a divergence at the nodes: ∂ₓτʸ − ∂ᵧτˣ
        curl = divergence(stress[1], -stress[0], self.grid) / (
            self.water_density * self.strat.H[0]
        )
        curl = curl / self._speed_factor()
        driven = jnp.zeros_like(q).at[0].set((curl * self.waters.free).astype(q.dtype))
        warmed = self._carried_heat(top, slab, stress) + self._heat(t, slab)
        return MixedLayerQGState(
            potential_vorticity=placed(driven, state.potential_vorticity, "T"),
            temperature=placed(
                self._on_water(warmed).astype(slab.dtype), state.temperature, "T"
            ),
        )

    def wind_stress(
        self, t: float, state: PyTree
    ) -> tuple[Float[Array, "y x"], Float[Array, "y x"]]:
        """τˣ at V and τʸ at U (N/m²), on the faces between the nodes."""
        self = paramax.unwrap(self)
        top = self._top(values(state.potential_vorticity))
        return self._stress(t, top, values(state.temperature))

    def _top(self, q: Float[Array, "layer y x"]) -> Float[Array, "y x"]:
        """ψ of the top layer less its value on the shore, so zero on the coasts."""
        streamfunction = self._streamfunction(q)
        return (streamfunction - self.waters.on_the_shore(streamfunction))[0]

    def _on_water(self, field: Float[Array, "y x"]) -> Float[Array, "y x"]:
        """The field, and zero off the water, where a reanalysis may have NaN."""
        return jnp.where(self.waters.free, field, 0.0)

    def _speed_factor(self) -> Float[Array, "y x"] | float:
        """f₀ / f with maps, what makes a current of the slope of ψ, or one."""
        return 1.0 if self._fixed_maps is None else self._fixed_maps.speed_factor

    def _stress(
        self, t: float, top: Float[Array, "y x"], slab: Float[Array, "y x"]
    ) -> tuple[Float[Array, "y x"], Float[Array, "y x"]]:
        """τˣ at V and τʸ at U, where the current along each is a slope of ψ."""
        factor = self.current_feedback * self._speed_factor()
        # u at V, v at U
        zonal, meridional = geostrophic_velocity(top, self.ops)
        zonal, meridional = factor * zonal, factor * meridional
        wind = self.wind_velocity(t, self.grid)
        water = self.waters.free.astype(slab.dtype)
        # s (T − Tₐ), on water
        air = self._on_water(self.air_temperature(t, self.grid))
        warmer = self.temperature_feedback * (self._on_water(slab) - air)

        def coefficient(to_face: Stencil) -> Float[Array, "y x"]:
            """C (1 + s (T − Tₐ)), of the nodes of water beside the face."""
            wet = _mean(water, to_face)
            change = _mean(warmer, to_face) / jnp.where(wet > 0.0, wet, 1.0)
            return self.drag_coefficient * jnp.maximum(1.0 + change, 0.1)

        def stress(
            east: Float[Array, "y x"], north: Float[Array, "y x"], to_face: Stencil
        ) -> tuple[Float[Array, "y x"], Float[Array, "y x"]]:
            u, v = _mean(wind, to_face)
            return bulk_wind_stress(
                u - east, v - north, coefficient(to_face), air_density=self.air_density
            )

        # v from U to V, and u from V to U
        across = _mean(meridional, avg_xbwd_yfwd_2d)
        along = _mean(zonal, avg_xfwd_ybwd_2d)
        return (
            stress(zonal, across, avg_y_fwd_2d)[0],
            stress(along, meridional, avg_x_fwd_2d)[1],
        )

    def _carried_heat(
        self,
        top: Float[Array, "y x"],
        slab: Float[Array, "y x"],
        stress: tuple[Float[Array, "y x"], Float[Array, "y x"]],
    ) -> Float[Array, "y x"]:
        """−(u + u_E) · ∇T + K ∇²T, with no flux through a coast."""
        east, north = velocity_around_nodes(top, self.grid, self._nodes)
        # u_E = (τʸ, −τˣ) / (ρ₀ f h)
        drift = 1.0 / (self.water_density * _coriolis(self) * self.mixed_layer_depth)
        factor = self._speed_factor()
        zonal = (factor * east + drift * stress[1]) * self._nodes.wet(at="U")
        meridional = (factor * north - drift * stress[0]) * self._nodes.wet(at="V")
        # −∇·(u T) + T ∇·u: what wells up has the temperature of the slab
        carried = advect(
            slab,
            zonal,
            meridional,
            self.grid,
            scheme=Upwind(3) if self.scheme is None else self.scheme,
            mask=self._nodes,
            bc=BC.no_flux("x", "y"),
        ) + slab * divergence(zonal, meridional, self.grid)
        return carried + diffuse(
            slab, self.grid, kappa=self.temperature_diffusivity, mask=self._nodes
        )

    def _heat(self, t: float, slab: Float[Array, "y x"]) -> Float[Array, "y x"]:
        """[Q + λ (Tₐ − T)] / (ρ₀ c h)."""
        air = self._on_water(self.air_temperature(t, self.grid))
        flux = self.heat_exchange * (air - self._on_water(slab))
        if self.heat_flux is not None:
            flux = flux + self._on_water(self.heat_flux(t, self.grid))
        return flux / (self.water_density * self.heat_capacity * self.mixed_layer_depth)


def _coriolis(model: BaroclinicQG) -> Float[Array, "y x"]:
    """f of each place: f₀ + βy, or what the maps say."""
    if model._fixed_maps is not None:
        return model._fixed_maps.coriolis
    return model.consts.coriolis_parameter + model.beta_y


def _mean(
    field: Float[Array, "*component y x"], stencil: Stencil
) -> Float[Array, "*component y x"]:
    """An average of gridax on the faces beside the walls too.

    `gridax.interpolate` leaves zero on the southern and western ones, so the field gets
    a ring of zeros more, which only faces off the water read.
    """
    return stencil(jnp.pad(field, [(0, 0)] * (field.ndim - 2) + [(1, 1), (1, 1)]))
