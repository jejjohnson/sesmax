"""The multilayer 2D shallow-water model (vector-invariant form) and its state.

In each layer k: ∂ₜhₖ = −∇·(hₖ uₖ), ∂ₜuₖ = q̄ₖ (h̄ₖ vₖ)‾ − ∂ₓPₖ and
∂ₜvₖ = −q̄ₖ (h̄ₖ uₖ)‾ − ∂ᵧPₖ, where qₖ = (ζₖ + f)/hₖ is the potential vorticity
and Pₖ = Kₖ + Σᵢ≤ₖ g′ᵢ ηᵢ the Bernoulli potential, with ηᵢ = b + Σⱼ≥ᵢ hⱼ the height
of the interface above layer i over a seabed of height b, plus the wind on the top
layer, the drag on the bottom one and the viscosity in all.
"""

from __future__ import annotations

import dataclasses
import operator
from collections.abc import Sequence
from functools import partial
from typing import Any, ClassVar

import einx
import equinox as eqx
import jax.numpy as jnp
import paramax
from geophysix.rotation import beta_plane
from gridax import (
    CartesianCGrid2D,
    CField,
    GridOps,
    Mask2D,
    area_sum,
    kinetic_energy,
)
from gridax.schemes import Scheme
from jaxtyping import Array, Float, PyTree

from sesmax_core import (
    Diagnostics,
    ModalTransform,
    Params,
    PhysConsts,
    Scales,
    State,
    StratificationProfile,
    Term,
    TermFn,
    as_parameter,
)
from sesmax_core.fields import each, placed, tendency_of, values
from sesmax_core.forcing import ConstantForcing, ForcingTerm, add_vector_to
from sesmax_core.gfd import burger_to_g_prime
from sesmax_core.guards import guard_finite, guard_positive
from sesmax_core.validation import (
    reject_derived_kwargs,
    require_non_negative,
    require_positive,
)
from sesmax_ocean._src.errors import ConfigurationError
from sesmax_ocean._src.swm._shared import (
    BCS,
    UPWIND,
    WALLS,
    WRAPS,
    FreeSlip,
    above_seabed,
    fill_box,
    filled_seabed,
    hold_walls,
    interface_heights,
    thickness_tendency,
    under_the_lowest,
    velocity_laplacian,
    vortex_force,
    wrap,
)
from sesmax_ocean._src.swm.thin_layers import (
    Face,
    ThinLayers,
    cut_layers,
    resting_thickness,
)
from sesmax_ocean._src.terms import BottomDrag, LateralViscosity, SumOfTerms
from sesmax_param import (
    EddyEnergy,
    ResolutionFunction,
    SmoothResolution,
    deformation_wavenumber,
)


#: Each velocity of a state, with its axis and its point.
_COMPONENTS = (("zonal_velocity", "x", "U"), ("meridional_velocity", "y", "V"))


class MultilayerSW2DState(State):
    """State for the multilayer 2D nonlinear shallow water model.

    Attributes:
        thickness: The thickness hₖ of each layer, at T-points.
        zonal_velocity: The velocity uₖ along x of each layer, at U-points.
        meridional_velocity: The velocity vₖ along y of each layer, at V-points.

    Examples:
        One field per layer, with the ghost ring:

        >>> import jax.numpy as jnp
        >>> from sesmax_ocean.swm import MultilayerSW2DState
        >>> zeros = jnp.zeros((3, 6, 6))
        >>> MultilayerSW2DState(
        ...     thickness=zeros + 100.0,
        ...     zonal_velocity=zeros,
        ...     meridional_velocity=zeros,
        ... ).thickness.shape
        (3, 6, 6)
    """

    #: ``StateAffine`` scales a field by its kind, which the name no longer gives.
    scale_kinds: ClassVar[dict[str, str]] = {
        "thickness": "thickness",
        "zonal_velocity": "velocity",
        "meridional_velocity": "velocity",
    }

    thickness: Float[Array, "layer y x"] | CField
    zonal_velocity: Float[Array, "layer y x"] | CField
    meridional_velocity: Float[Array, "layer y x"] | CField


class MultilayerSW2DEddyState(MultilayerSW2DState):
    """The state of a layered model that also carries the energy of its eddies.

    What :meth:`MultilayerShallowWater2D.with_eddies` steps.

    Attributes:
        thickness: The thickness hₖ of each layer, at T-points.
        zonal_velocity: The velocity uₖ along x of each layer, at U-points.
        meridional_velocity: The velocity vₖ along y of each layer, at V-points.
        eddy_energy: The kinetic energy e of the eddies that the grid does not
            resolve, per unit mass of the column (m²/s²), at T-points.

    Examples:
        One energy for the whole column:

        >>> from sesmax_ocean.swm import MultilayerShallowWater2D
        >>> model = MultilayerShallowWater2D.create(nx=8, ny=8).with_eddies()
        >>> state = model.at_rest()
        >>> state.thickness.shape, state.eddy_energy.shape
        ((3, 10, 10), (10, 10))
    """

    scale_kinds: ClassVar[dict[str, str]] = {
        **MultilayerSW2DState.scale_kinds,
        "eddy_energy": "energy",
    }

    eddy_energy: Float[Array, "y x"] | CField


class MultilayerSW2DParams(Params):
    """Differentiable parameters for the multilayer 2D shallow water model.

    Attributes:
        lateral_viscosity: The harmonic viscosity ν (m²/s).
        bottom_drag: The linear bottom drag κ (1/s).
        wind_amplitude: The amplitude τ₀ of the wind stress (m²/s²).

    Examples:
        ``create`` builds them as leaves that ``jax.grad`` reaches:

        >>> import jax.numpy as jnp
        >>> from sesmax_ocean.swm import MultilayerShallowWater2D
        >>> model = MultilayerShallowWater2D.create(nx=4, ny=4, bottom_drag=1e-7)
        >>> bool(jnp.isclose(model.params.bottom_drag, 1e-7))
        True
    """

    lateral_viscosity: Float[Array, ""]
    bottom_drag: Float[Array, ""]
    wind_amplitude: Float[Array, ""]


class MultilayerSW2DPhysConsts(PhysConsts):
    """Physical constants for the multilayer 2D shallow water model.

    Attributes:
        gravity: The gravitational acceleration g (m/s²).
        coriolis_parameter: The reference Coriolis parameter f₀ (1/s).
        coriolis_gradient: β = ∂ᵧf, the meridional gradient of f on the β-plane
            (1/(m s)).
        num_layers: The number of layers K.

    Examples:
        >>> from sesmax_ocean.swm import MultilayerSW2DPhysConsts
        >>> consts = MultilayerSW2DPhysConsts(num_layers=3)
        >>> consts.num_layers, consts.coriolis_parameter.shape
        (3, ())
    """

    gravity: Float[Array, ""] = eqx.field(converter=jnp.asarray, default=9.81)
    coriolis_parameter: Float[Array, ""] = eqx.field(
        converter=jnp.asarray, default=1e-4
    )
    coriolis_gradient: Float[Array, ""] = eqx.field(converter=jnp.asarray, default=0.0)
    num_layers: int = eqx.field(static=True, default=2)


class MultilayerSW2DDiagnostics(Diagnostics):
    """Diagnostics for the multilayer 2D shallow water model.

    Attributes:
        energy: ∫ (hₖ Kₖ + ½ g′ₖ (ηₖ² − b²)) dA, the kinetic energy of each layer and
            the potential energy of the interface above it, at the height
            ηₖ = b + Σⱼ≥ₖ hⱼ.
        total_energy: The energy, summed over the layers.
        enstrophy: ∫ ½ qₖ² hₖ dA, the potential enstrophy of each layer.
        total_enstrophy: The potential enstrophy, summed over the layers.
        mass: Mₖ = ∫ hₖ dA, the volume of each layer, which the flux-form mass
            equation conserves to round-off in a closed or periodic basin.
        cubic_casimir: ∫ qₖ³ hₖ dA, a higher-moment material invariant of each
            layer, more sensitive than the enstrophy.
        potential_vorticity: qₖ = (ζₖ + f)/hₖ of each layer, at X-points.
        relative_vorticity: ζₖ = ∂ₓvₖ − ∂ᵧuₖ of each layer, at X-points.
        kinetic_energy_field: Kₖ = ½ (uₖ² + vₖ²) of each layer, at T-points.

    Examples:
        Layers at rest have no relative vorticity:

        >>> import einx
        >>> import jax.numpy as jnp
        >>> from sesmax_ocean.swm import (
        ...     MultilayerShallowWater2D,
        ...     MultilayerSW2DState,
        ... )
        >>> model = MultilayerShallowWater2D.create(nx=8, ny=8)
        >>> depths = jnp.array([400.0, 1100.0, 2600.0])
        >>> h = einx.id("layer -> layer y x", depths, y=10, x=10)
        >>> rest = MultilayerSW2DState(
        ...     thickness=h,
        ...     zonal_velocity=jnp.zeros_like(h),
        ...     meridional_velocity=jnp.zeros_like(h),
        ... )
        >>> diagnostics = model.diagnose(rest)
        >>> (
        ...     float(jnp.abs(diagnostics.relative_vorticity).max()),
        ...     diagnostics.mass.shape,
        ... )
        (0.0, (3,))
    """

    energy: Float[Array, " layer"]
    total_energy: Float[Array, ""]
    enstrophy: Float[Array, " layer"]
    total_enstrophy: Float[Array, ""]
    mass: Float[Array, " layer"]
    cubic_casimir: Float[Array, " layer"]
    potential_vorticity: Float[Array, "layer y x"]
    relative_vorticity: Float[Array, "layer y x"]
    kinetic_energy_field: Float[Array, "layer y x"]

    def invariants(self) -> dict[str, Float[Array, ""]]:
        """The mass (tight), the total energy, the potential enstrophy, the Casimir.

        The mass is conserved to round-off (flux-form continuity); the energy,
        the enstrophy and the Casimir drift under the implicit dissipation of the
        upwind PV advection, and are signals of drift, not zero targets.
        """
        # Σₖ Mₖ
        mass = einx.sum("[layer]", self.mass)
        # Σₖ ∫ qₖ³ hₖ dA
        casimir = einx.sum("[layer]", self.cubic_casimir)
        return {
            "mass": mass,
            "total_energy": self.total_energy,
            "potential_enstrophy": self.total_enstrophy,
            "cubic_casimir": casimir,
        }


class MultilayerShallowWater2D(SumOfTerms):
    """Multilayer 2D nonlinear shallow water model in vector-invariant form.

    In each layer k,
    ∂ₜhₖ = −∇·(hₖ uₖ),
    ∂ₜuₖ = q̄ₖ (h̄ₖ vₖ)‾ − ∂ₓPₖ + forcing,
    ∂ₜvₖ = −q̄ₖ (h̄ₖ uₖ)‾ − ∂ᵧPₖ + forcing,
    where qₖ = (ζₖ + f)/hₖ is the potential vorticity and Pₖ = Kₖ + pₖ the
    Bernoulli potential, which couples the layers through the hydrostatic
    pressure pₖ = Σᵢ≤ₖ g′ᵢ ηᵢ, with ηᵢ = b + Σⱼ≥ᵢ hⱼ the height of the interface
    above layer i, over a seabed of height b (zero unless given). The wind acts
    on the top layer only, the bottom drag on the bottom one only.

    Attributes:
        params: Differentiable parameters.
        consts: Physical constants, array leaves that ``jax.grad`` reaches.
        grid: 2D Arakawa C-grid.
        ops: gridax's operations on the grid and the mask.
        mask: Optional Arakawa C-grid mask (``None`` = all-ocean).
        strat: Stratification profile (layer depths and reduced gravities).
        modal: Precomputed modal transform.
        y_offset: ``y - y0`` at the T-points, from the middle of the domain.
        free_slip: The potential vorticity on the walls and coasts.
        wind_stress_x: Precomputed x-wind stress pattern (normalised).
        wind_stress_y: Precomputed y-wind stress pattern (normalised).
        seabed: The height b of the seabed above the reference depth (m), at
            T-points with its ghosts filled, positive up (``None`` = flat).
        thin_layers: What a layer does where it has no room (``None`` = a layer
            cannot thin out).
        eddies: The energy budget of the unresolved eddies, from
            :meth:`with_eddies` (``None`` = no eddy closure).
        bc_type: Boundary condition type.
        scheme: Scheme of the face values in the mass equation.

    Examples:
        Layers at rest in a doubly periodic box stay at rest:

        >>> import einx
        >>> import jax.numpy as jnp
        >>> from sesmax_ocean.swm import (
        ...     MultilayerShallowWater2D,
        ...     MultilayerSW2DState,
        ... )
        >>> model = MultilayerShallowWater2D.create(nx=8, ny=8)
        >>> depths = jnp.array([400.0, 1100.0, 2600.0])
        >>> h = einx.id("layer -> layer y x", depths, y=10, x=10)
        >>> rest = MultilayerSW2DState(
        ...     thickness=h,
        ...     zonal_velocity=jnp.zeros_like(h),
        ...     meridional_velocity=jnp.zeros_like(h),
        ... )
        >>> tendency = model.vector_field(
        ...     0.0, model.apply_boundary_conditions(rest)
        ... )
        >>> (
        ...     float(jnp.abs(tendency.zonal_velocity).max()),
        ...     float(jnp.abs(tendency.thickness).max()),
        ... )
        (0.0, 0.0)

        The wind reaches only the top layer:

        >>> basin = MultilayerShallowWater2D.create(
        ...     nx=8, ny=8, bc="wall", wind_amplitude=1e-4
        ... )
        >>> spun = basin.vector_field(0.0, basin.apply_boundary_conditions(rest))
        >>> (
        ...     bool(jnp.abs(spun.zonal_velocity[0]).max() > 0.0),
        ...     float(jnp.abs(spun.zonal_velocity[1:]).max()),
        ... )
        (True, 0.0)
    """

    params: MultilayerSW2DParams
    consts: MultilayerSW2DPhysConsts
    grid: CartesianCGrid2D
    ops: GridOps
    mask: Mask2D | None
    strat: StratificationProfile
    modal: ModalTransform
    y_offset: Float[Array, "y x"]
    free_slip: FreeSlip
    wind_stress_x: Float[Array, "y x"]
    wind_stress_y: Float[Array, "y x"]
    seabed: Float[Array, "y x"] | None = None
    thin_layers: ThinLayers | None = None
    eddies: EddyEnergy | None = None
    bc_type: str = eqx.field(static=True, default="periodic")
    scheme: Scheme = eqx.field(static=True, default=UPWIND)

    @property
    def f_field(self) -> Float[Array, "y x"]:
        """The Coriolis parameter f = f₀ + β (y − y₀) at T-points, from ``consts``."""
        return beta_plane(
            self.y_offset,
            f0=self.consts.coriolis_parameter,
            beta=self.consts.coriolis_gradient,
            y0=0.0,
        )

    @property
    def f_field_ml(self) -> Float[Array, "layer y x"]:
        """The Coriolis parameter f, the same in every layer."""
        return einx.id("y x -> layer y x", self.f_field, layer=self.consts.num_layers)

    def _wrap(self, field: Any, at: str) -> Any:
        """``field`` with its ghosts filled on the periodic faces."""
        return wrap(field, self.grid, WRAPS[self.bc_type], at)

    def _potential_vorticity(self, u: Any, v: Any, h: Any) -> Any:
        """qₖ = (ζₖ + f)/hₖ at X-points, with f / hₖ on walls and coasts."""
        coriolis = self.f_field
        # qₖ = (ζₖ + f)/hₖ
        layered = placed(self.f_field_ml, h, "T")
        vorticity = self.ops.sw_potential_vorticity(u, v, h, layered)
        # qₖ = f / hₖ on the walls and coasts, where ζₖ = 0
        slipped = each(
            lambda array: self.free_slip(array, values(h), coriolis), vorticity
        )
        return self._wrap(slipped, "X")

    def _laplacian(self, velocity: Any, at: str) -> Any:
        """The Laplacian of a velocity component, with free slip along coasts."""
        return velocity_laplacian(
            velocity,
            self.grid,
            self.mask,
            at,
            thickness_bc=BCS[self.bc_type]["thickness"],
            wraps=WRAPS[self.bc_type],
        )

    def _hold_walls(self, tendency: Any, at: str) -> Any:
        """The tendency of a velocity, zero on the walls."""
        return hold_walls(tendency, self.grid, self.bc_type, at)

    def standing_height(
        self, thickness: Float[Array, "layer y x"]
    ) -> Float[Array, "layer y x"] | None:
        """The height each layer stands on at rest, up to a constant per layer.

        Added to hₖ it leaves the part of the thickness that is a signal: at rest
        the sum is flat. It is b under the lowest layer and zero under the others,
        or Hₖ less the layer cut by the seabed where layers may thin out.
        ``None`` over a flat bottom.
        """
        if self.seabed is None:
            return None
        if self.thin_layers is None:
            return under_the_lowest(self.seabed, thickness)
        depths = self.strat.H
        # Hₖ − (Hₖ cut by the seabed)
        return einx.subtract(
            "layer, layer y x -> layer y x", depths, cut_layers(self.seabed, depths)
        )

    def at_rest(self) -> MultilayerSW2DState:
        """The layers at rest: no flow, and flat interfaces where there is room.

        Over a seabed the lowest layer is H_K − b thick. With ``thin_layers`` the
        seabed may cut the layers, and those it cuts off keep a few metres.

        Examples:
            A shelf 20 m deep, under layers 400 m and more thick:

            >>> import jax.numpy as jnp
            >>> from sesmax_ocean.swm import MultilayerShallowWater2D, ThinLayers
            >>> shelf = jnp.zeros((10, 10)).at[:, 5:].set(4080.0)
            >>> model = MultilayerShallowWater2D.create(
            ...     nx=8, ny=8, bc="wall", seabed=shelf, thin_layers=ThinLayers()
            ... )
            >>> [round(float(h), 1) for h in model.at_rest().thickness[:, 5, 7]]
            [16.8, 2.1, 1.1]
        """
        model = paramax.unwrap(self)
        grid, depths = model.grid, model.strat.H
        if model.seabed is not None and model.thin_layers is not None:
            thickness = resting_thickness(
                model.thin_layers, model.seabed, depths, model.strat.g_prime
            )
        else:
            thickness = einx.id("layer -> layer y x", depths, y=grid.Ny, x=grid.Nx)
            if model.seabed is not None:
                # h_K = H_K − b, in the lowest layer
                thickness = thickness.at[-1].add(-model.seabed)
        still = jnp.zeros_like(thickness)
        flow = {"zonal_velocity": still, "meridional_velocity": still}
        if model.eddies is None:
            return MultilayerSW2DState(thickness=thickness, **flow)
        return MultilayerSW2DEddyState(
            thickness=thickness, **flow, eddy_energy=jnp.zeros_like(thickness[0])
        )

    def with_eddies(
        self, *, resolution: ResolutionFunction | None = None, **kwargs: Any
    ) -> MultilayerShallowWater2D:
        """The model with an energy budget of the eddies that the grid misses.

        :class:`~sesmax_param.EddyEnergy` flattens the interfaces with a
        diffusivity that follows from the energy of the eddies, a field the state
        then carries (:class:`MultilayerSW2DEddyState`). It is built here from the
        layers, the grid, the coasts, the seabed and the rotation of this model:

        - the deformation wavenumber is that of the first baroclinic mode of the
          layers at rest, k_d² = (f² + 2βc₁)/c₁²;
        - the gradient of f that bounds the size of an eddy is |β ŷ − f ∇H / H|,
          with H the depth of the water at rest.

        These are copies. After a change to the layers or the constants of the model,
        call this again, or the budget books the energy of the old ones.

        Args:
            resolution: How much of the closure the grid needs
                (``None`` = :class:`~sesmax_param.SmoothResolution`).
            **kwargs: The other settings of :class:`~sesmax_param.EddyEnergy`:
                ``efficiency``, ``drag``, ``biharmonic_viscosity`` and so on. Give
                ``dt``, the time step of the run, and step it with
                ``integrix.march.RK3SSP()`` to keep the energy non-negative.

        Returns:
            The same model with ``eddies``.

        Raises:
            ConfigurationError: If the model has one layer, which has no interface
                to flatten, ``thin_layers``, whose cut layers slope at rest, or
                coasts in a periodic box, which the viscosity does not have.

        Examples:
            >>> from sesmax_ocean.swm import MultilayerShallowWater2D
            >>> model = MultilayerShallowWater2D.create(nx=8, ny=8, bc="wall")
            >>> eddying = model.with_eddies(efficiency=0.6, dt=600.0)
            >>> state = eddying.apply_boundary_conditions(eddying.at_rest())
            >>> float(eddying.vector_field(0.0, state).eddy_energy.max())
            0.0
        """
        if self.consts.num_layers < 2:
            raise ConfigurationError("with_eddies needs two layers or more")
        if self.thin_layers is not None:
            raise ConfigurationError(
                "with_eddies does not take a model with thin_layers: the interfaces "
                "of the layers that the seabed cuts slope at rest, and the closure "
                "would flatten them (sesmax#448)"
            )
        if self.mask is not None and self.bc_type == "periodic":
            raise ConfigurationError(
                "with_eddies does not take a mask in a periodic box; use bc='wall'"
            )
        coriolis, beta = self.f_field, self.consts.coriolis_gradient
        # c₁ = 1/√Λ₁, of the first baroclinic mode
        wave_speed = 1.0 / jnp.sqrt(self.modal.eigenvalues[1])
        depth = self.strat.total_depth
        if self.seabed is not None:
            depth = depth - self.seabed
            # β ŷ − f ∇H / H
            slope_x, slope_y = (
                self.ops.interpolate(
                    self._wrap(
                        self.ops.difference(depth, axis=axis, src="T", dst=at), at
                    ),
                    src=at,
                    dst="T",
                )
                for _, axis, at in _COMPONENTS
            )
            square = (coriolis * slope_x / depth) ** 2 + (
                beta - coriolis * slope_y / depth
            ) ** 2
            # the square root has no gradient where f does not change
            curved = square > 0.0
            beta = jnp.where(curved, jnp.sqrt(jnp.where(curved, square, 1.0)), 0.0)
        eddies = EddyEnergy(
            reduced_gravity=self.strat.g_prime,
            depth=depth,
            grid=self.grid,
            beta=beta,
            resolution=SmoothResolution() if resolution is None else resolution,
            wavenumber=deformation_wavenumber(
                wave_speed, coriolis, beta=self.consts.coriolis_gradient
            ),
            velocity=("zonal_velocity", "meridional_velocity"),
            wall="periodic" if self.bc_type == "periodic" else "closed",
            seabed=self.seabed,
            mask=self.mask,
            **kwargs,
        )
        return dataclasses.replace(self, eddies=eddies)

    def _mass_tendency(self, h: Any, u: Any, v: Any) -> Any:
        """−∇·(h u), with the boundary condition of h at the edge faces."""
        standing = self.standing_height(values(h))
        if standing is not None and self.thin_layers is not None:
            # The scheme gets hₖ less its thickness at rest, or nothing where the layer
            # is thinner than that: an upwind face would carry water against the flow
            # where the step in what is left out is higher than the layer.
            missing = einx.subtract(
                "layer, layer y x -> layer y x", self.strat.H, values(h)
            )
            standing = jnp.maximum(standing, missing)
        return thickness_tendency(
            self.ops,
            h,
            u,
            v,
            standing,
            scheme=self.scheme,
            bc=BCS[self.bc_type]["thickness"],
        )

    @property
    def terms(self) -> Term:
        """The right-hand side as a sum: dynamics + wind + viscosity + drag.

        With ``thin_layers`` the friction of the thin layers is added, and with
        ``eddies`` the closure of the eddies.

        Each piece is a property that reads the model's leaves, so a subclass
        replaces one law by overriding one property; ``vector_field`` holds the
        sum on the walls and checks that it is finite. The leaves are read as
        stored: on a model with constrained parameters, take
        ``paramax.unwrap(model).terms``.

        The dynamics and the Laplacian are bound methods, so each term carries
        the whole model: priors and gradients go through the model
        (``priors(model)``, ``jax.grad`` with respect to ``model``), not through
        ``terms``, whose leaves repeat the model's.
        """
        terms = TermFn(self.dynamics) + self.wind + self.viscosity + self.drag
        if self.thin_layers is not None:
            terms = terms + TermFn(self._film_friction)
        if self.eddies is not None:
            terms = terms + self.eddies
        return terms

    def dynamics(
        self, t: float, state: PyTree, args: PyTree | None = None
    ) -> MultilayerSW2DState:
        """Mass, PV flux and pressure: the resolved dynamics of every layer."""
        zonal, meridional = state.zonal_velocity, state.meridional_velocity
        # Kₖ = ½ (uₖ² + vₖ²), at T
        kinetic = kinetic_energy(zonal, meridional, self.grid)
        # The PV qₖ = (ζₖ + f)/hₖ below is singular as hₖ → 0⁺, so a
        # non-positive thickness makes the rest of the tendency meaningless:
        # halt in the trace at this step rather than integrate a blow-up to the
        # end of the chunk.
        thickness = each(
            partial(guard_positive, where="layer thickness h_k"), state.thickness
        )

        # The velocity that carries water: uₖ, less where a face is all but shut
        through_x, through_y = zonal, meridional
        if self.thin_layers is not None:
            faces = self._faces(thickness)
            kinetic = placed(self._kinetic(faces, state), thickness, "T")
            # φₖ uₖ and φₖ vₖ, in the flux of mass and the one that turns the flow
            # alike, so that the pressure works on the flux that moves the water
            at_u, at_v = faces["zonal_velocity"], faces["meridional_velocity"]
            through_x = self._wrap(each(lambda u: at_u.opening * u, zonal), "U")
            through_y = self._wrap(each(lambda v: at_v.opening * v, meridional), "V")

        # --- mass ---
        # ∂ₜhₖ = −∇·(hₖ uₖ)
        thickness_tendency = self._mass_tendency(thickness, through_x, through_y)

        # --- potential vorticity flux ---
        # qₖ = (ζₖ + f)/hₖ, at X
        potential_vorticity = self._potential_vorticity(zonal, meridional, thickness)
        # h̄ₖ uₖ, at U
        thickness_at_u = self.ops.interpolate(thickness, src="T", dst="U")
        zonal_flux = each(operator.mul, thickness_at_u, through_x)
        # h̄ₖ vₖ, at V
        thickness_at_v = self.ops.interpolate(thickness, src="T", dst="V")
        meridional_flux = each(operator.mul, thickness_at_v, through_y)
        # The next averages read the ghosts of these, which the operators leave
        # at zero.
        zonal_flux = self._wrap(zonal_flux, "U")
        meridional_flux = self._wrap(meridional_flux, "V")
        # qₖ (h̄ₖ vₖ)‾ at U and −qₖ (h̄ₖ uₖ)‾ at V
        turn_x, turn_y = vortex_force(
            self.ops, potential_vorticity, zonal_flux, meridional_flux, self.seabed
        )

        # --- Bernoulli potential ---
        reduced_gravity, rest = self.strat.g_prime, self.strat.H

        def bernoulli(
            kinetic: Float[Array, "layer y x"], depth: Float[Array, "layer y x"]
        ) -> Float[Array, "layer y x"]:
            # hⱼ − Hⱼ: the rest depths only add a constant to pₖ, and in float32
            # they would round away the last millimetre of the interfaces
            anomaly = einx.subtract("layer y x, layer -> layer y x", depth, rest)
            # g′ᵢ ηᵢ, with ηᵢ = b + Σⱼ≥ᵢ (hⱼ − Hⱼ): b is the lowest interface
            weighted = einx.multiply(
                "layer, layer y x -> layer y x",
                reduced_gravity,
                above_seabed(interface_heights(anomaly), self.seabed),
            )
            # pₖ = Σᵢ≤ₖ g′ᵢ ηᵢ, the hydrostatic pressure, interface by interface from
            # the top. einx has no cumulative sum, and a sum in another order moves
            # the reference numbers.
            pressure = jnp.cumsum(weighted, axis=0)
            if self.thin_layers is not None:
                # pₖ + ψₖ(hₖ), which holds a layer open
                pressure += self.thin_layers.pressure(depth, reduced_gravity)
            # Pₖ = Kₖ + pₖ
            return kinetic + pressure

        potential = each(bernoulli, kinetic, thickness)
        potential = self._wrap(potential, "T")

        # --- momentum ---
        # ∂ₓPₖ, at U
        slope_x = self.ops.difference(potential, axis="x", src="T", dst="U")
        # ∂ᵧPₖ, at V
        slope_y = self.ops.difference(potential, axis="y", src="T", dst="V")
        # ∂ₜuₖ = q̄ₖ (h̄ₖ vₖ)‾ − ∂ₓPₖ
        zonal_tendency = each(operator.sub, turn_x, slope_x)
        # ∂ₜvₖ = −q̄ₖ (h̄ₖ uₖ)‾ − ∂ᵧPₖ
        meridional_tendency = each(operator.sub, turn_y, slope_y)
        return tendency_of(
            state,
            {
                "thickness": thickness_tendency,
                "zonal_velocity": zonal_tendency,
                "meridional_velocity": meridional_tendency,
            },
        )

    @property
    def wind(self) -> Term:
        """The wind stress on the top layer, τ₀ (τˣ, τʸ) / H₁.

        With ``thin_layers`` it is spread over the water it touches.
        """
        if self.thin_layers is not None:
            return TermFn(self._spread_wind)
        amplitude, depth = self.params.wind_amplitude, self.strat.H[0]
        # τ₀ τˣ / H₁
        zonal_stress = amplitude * self.wind_stress_x / depth
        # τ₀ τʸ / H₁
        meridional_stress = amplitude * self.wind_stress_y / depth
        stress = jnp.stack([zonal_stress, meridional_stress])
        forcing = ConstantForcing(stress)
        return ForcingTerm(
            forcing,
            place=add_vector_to(("zonal_velocity", "meridional_velocity"), layer=0),
        )

    @property
    def viscosity(self) -> LateralViscosity:
        """The lateral viscosity ν ∇²u, with free slip along the coasts."""
        return LateralViscosity(
            self.params.lateral_viscosity,
            self._laplacian,
            fields=(("zonal_velocity", "U"), ("meridional_velocity", "V")),
        )

    @property
    def drag(self) -> BottomDrag:
        """The linear bottom drag −κ u on the bottom layer."""
        return BottomDrag(
            self.params.bottom_drag,
            fields=("zonal_velocity", "meridional_velocity"),
            layer=-1,
        )

    def _faces(self, thickness: Any) -> dict[str, Face]:
        """The faces of the layers that each velocity goes through."""
        h = values(thickness)
        faces = {}
        for name, axis, point in _COMPONENTS:
            beside = self.ops.interpolate(h, src="T", dst=point)
            slope = self.ops.difference(h, axis=axis, src="T", dst=point)
            # δh = Δx ∂ₓh
            jump = self.grid.spacing(axis) * slope
            faces[name] = self.thin_layers.face(beside, jump)
        return faces

    def _kinetic(
        self, faces: dict[str, Face], state: PyTree
    ) -> Float[Array, "layer y x"]:
        """Kₖ = ∂E/∂hₖ at T, of the energy E = ∫ ½ φₖ h̄ₖ (uₖ² + vₖ²) dA.

        It is ½ (uₖ² + vₖ²) where every face is open. Beside a held one that would
        give the flow energy from nothing.
        """
        kinetic = jnp.zeros_like(values(state.thickness))
        for name, axis, point in _COMPONENTS:
            face = faces[name]
            # ½ uₖ²
            half_square = 0.5 * values(getattr(state, name)) ** 2
            # A cell is before its eastern face and after its western one, so with
            # e₋ = ½ u² ∂(φ h̄)/∂h₋ and e₊ alike, K = e₋ᴱ + e₊ᵂ, which is
            # (e₋ + e₊)‾ + ½ δ(e₋ − e₊)
            both = self._wrap((face.before + face.after) * half_square, point)
            uneven = self._wrap((face.before - face.after) * half_square, point)
            kinetic += self.ops.interpolate(both, src=point, dst="T")
            slope = self.ops.difference(uneven, axis=axis, src=point, dst="T")
            kinetic += 0.5 * self.grid.spacing(axis) * slope
        return kinetic

    def _spread_wind(
        self, t: float, state: PyTree, args: PyTree | None = None
    ) -> MultilayerSW2DState:
        """The wind stress over the layers it touches, each by its own thickness."""
        patterns = {
            "zonal_velocity": self.wind_stress_x,
            "meridional_velocity": self.wind_stress_y,
        }
        tendencies = {}
        for name, _, point in _COMPONENTS:
            moving = self._moving(state.thickness, name)
            # τ₀ τ
            stress = self.params.wind_amplitude * patterns[name]
            # ∂ₜuₖ = τ₀ τ wₖ / (φₖ h̄ₖ), with Σₖ wₖ = 1
            pushed = einx.multiply(
                "y x, layer y x -> layer y x",
                stress,
                self.thin_layers.wind_share(moving) / moving,
            )
            tendencies[name] = placed(pushed, getattr(state, name), point)
        return tendency_of(state, tendencies)

    def _film_friction(
        self, t: float, state: PyTree, args: PyTree | None = None
    ) -> MultilayerSW2DState:
        """The friction of a thin layer on what it touches, (τₖ₋₁ − τₖ) / (φₖ h̄ₖ)."""
        tendencies = {}
        for name, _, _ in _COMPONENTS:
            moving = self._moving(state.thickness, name)
            tendencies[name] = each(
                lambda velocity, moving=moving: (
                    self.thin_layers.friction_force(velocity, moving) / moving
                ),
                getattr(state, name),
            )
        return tendency_of(state, tendencies)

    def _moving(self, thickness: Any, name: str) -> Float[Array, "layer y x"]:
        """φₖ h̄ₖ at the points of a velocity, one where there is no water."""
        moving = self._faces(thickness)[name].moving
        return jnp.where(moving > 0.0, moving, 1.0)

    def vector_field(
        self, t: float, state: PyTree, args: PyTree | None = None
    ) -> MultilayerSW2DState:
        """The tendency: the sum :attr:`terms`, held on the walls."""
        tendency = self.terms(t, state, args)
        zonal = self._hold_walls(tendency.zonal_velocity, "U")
        meridional = self._hold_walls(tendency.meridional_velocity, "V")

        # Halt in the trace at the first step that produces a non-finite
        # tendency, earlier than a host-side check, which only runs once the
        # chunk has fully integrated.
        thickness = each(partial(guard_finite, where="RHS dh/dt"), tendency.thickness)
        zonal = each(partial(guard_finite, where="RHS du/dt"), zonal)
        meridional = each(partial(guard_finite, where="RHS dv/dt"), meridional)

        held = {
            "thickness": thickness,
            "zonal_velocity": zonal,
            "meridional_velocity": meridional,
        }
        if self.eddies is not None:
            held["eddy_energy"] = each(
                partial(guard_finite, where="RHS de/dt"), tendency.eddy_energy
            )
        return dataclasses.replace(tendency, **held)

    def apply_boundary_conditions(self, state: PyTree) -> MultilayerSW2DState:
        """The state with the ghost ring of every layer filled.

        A periodic box wraps the ghosts around. Walls have no normal flow and
        free slip:

        - uₖ = 0 on the eastern and western walls, and vₖ = 0 on the northern
          and southern ones;
        - the tangential velocity has no gradient across a wall;
        - nor has hₖ, on any wall.
        """
        return fill_box(state, self.grid, self.bc_type)

    def diagnose(self, state: PyTree) -> MultilayerSW2DDiagnostics:
        """The energy, the enstrophy, the PV, the vorticity and the kinetic energy."""
        thickness, zonal, meridional = (
            values(state.thickness),
            values(state.zonal_velocity),
            values(state.meridional_velocity),
        )
        grid = self.grid
        # Kₖ = ½ (uₖ² + vₖ²), at T
        kinetic = kinetic_energy(zonal, meridional, grid)
        # ζₖ = ∂ₓvₖ − ∂ᵧuₖ, at X
        relative_vorticity = self.ops.curl(zonal, meridional)
        # qₖ = (ζₖ + f)/hₖ, at X
        potential_vorticity = self.ops.sw_potential_vorticity(
            zonal, meridional, thickness, self.f_field_ml
        )
        thickness_at_x = self.ops.interpolate(thickness, src="T", dst="X")
        # The sums keep the layer axis, so every quantity below is per layer.
        # sₖ = Σⱼ≥ₖ hⱼ, the height above the seabed
        heights = interface_heights(thickness)
        squares = heights**2
        if self.seabed is not None:
            # ηₖ² − b² = sₖ² + 2 sₖ b: the b² alone does not move
            squares += 2.0 * heights * self.seabed
        # ½ g′ₖ (ηₖ² − b²)
        potential = einx.multiply(
            "layer, layer y x -> layer y x", 0.5 * self.strat.g_prime, squares
        )
        if self.thin_layers is not None:
            # + Vₖ(hₖ)
            potential += self.thin_layers.energy(thickness, self.strat.g_prime)
        # ∫ (hₖ Kₖ + ½ g′ₖ (ηₖ² − b²)) dA
        moving = thickness * kinetic
        if self.thin_layers is not None:
            # ½ φₖ h̄ₖ (uₖ² + vₖ²), of the water that goes through the faces
            faces = self._faces(thickness)
            moving = jnp.zeros_like(thickness)
            for name, _, point in _COMPONENTS:
                velocity = values(getattr(state, name))
                carried = 0.5 * faces[name].moving * velocity**2
                moving += self.ops.interpolate(
                    self._wrap(carried, point), src=point, dst="T"
                )
        energy = area_sum(moving + potential, grid)
        # ∫ ½ qₖ² hₖ dA, with hₖ at X
        enstrophy = area_sum(0.5 * potential_vorticity**2 * thickness_at_x, grid)
        # Mₖ = ∫ hₖ dA, the flux-form invariant
        mass = area_sum(thickness, grid)
        # ∫ qₖ³ hₖ dA
        casimir = area_sum(potential_vorticity**3 * thickness_at_x, grid)
        # Σₖ
        total_energy = einx.sum("[layer]", energy)
        total_enstrophy = einx.sum("[layer]", enstrophy)

        return MultilayerSW2DDiagnostics(
            energy=energy,
            total_energy=total_energy,
            enstrophy=enstrophy,
            total_enstrophy=total_enstrophy,
            mass=mass,
            cubic_casimir=casimir,
            potential_vorticity=potential_vorticity,
            relative_vorticity=relative_vorticity,
            kinetic_energy_field=kinetic,
        )

    @staticmethod
    def from_nondimensional(
        *,
        nx: int = 64,
        ny: int = 64,
        rossby: float,
        burger: Sequence[float],
        thickness_ratio: Sequence[float],
        beta_hat: float = 0.0,
        ekman: float = 0.0,
        ekman_lateral: float = 0.0,
        wind_hat: float = 0.0,
        aspect: float = 1.0,
        **create_kw: Any,
    ) -> tuple[MultilayerShallowWater2D, Scales]:
        """Build the model from dimensionless numbers instead of SI coefficients.

        The scale set is inertial (:meth:`sesmax_core.Scales.inertial`), with
        L = f₀ = 1 and the depth scale set by the first layer, so T = 1/f₀ = 1
        and U = Ro.

        The stratification comes from one Burger number **per interface**,
        Buₖ = g′ₖ Hₖ/(f₀ L)², inverted to
        ``g_prime[k] = Bu_k / thickness_ratio[k]``. That is the
        interface convention, not the per-mode one: the deformation
        radii of the vertical modes are a combination of the interface
        values, and are available on the built model as
        ``model.modal.rossby_radii`` once the eigenproblem is solved.

        Args:
            nx: Interior cells in x.
            ny: Interior cells in y.
            rossby: The Rossby number Ro, which sets the velocity scale.
            burger: The Burger number Buₖ of each interface, top to bottom.
            thickness_ratio: Layer thicknesses relative to the depth
                scale, Hₖ / H₁. Same length as ``burger``.
            beta_hat: β̂, the dimensionless planetary vorticity gradient.
            ekman: Linear bottom-drag Ekman number.
            ekman_lateral: Lateral-viscosity Ekman number.
            wind_hat: Dimensionless wind acceleration.
            aspect: ``Ly / Lx``; the domain is ``Lx = 1``.
            **create_kw: Forwarded to :meth:`create`.

        Returns:
            ``(model, scales)`` with ``scales.kind == "inertial"``.

        Raises:
            ValueError: If an input is out of range or the sequences
                disagree in length.

        Examples:
            >>> from sesmax_ocean.swm import MultilayerShallowWater2D
            >>> model, scales = MultilayerShallowWater2D.from_nondimensional(
            ...     nx=8,
            ...     ny=8,
            ...     rossby=0.1,
            ...     burger=(1.0, 0.01),
            ...     thickness_ratio=(0.5, 0.5),
            ... )
            >>> model.consts.num_layers, scales.kind
            (2, 'inertial')
        """
        context = "MultilayerShallowWater2D.from_nondimensional"
        reject_derived_kwargs(
            context,
            (
                "Lx",
                "Ly",
                "coriolis_parameter",
                "coriolis_gradient",
                "num_layers",
                "H",
                "g_prime",
                "stratification",
                "lateral_viscosity",
                "bottom_drag",
                "wind_amplitude",
            ),
            **create_kw,
        )
        require_positive(context, rossby=rossby, aspect=aspect)
        require_non_negative(
            context,
            beta_hat=beta_hat,
            ekman=ekman,
            ekman_lateral=ekman_lateral,
            wind_hat=wind_hat,
        )
        g_prime = burger_to_g_prime(
            context, burger, thickness_ratio, f0=1.0, length=1.0
        )
        thickness = tuple(float(h) for h in thickness_ratio)

        # The RHS applies the wind as τ₀ F / H₁, so the amplitude carries the
        # top-layer thickness; without it the realised acceleration is
        # τ̂ / H₁ whenever thickness_ratio[0] is not 1. Same convention as
        # the layered QG factories: τ₀ = τ̂ Ro H₁.
        wind_amplitude = wind_hat * rossby * thickness[0]
        model = MultilayerShallowWater2D.create(
            nx=nx,
            ny=ny,
            Lx=1.0,
            Ly=aspect,
            g=g_prime[0],
            coriolis_parameter=1.0,
            coriolis_gradient=beta_hat,
            num_layers=len(thickness),
            H=thickness,
            g_prime=g_prime,
            lateral_viscosity=ekman_lateral,
            bottom_drag=ekman,
            wind_amplitude=wind_amplitude,
            **create_kw,
        )
        scales = Scales.inertial(
            L=1.0, f0=1.0, H=thickness[0], rossby=rossby, g=g_prime[0]
        )
        return model, scales

    @staticmethod
    def create(
        nx: int = 64,
        ny: int = 64,
        Lx: float = 4e6,
        Ly: float = 4e6,
        g: float = 9.81,
        coriolis_parameter: float = 9.375e-5,
        coriolis_gradient: float = 1.754e-11,
        num_layers: int = 3,
        H: tuple[float, ...] = (400.0, 1100.0, 2600.0),
        g_prime: tuple[float, ...] = (9.81, 0.025, 0.0125),
        stratification: StratificationProfile | None = None,
        lateral_viscosity: float = 0.0,
        bottom_drag: float = 0.0,
        wind_amplitude: float = 0.0,
        wind_profile: str = "doublegyre",
        bc: str = "periodic",
        scheme: Scheme = UPWIND,
        mask: Mask2D | None = None,
        seabed: Float[Array, "y x"] | None = None,
        thin_layers: ThinLayers | None = None,
    ) -> MultilayerShallowWater2D:
        """Convenience factory for the multilayer shallow water model.

        Args:
            nx: Number of interior cells in x.
            ny: Number of interior cells in y.
            Lx: Domain length in x (m).
            Ly: Domain length in y (m).
            g: The gravitational acceleration g (m/s²), held as
                ``consts.gravity``.
            coriolis_parameter: The reference Coriolis parameter f₀ (1/s).
            coriolis_gradient: β, the meridional gradient of f (1/(m s)).
            num_layers: The number of layers K (ignored if ``stratification``
                is given).
            H: The layer thicknesses Hₖ (m), top to bottom (ignored if
                ``stratification`` is given).
            g_prime: The reduced gravities g′ₖ (m/s²) at each interface, with
                g′₁ the full gravity of the surface (ignored if
                ``stratification`` is given).
            stratification: Pre-built ``StratificationProfile``, or None
                to build from ``H`` and ``g_prime``.
            lateral_viscosity: The harmonic viscosity ν (m²/s).
            bottom_drag: The linear bottom drag κ (1/s).
            wind_amplitude: The amplitude τ₀ of the wind stress (m²/s²),
                divided by H₁ on the top layer.
            wind_profile: The pattern of the wind stress. ``"doublegyre"``
                gives τˣ = −cos(2πy/L_y), ``"single"`` τˣ = −cos(πy/L_y).
            bc: Boundary condition type.
            scheme: Scheme of the face values in the mass equation.
            mask: Optional Arakawa C-grid mask (``None`` = all-ocean).
            seabed: The height b of the seabed (m), positive up from the depth
                Σₖ Hₖ, on every point of the grid, as
                :func:`~sesmax_ocean.initial_conditions.gaussian_mountain` gives
                it (``None`` = flat). With one the rotation takes the scheme
                of Arakawa and Lamb (1981), so a seabed of zero is not ``None``
                to the last digit. The lowest layer at rest is then
                H_K − b thick. The seabed has to stay inside it unless
                ``thin_layers`` is given, which is not checked here (a run
                stops at a layer with no thickness), and the deepest water
                sets the stable step.
            thin_layers: What a layer does where it has no room, as over a
                shelf shallower than the layers above it
                (:class:`ThinLayers`; ``None`` = a layer cannot thin out). It
                starts from :meth:`at_rest`.

        Returns:
            A ``MultilayerShallowWater2D`` model instance.

        Raises:
            ConfigurationError: If ``num_layers``, ``H``, and ``g_prime`` have
                inconsistent lengths (when ``stratification`` is None).
            GeometryError: If ``seabed`` has another shape than the grid.

        Examples:
            >>> from sesmax_ocean.swm import MultilayerShallowWater2D
            >>> model = MultilayerShallowWater2D.create(nx=8, ny=8)
            >>> model.consts.num_layers, model.grid.shape
            (3, (10, 10))

            The layer depths and the reduced gravities must agree in length:

            >>> build = MultilayerShallowWater2D.create
            >>> build(num_layers=2)  # doctest: +IGNORE_EXCEPTION_DETAIL
            Traceback (most recent call last):
            ...
            ConfigurationError: num_layers, H and g_prime differ in length
        """
        grid = CartesianCGrid2D.from_interior(nx, ny, Lx, Ly)

        # Stratification
        if stratification is not None:
            strat = stratification
        else:
            if len(H) != num_layers or len(g_prime) != num_layers:
                msg = (
                    f"num_layers ({num_layers}), len(H) ({len(H)}), and "
                    f"len(g_prime) ({len(g_prime)}) must all be equal"
                )
                raise ConfigurationError(msg)
            strat = StratificationProfile.from_layers(H=list(H), g_prime=list(g_prime))

        nl = strat.nl

        # Modal transform (for diagnostics / optional barotropic filter)
        modal = ModalTransform.from_stratification(strat, coriolis_parameter)

        params = MultilayerSW2DParams(
            lateral_viscosity=as_parameter(lateral_viscosity),
            bottom_drag=as_parameter(bottom_drag),
            wind_amplitude=as_parameter(wind_amplitude),
        )
        consts = MultilayerSW2DPhysConsts(
            gravity=g,
            coriolis_parameter=coriolis_parameter,
            coriolis_gradient=coriolis_gradient,
            num_layers=nl,
        )

        # y = (j − ½) Δy, the centres: row 0 is the ghost, half a cell south
        northward = (jnp.arange(grid.Ny) - 0.5) * grid.spacing("y")
        y_points = einx.id("y -> y x", northward, x=grid.Nx)
        # y − y₀, from the middle of the domain
        y_offset = y_points - Ly / 2.0
        # f = f₀ + β (y − y₀)
        coriolis = beta_plane(
            y_offset, f0=coriolis_parameter, beta=coriolis_gradient, y0=0.0
        )

        # The normalised pattern of the wind stress
        if wind_profile == "single":
            # τˣ = −cos(πy / L_y)
            wind_stress_x = -jnp.cos(jnp.pi * y_points / Ly)
        else:
            # τˣ = −cos(2πy / L_y), the double gyre
            wind_stress_x = -jnp.cos(2.0 * jnp.pi * y_points / Ly)
        wind_stress_y = jnp.zeros_like(wind_stress_x)

        return MultilayerShallowWater2D(
            params=params,
            consts=consts,
            grid=grid,
            ops=GridOps(grid, mask),
            mask=mask,
            strat=strat,
            modal=modal,
            y_offset=y_offset,
            free_slip=FreeSlip.build(
                grid,
                mask,
                BCS[bc]["thickness"],
                coriolis,
                walls=WALLS[bc],
            ),
            wind_stress_x=wind_stress_x,
            wind_stress_y=wind_stress_y,
            seabed=filled_seabed(
                "MultilayerShallowWater2D.create", seabed, grid, BCS[bc]["thickness"]
            ),
            thin_layers=thin_layers,
            bc_type=bc,
            scheme=scheme,
        )
