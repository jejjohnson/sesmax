"""The 2D nonlinear shallow-water model (vector-invariant form) and its state.

∂ₜh = −∇·(h u), ∂ₜu = q h v − ∂ₓP + ν ∇²u − κ u + τ₀ τˣ and
∂ₜv = −q h u − ∂ᵧP + ν ∇²v − κ v + τ₀ τʸ on an Arakawa C-grid, where
q = (ζ + f)/h is the potential vorticity and P = K + g (h + b) the Bernoulli
potential over a seabed of height b.
"""

from __future__ import annotations

import operator
from typing import Any, ClassVar

import einx
import equinox as eqx
import jax.numpy as jnp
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
    Params,
    PhysConsts,
    Scales,
    State,
    Term,
    TermFn,
    as_parameter,
)
from sesmax_core.fields import each, placed, values
from sesmax_core.forcing import ConstantForcing, ForcingTerm, add_vector_to
from sesmax_core.gfd import resolve_burger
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
    thickness_tendency,
    velocity_laplacian,
    vortex_force,
    wrap,
)
from sesmax_ocean._src.terms import BottomDrag, LateralViscosity, SumOfTerms


class NonlinearSW2DState(State):
    """State for the 2D nonlinear shallow water model.

    Attributes:
        thickness: The total thickness h of the layer, at T-points.
        zonal_velocity: The velocity u along x, at U-points.
        meridional_velocity: The velocity v along y, at V-points.

    Examples:
        Each field is an array or a `gridax.CField`, with the ghost ring:

        >>> import jax.numpy as jnp
        >>> from sesmax_ocean.swm import NonlinearSW2DState
        >>> ones = jnp.ones((6, 6))
        >>> state = NonlinearSW2DState(
        ...     thickness=100.0 * ones,
        ...     zonal_velocity=0.0 * ones,
        ...     meridional_velocity=0.0 * ones,
        ... )
        >>> state.thickness.shape
        (6, 6)
    """

    #: ``StateAffine`` scales a field by its kind, which the name no longer gives.
    scale_kinds: ClassVar[dict[str, str]] = {
        "thickness": "thickness",
        "zonal_velocity": "velocity",
        "meridional_velocity": "velocity",
    }

    thickness: Float[Array, "y x"] | CField
    zonal_velocity: Float[Array, "y x"] | CField
    meridional_velocity: Float[Array, "y x"] | CField


class NonlinearSW2DParams(Params):
    """Differentiable parameters for the 2D nonlinear shallow water model.

    Attributes:
        lateral_viscosity: The harmonic viscosity ν (m²/s).
        bottom_drag: The linear bottom drag κ (1/s).
        wind_amplitude: The amplitude τ₀ of the wind stress (m/s²).

    Examples:
        ``create`` builds them as leaves that ``jax.grad`` reaches:

        >>> import jax.numpy as jnp
        >>> from sesmax_ocean.swm import NonlinearShallowWater2D
        >>> params = NonlinearShallowWater2D.create(
        ...     nx=4, ny=4, bottom_drag=1e-6
        ... ).params
        >>> bool(jnp.isclose(params.bottom_drag, 1e-6)), params.bottom_drag.shape
        (True, ())
    """

    lateral_viscosity: Float[Array, ""]
    bottom_drag: Float[Array, ""]
    wind_amplitude: Float[Array, ""]


class NonlinearSW2DPhysConsts(PhysConsts):
    """Physical constants for the 2D nonlinear shallow water model.

    Attributes:
        gravity: The gravitational acceleration g (m/s²).
        coriolis_parameter: The reference Coriolis parameter f₀ (1/s).
        coriolis_gradient: β = ∂ᵧf, the meridional gradient of f on the β-plane
            (1/(m s)).
        mean_depth: The mean depth H₀ of the layer (m).

    Examples:
        >>> from sesmax_ocean.swm import NonlinearSW2DPhysConsts
        >>> consts = NonlinearSW2DPhysConsts(mean_depth=400.0)
        >>> float(consts.mean_depth), consts.gravity.shape
        (400.0, ())
    """

    gravity: Float[Array, ""] = eqx.field(converter=jnp.asarray, default=9.81)
    coriolis_parameter: Float[Array, ""] = eqx.field(
        converter=jnp.asarray, default=1e-4
    )
    coriolis_gradient: Float[Array, ""] = eqx.field(converter=jnp.asarray, default=0.0)
    mean_depth: Float[Array, ""] = eqx.field(converter=jnp.asarray, default=100.0)


class NonlinearSW2DDiagnostics(Diagnostics):
    """Diagnostics for the 2D nonlinear shallow water model.

    Attributes:
        energy: ∫ (h K + ½ g h² + g h b) dA, the total energy.
        enstrophy: ∫ ½ q² h dA, the potential enstrophy.
        mass: ∫ h dA, the volume, which the flux-form mass equation conserves to
            round-off.
        cubic_casimir: ∫ q³ h dA, a higher-moment material invariant.
        potential_vorticity: q = (ζ + f)/h, at X-points.
        relative_vorticity: ζ = ∂ₓv − ∂ᵧu, at X-points.
        kinetic_energy_field: K = ½ (u² + v²), at T-points.

    Examples:
        A layer at rest has no kinetic energy and no relative vorticity:

        >>> import jax.numpy as jnp
        >>> from sesmax_ocean.swm import NonlinearShallowWater2D, NonlinearSW2DState
        >>> model = NonlinearShallowWater2D.create(nx=8, ny=8)
        >>> h = jnp.full(model.grid.shape, 100.0)
        >>> rest = NonlinearSW2DState(
        ...     thickness=h,
        ...     zonal_velocity=jnp.zeros_like(h),
        ...     meridional_velocity=jnp.zeros_like(h),
        ... )
        >>> diagnostics = model.diagnose(rest)
        >>> float(jnp.abs(diagnostics.relative_vorticity).max())
        0.0
        >>> sorted(diagnostics.invariants())
        ['cubic_casimir', 'mass', 'potential_enstrophy', 'total_energy']
    """

    energy: Float[Array, ""]
    enstrophy: Float[Array, ""]
    mass: Float[Array, ""]
    cubic_casimir: Float[Array, ""]
    potential_vorticity: Float[Array, "y x"]
    relative_vorticity: Float[Array, "y x"]
    kinetic_energy_field: Float[Array, "y x"]

    def invariants(self) -> dict[str, Float[Array, ""]]:
        """The mass (tight), the total energy, the potential enstrophy, the Casimir."""
        return {
            "mass": self.mass,
            "total_energy": self.energy,
            "potential_enstrophy": self.enstrophy,
            "cubic_casimir": self.cubic_casimir,
        }


class NonlinearShallowWater2D(SumOfTerms):
    """2D nonlinear shallow water model in vector-invariant form, on a C-grid.

    ∂ₜh = −∇·(h u),
    ∂ₜu = q̄ (h̄ v)‾ − ∂ₓP + ν ∇²u − κ u + τ₀ τˣ,
    ∂ₜv = −q̄ (h̄ u)‾ − ∂ᵧP + ν ∇²v − κ v + τ₀ τʸ,
    where q = (ζ + f)/h is the potential vorticity, P = K + g (h + b)
    the Bernoulli potential over a seabed of height b (zero unless given) and an
    overbar an average onto the velocity point.

    Attributes:
        params: Differentiable parameters.
        consts: Physical constants, array leaves that ``jax.grad`` reaches.
        grid: 2D Arakawa C-grid.
        ops: gridax's operations on the grid and the mask.
        mask: Optional Arakawa C-grid mask (``None`` = all-ocean).
        y_offset: ``y - y0`` at the T-points, from the middle of the domain.
        free_slip: The potential vorticity on the walls and coasts.
        wind_stress_x: Precomputed x-wind stress pattern (normalised).
        wind_stress_y: Precomputed y-wind stress pattern (normalised).
        seabed: The height b of the seabed above the reference depth (m), at
            T-points with its ghosts filled, positive up (``None`` = flat).
        bc_type: Boundary condition type.
        scheme: Scheme of the face values in the mass equation.

    Examples:
        A doubly periodic f-plane at rest stays at rest:

        >>> import jax.numpy as jnp
        >>> from sesmax_ocean.swm import NonlinearShallowWater2D, NonlinearSW2DState
        >>> model = NonlinearShallowWater2D.create(nx=8, ny=8)
        >>> h = jnp.full(model.grid.shape, 100.0)
        >>> rest = NonlinearSW2DState(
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

        So does the sea over a seamount, if its surface is flat:

        >>> from sesmax_ocean.initial_conditions import gaussian_mountain
        >>> b = gaussian_mountain(
        ...     model.grid, height=50.0, center=(5e5, 5e5), width=2e5
        ... )
        >>> model = NonlinearShallowWater2D.create(nx=8, ny=8, seabed=b)
        >>> over = NonlinearSW2DState(
        ...     thickness=100.0 - b,
        ...     zonal_velocity=jnp.zeros_like(h),
        ...     meridional_velocity=jnp.zeros_like(h),
        ... )
        >>> tendency = model.vector_field(
        ...     0.0, model.apply_boundary_conditions(over)
        ... )
        >>> bool(jnp.abs(tendency.zonal_velocity).max() < 1e-9)
        True

        The wind spins up a closed basin:

        >>> basin = NonlinearShallowWater2D.create(
        ...     nx=8, ny=8, bc="wall", wind_amplitude=1e-6
        ... )
        >>> spun = basin.vector_field(0.0, basin.apply_boundary_conditions(rest))
        >>> bool(jnp.abs(spun.zonal_velocity).max() > 0.0)
        True
    """

    params: NonlinearSW2DParams
    consts: NonlinearSW2DPhysConsts
    grid: CartesianCGrid2D
    ops: GridOps
    mask: Mask2D | None
    y_offset: Float[Array, "y x"]
    free_slip: FreeSlip
    wind_stress_x: Float[Array, "y x"]
    wind_stress_y: Float[Array, "y x"]
    seabed: Float[Array, "y x"] | None = None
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

    def _wrap(self, field: Any, at: str) -> Any:
        """``field`` with its ghosts filled on the periodic faces."""
        return wrap(field, self.grid, WRAPS[self.bc_type], at)

    def _potential_vorticity(self, u: Any, v: Any, h: Any) -> Any:
        """q = (ζ + f)/h at X-points, with f / h on walls and coasts."""
        coriolis = self.f_field
        # q = (ζ + f)/h
        vorticity = self.ops.sw_potential_vorticity(u, v, h, placed(coriolis, h, "T"))
        # q = f / h on the walls and coasts, where ζ = 0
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

    def _mass_tendency(self, h: Any, u: Any, v: Any) -> Any:
        """−∇·(h u), with the boundary condition of h at the edge faces."""
        return thickness_tendency(
            self.ops,
            h,
            u,
            v,
            self.seabed,
            scheme=self.scheme,
            bc=BCS[self.bc_type]["thickness"],
        )

    @property
    def terms(self) -> Term:
        """The right-hand side as a sum: dynamics + wind + viscosity + drag.

        Each piece is a property that reads the model's leaves, so a subclass
        replaces one law by overriding one property; ``vector_field`` holds the
        sum on the walls. The leaves are read as stored: on a model with
        constrained parameters, take ``paramax.unwrap(model).terms``.

        The dynamics and the Laplacian are bound methods, so each term carries
        the whole model: priors and gradients go through the model
        (``priors(model)``, ``jax.grad`` with respect to ``model``), not through
        ``terms``, whose leaves repeat the model's.
        """
        return TermFn(self.dynamics) + self.wind + self.viscosity + self.drag

    def dynamics(
        self, t: float, state: PyTree, args: PyTree | None = None
    ) -> NonlinearSW2DState:
        """Mass, PV flux and pressure: the resolved dynamics."""
        thickness, zonal, meridional = (
            state.thickness,
            state.zonal_velocity,
            state.meridional_velocity,
        )
        gravity = self.consts.gravity

        # --- mass ---
        # ∂ₜh = −∇·(h u)
        thickness_tendency = self._mass_tendency(thickness, zonal, meridional)

        # --- potential vorticity flux ---
        # q = (ζ + f)/h, at X
        potential_vorticity = self._potential_vorticity(zonal, meridional, thickness)
        # h̄ u, at U
        thickness_at_u = self.ops.interpolate(thickness, src="T", dst="U")
        zonal_flux = each(operator.mul, thickness_at_u, zonal)
        # h̄ v, at V
        thickness_at_v = self.ops.interpolate(thickness, src="T", dst="V")
        meridional_flux = each(operator.mul, thickness_at_v, meridional)
        # The next averages read the ghosts of these, which the operators leave
        # at zero.
        zonal_flux = self._wrap(zonal_flux, "U")
        meridional_flux = self._wrap(meridional_flux, "V")
        # q (h̄ v)‾ at U and −q (h̄ u)‾ at V
        turn_x, turn_y = vortex_force(
            self.ops, potential_vorticity, zonal_flux, meridional_flux, self.seabed
        )

        # --- Bernoulli potential ---
        # K = ½ (u² + v²), at T
        kinetic = kinetic_energy(zonal, meridional, self.grid)
        # P = K + g (h + b)
        bernoulli = each(
            lambda k, depth: k + gravity * above_seabed(depth, self.seabed),
            kinetic,
            thickness,
        )
        bernoulli = self._wrap(bernoulli, "T")

        # --- momentum ---
        # ∂ₓP, at U
        slope_x = self.ops.difference(bernoulli, axis="x", src="T", dst="U")
        # ∂ᵧP, at V
        slope_y = self.ops.difference(bernoulli, axis="y", src="T", dst="V")
        # ∂ₜu = q̄ (h̄ v)‾ − ∂ₓP
        zonal_tendency = each(operator.sub, turn_x, slope_x)
        # ∂ₜv = −q̄ (h̄ u)‾ − ∂ᵧP
        meridional_tendency = each(operator.sub, turn_y, slope_y)
        return NonlinearSW2DState(
            thickness=thickness_tendency,
            zonal_velocity=zonal_tendency,
            meridional_velocity=meridional_tendency,
        )

    @property
    def wind(self) -> ForcingTerm:
        """The wind stress, τ₀ (τˣ, τʸ)."""
        amplitude = self.params.wind_amplitude
        # τ₀ τˣ
        zonal_stress = amplitude * self.wind_stress_x
        # τ₀ τʸ
        meridional_stress = amplitude * self.wind_stress_y
        stress = jnp.stack([zonal_stress, meridional_stress])
        forcing = ConstantForcing(stress)
        return ForcingTerm(
            forcing, place=add_vector_to(("zonal_velocity", "meridional_velocity"))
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
        """The linear bottom drag −κ u."""
        return BottomDrag(
            self.params.bottom_drag, fields=("zonal_velocity", "meridional_velocity")
        )

    def vector_field(
        self, t: float, state: PyTree, args: PyTree | None = None
    ) -> NonlinearSW2DState:
        """The tendency: the sum :attr:`terms`, held on the walls."""
        tendency = self.terms(t, state, args)
        return NonlinearSW2DState(
            thickness=tendency.thickness,
            zonal_velocity=self._hold_walls(tendency.zonal_velocity, "U"),
            meridional_velocity=self._hold_walls(tendency.meridional_velocity, "V"),
        )

    def apply_boundary_conditions(self, state: PyTree) -> NonlinearSW2DState:
        """The state with its ghost ring filled.

        A periodic box wraps the ghosts around. Walls have no normal flow and
        free slip:

        - u = 0 on the eastern and western walls, and v = 0 on the northern and
          southern ones;
        - the tangential velocity has no gradient across a wall;
        - nor has h, on any wall.
        """
        return fill_box(state, self.grid, self.bc_type)

    def diagnose(self, state: PyTree) -> NonlinearSW2DDiagnostics:
        """The energy, the enstrophy, the PV, the vorticity and the kinetic energy."""
        thickness, zonal, meridional = (
            values(state.thickness),
            values(state.zonal_velocity),
            values(state.meridional_velocity),
        )
        grid = self.grid
        # K = ½ (u² + v²), at T
        kinetic = kinetic_energy(zonal, meridional, grid)
        # ζ = ∂ₓv − ∂ᵧu, at X
        relative_vorticity = self.ops.curl(zonal, meridional)
        # q = (ζ + f)/h, at X
        potential_vorticity = self.ops.sw_potential_vorticity(
            zonal, meridional, thickness, self.f_field
        )
        # h K + ½ g h²
        energy_density = thickness * kinetic + 0.5 * self.consts.gravity * thickness**2
        if self.seabed is not None:
            # + g h b
            energy_density += self.consts.gravity * thickness * self.seabed
        # ∫ (h K + ½ g h² + g h b) dA
        energy = area_sum(energy_density, grid)
        # ∫ ½ q² h dA, with h at X
        thickness_at_x = self.ops.interpolate(thickness, src="T", dst="X")
        enstrophy = area_sum(0.5 * potential_vorticity**2 * thickness_at_x, grid)
        # ∫ h dA, the flux-form invariant
        mass = area_sum(thickness, grid)
        # ∫ q³ h dA
        casimir = area_sum(potential_vorticity**3 * thickness_at_x, grid)

        return NonlinearSW2DDiagnostics(
            energy=energy,
            enstrophy=enstrophy,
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
        burger: float | None = None,
        froude: float | None = None,
        beta_hat: float = 0.0,
        ekman: float = 0.0,
        ekman_lateral: float = 0.0,
        wind_hat: float = 0.0,
        aspect: float = 1.0,
        **create_kw: Any,
    ) -> tuple[NonlinearShallowWater2D, Scales]:
        """Build the model from dimensionless numbers instead of SI coefficients.

        The scale set is inertial (:meth:`sesmax_core.Scales.inertial`), with
        L = f₀ = H = 1, so that T = 1/f₀ = 1 and the velocity scale is
        U = f₀ L Ro = Ro. The model's own velocities are therefore O(Ro); wrap it
        in a :class:`~sesmax_core.ScaledModel` built from the returned ``Scales``
        to work with an O(1) state instead. The dimensionless numbers and what
        each sets in ``create``:

        - ``rossby``: Ro = U/(f₀ L), which sets U.
        - ``burger``: Bu = g H/(f₀ L)², which sets ``g``.
        - ``froude``: Fr = U/√(g H), which sets ``g`` through Bu.
        - ``beta_hat``: β̂ = β L/f₀, which sets ``beta``.
        - ``ekman``: κ/f₀, which sets ``bottom_drag``.
        - ``ekman_lateral``: ν/(f₀ L²), which sets ``lateral_viscosity``.
        - ``wind_hat``: τ̂ = τ₀/(f₀ U), which sets ``wind_amplitude``.

        Args:
            nx: Interior cells in x.
            ny: Interior cells in y.
            rossby: The Rossby number Ro, which sets the velocity scale.
            burger: The Burger number Bu. Give this or ``froude``, not both.
            froude: The Froude number Fr, equivalent to ``burger`` through
                Bu = (Ro/Fr)².
            beta_hat: β̂, the dimensionless planetary vorticity gradient. Zero
                (the default) is an f-plane.
            ekman: Linear bottom-drag Ekman number.
            ekman_lateral: Lateral-viscosity Ekman number.
            wind_hat: Dimensionless wind acceleration.
            aspect: ``Ly / Lx``; the domain is ``Lx = 1``.
            **create_kw: Forwarded to :meth:`create` (``bc``,
                ``scheme``, ``wind_profile``, ``mask``, ``seabed`` in units of H).

        Returns:
            ``(model, scales)`` with ``scales.kind == "inertial"``.

        Raises:
            ValueError: If an input is out of range, or if neither or
                both of ``burger`` and ``froude`` is given.

        Examples:
            >>> from sesmax_ocean.swm import NonlinearShallowWater2D
            >>> model, scales = NonlinearShallowWater2D.from_nondimensional(
            ...     nx=8, ny=8, rossby=0.1, burger=1.0
            ... )
            >>> float(model.consts.gravity), scales.kind
            (1.0, 'inertial')

            Burger and Froude numbers say the same thing, so only one is taken:

            >>> build = NonlinearShallowWater2D.from_nondimensional
            >>> build(
            ...     rossby=0.1, burger=1.0, froude=0.1
            ... )  # doctest: +IGNORE_EXCEPTION_DETAIL
            Traceback (most recent call last):
            ...
            ValueError: give burger or froude, not both
        """
        context = "NonlinearShallowWater2D.from_nondimensional"
        reject_derived_kwargs(
            context,
            (
                "Lx",
                "Ly",
                "g",
                "coriolis_parameter",
                "coriolis_gradient",
                "mean_depth",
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
        bu = resolve_burger(context, burger, froude, rossby)

        # Unit scales: L = f₀ = H₀ = 1, so every coefficient below is
        # the dimensionless group itself. The exception is the wind,
        # which enters the momentum equation as an acceleration and so
        # carries the velocity scale U = Ro: τ₀ = τ̂ Ro.
        wind_amplitude = wind_hat * rossby
        model = NonlinearShallowWater2D.create(
            nx=nx,
            ny=ny,
            Lx=1.0,
            Ly=aspect,
            g=bu,
            coriolis_parameter=1.0,
            coriolis_gradient=beta_hat,
            mean_depth=1.0,
            lateral_viscosity=ekman_lateral,
            bottom_drag=ekman,
            wind_amplitude=wind_amplitude,
            **create_kw,
        )
        scales = Scales.inertial(L=1.0, f0=1.0, H=1.0, rossby=rossby, g=bu)
        return model, scales

    @staticmethod
    def from_reduced_gravity(
        g_prime: float, H: float, **create_kw: Any
    ) -> NonlinearShallowWater2D:
        """Build the one-layer model of a thermocline over a deep resting layer.

        The layer below is deep and at rest, so the fast external wave goes and
        the model is the same system with the reduced gravity g′ in place of g
        and the depth H of the upper layer in place of ``H0``. No equation
        changes. The gravity waves travel at c = √(g′ H), which bounds the step
        by Δt ≤ Δx / √(g′ H) up to the constant of the scheme, so against the
        free-surface model of the same depth, whose waves travel at √(g H), the
        stable step grows by √(g / g′). The deformation radius is
        R_d = √(g′ H) / f₀. For more than one moving layer, use
        :class:`~sesmax_ocean.swm.MultilayerShallowWater2D`, whose ``g_prime``
        holds one reduced gravity per interface.

        ``g_prime`` is held as ``consts.gravity``, an array leaf, so ``jax.grad``
        reaches it as it reaches ``g``.

        Args:
            g_prime: The reduced gravity g′ = g Δρ / ρ₀ across the
                thermocline (m/s²).
            H: Resting depth of the upper layer (m).
            **create_kw: Forwarded to :meth:`create` (the grid, ``f0``,
                ``beta``, the friction, the wind, ``bc``, ``scheme``, ``mask``).

        Returns:
            The model with ``consts.gravity == g_prime`` and
            ``consts.mean_depth == H``.

        Raises:
            ValueError: If ``g_prime`` or ``H`` is not finite and positive, or
                if ``g`` or ``H0`` is passed in ``create_kw``, or a ``seabed``,
                which the layer does not touch.

        Examples:
            >>> import math
            >>> model = NonlinearShallowWater2D.from_reduced_gravity(
            ...     g_prime=0.025, H=400.0, nx=8, ny=8
            ... )
            >>> c = math.sqrt(model.consts.gravity * model.consts.mean_depth)
            >>> print(f"{c:.2f} m/s")
            3.16 m/s
        """
        context = "NonlinearShallowWater2D.from_reduced_gravity"
        clash = sorted(set(create_kw) & {"g", "mean_depth"})
        if clash:
            raise ConfigurationError(
                f"{context}: {clash} is set by g_prime and H and cannot be "
                f"passed through to create(); drop it, or call create() directly."
            )
        if create_kw.get("seabed") is not None:
            raise ConfigurationError(
                f"{context}: the upper layer floats on a deep one at rest, so it "
                "feels no seabed; drop it, or use MultilayerShallowWater2D"
            )
        require_positive(context, g_prime=g_prime, H=H)
        return NonlinearShallowWater2D.create(g=g_prime, mean_depth=H, **create_kw)

    @staticmethod
    def create(
        nx: int = 64,
        ny: int = 64,
        Lx: float = 1e6,
        Ly: float = 1e6,
        g: float = 9.81,
        coriolis_parameter: float = 1e-4,
        coriolis_gradient: float = 0.0,
        mean_depth: float = 100.0,
        lateral_viscosity: float = 0.0,
        bottom_drag: float = 0.0,
        wind_amplitude: float = 0.0,
        wind_profile: str = "doublegyre",
        bc: str = "periodic",
        scheme: Scheme = UPWIND,
        mask: Mask2D | None = None,
        seabed: Float[Array, "y x"] | None = None,
    ) -> NonlinearShallowWater2D:
        """Convenience factory.

        Args:
            nx: Number of interior cells in x.
            ny: Number of interior cells in y.
            Lx: Domain length in x (m).
            Ly: Domain length in y (m).
            g: The gravitational acceleration g (m/s²).
            coriolis_parameter: The reference Coriolis parameter f₀ (1/s).
            coriolis_gradient: β, the meridional gradient of f (1/(m s)).
            mean_depth: The mean depth H₀ of the layer (m).
            lateral_viscosity: The harmonic viscosity ν (m²/s).
            bottom_drag: The linear bottom drag κ (1/s).
            wind_amplitude: The amplitude τ₀ of the wind stress (m/s²).
            wind_profile: The pattern of the wind stress. ``"doublegyre"``
                gives τˣ = −cos(2πy/L_y), ``"single"`` τˣ = −cos(πy/L_y).
            bc: Boundary condition type.
            scheme: Scheme of the face values in the mass equation.
            mask: Optional Arakawa C-grid mask (``None`` = all-ocean).
            seabed: The height b of the seabed (m), positive up from the depth
                ``mean_depth``, on every point of the grid, as
                :func:`~sesmax_ocean.initial_conditions.gaussian_mountain` gives
                it (``None`` = flat). With one the rotation takes the scheme
                of Arakawa and Lamb (1981), so a seabed of zero is not ``None``
                to the last digit. The water at rest is then H₀ − b
                thick. It has to stay under water, which is not checked, and
                the deepest water sets the stable step.

        Returns:
            A ``NonlinearShallowWater2D`` model instance.

        Raises:
            GeometryError: If ``seabed`` has another shape than the grid.

        Examples:
            >>> from sesmax_ocean.swm import NonlinearShallowWater2D
            >>> model = NonlinearShallowWater2D.create(nx=8, ny=8, bc="wall")
            >>> model.grid.shape, model.bc_type
            ((10, 10), 'wall')
        """
        grid = CartesianCGrid2D.from_interior(nx, ny, Lx, Ly)
        params = NonlinearSW2DParams(
            lateral_viscosity=as_parameter(lateral_viscosity),
            bottom_drag=as_parameter(bottom_drag),
            wind_amplitude=as_parameter(wind_amplitude),
        )
        consts = NonlinearSW2DPhysConsts(
            gravity=g,
            coriolis_parameter=coriolis_parameter,
            coriolis_gradient=coriolis_gradient,
            mean_depth=mean_depth,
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

        return NonlinearShallowWater2D(
            params=params,
            consts=consts,
            grid=grid,
            ops=GridOps(grid, mask),
            mask=mask,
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
                "NonlinearShallowWater2D.create", seabed, grid, BCS[bc]["thickness"]
            ),
            bc_type=bc,
            scheme=scheme,
        )
