"""Single-layer shallow water on a sphere (vector-invariant form), and its state.

∂ₜh = −∇·(h u), ∂ₜu = q (h v)‾ − (1/(R cos φ)) ∂_λP + ν Fᵘ − κ u and
∂ₜv = −q (h u)‾ − (1/R) ∂_φP + ν Fᵛ − κ v, with F the divergence of the strain,
q = (ζ + f)/h, f = 2Ω sin φ and P = K + g (h + b) over a seabed of height b.
"""

from __future__ import annotations

import operator
from typing import Any, ClassVar

import einx
import equinox as eqx
import jax.numpy as jnp
from geophysix.earth import SPHERE
from gridax import (
    BC,
    CField,
    Constant,
    Dirichlet,
    GridOps,
    Mask2D,
    Neumann,
    Periodic,
    SphericalCGrid2D,
    apply_mask,
    area_sum,
    fill_ghosts,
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
from sesmax_core.gfd import resolve_burger_spherical
from sesmax_core.validation import require_non_negative, require_positive
from sesmax_ocean._src.resolution import check_equatorial_deformation_radius
from sesmax_ocean._src.spherical._geometry import (
    latitudes,
    require_global_longitude,
    require_open_poles,
)
from sesmax_ocean._src.swm._shared import (
    POINTS,
    UPWIND,
    FreeSlip,
    above_seabed,
    corner_mean,
    filled_seabed,
    thickness_tendency,
    vortex_force,
    wrap,
)
from sesmax_ocean._src.terms import BottomDrag, SumOfTerms


# Periodic in longitude, solid walls with free slip in latitude.
_BAND = {
    "thickness": BC(x=Periodic(), y=Neumann()),
    "zonal_velocity": BC(x=Periodic(), y=Neumann()),
    "meridional_velocity": BC(x=Periodic(), y=Dirichlet(0.0)),
}
_WRAP = BC(x=Periodic())


class SphericalSWMState(State):
    """State for the spherical shallow water model.

    Attributes:
        thickness: The thickness h of the layer, at T-points.
        zonal_velocity: The zonal velocity u, at U-points.
        meridional_velocity: The meridional velocity v, at V-points.

    Examples:
        >>> import jax.numpy as jnp
        >>> from sesmax_ocean.spherical import SphericalSWMState
        >>> zeros = jnp.zeros((6, 10))
        >>> SphericalSWMState(
        ...     thickness=zeros + 1000.0,
        ...     zonal_velocity=zeros,
        ...     meridional_velocity=zeros,
        ... ).thickness.shape
        (6, 10)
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


class SphericalSWMParams(Params):
    """Differentiable parameters for the spherical shallow water model.

    Attributes:
        lateral_viscosity: The harmonic viscosity ν (m²/s).
        bottom_drag: The linear bottom drag κ (1/s).
        wind_amplitude: The amplitude τ₀ of the wind stress (m/s²).

    Examples:
        ``create`` builds them as leaves that ``jax.grad`` reaches:

        >>> import jax.numpy as jnp
        >>> from sesmax_ocean.spherical import SphericalSWM
        >>> model = SphericalSWM.create(nx=8, ny=4, bottom_drag=1e-7)
        >>> bool(jnp.isclose(model.params.bottom_drag, 1e-7))
        True
    """

    lateral_viscosity: Float[Array, ""]
    bottom_drag: Float[Array, ""]
    wind_amplitude: Float[Array, ""]


class SphericalSWMPhysConsts(PhysConsts):
    """Physical constants for the spherical shallow water model.

    Note the absence of ``f0`` and ``beta``. On a sphere the Coriolis
    parameter is a *field*, f(φ) = 2Ω sin φ, and its meridional gradient
    follows from the geometry rather than being a free constant, which is
    the whole point of leaving the β-plane.

    ``gravity``, ``omega`` and ``H0`` are array leaves that ``jax.grad``
    reaches. ``radius`` stays static: the grid's metric terms are built from
    it, and no step reads it from here, so as a leaf its gradient would be
    silently zero and a new value would change nothing. Rebuild the model to
    change the radius.

    Attributes:
        gravity: The gravitational acceleration g (m/s²).
        rotation_rate: The angular velocity Ω of the planet (rad/s).
        planet_radius: The radius R of the planet (m), static; the grid holds it.
        mean_depth: The mean depth H₀ of the layer (m).

    Examples:
        >>> from sesmax_ocean.spherical import SphericalSWMPhysConsts
        >>> consts = SphericalSWMPhysConsts(mean_depth=4000.0)
        >>> float(consts.mean_depth), consts.rotation_rate.shape
        (4000.0, ())
    """

    gravity: Float[Array, ""] = eqx.field(converter=jnp.asarray, default=9.81)
    rotation_rate: Float[Array, ""] = eqx.field(
        converter=jnp.asarray, default=SPHERE.rotation_rate
    )
    planet_radius: float = eqx.field(static=True, default=SPHERE.semi_major)
    mean_depth: Float[Array, ""] = eqx.field(converter=jnp.asarray, default=1000.0)


class SphericalSWMDiagnostics(Diagnostics):
    """Diagnostics for the spherical shallow water model.

    Integrals use the spherical cell area dA = R² cos φ Δλ Δφ rather than a
    uniform Δx Δy, so a conservation statement means the same thing at every
    latitude.

    Attributes:
        energy: ∫ (h K + ½ g h² + g h b) dA, the total energy.
        enstrophy: ∫ ½ q² h dA, the potential enstrophy.
        mass: ∫ h dA.
        cubic_casimir: ∫ q³ h dA, a Casimir of the PV.
        potential_vorticity: q = (ζ + f)/h, at X-points.
        relative_vorticity: ζ, at X-points.
        kinetic_energy_field: K = ½ (u² + v²), at T-points.

    Examples:
        A layer at rest has no relative vorticity:

        >>> import jax.numpy as jnp
        >>> from sesmax_ocean.spherical import SphericalSWM, SphericalSWMState
        >>> model = SphericalSWM.create(nx=8, ny=4)
        >>> h = jnp.full(model.grid.shape, 1000.0)
        >>> rest = SphericalSWMState(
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


class SphericalSWM(SumOfTerms):
    """Shallow water on a sphere, in vector-invariant form, on a C-grid.

    ∂ₜh = −∇·(h u),
    ∂ₜu = q (h v)‾ − (1/(R cos φ)) ∂_λP + ν Fᵘ − κ u,
    ∂ₜv = −q (h u)‾ − (1/R) ∂_φP + ν Fᵛ − κ v,
    with q = (ζ + f)/h the potential vorticity, P = K + g (h + b) the
    Bernoulli potential over a seabed of height b (zero unless given) and F the
    divergence of the strain, ∇²u on a plane (:meth:`friction`). Every
    horizontal derivative carries the spherical metric, the factor 1/(R cos φ) in
    longitude and 1/R in latitude, supplied by the grid.

    The Coriolis parameter is the full f(φ) = 2Ω sin φ, not a β-plane expansion
    about a reference latitude. The planetary vorticity gradient
    β = 2Ω cos φ / R is then implicit in the field and varies correctly from
    the equator to the pole.

    Attributes:
        params: Differentiable parameters.
        consts: Physical constants; all but ``radius`` are leaves that
            ``jax.grad`` reaches, and ``radius`` is static, since the grid
            holds it.
        grid: Spherical Arakawa C-grid.
        ops: gridax's operations on the grid and the mask.
        mask: Optional land/ocean mask (``None`` = all-ocean).
        sin_lat: sin φ at T-points; 2Ω times it is the Coriolis parameter,
            which the PV averages to its corners.
        free_slip: The potential vorticity on the walls and coasts.
        wind_stress_x: Normalised zonal wind-stress pattern.
        wind_stress_y: Normalised meridional wind-stress pattern.
        seabed: The height b of the seabed above the reference depth (m), at
            T-points with its ghosts filled, positive up (``None`` = flat).
        scheme: Scheme of the face values in the mass equation.

    Examples:
        A layer at rest stays at rest:

        >>> import jax.numpy as jnp
        >>> from sesmax_ocean.spherical import SphericalSWM, SphericalSWMState
        >>> model = SphericalSWM.create(nx=16, ny=8)
        >>> h = jnp.full(model.grid.shape, 1000.0)
        >>> rest = SphericalSWMState(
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

        The wind spins up the zonal flow:

        >>> windy = SphericalSWM.create(nx=16, ny=8, wind_amplitude=1e-6)
        >>> spun = windy.vector_field(0.0, windy.apply_boundary_conditions(rest))
        >>> bool(jnp.abs(spun.zonal_velocity).max() > 0.0)
        True
    """

    params: SphericalSWMParams
    consts: SphericalSWMPhysConsts
    grid: SphericalCGrid2D
    ops: GridOps
    mask: Mask2D | None
    sin_lat: Float[Array, "y x"]
    free_slip: FreeSlip
    wind_stress_x: Float[Array, "y x"]
    wind_stress_y: Float[Array, "y x"]
    seabed: Float[Array, "y x"] | None = None
    scheme: Scheme = eqx.field(static=True, default=UPWIND)

    @property
    def f_field(self) -> Float[Array, "y x"]:
        """The Coriolis parameter f = 2Ω sin φ at T-points, from ``consts``."""
        return 2.0 * self.consts.rotation_rate * self.sin_lat

    def _masked(self, field: Float[Array, "y x"], at: str) -> Float[Array, "y x"]:
        """``field`` zeroed on land at the given C-grid stagger."""
        return field if self.mask is None else apply_mask(field, self.mask, at=at)

    def _wrap(self, field: Any, at: str) -> Any:
        """``field`` with its ghosts filled on the periodic faces."""
        return wrap(field, self.grid, _WRAP, at)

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

    def friction(
        self, t: float, state: PyTree, args: PyTree | None = None
    ) -> SphericalSWMState:
        """The lateral friction ν F, the divergence of a stress on the sphere.

        With the tension D_T at T and the shear D_S at X, free of trace,

            D_T = (1/(R cos φ)) ∂_λu − (cos φ/R) ∂_φ(v / cos φ)
            D_S = (cos φ/R) ∂_φ(u / cos φ) + (1/(R cos φ)) ∂_λv
            Fᵘ = (1/(R cos φ)) ∂_λD_T + (1/(R cos² φ)) ∂_φ(cos² φ D_S)
            Fᵛ = (1/(R cos φ)) ∂_λD_S − (1/(R cos² φ)) ∂_φ(cos² φ D_T).

        On a plane it is ∇²u and ∇²v. The Laplacian of each component alone
        leaves out that the axes turn along a parallel, and so brakes a solid-body
        rotation, which has no strain. This one gives it no friction, keeps the
        angular momentum between the walls, and only removes kinetic energy.
        Walls and coasts are free slip: no flow through them and no shear on them.
        """
        grid = self.grid
        u = self._masked(values(state.zonal_velocity), "U")
        v = self._masked(values(state.meridional_velocity), "V")
        latitude = latitudes(grid)
        # cos φ on the rows of T and U, and on those of V and X
        cos_t = jnp.cos(latitude)
        cos_x = jnp.cos(latitude + 0.5 * grid.dlat)

        def slope(
            field: Float[Array, "y x"], axis: str, src: str, dst: str
        ) -> Float[Array, "y x"]:
            return self.ops.difference(field, axis=axis, src=src, dst=dst)

        # --- strain ---
        # u / cos φ, even about the walls, so that they have no shear
        turning = fill_ghosts(u / cos_t, grid, _BAND["zonal_velocity"], stagger="U")
        # D_T, at T
        tension = slope(u, "x", "U", "T") - cos_t * slope(v / cos_x, "y", "V", "T")
        tension = self._wrap(tension, "T")
        # D_S, at X, zero on the corners without four wet cells
        shear = cos_x * slope(turning, "y", "U", "X") + slope(v, "x", "V", "X")
        shear = self._wrap(shear, "X")

        # --- its divergence ---
        # Fᵘ, at U
        across = slope(cos_x**2 * shear, "y", "X", "U") / cos_t**2
        zonal = slope(tension, "x", "T", "U") + across
        # Fᵛ, at V
        along = slope(cos_t**2 * tension, "y", "T", "V") / cos_x**2
        meridional = slope(shear, "x", "X", "V") - along

        viscosity = self.params.lateral_viscosity
        return SphericalSWMState(
            thickness=each(jnp.zeros_like, state.thickness),
            zonal_velocity=placed(viscosity * zonal, state.zonal_velocity, "U"),
            meridional_velocity=placed(
                viscosity * meridional, state.meridional_velocity, "V"
            ),
        )

    def _mass_tendency(self, h: Any, u: Any, v: Any) -> Any:
        """−∇·(h u), with the boundary condition of h at the edge faces."""
        return thickness_tendency(
            self.ops, h, u, v, self.seabed, scheme=self.scheme, bc=_BAND["thickness"]
        )

    @property
    def terms(self) -> Term:
        """The right-hand side as a sum: dynamics + wind + viscosity + drag.

        Each piece is a property that reads the model's leaves, so a subclass
        replaces one law by overriding one property; ``vector_field`` holds the
        sum at the walls. The leaves are read as stored: on a model with
        constrained parameters, take ``paramax.unwrap(model).terms``.

        The dynamics and the friction are bound methods, so each term carries
        the whole model: priors and gradients go through the model
        (``priors(model)``, ``jax.grad`` with respect to ``model``), not through
        ``terms``, whose leaves repeat the model's.
        """
        return TermFn(self.dynamics) + self.wind + TermFn(self.friction) + self.drag

    def dynamics(
        self, t: float, state: PyTree, args: PyTree | None = None
    ) -> SphericalSWMState:
        """Mass, PV flux and pressure on the sphere: the resolved dynamics."""
        thickness, zonal, meridional = (
            state.thickness,
            state.zonal_velocity,
            state.meridional_velocity,
        )
        gravity = self.consts.gravity

        # --- mass ---
        # ∂ₜh = −∇·(h u), on the sphere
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

        # --- momentum, whose pressure gradients carry the spherical metric ---
        # (1/(R cos φ)) ∂_λP, at U
        slope_x = self.ops.difference(bernoulli, axis="x", src="T", dst="U")
        # (1/R) ∂_φP, at V
        slope_y = self.ops.difference(bernoulli, axis="y", src="T", dst="V")
        # ∂ₜu = q (h v)‾ − (1/(R cos φ)) ∂_λP
        zonal_tendency = each(operator.sub, turn_x, slope_x)
        # ∂ₜv = −q (h u)‾ − (1/R) ∂_φP
        meridional_tendency = each(operator.sub, turn_y, slope_y)
        return SphericalSWMState(
            thickness=thickness_tendency,
            zonal_velocity=zonal_tendency,
            meridional_velocity=meridional_tendency,
        )

    @property
    def wind(self) -> ForcingTerm:
        """The wind stress τ₀ (τˣ, τʸ), masked at its stagger.

        Every other operator here is masked, so an unmasked source would be
        the one thing giving dry U/V cells a velocity, and nothing projects it
        back out of the saved states.
        """
        amplitude = self.params.wind_amplitude
        # τ₀ τˣ, zero on dry U-points
        zonal_stress = amplitude * self._masked(self.wind_stress_x, "U")
        # τ₀ τʸ, zero on dry V-points
        meridional_stress = amplitude * self._masked(self.wind_stress_y, "V")
        stress = jnp.stack([zonal_stress, meridional_stress])
        forcing = ConstantForcing(stress)
        return ForcingTerm(
            forcing, place=add_vector_to(("zonal_velocity", "meridional_velocity"))
        )

    @property
    def drag(self) -> BottomDrag:
        """The linear bottom drag −κ u."""
        return BottomDrag(
            self.params.bottom_drag, fields=("zonal_velocity", "meridional_velocity")
        )

    def vector_field(
        self, t: float, state: PyTree, args: PyTree | None = None
    ) -> SphericalSWMState:
        """The tendency: the sum :attr:`terms`, held at the walls."""
        tendency = self.terms(t, state, args)
        # Hold the constrained rows fixed. ``apply_boundary_conditions``
        # zeroes the wall-normal v before each evaluation, but the
        # integrator projects only the RHS *input* (the returned and
        # saved states are not projected), so a nonzero ∂ₜv on those
        # rows would accumulate there and the snapshots would show
        # through-flow at a wall the model says is closed.
        meridional = fill_ghosts(
            tendency.meridional_velocity,
            self.grid,
            BC.wall_tendency("y"),
            stagger="V",
        )
        return SphericalSWMState(
            thickness=tendency.thickness,
            zonal_velocity=tendency.zonal_velocity,
            meridional_velocity=meridional,
        )

    def apply_boundary_conditions(self, state: PyTree) -> SphericalSWMState:
        """Periodic in longitude, solid walls in latitude.

        Longitude wraps because a lat-lon grid spanning the full globe
        is genuinely periodic there. Latitude does not: the poles are
        coordinate singularities, not a boundary the flow crosses, so
        the meridional velocity is set to zero at the northern and
        southern edges and thickness is given a zero-gradient condition.
        """
        return fill_ghosts(
            state,
            self.grid,
            SphericalSWMState(**_BAND),
            stagger=SphericalSWMState(**POINTS),
        )

    def diagnose(self, state: PyTree) -> SphericalSWMDiagnostics:
        """The area-weighted invariants, and the PV, vorticity and energy fields."""
        gravity = self.consts.gravity
        thickness, zonal, meridional = (
            values(state.thickness),
            values(state.zonal_velocity),
            values(state.meridional_velocity),
        )
        grid = self.grid

        # K = ½ (u² + v²), at T
        kinetic = kinetic_energy(zonal, meridional, grid)
        # ζ, at X
        relative_vorticity = self.ops.curl(zonal, meridional)
        # q = (ζ + f)/h, at X
        potential_vorticity = self.ops.sw_potential_vorticity(
            zonal, meridional, thickness, self.f_field
        )

        # The PV invariants live at X-points. The water a corner holds is a
        # quarter of h A from each cell around it, none from land or beyond a
        # wall, so the corners of a wall count half and those hold ∫ h dA in all.
        # Their q is that of the dynamics, f / h on walls and coasts.
        volume = self._masked(thickness * grid.area(at="T"), "T")
        volume = fill_ghosts(volume, grid, BC(x=Periodic(), y=Constant(0.0)))
        # one column of each pair that the period makes the same, both walls
        corners = (slice(None, -1), slice(1, -1))
        volume_at_x = corner_mean(volume)[corners]
        vorticity_at_x = self._potential_vorticity(zonal, meridional, thickness)
        vorticity_at_x = vorticity_at_x[corners]

        # ``kinetic_energy`` returns the *specific* energy K, so it has to
        # be weighted by the thickness before it can be added to the
        # potential term; otherwise the two have different units and the
        # kinetic part is undercounted by a factor of h.
        # h K + ½ g h²
        energy_density = thickness * kinetic + 0.5 * gravity * thickness**2
        if self.seabed is not None:
            # + g h b
            energy_density += gravity * thickness * self.seabed
        # ∫ (h K + ½ g h² + g h b) dA
        energy = area_sum(energy_density, grid)
        # ∫ ½ q² h dA
        enstrophy_density = volume_at_x * vorticity_at_x**2
        enstrophy = 0.5 * einx.sum("[y x]", enstrophy_density)
        # ∫ h dA
        mass = area_sum(thickness, grid)
        # ∫ q³ h dA
        casimir_density = volume_at_x * vorticity_at_x**3
        casimir = einx.sum("[y x]", casimir_density)

        return SphericalSWMDiagnostics(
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
        nx: int = 128,
        ny: int = 64,
        rossby: float,
        burger: float | None = None,
        froude: float | None = None,
        lamb: float | None = None,
        ekman: float = 0.0,
        ekman_lateral: float = 0.0,
        wind_hat: float = 0.0,
        lat_range: tuple[float, float] = (-80.0, 80.0),
        lon_range: tuple[float, float] = (0.0, 360.0),
        check_resolution: bool = True,
        **create_kw: Any,
    ) -> tuple[SphericalSWM, Scales]:
        """Build the model from dimensionless numbers instead of SI coefficients.

        The scale set is planetary (:meth:`sesmax_core.Scales.planetary`), with
        a = Ω = H = 1. The planet radius is the length scale and the rotation
        period the time scale, so T = 1/Ω = 1 and f₀ = 2Ω = 2; the velocity
        scale follows from the Rossby number as U = 2Ω a Ro = 2 Ro.

        The factor of two is not cosmetic. On a sphere the Coriolis parameter is
        f(φ) = 2Ω sin φ, so the quantity that plays the role of a Cartesian f₀
        is 2Ω, and the conventional spherical Rossby number is U/(2Ω a). Writing
        it that way keeps :attr:`Scales.rossby` the same U/(f₀ L) it is for
        every other family, at the cost of the twos in the list below, which
        gives each dimensionless number and what it sets in ``create``:

        - ``rossby``: Ro = U/(2Ω a), which sets U.
        - ``burger``: Bu = g H/(2Ω a)², which sets g = 4 Bu.
        - ``froude``: Fr = U/√(g H), which sets ``g`` through Bu.
        - ``lamb``: ε = 1/Bu, which sets g = 4/ε.
        - ``ekman``: κ/(2Ω), which sets ``bottom_drag``.
        - ``ekman_lateral``: ν/(2Ω a²), which sets ``lateral_viscosity``.
        - ``wind_hat``: τ̂ = τ₀/(2Ω U), which sets ``wind_amplitude``.

        The latitude range stays in degrees: it is a geometric choice,
        not a scale, and a nondimensional sphere is still a sphere.

        Args:
            nx: Interior cells in longitude.
            ny: Interior cells in latitude.
            rossby: The Rossby number Ro, which sets the velocity scale.
            burger: The Burger number Bu. Give exactly one of this,
                ``froude`` or ``lamb``.
            froude: The Froude number Fr, equivalent through Bu = (Ro/Fr)².
            lamb: The Lamb parameter ε = 4Ω² a²/(g H), the inverse Burger
                number and the usual spelling in the spherical literature.
            ekman: Linear bottom-drag Ekman number.
            ekman_lateral: Lateral-viscosity Ekman number.
            wind_hat: Dimensionless wind acceleration.
            lat_range: ``(lat_min, lat_max)`` in degrees.
            lon_range: ``(lon_min, lon_max)`` in degrees.
            check_resolution: Run the equatorial-deformation-radius
                guard and raise if the grid cannot span it. Set
                ``False`` only to build a deliberately coarse model.
            **create_kw: Forwarded to :meth:`create` (``wind_profile``,
                ``scheme``, ``mask``).

        Returns:
            ``(model, scales)`` with ``scales.kind == "planetary"``.

        Raises:
            ValueError: If an input is out of range, or if not exactly
                one of ``burger``, ``froude`` and ``lamb`` is given.
            AssertionFailedError: If ``check_resolution`` is set and the
                equatorial deformation radius is unresolved.

        Examples:
            >>> from sesmax_ocean.spherical import SphericalSWM
            >>> model, scales = SphericalSWM.from_nondimensional(
            ...     nx=128,
            ...     ny=64,
            ...     rossby=0.05,
            ...     lamb=10.0,
            ... )
            >>> scales.kind
            'planetary'
        """
        context = "SphericalSWM.from_nondimensional"
        require_positive(context, rossby=rossby)
        require_non_negative(
            context,
            ekman=ekman,
            ekman_lateral=ekman_lateral,
            wind_hat=wind_hat,
        )
        bu = resolve_burger_spherical(context, burger, froude, lamb, rossby)

        # Unit scales: a = Ω = H₀ = 1, so f₀ = 2 and U = 2 Ro. Rate
        # coefficients carry one factor of f₀; the wind is an
        # acceleration and so carries f₀ U.
        f0 = 2.0
        # U = f₀ Ro
        velocity = f0 * rossby
        # g = f₀² Bu
        gravity = f0**2 * bu
        # ν = f₀ Ek_lateral, κ = f₀ Ek, τ₀ = τ̂ f₀ U
        viscosity = f0 * ekman_lateral
        drag = f0 * ekman
        wind_amplitude = wind_hat * f0 * velocity
        model = SphericalSWM.create(
            nx=nx,
            ny=ny,
            lon_range=lon_range,
            lat_range=lat_range,
            planet_radius=1.0,
            rotation_rate=1.0,
            g=gravity,
            mean_depth=1.0,
            lateral_viscosity=viscosity,
            bottom_drag=drag,
            wind_amplitude=wind_amplitude,
            **create_kw,
        )
        scales = Scales.planetary(a=1.0, Omega=1.0, H=1.0, rossby=rossby, g=gravity)

        if check_resolution:
            check_equatorial_deformation_radius(None, model)

        return model, scales

    @staticmethod
    def create(
        nx: int = 128,
        ny: int = 64,
        lon_range: tuple[float, float] = (0.0, 360.0),
        lat_range: tuple[float, float] = (-80.0, 80.0),
        planet_radius: float = SPHERE.semi_major,
        rotation_rate: float = SPHERE.rotation_rate,
        g: float = 9.81,
        mean_depth: float = 1000.0,
        lateral_viscosity: float = 0.0,
        bottom_drag: float = 0.0,
        wind_amplitude: float = 0.0,
        wind_profile: str = "zonal",
        scheme: Scheme = UPWIND,
        mask: Mask2D | None = None,
        seabed: Float[Array, "y x"] | None = None,
        wind_stress_x: Float[Array, "y x"] | None = None,
        wind_stress_y: Float[Array, "y x"] | None = None,
    ) -> SphericalSWM:
        """Convenience factory.

        Args:
            nx: Interior cells in longitude.
            ny: Interior cells in latitude.
            lon_range: ``(lon_min, lon_max)`` in degrees.
            lat_range: ``(lat_min, lat_max)`` in degrees.
            planet_radius: The radius R of the planet (m).
            rotation_rate: The angular velocity Ω of the planet (rad/s).
            g: The gravitational acceleration g (m/s²).
            mean_depth: The mean depth H₀ of the layer (m).
            lateral_viscosity: The harmonic viscosity ν (m²/s).
            bottom_drag: The linear bottom drag κ (1/s).
            wind_amplitude: The amplitude τ₀ of the wind stress (m/s²).
            wind_profile: ``"zonal"`` gives the zonal stress τˣ = −cos 2φ
                (trades and westerlies); ``"none"`` gives no pattern.
            scheme: Scheme of the face values in the mass equation.
            mask: Optional land/ocean mask.
            seabed: The height b of the seabed (m), positive up from the depth
                ``mean_depth``, on every point of the grid, as
                :func:`~sesmax_ocean.initial_conditions.gaussian_mountain` gives
                it (``None`` = flat). With one the rotation takes the scheme
                of Arakawa and Lamb (1981), so a seabed of zero is not ``None``
                to the last digit. The water at rest is then H₀ − b
                thick. It has to stay under water, which is not checked, and
                the deepest water sets the stable step.
            wind_stress_x: Precomputed zonal stress pattern on the
                model grid, overriding ``wind_profile``. For a scenario
                that supplies its own forcing field rather than one of
                the analytic profiles.
            wind_stress_y: Precomputed meridional stress pattern.

        Returns:
            A ``SphericalSWM`` instance.

        Raises:
            GeometryError: If ``lon_range`` is not the whole globe,
                ``lat_range`` reaches a pole, or ``seabed`` has another shape
                than the grid.

        Examples:
            >>> from sesmax_ocean.spherical import SphericalSWM
            >>> SphericalSWM.create(nx=16, ny=8).grid.shape
            (10, 18)

            The longitudes must close on themselves:

            >>> build = SphericalSWM.create
            >>> build(lon_range=(0.0, 90.0))  # doctest: +IGNORE_EXCEPTION_DETAIL
            Traceback (most recent call last):
            ...
            GeometryError: SphericalSWM.create: lon_range=(0.0, 90.0) spans 90 degrees
        """
        context = "SphericalSWM.create"
        require_global_longitude(context, lon_range)
        require_open_poles(context, lat_range)
        grid = SphericalCGrid2D.from_interior(
            nx, ny, lon_range, lat_range, R=planet_radius
        )

        params = SphericalSWMParams(
            lateral_viscosity=as_parameter(lateral_viscosity),
            bottom_drag=as_parameter(bottom_drag),
            wind_amplitude=as_parameter(wind_amplitude),
        )
        consts = SphericalSWMPhysConsts(
            gravity=g,
            rotation_rate=rotation_rate,
            planet_radius=planet_radius,
            mean_depth=mean_depth,
        )

        latitude = latitudes(grid)
        sin_lat = jnp.sin(latitude)
        # f = 2Ω sin φ at T-points; the PV averages it to the corners, as it
        # does the thickness.
        coriolis = 2.0 * rotation_rate * sin_lat

        if wind_stress_x is None:
            if wind_profile == "none":
                wind_stress_x = jnp.zeros_like(latitude)
            else:
                # τˣ = −cos 2φ: the trades and the westerlies, eastward at
                # mid-latitudes and westward at the equator and the poles.
                wind_stress_x = -jnp.cos(2.0 * latitude)
        else:
            wind_stress_x = jnp.asarray(wind_stress_x)
        wind_stress_y = (
            jnp.zeros_like(latitude)
            if wind_stress_y is None
            else jnp.asarray(wind_stress_y)
        )

        return SphericalSWM(
            params=params,
            consts=consts,
            grid=grid,
            ops=GridOps(grid, mask),
            mask=mask,
            sin_lat=sin_lat,
            free_slip=FreeSlip.build(
                grid, mask, _BAND["thickness"], coriolis, walls="y"
            ),
            wind_stress_x=wind_stress_x,
            wind_stress_y=wind_stress_y,
            seabed=filled_seabed(context, seabed, grid, _BAND["thickness"]),
            scheme=scheme,
        )
