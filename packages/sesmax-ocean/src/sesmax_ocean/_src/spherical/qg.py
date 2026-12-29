"""Barotropic quasi-geostrophic flow on a sphere: the model, its state and diagnostics.

∂ₜq = −∇·((q + f) u) + ν ∇²q − κ q + τ₀ F, with f = 2Ω sin φ, the flow
u = (−(1/R) ∂_φψ, (1/(R cos φ)) ∂_λψ) and ψ from ∇²ψ = q on the sphere.
"""

from __future__ import annotations

from typing import Any, ClassVar

import equinox as eqx
import gaussx_linalg
import jax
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
    area_weights,
    embed,
    fill_ghosts,
    interior,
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
from sesmax_core.fields import placed, values
from sesmax_core.forcing import ConstantForcing, ForcingTerm, add_to
from sesmax_core.validation import require_non_negative, require_positive
from sesmax_ocean._src.spherical._geometry import (
    latitudes,
    require_global_longitude,
    require_open_poles,
)
from sesmax_ocean._src.swm._shared import UPWIND
from sesmax_ocean._src.terms import BottomDrag, LateralViscosity, SumOfTerms


# Periodic in longitude; zero on the wall of a streamfunction, which lies between
# the last cell centre and its ghost.
_STREAMFUNCTION = BC(x=Periodic(), y=Dirichlet(0.0))
_WRAP = BC(x=Periodic())
#: The tendency of the vorticity on the polar rows, which hold still.
_STILL = BC(y=Constant(0.0))
# No flux of vorticity through the walls.
_FLAT = BC(x=Periodic(), y=Neumann())


class SphericalQGState(State):
    """State for the spherical barotropic QG model.

    Attributes:
        potential_vorticity: The relative vorticity q at T-points, with the ghost
            ring. The streamfunction ψ is recovered on the fly by inverting the
            spherical Laplacian, so it is not carried.

    Examples:
        >>> import jax.numpy as jnp
        >>> from sesmax_ocean.spherical import SphericalQGState
        >>> SphericalQGState(
        ...     potential_vorticity=jnp.zeros((6, 10))
        ... ).potential_vorticity.shape
        (6, 10)
    """

    #: ``StateAffine`` scales a field by its kind, which the name no longer gives.
    scale_kinds: ClassVar[dict[str, str]] = {"potential_vorticity": "vorticity"}

    potential_vorticity: Float[Array, "y x"] | CField


class SphericalQGParams(Params):
    """Differentiable parameters for the spherical QG model.

    Attributes:
        lateral_viscosity: The harmonic viscosity ν (m²/s).
        bottom_drag: The linear bottom drag κ (1/s).
        wind_amplitude: The amplitude τ₀ of the curl of the wind stress (1/s²).

    Examples:
        ``create`` builds them as leaves that ``jax.grad`` reaches:

        >>> import jax.numpy as jnp
        >>> from sesmax_ocean.spherical import SphericalQG
        >>> model = SphericalQG.create(nx=8, ny=4, bottom_drag=1e-7)
        >>> bool(jnp.isclose(model.params.bottom_drag, 1e-7))
        True
    """

    lateral_viscosity: Float[Array, ""]
    bottom_drag: Float[Array, ""]
    wind_amplitude: Float[Array, ""]


class SphericalQGPhysConsts(PhysConsts):
    """Physical constants for the spherical QG model.

    ``omega`` is an array leaf that ``jax.grad`` reaches. ``radius`` stays
    static: the grid's metric terms are built from it, and no step reads it
    from here, so as a leaf its gradient would be silently zero and a new value
    would change nothing. Rebuild the model to change the radius.

    Attributes:
        rotation_rate: The angular velocity Ω of the planet (rad/s).
        planet_radius: The radius R of the planet (m), static; the grid holds it.

    Examples:
        >>> from sesmax_ocean.spherical import SphericalQGPhysConsts
        >>> consts = SphericalQGPhysConsts(rotation_rate=1.0, planet_radius=1.0)
        >>> float(consts.rotation_rate), consts.planet_radius
        (1.0, 1.0)
    """

    rotation_rate: Float[Array, ""] = eqx.field(
        converter=jnp.asarray, default=SPHERE.rotation_rate
    )
    planet_radius: float = eqx.field(static=True, default=SPHERE.semi_major)


class SphericalQGDiagnostics(Diagnostics):
    """Diagnostics for the spherical QG model.

    Attributes:
        kinetic_energy: ∫ ½ (u² + v²) dA.
        enstrophy: ∫ ½ q² dA.
        circulation: ∫ q dA.
        streamfunction: The streamfunction ψ recovered at T-points.
        relative_vorticity: The vorticity q of the state.

    Examples:
        A sphere at rest has no energy:

        >>> import jax.numpy as jnp
        >>> from sesmax_ocean.spherical import SphericalQG, SphericalQGState
        >>> model = SphericalQG.create(nx=8, ny=4)
        >>> rest = SphericalQGState(potential_vorticity=jnp.zeros(model.grid.shape))
        >>> diagnostics = model.diagnose(rest)
        >>> float(diagnostics.kinetic_energy), sorted(diagnostics.invariants())
        (0.0, ['circulation', 'enstrophy', 'kinetic_energy'])
    """

    kinetic_energy: Float[Array, ""]
    enstrophy: Float[Array, ""]
    circulation: Float[Array, ""]
    streamfunction: Float[Array, "y x"]
    relative_vorticity: Float[Array, "y x"]

    def invariants(self) -> dict[str, Float[Array, ""]]:
        """Kinetic energy, enstrophy and circulation."""
        return {
            "kinetic_energy": self.kinetic_energy,
            "enstrophy": self.enstrophy,
            "circulation": self.circulation,
        }


class SphericalQG(SumOfTerms):
    """Barotropic quasi-geostrophic flow on a sphere.

    It advects the absolute vorticity q + f by the non-divergent flow recovered
    from the streamfunction:
    ∂ₜq = −∇·((q + f) u) + ν ∇²q − κ q + τ₀ F,
    with u = −(1/R) ∂_φψ, v = (1/(R cos φ)) ∂_λψ and ψ from ∇²ψ = q.

    The planetary vorticity gradient is not a constant here. Advecting the
    *absolute* vorticity q + f(φ) with f = 2Ω sin φ reproduces
    β = 2Ω cos φ / R implicitly, so it varies from its maximum at the equator
    to zero at the poles rather than being frozen at a reference latitude.

    The inversion is iterative. The spherical Laplacian is not diagonal in any
    transform a lat-lon grid affords (the cos φ metric couples latitudes), so
    the DST route the Cartesian model uses does not apply, and the elliptic
    problem is solved by conjugate gradients against the masked spherical
    Laplacian.

    Attributes:
        params: Differentiable parameters.
        consts: Physical constants; ``omega`` is a leaf that ``jax.grad``
            reaches and ``radius`` is static, since the grid holds it.
        grid: Spherical Arakawa C-grid.
        ops: gridax's operations on the grid and the mask.
        mask: Optional land/ocean mask (``None`` = all-ocean).
        sin_lat: sin φ at T-points; 2Ω times it is the Coriolis parameter.
        wind_forcing: Normalised wind-stress-curl pattern.
        scheme: Scheme of the advective face values.
        cg_tol: Convergence tolerance for the PV inversion, used for
            both the relative and the absolute criterion. The default
            is chosen for float32: a tighter absolute tolerance never
            trips, and CG runs to its step cap.
        cg_max_steps: Iteration cap for the PV inversion.

    Examples:
        A sphere at rest stays at rest:

        >>> import jax.numpy as jnp
        >>> from sesmax_ocean.spherical import SphericalQG, SphericalQGState
        >>> model = SphericalQG.create(nx=16, ny=8)
        >>> rest = SphericalQGState(potential_vorticity=jnp.zeros(model.grid.shape))
        >>> tendency = model.vector_field(0.0, rest).potential_vorticity
        >>> tendency.shape, float(jnp.abs(tendency).max())
        ((10, 18), 0.0)

        The wind spins it up away from the polar walls:

        >>> windy = SphericalQG.create(nx=16, ny=8, wind_amplitude=1e-12)
        >>> spun = windy.vector_field(0.0, rest).potential_vorticity
        >>> bool(jnp.abs(spun).max() > 0.0), float(jnp.abs(spun[0]).max())
        (True, 0.0)
    """

    params: SphericalQGParams
    consts: SphericalQGPhysConsts
    grid: SphericalCGrid2D
    ops: GridOps
    mask: Mask2D | None
    sin_lat: Float[Array, "y x"]
    wind_forcing: Float[Array, "y x"]
    scheme: Scheme = eqx.field(static=True, default=UPWIND)
    cg_tol: float = eqx.field(static=True, default=1e-6)
    cg_max_steps: int = eqx.field(static=True, default=500)

    @property
    def f_field(self) -> Float[Array, "y x"]:
        """The Coriolis parameter f = 2Ω sin φ at T-points, from ``consts``."""
        return 2.0 * self.consts.rotation_rate * self.sin_lat

    def _masked(self, field: Float[Array, "y x"]) -> Float[Array, "y x"]:
        """``field`` zeroed on land at T-points."""
        return field if self.mask is None else apply_mask(field, self.mask, at="T")

    def laplacian(self, psi: Float[Array, "y x"]) -> Float[Array, "y x"]:
        """∇²ψ, the spherical Laplacian of a field at T-points.

        Examples:
            A uniform field has no Laplacian:

            >>> import jax.numpy as jnp
            >>> from sesmax_ocean.spherical import SphericalQG
            >>> model = SphericalQG.create(nx=8, ny=4)
            >>> flat = model.laplacian(jnp.ones(model.grid.shape))
            >>> bool(jnp.allclose(flat[1:-1, 1:-1], 0.0))
            True
        """
        return self.ops.laplacian(psi, at="T")

    def _expand(self, unknowns: Float[Array, "inner_y inner_x"]) -> Float[Array, "y x"]:
        """Place interior unknowns into a full field with its ghost ring.

        Longitude wraps. The polar ghost rows are filled
        *antisymmetrically*, ψ_ghost = −ψ_adjacent: this grid is
        cell-centred, so the wall lies on the face between the ghost
        centre and the first interior centre, and it is their average
        that the boundary condition constrains. Zeroing the ghost centre
        instead would put ψ = 0 half a cell outside the wall, shifting
        the stencil and leaving the recovered flow free to cross it. It
        removes the constant null space just the same, so CG is still
        happy.
        """
        full = embed(unknowns, self.grid)
        return fill_ghosts(full, self.grid, _STREAMFUNCTION, stagger="T")

    def invert_pv(self, q: Float[Array, "y x"]) -> Float[Array, "y x"]:
        """Recover the streamfunction from the vorticity: ∇²ψ = q.

        Three things have to be arranged before conjugate gradients
        will touch this problem, and each was found by it refusing to:

        **The unknowns are the interior only,** with ψ = 0 on the
        polar ghost rows and longitude wrapping. A Laplacian over the
        whole array has zero rows on the ghost ring and a constant null
        space; the Dirichlet condition removes both, and it is the
        physically right one — no flow through the polar walls, with the
        gauge pinned.

        **The operator is area-weighted.** The spherical Laplacian is
        self-adjoint in the area-weighted inner product, not the
        Euclidean one CG assumes: measured directly, the bare operator
        is 15% asymmetric, while A ∇² is symmetric to machine
        precision and negative definite. CG on the bare operator does
        not converge to anything.

        **The right-hand side is normalised.** With an Earth-radius
        grid the weighted residual sits around 1e-13, and CG's
        internal inner products then underflow float32. Solving the
        unit-norm system and rescaling afterwards is exact, since the
        operator is linear.

        **The vorticity on land is dropped.** The masked Laplacian is zero
        on land, so a right-hand side with vorticity there has no solution,
        and CG on it diverges: noise of 1e-6 on an island gave a
        streamfunction of 1e239.

        Args:
            q: Relative vorticity at T-points.

        Returns:
            Streamfunction at T-points, zero on the polar boundary.

        Examples:
            No vorticity, no streamfunction:

            >>> import jax.numpy as jnp
            >>> from sesmax_ocean.spherical import SphericalQG
            >>> model = SphericalQG.create(nx=8, ny=4)
            >>> psi = model.invert_pv(jnp.zeros(model.grid.shape))
            >>> psi.shape, float(jnp.abs(psi).max())
            ((6, 10), 0.0)
        """
        # A, the cell areas of the unknowns
        weights = interior(area_weights(self.grid), self.grid)

        def matvec(
            psi: Float[Array, "inner_y inner_x"],
        ) -> Float[Array, "inner_y inner_x"]:
            # A ∇²ψ, on the unknowns
            laplacian = self.laplacian(self._expand(psi))
            return weights * interior(laplacian, self.grid)

        # b = A q, with no vorticity on land
        rhs = weights * interior(self._masked(q), self.grid)
        # ‖b‖, a unit for the tolerance of CG. ψ is linear in b, so it does not
        # depend on the unit, and no gradient goes through it: that of the norm
        # is NaN at b = 0. One for b = 0, where b / ‖b‖ would be 0/0.
        norm = jax.lax.stop_gradient(jnp.linalg.norm(rhs))
        scale = jnp.where(norm == 0.0, 1.0, norm)
        operator = gaussx_linalg.as_linear_operator(
            matvec,
            in_structure=jax.ShapeDtypeStruct(rhs.shape, rhs.dtype),
            negative_definite=True,
        )
        solver = gaussx_linalg.CGSolver(
            rtol=self.cg_tol, atol=self.cg_tol, max_steps=self.cg_max_steps
        )
        # A ∇²ψ̂ = b / ‖b‖
        solution, _ = gaussx_linalg.linear_solve_with_info(
            operator, rhs / scale, solver=solver
        )
        # ψ = ‖b‖ ψ̂
        return self._expand(solution * scale)

    def velocities(
        self, psi: Float[Array, "y x"]
    ) -> tuple[Float[Array, "y x"], Float[Array, "y x"]]:
        """The non-divergent velocity of the streamfunction.

        u = −(1/R) ∂_φψ at U-points and v = (1/(R cos φ)) ∂_λψ at V-points,
        from ψ averaged to the corners. It is zero on the walls, so no flow
        crosses them, and the discrete divergence vanishes.

        Args:
            psi: Streamfunction at T-points, with its ghosts filled.

        Returns:
            ``(u, v)`` on their staggered points.

        Examples:
            A uniform streamfunction carries no flow:

            >>> import jax.numpy as jnp
            >>> from sesmax_ocean.spherical import SphericalQG
            >>> model = SphericalQG.create(nx=8, ny=4)
            >>> u, v = model.velocities(jnp.ones(model.grid.shape))
            >>> float(jnp.abs(u[1:-1, 1:-1]).max()), u.shape
            (0.0, (6, 10))
        """
        # (u, v) = (−(1/R) ∂_φψ, (1/(R cos φ)) ∂_λψ)
        zonal, meridional = self.ops.grad_perp(psi, at="T")
        return (
            fill_ghosts(zonal, self.grid, _WRAP, stagger="U"),
            fill_ghosts(meridional, self.grid, _WRAP, stagger="V"),
        )

    def _advection(
        self,
        q: Float[Array, "y x"],
        u: Float[Array, "y x"],
        v: Float[Array, "y x"],
    ) -> Float[Array, "y x"]:
        """−∇·(q u), with no flux through the walls."""
        return self.ops.advect(q, u, v, scheme=self.scheme, bc=_FLAT)

    def _laplacian_of_vorticity(self, q: Any) -> Any:
        """The Laplacian of the vorticity, with no flux through the walls."""
        filled = fill_ghosts(q, self.grid, _FLAT, stagger="T")
        # ∇²q
        return self.ops.laplacian(filled, at="T")

    @property
    def terms(self) -> Term:
        """The right-hand side as a sum: dynamics + wind + viscosity + drag.

        Each piece is a property that reads the model's leaves, so a subclass
        replaces one law by overriding one property; ``vector_field`` holds the
        sum at the polar walls. The leaves are read as stored: on a model with
        constrained parameters, take ``paramax.unwrap(model).terms``.

        The dynamics and the Laplacian are bound methods, so each term carries
        the whole model: priors and gradients go through the model
        (``priors(model)``, ``jax.grad`` with respect to ``model``), not through
        ``terms``, whose leaves repeat the model's.
        """
        return TermFn(self.dynamics) + self.wind + self.viscosity + self.drag

    def dynamics(
        self, t: float, state: PyTree, args: PyTree | None = None
    ) -> SphericalQGState:
        """The advection of the absolute vorticity, where β comes from."""
        vorticity = values(state.potential_vorticity)
        # ψ from ∇²ψ = q
        streamfunction = self.invert_pv(vorticity)
        zonal, meridional = self.velocities(streamfunction)
        # q + f
        absolute = vorticity + self.f_field
        # −∇·((q + f) u)
        advection = self._advection(absolute, zonal, meridional)
        return SphericalQGState(
            potential_vorticity=placed(advection, state.potential_vorticity, "T")
        )

    @property
    def wind(self) -> ForcingTerm:
        """The wind, τ₀ F, masked at T-points.

        Like every other operator here: an unmasked source would inject
        vorticity over land, and nothing projects it back out of the saved
        state.
        """
        # τ₀ F, zero on land
        curl = self.params.wind_amplitude * self._masked(self.wind_forcing)
        return ForcingTerm(ConstantForcing(curl), place=add_to("potential_vorticity"))

    @property
    def viscosity(self) -> LateralViscosity:
        """The lateral viscosity ν ∇²q, with the metric of the sphere."""
        return LateralViscosity(
            self.params.lateral_viscosity,
            self._laplacian,
            fields=(("potential_vorticity", "T"),),
        )

    @property
    def drag(self) -> BottomDrag:
        """The linear bottom drag on the vorticity, −κ q."""
        return BottomDrag(self.params.bottom_drag, fields=("potential_vorticity",))

    def _laplacian(self, q: Any, at: str) -> Any:
        """The Laplacian of the viscosity, :meth:`_laplacian_of_vorticity`."""
        return self._laplacian_of_vorticity(q)

    def vector_field(
        self, t: float, state: PyTree, args: PyTree | None = None
    ) -> SphericalQGState:
        """The tendency of the vorticity, the sum :attr:`terms`."""
        # Same reason as the shallow-water model: the polar rows carry
        # a Dirichlet condition that the integrator does not reapply to
        # the returned state, so the tendency there has to be zero for
        # the condition to survive a step.
        tendency = self.terms(t, state, args).potential_vorticity
        return SphericalQGState(
            potential_vorticity=fill_ghosts(tendency, self.grid, _STILL, stagger="T")
        )

    def apply_boundary_conditions(self, state: PyTree) -> SphericalQGState:
        """Periodic in longitude, zero vorticity on the polar edges."""
        inside = interior(state.potential_vorticity, self.grid)
        vorticity = embed(inside, self.grid)
        filled = fill_ghosts(vorticity, self.grid, _WRAP, stagger="T")
        return SphericalQGState(potential_vorticity=filled)

    def diagnose(self, state: PyTree) -> SphericalQGDiagnostics:
        """The area-weighted energy, enstrophy and circulation."""
        vorticity = values(state.potential_vorticity)
        streamfunction = self.invert_pv(vorticity)
        zonal, meridional = self.velocities(streamfunction)

        zonal_at_t = self.ops.interpolate(zonal, src="U", dst="T")
        meridional_at_t = self.ops.interpolate(meridional, src="V", dst="T")
        # ∫ ½ (u² + v²) dA
        kinetic = 0.5 * area_sum(zonal_at_t**2 + meridional_at_t**2, self.grid)
        # ∫ ½ q² dA
        enstrophy = 0.5 * area_sum(vorticity**2, self.grid)
        # ∫ q dA
        circulation = area_sum(vorticity, self.grid)

        return SphericalQGDiagnostics(
            kinetic_energy=kinetic,
            enstrophy=enstrophy,
            circulation=circulation,
            streamfunction=streamfunction,
            relative_vorticity=vorticity,
        )

    @staticmethod
    def from_nondimensional(
        *,
        nx: int = 128,
        ny: int = 64,
        rossby: float,
        ekman: float = 0.0,
        ekman_lateral: float = 0.0,
        wind_hat: float = 0.0,
        lat_range: tuple[float, float] = (-80.0, 80.0),
        lon_range: tuple[float, float] = (0.0, 360.0),
        **create_kw: Any,
    ) -> tuple[SphericalQG, Scales]:
        """Build the model from dimensionless numbers instead of SI coefficients.

        The scale set is planetary (:meth:`sesmax_core.Scales.planetary`), with
        a = Ω = 1, so T = 1/Ω = 1, f₀ = 2Ω = 2 and U = 2Ω a Ro = 2 Ro. The
        vorticity the state carries is then O(U/a) = O(2 Ro). The dimensionless
        numbers and what each sets in ``create``:

        - ``rossby``: Ro = U/(2Ω a), which sets U.
        - ``ekman``: κ/(2Ω), which sets ``bottom_drag``.
        - ``ekman_lateral``: ν/(2Ω a²), which sets ``lateral_viscosity``.
        - ``wind_hat``: τ̂ = a τ₀/(2Ω U), which sets ``wind_amplitude``.

        There is no Burger number here and no ``g``: the barotropic QG
        model is rigid-lid, so it has no gravity wave and no
        deformation radius to resolve. The stratification knobs belong
        to :class:`SphericalSWM`.

        Neither is there a ``beta_hat``. On a sphere the planetary
        vorticity gradient is fixed by the geometry, β = 2Ω cos φ / a,
        which is 2 cos φ in these units, so it is not a free
        dimensionless number the way it is on a β-plane.

        Args:
            nx: Interior cells in longitude.
            ny: Interior cells in latitude.
            rossby: The Rossby number Ro, which sets the velocity scale.
            ekman: Linear bottom-drag Ekman number.
            ekman_lateral: Lateral-viscosity Ekman number.
            wind_hat: Dimensionless wind-stress-curl amplitude.
            lat_range: ``(lat_min, lat_max)`` in degrees.
            lon_range: ``(lon_min, lon_max)`` in degrees.
            **create_kw: Forwarded to :meth:`create` (``wind_profile``,
                ``scheme``, ``mask``, ``cg_tol``, ``cg_max_steps``).

        Returns:
            ``(model, scales)`` with ``scales.kind == "planetary"``.

        Raises:
            ValueError: If a dimensionless input is out of range.

        Examples:
            >>> from sesmax_ocean.spherical import SphericalQG
            >>> model, scales = SphericalQG.from_nondimensional(
            ...     nx=64,
            ...     ny=32,
            ...     rossby=0.05,
            ...     ekman=0.01,
            ... )
            >>> scales.kind
            'planetary'
        """
        context = "SphericalQG.from_nondimensional"
        require_positive(context, rossby=rossby)
        require_non_negative(
            context,
            ekman=ekman,
            ekman_lateral=ekman_lateral,
            wind_hat=wind_hat,
        )

        # Unit scales: a = Ω = 1, so f₀ = 2 and U = 2 Ro. The wind
        # enters as a vorticity tendency, so it carries f₀ U/a rather
        # than the f₀ U of a momentum forcing.
        f0 = 2.0
        # U / a = f₀ Ro
        vorticity_scale = f0 * rossby
        # ν = f₀ Ek_lateral, κ = f₀ Ek, τ₀ = τ̂ f₀ U/a
        viscosity = f0 * ekman_lateral
        drag = f0 * ekman
        wind_amplitude = wind_hat * f0 * vorticity_scale
        model = SphericalQG.create(
            nx=nx,
            ny=ny,
            lon_range=lon_range,
            lat_range=lat_range,
            planet_radius=1.0,
            rotation_rate=1.0,
            lateral_viscosity=viscosity,
            bottom_drag=drag,
            wind_amplitude=wind_amplitude,
            **create_kw,
        )
        scales = Scales.planetary(a=1.0, Omega=1.0, H=1.0, rossby=rossby)
        return model, scales

    @staticmethod
    def create(
        nx: int = 128,
        ny: int = 64,
        lon_range: tuple[float, float] = (0.0, 360.0),
        lat_range: tuple[float, float] = (-80.0, 80.0),
        planet_radius: float = SPHERE.semi_major,
        rotation_rate: float = SPHERE.rotation_rate,
        lateral_viscosity: float = 0.0,
        bottom_drag: float = 0.0,
        wind_amplitude: float = 0.0,
        wind_profile: str = "zonal",
        scheme: Scheme = UPWIND,
        mask: Mask2D | None = None,
        cg_tol: float = 1e-6,
        cg_max_steps: int = 500,
        wind_forcing: Float[Array, "y x"] | None = None,
    ) -> SphericalQG:
        """Convenience factory.

        Args:
            nx: Interior cells in longitude.
            ny: Interior cells in latitude.
            lon_range: ``(lon_min, lon_max)`` in degrees.
            lat_range: ``(lat_min, lat_max)`` in degrees.
            planet_radius: The radius R of the planet (m).
            rotation_rate: The angular velocity Ω of the planet (rad/s).
            lateral_viscosity: The harmonic viscosity ν (m²/s).
            bottom_drag: The linear bottom drag κ (1/s).
            wind_amplitude: The amplitude τ₀ of the curl of the wind
                stress (1/s²).
            wind_profile: ``"zonal"`` gives the curl F = −sin 2φ;
                ``"none"`` gives no pattern.
            scheme: Scheme of the advective face values.
            mask: Optional land/ocean mask.
            cg_tol: Convergence tolerance for the PV inversion, used for
                both the relative and the absolute criterion. The default
                is chosen for float32: a tighter absolute tolerance never
                trips, and CG runs to its step cap.
            cg_max_steps: Iteration cap for the PV inversion.
            wind_forcing: Precomputed wind-stress-curl pattern on the
                model grid, overriding ``wind_profile``. For a scenario
                that supplies its own forcing field.

        Returns:
            A ``SphericalQG`` instance.

        Raises:
            GeometryError: If ``lon_range`` is not the whole globe, or
                ``lat_range`` reaches a pole.

        Examples:
            >>> from sesmax_ocean.spherical import SphericalQG
            >>> SphericalQG.create(nx=16, ny=8).grid.shape
            (10, 18)

            A band must stop short of the poles:

            >>> SphericalQG.create(
            ...     lat_range=(-90.0, 90.0)
            ... )  # doctest: +IGNORE_EXCEPTION_DETAIL
            Traceback (most recent call last):
            ...
            GeometryError: SphericalQG.create: lat_range=(-90.0, 90.0) reaches a pole
        """
        context = "SphericalQG.create"
        require_global_longitude(context, lon_range)
        require_open_poles(context, lat_range)
        grid = SphericalCGrid2D.from_interior(
            nx, ny, lon_range, lat_range, R=planet_radius
        )

        params = SphericalQGParams(
            lateral_viscosity=as_parameter(lateral_viscosity),
            bottom_drag=as_parameter(bottom_drag),
            wind_amplitude=as_parameter(wind_amplitude),
        )
        consts = SphericalQGPhysConsts(
            rotation_rate=rotation_rate, planet_radius=planet_radius
        )

        latitude = latitudes(grid)
        sin_lat = jnp.sin(latitude)
        if wind_forcing is not None:
            wind_forcing = jnp.asarray(wind_forcing)
        elif wind_profile == "none":
            wind_forcing = jnp.zeros_like(latitude)
        else:
            # F = −sin 2φ
            wind_forcing = -jnp.sin(2.0 * latitude)

        return SphericalQG(
            params=params,
            consts=consts,
            grid=grid,
            ops=GridOps(grid, mask),
            mask=mask,
            sin_lat=sin_lat,
            wind_forcing=wind_forcing,
            scheme=scheme,
            cg_tol=cg_tol,
            cg_max_steps=cg_max_steps,
        )
