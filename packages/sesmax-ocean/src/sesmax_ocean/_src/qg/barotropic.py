"""The barotropic quasi-geostrophic model, its state, parameters and diagnostics.

∂ₜq + J(ψ, q + βy) = τ₀ F − κ ∇²ψ + ν ∇²q, with ∇²ψ = q, on a closed basin of an
Arakawa C-grid. q is the relative vorticity, ψ the streamfunction, β the
meridional gradient of the Coriolis parameter, F the normalised curl of the wind
stress with amplitude τ₀, κ the bottom drag and ν the lateral viscosity.
"""

from __future__ import annotations

from typing import Any, ClassVar

import einx
import equinox as eqx
import jax.numpy as jnp
from gridax import (
    BC,
    CartesianCGrid2D,
    CField,
    Dirichlet,
    GridOps,
    Mask2D,
    arakawa_jacobian,
    area_sum,
    fill_ghosts,
)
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
from sesmax_core.forcing import ConstantForcing, ForcingTerm, add_to
from sesmax_core.gfd import streamfunction_from_vorticity
from sesmax_core.validation import require_non_negative, require_positive
from sesmax_ocean._src.eval import kinetic_energy as sum_kinetic_energy
from sesmax_ocean._src.qg.coast import CoastInversion
from sesmax_ocean._src.qg.geostrophic import geostrophic_velocity
from sesmax_ocean._src.resolution import check_munk_width, check_stommel_width
from sesmax_ocean._src.terms import LateralViscosity, SumOfTerms, VorticityDrag


# q is zero on the walls, which lie on the corners (free slip).
_WALLS = BC(x=Dirichlet(0.0), y=Dirichlet(0.0))


def _is_none(x: object) -> bool:
    """Whether ``x`` is ``None``, a node ``eqx.tree_at`` must replace."""
    return x is None


def wind_curl(
    profile: str, northward: Float[Array, "*points"], length: float
) -> Float[Array, "*points"]:
    """F, the normalised curl of an idealised wind stress.

    Args:
        profile: ``"single"`` for sin(πy / L_y); any other name gives the double
            gyre, −sin(2πy / L_y).
        northward: y, the distance from the southern end of the basin (m).
        length: L_y, the extent of the basin in y (m).

    Returns:
        F at the points of ``northward``.

    Examples:
        >>> import jax.numpy as jnp
        >>> from sesmax_ocean._src.qg.barotropic import wind_curl
        >>> wind_curl("doublegyre", jnp.array([0.25, 0.75]), 1.0).tolist()
        [-1.0, 1.0]
    """
    if profile == "single":
        # F = sin(πy / L_y)
        return jnp.sin(jnp.pi * northward / length)
    # F = −sin(2πy / L_y), the double gyre
    return -jnp.sin(2.0 * jnp.pi * northward / length)


class BarotropicQGState(State):
    """State for the barotropic quasi-geostrophic model.

    Attributes:
        potential_vorticity: The PV anomaly q = ζ = ∇²ψ, the relative vorticity, at
            T-points with the ghost ring. The total PV is q + βy, and the inversion
            solves ∇²ψ = q.

    Examples:
        An array, or a `gridax.CField` that knows its point:

        >>> import jax.numpy as jnp
        >>> from gridax import CField
        >>> from sesmax_ocean.qg import BarotropicQGState
        >>> BarotropicQGState(
        ...     potential_vorticity=jnp.zeros((6, 6))
        ... ).potential_vorticity.shape
        (6, 6)
        >>> BarotropicQGState(
        ...     potential_vorticity=CField(jnp.zeros((6, 6)), ("y", "x"), loc="T")
        ... ).potential_vorticity.loc
        'T'
    """

    #: ``StateAffine`` scales a field by its kind, which the name no longer gives.
    scale_kinds: ClassVar[dict[str, str]] = {"potential_vorticity": "vorticity"}

    potential_vorticity: Float[Array, "y x"] | CField


class BarotropicQGParams(Params):
    """Differentiable parameters for the barotropic QG model.

    Attributes:
        lateral_viscosity: The harmonic viscosity ν (m²/s).
        bottom_drag: The linear bottom drag κ (1/s).
        wind_amplitude: The amplitude τ₀ of the wind forcing.

    Examples:
        ``create`` builds them as leaves that ``jax.grad`` reaches:

        >>> import jax.numpy as jnp
        >>> from sesmax_ocean.qg import BarotropicQG
        >>> params = BarotropicQG.create(nx=4, ny=4, bottom_drag=1e-7).params
        >>> bool(jnp.isclose(params.bottom_drag, 1e-7)), params.bottom_drag.shape
        (True, ())
    """

    lateral_viscosity: Float[Array, ""]
    bottom_drag: Float[Array, ""]
    wind_amplitude: Float[Array, ""]


class BarotropicQGPhysConsts(PhysConsts):
    """Physical constants for the barotropic QG model.

    Attributes:
        coriolis_parameter: The reference Coriolis parameter f₀ (1/s).
        coriolis_gradient: β = ∂ᵧf, the meridional gradient of f (1/(m s)).

    Examples:
        >>> import jax.numpy as jnp
        >>> from sesmax_ocean.qg import BarotropicQGPhysConsts
        >>> consts = BarotropicQGPhysConsts()
        >>> (
        ...     bool(jnp.isclose(consts.coriolis_parameter, 1e-4)),
        ...     consts.coriolis_gradient.shape,
        ... )
        (True, ())
    """

    coriolis_parameter: Float[Array, ""] = eqx.field(
        converter=jnp.asarray, default=1e-4
    )
    coriolis_gradient: Float[Array, ""] = eqx.field(
        converter=jnp.asarray, default=1.6e-11
    )


class BarotropicQGDiagnostics(Diagnostics):
    """Diagnostics for the barotropic QG model.

    Attributes:
        streamfunction: The streamfunction ψ, at T.
        zonal_velocity: The geostrophic velocity u = −∂ᵧψ, at V.
        meridional_velocity: The geostrophic velocity v = ∂ₓψ, at U.
        kinetic_energy: ∫ ½ (u² + v²) dA, a sum over the faces.
        enstrophy: ∫ ½ q² dA.
        relative_vorticity: ζ = ∇²ψ, at T.

    Examples:
        A basin at rest has no energy and no enstrophy:

        >>> import jax.numpy as jnp
        >>> from sesmax_ocean.qg import BarotropicQG, BarotropicQGState
        >>> model = BarotropicQG.create(nx=4, ny=4)
        >>> rest = BarotropicQGState(
        ...     potential_vorticity=jnp.zeros(model.grid.shape)
        ... )
        >>> diagnostics = model.diagnose(rest)
        >>> float(diagnostics.kinetic_energy), float(diagnostics.enstrophy)
        (0.0, 0.0)
        >>> sorted(diagnostics.invariants())
        ['enstrophy', 'kinetic_energy']
    """

    streamfunction: Float[Array, "y x"]
    zonal_velocity: Float[Array, "y x"]
    meridional_velocity: Float[Array, "y x"]
    kinetic_energy: Float[Array, ""]
    enstrophy: Float[Array, ""]
    relative_vorticity: Float[Array, "y x"]

    def invariants(self) -> dict[str, Float[Array, ""]]:
        """Energy and enstrophy — the barotropic QG quadratic invariants.

        The Arakawa Jacobian used for advection conserves both energy and
        enstrophy in the inviscid, unforced limit (up to time-truncation
        error), so for that configuration these drive close to zero; with
        viscosity/forcing they quantify the budget instead.
        """
        return {
            "kinetic_energy": self.kinetic_energy,
            "enstrophy": self.enstrophy,
        }


class BarotropicQG(SumOfTerms):
    """Barotropic quasi-geostrophic model on an Arakawa C-grid.

    ∂ₜq = −J(ψ, q + βy) + τ₀ F − κ ∇²ψ + ν ∇²q, with ∇²ψ = q, where q is the PV
    anomaly (the relative vorticity), q + βy the total PV, J the Arakawa Jacobian
    (which conserves energy and enstrophy), and u = −∂ᵧψ, v = ∂ₓψ the geostrophic
    velocity.

    Algorithm:
        1. Invert the PV once: ψ = (∇²)⁻¹ q, with ψ = 0 on the walls and the coasts.
        2. Sum the terms: the advection −J(ψ, q + βy), the wind τ₀ F, the drag
           −κ ∇²ψ and the viscosity ν ∇²q, the drag reading the same ψ.

    Attributes:
        params: Differentiable parameters.
        consts: Physical constants, array leaves that ``jax.grad`` reaches.
        grid: 2D Arakawa C-grid.
        ops: gridax's operations on the grid, and on the mask if it has no land. With
            land ψ and q are zero on the nodes of a coast, as they are on the walls.
        mask: Optional Arakawa C-grid mask (``None`` = all-ocean).
        y_offset: ``y - y0`` at the T-points, from the middle of the domain.
        wind_forcing: Precomputed wind stress curl pattern (normalised).
        poisson_bc: Spectral solver BC type for PV inversion.
        coast: The inversion with ψ = 0 on the coasts of the mask, islands included,
            or ``None`` if it has no land inside the walls.

    Examples:
        A double gyre spun by the wind from rest:

        >>> import jax.numpy as jnp
        >>> from sesmax_ocean.qg import BarotropicQG, BarotropicQGState
        >>> model = BarotropicQG.create(nx=8, ny=8, wind_amplitude=1e-12)
        >>> rest = BarotropicQGState(
        ...     potential_vorticity=jnp.zeros(model.grid.shape)
        ... )
        >>> tendency = model.vector_field(0.0, rest)
        >>> (
        ...     tendency.potential_vorticity.shape,
        ...     bool(jnp.abs(tendency.potential_vorticity).max() > 0.0),
        ... )
        ((10, 10), True)

        The walls, on the corners 0 and N, hold q at zero:

        >>> filled = model.apply_boundary_conditions(
        ...     BarotropicQGState(potential_vorticity=jnp.ones(model.grid.shape))
        ... )
        >>> filled.potential_vorticity[3].tolist()
        [0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, -1.0]
    """

    params: BarotropicQGParams
    consts: BarotropicQGPhysConsts
    grid: CartesianCGrid2D
    ops: GridOps
    mask: Mask2D | None
    y_offset: Float[Array, "y x"]
    wind_forcing: Float[Array, "y x"]
    poisson_bc: str = eqx.field(static=True, default="dst")
    coast: CoastInversion | None = None
    #: The streamfunction of the state that :meth:`vector_field` is summing
    #: the terms of, so that the dynamics and the drag share one inversion
    #: (``jax.grad`` does not merge two). ``None`` everywhere else.
    _psi: Float[Array, "y x"] | None = eqx.field(default=None, repr=False)
    #: The discretisation of the advection J(ψ, q), which a manifest records:
    #: Arakawa's (1966) average of three forms, which conserves energy and
    #: enstrophy in the discrete sum (``gridax.arakawa_jacobian``). The energy
    #: it conserves is −½ Σ ψ q ΔA, which is ``diagnose().kinetic_energy``. With
    #: β and free-slip walls the enstrophy Σ q² of the relative PV is not an
    #: invariant (β exchanges it with the planetary part), and the walls make the
    #: total PV's enstrophy non-conservative; with β = 0 both energy and
    #: enstrophy are conserved.
    jacobian: ClassVar[str] = "arakawa_three_term"

    @property
    def beta_y(self) -> Float[Array, "y x"]:
        """The planetary vorticity β (y − y₀), with β = ``consts.coriolis_gradient``."""
        return self.consts.coriolis_gradient * self.y_offset

    def _invert_pv(self, q: Float[Array, "y x"]) -> Float[Array, "y x"]:
        """The streamfunction of a PV anomaly: ψ = (∇²)⁻¹ q, zero on the coast."""
        if self.coast is not None:
            # one mode, with λ = 0
            return self.coast(q[None], jnp.zeros(1, dtype=q.dtype))[0]
        spacing_x = self.grid.spacing("x")
        spacing_y = self.grid.spacing("y")
        return streamfunction_from_vorticity(
            q, spacing_x, spacing_y, bc=self.poisson_bc
        )

    def _streamfunction(self, q: Any) -> Any:
        """ψ of q: the one :meth:`vector_field` shares, or a new inversion."""
        return self._invert_pv(q) if self._psi is None else self._psi

    @property
    def terms(self) -> Term:
        """The right-hand side as a sum: dynamics + wind + drag + viscosity.

        Each piece is a property that reads the model's leaves, so a subclass
        replaces one law by overriding one property. The leaves are read as
        stored: on a model with constrained parameters, take
        ``paramax.unwrap(model).terms``.

        The drag and the dynamics are bound methods, so each term carries the
        whole model: priors and gradients go through the model
        (``priors(model)``, ``jax.grad`` with respect to ``model``), not through
        ``terms``, whose leaves repeat the model's.
        """
        return TermFn(self.dynamics) + self.wind + self.drag + self.viscosity

    def dynamics(
        self, t: float, state: PyTree, args: PyTree | None = None
    ) -> BarotropicQGState:
        """The advection of the total PV, −J(ψ, q + βy)."""
        potential_vorticity = values(state.potential_vorticity)
        # ψ = (∇²)⁻¹ q
        streamfunction = self._streamfunction(potential_vorticity)
        # q + βy, the total PV
        total_vorticity = potential_vorticity + self.beta_y
        # J(ψ, q + βy)
        jacobian = arakawa_jacobian(streamfunction, total_vorticity, self.grid)
        # ∂ₜq = −J(ψ, q + βy)
        advection = placed(-jacobian, state.potential_vorticity, "T")
        return BarotropicQGState(potential_vorticity=advection)

    @property
    def wind(self) -> ForcingTerm:
        """The wind, τ₀ F with F the normalised curl of the stress."""
        # τ₀ F
        curl = self.params.wind_amplitude * self.wind_forcing
        forcing = ConstantForcing(curl)
        return ForcingTerm(forcing, place=add_to("potential_vorticity"))

    @property
    def drag(self) -> VorticityDrag:
        """The bottom drag, −κ ∇²ψ, on the relative vorticity."""
        return VorticityDrag(self.params.bottom_drag, self._relative_vorticity)

    @property
    def viscosity(self) -> LateralViscosity:
        """The lateral viscosity, ν ∇²q."""
        return LateralViscosity(
            self.params.lateral_viscosity,
            self._laplacian,
            fields=(("potential_vorticity", "T"),),
        )

    def _relative_vorticity(self, q: Float[Array, "y x"]) -> Float[Array, "y x"]:
        """ζ = ∇²ψ of the streamfunction that q inverts to."""
        streamfunction = self._streamfunction(q)
        # ζ = ∇²ψ
        return self.ops.laplacian(streamfunction, at="T")

    def _laplacian(self, field: Any, at: str) -> Any:
        """The Laplacian of the viscosity, gridax's at ``at``."""
        return self.ops.laplacian(field, at=at)

    def vector_field(
        self, t: float, state: PyTree, args: PyTree | None = None
    ) -> BarotropicQGState:
        """Compute PV anomaly tendency, the sum :attr:`terms`.

        ψ is inverted once here and shared by the dynamics and the drag.
        """
        # ψ = (∇²)⁻¹ q, once
        streamfunction = self._invert_pv(values(state.potential_vorticity))
        shared = eqx.tree_at(
            lambda model: model._psi, self, streamfunction, is_leaf=_is_none
        )
        return shared.terms(t, state, args)

    def apply_boundary_conditions(self, state: PyTree) -> BarotropicQGState:
        """q = 0 on the four walls, on the corners 0 and N, and on the coasts.

        Both are free slip.
        """
        return BarotropicQGState(
            potential_vorticity=self._hold_walls(state.potential_vorticity)
        )

    def _hold_walls(self, q: Any) -> Any:
        """Zero on the wall corners, and odd about them on the ghost ring.

        ψ is zero on the same corners, so q is the vorticity at the corners; a ring
        of zeros, as for a field of cells, would leave the northern and eastern walls
        free.
        """
        if self.coast is not None:
            wet = self.coast.wet
            q = each(lambda array: array * wet.astype(array.dtype), q)
        return each(lambda array: fill_ghosts(array, self.grid, _WALLS, stagger="X"), q)

    def diagnose(self, state: PyTree) -> BarotropicQGDiagnostics:
        """The streamfunction, the velocity, the energy and the enstrophy."""
        potential_vorticity = values(state.potential_vorticity)
        # ψ = (∇²)⁻¹ q
        streamfunction = self._invert_pv(potential_vorticity)
        # (u, v) = (−∂ᵧψ, ∂ₓψ), at V and U
        zonal_velocity, meridional_velocity = geostrophic_velocity(
            streamfunction, self.ops
        )
        # ∫ ½ (u² + v²) dA over all the faces, those by the walls too
        kinetic_energy = sum_kinetic_energy(
            zonal_velocity, meridional_velocity, self.grid, interior=False
        )
        # ζ = ∇²ψ
        relative_vorticity = self.ops.laplacian(streamfunction, at="T")
        # ∫ ½ q² dA
        enstrophy = area_sum(0.5 * potential_vorticity**2, self.grid)

        return BarotropicQGDiagnostics(
            streamfunction=streamfunction,
            zonal_velocity=zonal_velocity,
            meridional_velocity=meridional_velocity,
            kinetic_energy=kinetic_energy,
            enstrophy=enstrophy,
            relative_vorticity=relative_vorticity,
        )

    @staticmethod
    def from_nondimensional(
        *,
        nx: int = 64,
        ny: int = 64,
        rossby: float,
        beta_hat: float,
        delta_M: float,
        delta_S: float = 0.0,
        delta_I: float | None = None,
        aspect: float = 1.0,
        wind_profile: str = "doublegyre",
        mask: Mask2D | None = None,
        check_resolution: bool = True,
    ) -> tuple[BarotropicQG, Scales]:
        """Build the model from dimensionless numbers instead of SI coefficients.

        The scale set is advective (:meth:`sesmax_core.Scales.advective`), with
        L = U = H = 1, so that T = L/U = 1 and f₀ = 1/Ro. In these units the
        barotropic QG equation reads

        ∂ₜq + J(ψ, q + β̂y) = δ_M³ β̂ ∇²q − δ_S β̂ ∇²ψ + τ̂ curl τ.

        The dimensionless numbers and what each sets in ``create``:

        - ``rossby``: Ro = U/(f₀ L), which sets ``f0 = 1/Ro``.
        - ``beta_hat``: β̂ = β L²/U, which sets ``beta``.
        - ``delta_M``: δ_M = (ν/β)^(1/3)/L, which sets ``lateral_viscosity``.
        - ``delta_S``: δ_S = κ/(β L), which sets ``bottom_drag``.
        - ``delta_I``: δ_I = (U/β)^(1/2)/L, which sets ``wind_amplitude``.

        Choosing ``delta_M`` and ``delta_S`` rather than ``nu`` and
        ``kappa`` is the point of this factory: the western-boundary-layer
        widths are what has to be resolved, and picking them directly
        replaces tuning two coefficients until a run is both stable and
        resolved.

        Args:
            nx: Interior cells in x.
            ny: Interior cells in y.
            rossby: The Rossby number Ro = U / (f₀ L), which sets f₀ = 1/Ro.
            beta_hat: The planetary vorticity gradient β̂ = β L² / U.
            delta_M: δ_M, the Munk-layer width as a fraction of L.
            delta_S: δ_S, the Stommel-layer width as a fraction of L. Zero (the
                default) means no bottom drag.
            delta_I: δ_I, the inertial-layer width as a fraction of L. This
                fixes the wind amplitude through the Sverdrup balance
                τ₀ = δ_I² β̂². Left at ``None``, the wind is set to β̂, the
                amplitude whose Sverdrup interior velocity is exactly the
                velocity scale U, as with δ_I = β̂^(−1/2).
            aspect: L_y / L_x. The domain is L_x = 1 by construction.
            wind_profile: Passed through to :meth:`create`.
            mask: Passed through to :meth:`create`.
            check_resolution: Run the Munk and Stommel resolution guards
                and raise if the boundary layers are unresolved. Set
                ``False`` only to build a deliberately coarse model (a
                unit test, say).

        Returns:
            ``(model, scales)``. The ``Scales`` records the unit scale
            set the model *runs in*, L = U = H = 1.

            It is therefore not enough on its own to convert a
            dimensional state: with L = U = 1 the vorticity scale
            is 1 and the time scale is 1, so
            :meth:`sesmax_core.StateAffine.from_scales` built from it leaves
            a dimensional ``q`` unchanged. Converting needs the
            *physical* scale set as well — the
            ``Scales.advective(L=..., U=...)`` describing the run being
            reproduced — with this one as the target:

            >>> physical = Scales.advective(L=1.0e6, U=0.05, f0=1.0e-4)
            >>> to_units = StateAffine.from_scales(  # doctest: +SKIP
            ...     BarotropicQGState, physical
            ... )

            Keep both; this return value is the second of the pair.

        Raises:
            ValueError: If a dimensionless input is out of range.
            AssertionFailedError: If ``check_resolution`` is set and a
                boundary layer is unresolved on this grid.

        Examples:
            A resolved double gyre, and the unit scale set it runs in:

            >>> model, scales = BarotropicQG.from_nondimensional(
            ...     nx=128,
            ...     ny=128,
            ...     rossby=0.02,
            ...     beta_hat=50.0,
            ...     delta_M=0.04,
            ...     delta_S=0.02,
            ... )
            >>> scales.kind
            'advective'

            The viscosity is δ_M³ β̂:

            >>> round(float(model.params.lateral_viscosity), 6)
            0.0032

            A negative Rossby number is refused:

            >>> BarotropicQG.from_nondimensional(  # doctest: +IGNORE_EXCEPTION_DETAIL
            ...     rossby=-1.0, beta_hat=50.0, delta_M=0.04
            ... )
            Traceback (most recent call last):
            ...
            ValueError: rossby must be positive
        """
        # Every check is stated as "must be finite and in range" rather
        # than as a one-sided comparison: every comparison with NaN is
        # false, and +inf passes a bare ``> 0``, so the one-sided form
        # lets both through. A NaN delta_M then makes a NaN viscosity,
        # and the resolution guard below falls through too because its
        # ratio compares false against both thresholds — handing back a
        # model that will quietly corrupt a simulation.
        context = "from_nondimensional"
        require_positive(context, rossby=rossby, beta_hat=beta_hat, aspect=aspect)
        require_non_negative(context, delta_M=delta_M, delta_S=delta_S)
        if delta_I is not None:
            require_positive(context, delta_I=delta_I)

        # Unit scales: L = U = H = 1, so f₀ = 1/Ro and every coefficient
        # below is already the nondimensional group itself.
        # τ₀ = δ_I² β̂², or β̂
        wind_amplitude = beta_hat if delta_I is None else delta_I**2 * beta_hat**2
        # ν = δ_M³ β̂
        viscosity = delta_M**3 * beta_hat
        # κ = δ_S β̂
        drag = delta_S * beta_hat
        model = BarotropicQG.create(
            nx=nx,
            ny=ny,
            Lx=1.0,
            Ly=aspect,
            coriolis_parameter=1.0 / rossby,
            coriolis_gradient=beta_hat,
            lateral_viscosity=viscosity,
            bottom_drag=drag,
            wind_amplitude=wind_amplitude,
            wind_profile=wind_profile,
            mask=mask,
        )
        scales = Scales.advective(L=1.0, U=1.0, f0=1.0 / rossby, H=1.0)

        if check_resolution:
            check_munk_width(None, model)
            if delta_S > 0.0:
                check_stommel_width(None, model)

        return model, scales

    @staticmethod
    def create(
        nx: int = 64,
        ny: int = 64,
        Lx: float = 1e6,
        Ly: float = 1e6,
        coriolis_parameter: float = 1e-4,
        coriolis_gradient: float = 1.6e-11,
        lateral_viscosity: float = 0.0,
        bottom_drag: float = 0.0,
        wind_amplitude: float = 0.0,
        wind_profile: str = "doublegyre",
        mask: Mask2D | None = None,
    ) -> BarotropicQG:
        """Convenience factory.

        Args:
            nx: Number of interior cells in x.
            ny: Number of interior cells in y.
            Lx: Domain length in x (m).
            Ly: Domain length in y (m).
            coriolis_parameter: The reference Coriolis parameter f₀ (1/s).
            coriolis_gradient: β, the meridional gradient of f (1/(m s)).
            lateral_viscosity: The harmonic viscosity ν (m²/s).
            bottom_drag: The linear bottom drag κ (1/s).
            wind_amplitude: The amplitude τ₀ of the wind forcing.
            wind_profile: The profile F of the curl of the wind stress.
                ``"doublegyre"`` gives −sin(2πy/L_y), ``"single"`` sin(πy/L_y).
            mask: Optional Arakawa C-grid mask (``None`` = all-ocean). Its coasts are
                free-slip walls: ψ = q = 0 on each corner that touches a dry cell.

        Returns:
            A ``BarotropicQG`` model instance.

        Examples:
            >>> from sesmax_ocean.qg import BarotropicQG
            >>> model = BarotropicQG.create(nx=8, ny=4)
            >>> model.grid.shape
            (6, 10)

            The double gyre's wind turns sign across the middle of the basin:

            >>> bool(model.wind_forcing[1, 0] < 0.0 < model.wind_forcing[3, 0])
            True
        """
        grid = CartesianCGrid2D.from_interior(nx, ny, Lx, Ly)
        params = BarotropicQGParams(
            lateral_viscosity=as_parameter(lateral_viscosity),
            bottom_drag=as_parameter(bottom_drag),
            wind_amplitude=as_parameter(wind_amplitude),
        )
        consts = BarotropicQGPhysConsts(
            coriolis_parameter=coriolis_parameter, coriolis_gradient=coriolis_gradient
        )

        # y = j Δy
        northward = jnp.arange(grid.Ny) * grid.spacing("y")
        y_points = einx.id("y -> y x", northward, x=grid.Nx)
        # y − y₀, which consts.coriolis_gradient multiplies
        y_offset = y_points - Ly / 2.0

        wind_forcing = wind_curl(wind_profile, y_points, Ly)

        coast = None if mask is None else CoastInversion.build(mask, grid, [0.0])

        return BarotropicQG(
            params=params,
            consts=consts,
            grid=grid,
            ops=GridOps(grid, mask if coast is None else None),
            mask=mask,
            y_offset=y_offset,
            wind_forcing=wind_forcing,
            poisson_bc="dst",
            coast=coast,
        )
