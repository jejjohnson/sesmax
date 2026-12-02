"""Barotropic quasi-geostrophic model."""

from __future__ import annotations

from typing import Any, ClassVar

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
from sesmax_ocean._src.resolution import check_munk_width, check_stommel_width
from sesmax_ocean._src.terms import LateralViscosity, SumOfTerms, VorticityDrag


# q is zero on the walls, which lie on the corners (free slip).
_WALLS = BC(x=Dirichlet(0.0), y=Dirichlet(0.0))


def _is_none(x: object) -> bool:
    """Whether ``x`` is ``None``, a node ``eqx.tree_at`` must replace."""
    return x is None


class BarotropicQGState(State):
    """State for the barotropic quasi-geostrophic model.

    Args:
        q: PV anomaly (relative vorticity, zeta = nabla^2 psi)
            on T-points, shape ``(Ny, Nx)``. The total PV is
            ``q + beta * y``; the inversion solves ``nabla^2 psi = q``.
    """

    q: Float[Array, "Ny Nx"] | CField


class BarotropicQGParams(Params):
    """Differentiable parameters for the barotropic QG model.

    Args:
        lateral_viscosity: Harmonic viscosity coefficient nu.
        bottom_drag: Linear bottom drag coefficient kappa.
        wind_amplitude: Wind forcing amplitude tau0.
    """

    lateral_viscosity: Array
    bottom_drag: Array
    wind_amplitude: Array


class BarotropicQGPhysConsts(PhysConsts):
    """Physical constants for the barotropic QG model.

    Args:
        f0: Reference Coriolis parameter.
        beta: Meridional gradient of f.
    """

    f0: Array = eqx.field(converter=jnp.asarray, default=1e-4)
    beta: Array = eqx.field(converter=jnp.asarray, default=1.6e-11)


class BarotropicQGDiagnostics(Diagnostics):
    """Diagnostics for the barotropic QG model.

    Args:
        psi: Streamfunction.
        u: x-velocity (geostrophic).
        v: y-velocity (geostrophic).
        kinetic_energy: Domain-integrated kinetic energy.
        enstrophy: Domain-integrated enstrophy.
        relative_vorticity: ζ = ∇²ψ.
    """

    psi: Float[Array, "Ny Nx"]
    u: Float[Array, "Ny Nx"]
    v: Float[Array, "Ny Nx"]
    kinetic_energy: Array
    enstrophy: Array
    relative_vorticity: Float[Array, "Ny Nx"]

    def invariants(self) -> dict[str, Array]:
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
    r"""Barotropic quasi-geostrophic model on an Arakawa C-grid.

    Solves the barotropic QG PV equation::

        dq/dt = -J(ψ, q) + tau0*F_wind - kappa*laplacian(psi) + nu*laplacian(q)

    where:
        - q is the PV anomaly (relative vorticity, nabla^2 psi)
        - total PV is q + beta*y
        - psi is the streamfunction from inversion: nabla^2 psi = q
        - J(psi, q + beta*y) is the Arakawa Jacobian (energy+enstrophy conserving)
        - u = -dpsi/dy, v = dpsi/dx (geostrophic velocity)

    Args:
        params: Differentiable parameters.
        consts: Physical constants, array leaves that ``jax.grad`` reaches.
        grid: 2D Arakawa C-grid.
        ops: gridax's operations on the grid and the mask.
        mask: Optional Arakawa C-grid mask (``None`` = all-ocean).
        y_offset: ``y - y0`` at the T-points, from the middle of the domain.
        wind_forcing: Precomputed wind stress curl pattern (normalised).
        poisson_bc: Spectral solver BC type for PV inversion.
    """

    params: BarotropicQGParams
    consts: BarotropicQGPhysConsts
    grid: CartesianCGrid2D
    ops: GridOps
    mask: Mask2D | None
    y_offset: Float[Array, "Ny Nx"]
    wind_forcing: Float[Array, "Ny Nx"]
    poisson_bc: str = eqx.field(static=True, default="dst")
    #: The streamfunction of the state that :meth:`vector_field` is summing
    #: the terms of, so that the dynamics and the drag share one inversion
    #: (``jax.grad`` does not merge two). ``None`` everywhere else.
    _psi: Float[Array, "Ny Nx"] | None = eqx.field(default=None, repr=False)
    #: The discretisation of the advection J(psi, q), which a manifest records:
    #: Arakawa's (1966) average of three forms, which conserves energy and
    #: enstrophy in the discrete sum (``gridax.arakawa_jacobian``). The energy
    #: it conserves is -1/2 sum(psi q), not ``diagnose().kinetic_energy``,
    #: which interpolates the velocities to T and so damps the grid-scale
    #: energy. With beta and free-slip walls the enstrophy sum(q**2) of the
    #: relative PV is not an invariant (beta exchanges it with the planetary
    #: part), and the walls make the total PV's enstrophy non-conservative;
    #: with beta = 0 both energy and enstrophy are conserved.
    jacobian: ClassVar[str] = "arakawa_three_term"

    @property
    def beta_y(self) -> Float[Array, "Ny Nx"]:
        """The planetary vorticity ``beta (y - y0)``, read from ``consts.beta``."""
        return self.consts.beta * self.y_offset

    def _invert_pv(self, q: Float[Array, "Ny Nx"]) -> Float[Array, "Ny Nx"]:
        r"""Recover streamfunction from PV anomaly via Poisson inversion.

        The state q is the PV anomaly (relative vorticity zeta = nabla^2 psi).
        Solves nabla^2 psi = q with Dirichlet BCs (psi=0 at walls).
        """
        return streamfunction_from_vorticity(
            q, self.grid.spacing("x"), self.grid.spacing("y"), bc=self.poisson_bc
        )

    def _streamfunction(self, q: Any) -> Any:
        """``ψ`` of ``q``: the one :meth:`vector_field` shares, or a new inversion."""
        return self._invert_pv(q) if self._psi is None else self._psi

    @property
    def terms(self) -> Term:
        """The right-hand side as a sum: ``dynamics + wind + drag + viscosity``.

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
        """The advection of the total PV, ``-J(ψ, q + βy)``."""
        q = values(state.q)
        # 1. PV inversion: nabla^2 psi = q (anomaly)
        psi = self._streamfunction(q)
        # 2. Advection: -J(psi, q + beta*y)  (advect total PV)
        jacobian = arakawa_jacobian(psi, q + self.beta_y, self.grid)
        return BarotropicQGState(q=placed(-jacobian, state.q, "T"))

    @property
    def wind(self) -> ForcingTerm:
        """The wind, ``τ₀ F`` with ``F`` the normalised curl of the stress."""
        forcing = ConstantForcing(self.params.wind_amplitude * self.wind_forcing)
        return ForcingTerm(forcing, place=add_to("q"))

    @property
    def drag(self) -> VorticityDrag:
        """The bottom drag, ``-κ ∇²ψ``, on the relative vorticity."""
        return VorticityDrag(self.params.bottom_drag, self._relative_vorticity)

    @property
    def viscosity(self) -> LateralViscosity:
        """The lateral viscosity, ``nu ∇²q``."""
        return LateralViscosity(
            self.params.lateral_viscosity, self._laplacian, fields=(("q", "T"),)
        )

    def _relative_vorticity(self, q: Float[Array, "Ny Nx"]) -> Float[Array, "Ny Nx"]:
        """``ζ = ∇²ψ`` of the streamfunction that ``q`` inverts to."""
        return self.ops.laplacian(self._streamfunction(q), at="T")

    def _laplacian(self, field: Any, at: str) -> Any:
        """The Laplacian of the viscosity, gridax's at ``at``."""
        return self.ops.laplacian(field, at=at)

    def vector_field(
        self, t: float, state: PyTree, args: PyTree | None = None
    ) -> BarotropicQGState:
        """Compute PV anomaly tendency, the sum :attr:`terms`.

        ψ is inverted once here and shared by the dynamics and the drag.
        """
        psi = self._invert_pv(values(state.q))
        shared = eqx.tree_at(lambda m: m._psi, self, psi, is_leaf=_is_none)
        return shared.terms(t, state, args)

    def apply_boundary_conditions(self, state: PyTree) -> BarotropicQGState:
        """q = 0 on the four walls (free slip), which lie on the corners 0 and N."""
        return BarotropicQGState(q=self._hold_walls(state.q))

    def _hold_walls(self, q: Any) -> Any:
        """Zero on the wall corners, and odd about them on the ghost ring.

        ψ is zero on the same corners, so q is the vorticity at the corners; a ring
        of zeros, as for a field of cells, would leave the northern and eastern walls
        free.
        """
        return each(lambda a: fill_ghosts(a, self.grid, _WALLS, stagger="X"), q)

    def diagnose(self, state: PyTree) -> BarotropicQGDiagnostics:
        """Compute streamfunction, velocity, KE, and enstrophy."""
        q = values(state.q)
        psi = self._invert_pv(q)
        # Geostrophic velocity: u = -dpsi/dy, v = dpsi/dx
        u = -self.ops.difference(psi, axis="y", src="T", dst="V")
        v = self.ops.difference(psi, axis="x", src="T", dst="U")
        u_T = self.ops.interpolate(u, src="V", dst="T")
        v_T = self.ops.interpolate(v, src="U", dst="T")
        # Sums over the interior, times dx dy
        ke = area_sum(0.5 * (u_T**2 + v_T**2), self.grid)
        zeta = self.ops.laplacian(psi, at="T")
        enstrophy = area_sum(0.5 * q**2, self.grid)

        return BarotropicQGDiagnostics(
            psi=psi,
            u=u,
            v=v,
            kinetic_energy=ke,
            enstrophy=enstrophy,
            relative_vorticity=zeta,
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
        r"""Build the model from dimensionless numbers instead of SI coefficients.

        Non-dimensional form
        --------------------
        Scale set: **advective** (:meth:`sesmax_core.Scales.advective`), with
        ``L = U = H = 1`` so that ``T = L/U = 1`` and ``f0 = 1/Ro``.
        In these units the barotropic QG equation reads

        .. math::

            \partial_t q + J(\psi,\, q + \hat\beta y)
                = \delta_M^3 \hat\beta\, \nabla^2 q
                - \delta_S \hat\beta\, \nabla^2 \psi
                + \hat\tau\, \mathrm{curl}\,\tau .

        The dimensionless numbers and what each sets:

        ==============  ==========================  =========================
        Input           Definition                  ``create()`` kwarg
        ==============  ==========================  =========================
        ``rossby``      :math:`Ro = U/(f_0 L)`      ``f0 = 1/Ro``
        ``beta_hat``    :math:`\hat\beta = \beta L^2/U`  ``beta``
        ``delta_M``     :math:`(\nu/\beta)^{1/3}/L`   ``lateral_viscosity``
        ``delta_S``     :math:`\kappa/(\beta L)`      ``bottom_drag``
        ``delta_I``     :math:`(U/\beta)^{1/2}/L`     ``wind_amplitude``
        ==============  ==========================  =========================

        Choosing ``delta_M`` and ``delta_S`` rather than ``nu`` and
        ``kappa`` is the point of this factory: the western-boundary-layer
        widths are what has to be resolved, and picking them directly
        replaces tuning two coefficients until a run is both stable and
        resolved.

        Args:
            nx: Interior cells in x.
            ny: Interior cells in y.
            rossby: Rossby number ``Ro = U / (f0 L)``. Sets ``f0 = 1/Ro``.
            beta_hat: Planetary vorticity gradient ``beta L^2 / U``.
            delta_M: Munk-layer width as a fraction of ``L``.
            delta_S: Stommel-layer width as a fraction of ``L``. Zero
                (the default) means no bottom drag.
            delta_I: Inertial-layer width as a fraction of ``L``. This
                fixes the wind amplitude through the Sverdrup balance
                ``tau0 = delta_I**2 * beta_hat**2``. Left at ``None``,
                the wind is set to ``beta_hat``, the amplitude whose
                Sverdrup interior velocity is exactly the velocity scale
                ``U`` — equivalent to ``delta_I = beta_hat**-0.5``.
            aspect: ``Ly / Lx``. The domain is ``Lx = 1`` by construction.
            wind_profile: Passed through to :meth:`create`.
            mask: Passed through to :meth:`create`.
            check_resolution: Run the Munk and Stommel resolution guards
                and raise if the boundary layers are unresolved. Set
                ``False`` only to build a deliberately coarse model (a
                unit test, say).

        Returns:
            ``(model, scales)``. The ``Scales`` records the unit scale
            set the model *runs in* — ``L = U = H = 1``.

            It is therefore not enough on its own to convert a
            dimensional state: with ``L = U = 1`` the vorticity scale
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

        Example:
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

        # Unit scales: L = U = H = 1, so f0 = 1/Ro and every coefficient
        # below is already the nondimensional group itself.
        wind_amplitude = beta_hat if delta_I is None else delta_I**2 * beta_hat**2
        model = BarotropicQG.create(
            nx=nx,
            ny=ny,
            Lx=1.0,
            Ly=aspect,
            f0=1.0 / rossby,
            beta=beta_hat,
            lateral_viscosity=delta_M**3 * beta_hat,
            bottom_drag=delta_S * beta_hat,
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
        f0: float = 1e-4,
        beta: float = 1.6e-11,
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
            f0: Reference Coriolis parameter (1/s).
            beta: Meridional gradient of f (1/(m·s)).
            lateral_viscosity: Harmonic viscosity (m²/s).
            bottom_drag: Linear bottom drag (1/s).
            wind_amplitude: Wind forcing amplitude.
            wind_profile: Wind stress curl profile. ``"doublegyre"``
                gives sin(2πy/Ly), ``"single"`` gives sin(πy/Ly).
            mask: Optional Arakawa C-grid mask (``None`` = all-ocean).

        Returns:
            A ``BarotropicQG`` model instance.
        """
        grid = CartesianCGrid2D.from_interior(nx, ny, Lx, Ly)
        params = BarotropicQGParams(
            lateral_viscosity=as_parameter(lateral_viscosity),
            bottom_drag=as_parameter(bottom_drag),
            wind_amplitude=as_parameter(wind_amplitude),
        )
        consts = BarotropicQGPhysConsts(f0=f0, beta=beta)

        # y - y0, which consts.beta multiplies
        y = jnp.arange(grid.Ny) * grid.spacing("y")
        y0 = Ly / 2.0
        Y = jnp.broadcast_to(y[:, None], (grid.Ny, grid.Nx))
        y_offset = Y - y0

        # Wind forcing profile (normalised curl of wind stress)
        if wind_profile == "single":
            wind_forcing = jnp.sin(jnp.pi * Y / Ly)
        else:
            # Double gyre: curl(tau) ~ -sin(2*pi*y/Ly)
            wind_forcing = -jnp.sin(2.0 * jnp.pi * Y / Ly)

        return BarotropicQG(
            params=params,
            consts=consts,
            grid=grid,
            ops=GridOps(grid, mask),
            mask=mask,
            y_offset=y_offset,
            wind_forcing=wind_forcing,
            poisson_bc="dst",
        )
