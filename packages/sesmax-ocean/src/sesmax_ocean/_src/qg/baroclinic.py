"""Baroclinic (multilayer) quasi-geostrophic model."""

from __future__ import annotations

from collections.abc import Sequence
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
    embed,
    fill_ghosts,
    interior,
)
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
from sesmax_core.fields import each, placed, values
from sesmax_core.forcing import ConstantForcing, ForcingTerm, add_to
from sesmax_core.gfd import burger_to_g_prime, pv_inversion
from sesmax_core.validation import (
    reject_derived_kwargs,
    require_non_negative,
    require_positive,
)
from sesmax_ocean._src.errors import ConfigurationError
from sesmax_ocean._src.resolution import (
    check_deformation_radius,
    check_munk_width,
    check_stommel_width,
)
from sesmax_ocean._src.terms import LateralViscosity, SumOfTerms, VorticityDrag


# q is zero on the walls, which lie on the corners (free slip).
_WALLS = BC(x=Dirichlet(0.0), y=Dirichlet(0.0))


def _is_none(x: object) -> bool:
    """Whether ``x`` is ``None``, a node ``eqx.tree_at`` must replace."""
    return x is None


class BaroclinicQGState(State):
    """State for the multilayer quasi-geostrophic model.

    Args:
        q: Layer PV anomaly on T-points, shape ``(nl, Ny, Nx)``.
            The total PV in layer k is ``q[k] + beta * (y - y0)``.
            PV inversion solves
            ``(nabla^2 - f0^2 * A) psi = q`` in layer space,
            which decouples to per-mode Helmholtz problems in modal space.
    """

    q: Float[Array, "nl Ny Nx"] | CField


class BaroclinicQGParams(Params):
    """Differentiable parameters for the multilayer QG model.

    Args:
        lateral_viscosity: Harmonic viscosity coefficient nu (m^2/s).
        bottom_drag: Linear bottom drag coefficient kappa (1/s).
        wind_amplitude: Wind forcing amplitude tau0.
    """

    lateral_viscosity: Array
    bottom_drag: Array
    wind_amplitude: Array


class BaroclinicQGPhysConsts(PhysConsts):
    """Physical constants for the multilayer QG model.

    Args:
        f0: Reference Coriolis parameter (1/s).
        beta: Meridional gradient of f (1/(m*s)).
        n_layers: Number of layers.
    """

    f0: Array = eqx.field(converter=jnp.asarray, default=1e-4)
    beta: Array = eqx.field(converter=jnp.asarray, default=1.6e-11)
    n_layers: int = eqx.field(static=True, default=2)


class BaroclinicQGDiagnostics(Diagnostics):
    """Diagnostics for the multilayer QG model.

    Args:
        psi: Streamfunction per layer, shape ``(nl, Ny, Nx)``.
        u: x-velocity (geostrophic) per layer.
        v: y-velocity (geostrophic) per layer.
        kinetic_energy: Domain-integrated KE per layer, shape ``(nl,)``.
        total_kinetic_energy: Domain-integrated total KE (scalar).
        enstrophy: Domain-integrated enstrophy per layer, shape ``(nl,)``.
        total_enstrophy: Domain-integrated total enstrophy (scalar).
        relative_vorticity: Relative vorticity per layer.
        rossby_radii: Deformation radii per mode, shape ``(nl,)``.
    """

    psi: Float[Array, "nl Ny Nx"]
    u: Float[Array, "nl Ny Nx"]
    v: Float[Array, "nl Ny Nx"]
    kinetic_energy: Array
    total_kinetic_energy: Array
    enstrophy: Array
    total_enstrophy: Array
    relative_vorticity: Float[Array, "nl Ny Nx"]
    rossby_radii: Array

    def invariants(self) -> dict[str, Array]:
        """Total kinetic energy and total enstrophy across layers.

        Quadratic QG invariants summed over layers; conserved up to
        time-truncation error in the inviscid/unforced limit, otherwise a
        budget signal.
        """
        return {
            "total_kinetic_energy": self.total_kinetic_energy,
            "total_enstrophy": self.total_enstrophy,
        }


class BaroclinicQG(SumOfTerms):
    r"""Multilayer quasi-geostrophic model on an Arakawa C-grid.

    Solves the multilayer QG PV equation per layer k::

        dq_k/dt = -J(psi_k, q_k + beta*y)
                  + tau0 * F_wind / H[0]  (top layer only)
                  - kappa * zeta_{nl-1}   (bottom layer only)
                  + nu * laplacian(q_k)

    PV inversion uses vertical mode decomposition::

        q_modal = Cl2m @ q_layer
        (nabla^2 - f0^2 * lambda_m) psi_modal_m = q_modal_m
        psi_layer = Cm2l @ psi_modal

    following the MQGeometry approach (louity/MQGeometry).

    Args:
        params: Differentiable parameters.
        consts: Physical constants, array leaves that ``jax.grad`` reaches.
        grid: 2D Arakawa C-grid.
        ops: gridax's operations on the grid and the mask.
        mask: Optional Arakawa C-grid mask (``None`` = all-ocean).
        modal: Precomputed modal transform.
        strat: Stratification profile.
        y_offset: ``y - y0`` at the T-points, from the middle of the domain.
        wind_forcing: Normalised wind stress curl pattern.
        poisson_bc: Spectral solver BC type for PV inversion.
    """

    params: BaroclinicQGParams
    consts: BaroclinicQGPhysConsts
    grid: CartesianCGrid2D
    ops: GridOps
    mask: Mask2D | None
    modal: ModalTransform
    strat: StratificationProfile
    y_offset: Float[Array, "Ny Nx"]
    wind_forcing: Float[Array, "Ny Nx"]
    poisson_bc: str = eqx.field(static=True, default="dst")
    #: The streamfunction of the state that :meth:`vector_field` is summing
    #: the terms of, so that the dynamics and the drag share one inversion
    #: (``jax.grad`` does not merge two). ``None`` everywhere else.
    _psi: Float[Array, "nl Ny Nx"] | None = eqx.field(default=None, repr=False)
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

    @property
    def helmholtz_lambdas(self) -> Array:
        """``f0^2`` times the modal eigenvalues, shape ``(nl,)``, from ``consts``."""
        return self.consts.f0**2 * self.modal.eigenvalues

    def _invert_pv(self, q: Float[Array, "nl Ny Nx"]) -> Float[Array, "nl Ny Nx"]:
        r"""Recover streamfunction from layer PV anomaly.

        1. Project q to modal space.
        2. Solve per-mode Helmholtz: (nabla^2 - lambda_m) psi_m = q_m.
        3. Project back to layer space.
        """
        # Layer -> modal
        q_modal = self.modal.to_modal(q)

        # Per-mode Helmholtz solve
        psi_modal = pv_inversion(
            q_modal,
            self.grid.spacing("x"),
            self.grid.spacing("y"),
            lambda_=self.helmholtz_lambdas,
            bc=self.poisson_bc,
        )

        # Modal -> layer
        psi = self.modal.to_layer(psi_modal)

        # Enforce boundary conditions on psi
        return embed(interior(psi, self.grid), self.grid)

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
    ) -> BaroclinicQGState:
        """The advection of the total PV in each layer, ``-J(ψₖ, qₖ + βy)``."""
        q = values(state.q)
        psi = self._streamfunction(q)
        advection = -arakawa_jacobian(psi, q + self.beta_y[None, :, :], self.grid)
        return BaroclinicQGState(q=placed(advection, state.q, "T"))

    @property
    def wind(self) -> ForcingTerm:
        """The wind on the top layer, ``τ₀ F / H₀``."""
        field = self.params.wind_amplitude * self.wind_forcing / self.strat.H[0]
        return ForcingTerm(ConstantForcing(field), place=add_to("q", layer=0))

    @property
    def drag(self) -> VorticityDrag:
        """The bottom drag, ``-κ ∇²ψ`` on the bottom layer."""
        return VorticityDrag(self.params.bottom_drag, self._bottom_vorticity, layer=-1)

    @property
    def viscosity(self) -> LateralViscosity:
        """The lateral viscosity, ``nu ∇²qₖ`` in every layer."""
        return LateralViscosity(
            self.params.lateral_viscosity, self._laplacian, fields=(("q", "T"),)
        )

    def _bottom_vorticity(self, q: Float[Array, "nl Ny Nx"]) -> Float[Array, "Ny Nx"]:
        """``ζ = ∇²ψ`` of the bottom layer, from the inversion of ``q``."""
        return self.ops.laplacian(self._streamfunction(q)[-1], at="T")

    def _laplacian(self, field: Any, at: str) -> Any:
        """The Laplacian of the viscosity, gridax's at ``at``."""
        return self.ops.laplacian(field, at=at)

    def vector_field(
        self, t: float, state: PyTree, args: PyTree | None = None
    ) -> BaroclinicQGState:
        """Compute PV anomaly tendency for all layers, the sum :attr:`terms`.

        ψ is inverted once here and shared by the dynamics and the drag.
        """
        psi = self._invert_pv(values(state.q))
        shared = eqx.tree_at(lambda m: m._psi, self, psi, is_leaf=_is_none)
        return shared.terms(t, state, args)

    def apply_boundary_conditions(self, state: PyTree) -> BaroclinicQGState:
        """q = 0 on the four walls (free slip), which lie on the corners 0 and N."""
        return BaroclinicQGState(q=self._hold_walls(state.q))

    def _hold_walls(self, q: Any) -> Any:
        """Zero on the wall corners, and odd about them on the ghost ring.

        ψ is zero on the same corners, so q is the vorticity at the corners; a ring
        of zeros, as for a field of cells, would leave the northern and eastern walls
        free.
        """
        return each(lambda a: fill_ghosts(a, self.grid, _WALLS, stagger="X"), q)

    def diagnose(self, state: PyTree) -> BaroclinicQGDiagnostics:
        """Compute streamfunction, velocity, KE, and enstrophy per layer."""
        q = values(state.q)
        psi = self._invert_pv(q)

        # Geostrophic velocity per layer
        u = -self.ops.difference(psi, axis="y", src="T", dst="V")
        v = self.ops.difference(psi, axis="x", src="T", dst="U")

        # KE and enstrophy per layer (interior only)
        u_T = self.ops.interpolate(u, src="V", dst="T")
        v_T = self.ops.interpolate(v, src="U", dst="T")
        ke_per_layer = area_sum(0.5 * (u_T**2 + v_T**2), self.grid)
        enstrophy_per_layer = area_sum(0.5 * q**2, self.grid)

        zeta = self.ops.laplacian(psi, at="T")

        return BaroclinicQGDiagnostics(
            psi=psi,
            u=u,
            v=v,
            kinetic_energy=ke_per_layer,
            total_kinetic_energy=jnp.sum(ke_per_layer),
            enstrophy=enstrophy_per_layer,
            total_enstrophy=jnp.sum(enstrophy_per_layer),
            relative_vorticity=zeta,
            rossby_radii=self.modal.rossby_radii,
        )

    @staticmethod
    def from_nondimensional(
        *,
        nx: int = 64,
        ny: int = 64,
        rossby: float,
        beta_hat: float,
        burger: Sequence[float],
        thickness_ratio: Sequence[float],
        delta_M: float,
        delta_S: float = 0.0,
        wind_hat: float | None = None,
        aspect: float = 1.0,
        check_resolution: bool = True,
        **create_kw: Any,
    ) -> tuple[BaroclinicQG, Scales]:
        r"""Build the model from dimensionless numbers instead of SI coefficients.

        Non-dimensional form
        --------------------
        Scale set: **advective** (:meth:`sesmax_core.Scales.advective`), with
        ``L = U = 1`` so that ``T = L/U = 1`` and ``f0 = 1/Ro`` — the
        same set :meth:`sesmax_ocean.qg.BarotropicQG.from_nondimensional` uses,
        plus stratification.

        =================  ===============================  ======================
        Input              Definition                       ``create()`` kwarg
        =================  ===============================  ======================
        ``rossby``         :math:`Ro = U/(f_0 L)`           ``f0 = 1/Ro``
        ``beta_hat``       :math:`\beta L^2/U`               ``beta``
        ``burger``         :math:`g'_k H_k/(f_0 L)^2`       ``g_prime``
        ``delta_M``        :math:`(\nu/\beta)^{1/3}/L`       ``lateral_viscosity``
        ``delta_S``        :math:`\kappa/(\beta L)`           ``bottom_drag``
        =================  ===============================  ======================

        ``burger`` is the **per-interface** Burger number, which inverts
        to the stratification one-to-one. It is not the per-mode value:
        the deformation radius of vertical mode ``m`` is a combination
        of the interface numbers, and the built model reports the
        resulting radii as ``model.modal.rossby_radii`` — already in
        units of ``L``, so directly comparable with ``dx``.

        Args:
            nx: Interior cells in x.
            ny: Interior cells in y.
            rossby: Rossby number. Sets ``f0 = 1/Ro``.
            beta_hat: Dimensionless planetary vorticity gradient.
            burger: Per-interface Burger numbers, top to bottom.
            thickness_ratio: Layer thicknesses relative to the depth
                scale. Same length as ``burger``.
            delta_M: Munk-layer width as a fraction of ``L``.
            delta_S: Stommel-layer width as a fraction of ``L``.
            wind_hat: Dimensionless wind amplitude
                :math:`\\tau_0 L^2/(U^2 H_1)`. Defaults to
                ``beta_hat``, the Sverdrup-balanced value.
            aspect: ``Ly / Lx``; the domain is ``Lx = 1``.
            check_resolution: Run the Munk, Stommel and deformation
                radius guards.
            **create_kw: Forwarded to :meth:`create`.

        Returns:
            ``(model, scales)`` with ``scales.kind == "advective"``.

        Raises:
            ValueError: If an input is out of range.
            AssertionFailedError: If ``check_resolution`` is set and the
                grid cannot resolve a boundary layer or the first
                internal deformation radius.
        """
        context = "BaroclinicQG.from_nondimensional"
        reject_derived_kwargs(
            context,
            (
                "Lx",
                "Ly",
                "f0",
                "beta",
                "n_layers",
                "H",
                "g_prime",
                "stratification",
                "lateral_viscosity",
                "bottom_drag",
                "wind_amplitude",
            ),
            **create_kw,
        )
        require_positive(context, rossby=rossby, beta_hat=beta_hat, aspect=aspect)
        require_non_negative(context, delta_M=delta_M, delta_S=delta_S)
        if wind_hat is not None:
            # Only when supplied: the default is beta_hat, already
            # checked. Left unvalidated, a non-finite value was
            # copied straight into wind_amplitude and produced
            # non-finite tendencies on the first step.
            require_non_negative(context, wind_hat=wind_hat)
        f0 = 1.0 / rossby
        g_prime = burger_to_g_prime(context, burger, thickness_ratio, f0=f0, length=1.0)
        thickness = tuple(float(h) for h in thickness_ratio)

        model = BaroclinicQG.create(
            nx=nx,
            ny=ny,
            Lx=1.0,
            Ly=aspect,
            f0=f0,
            beta=beta_hat,
            n_layers=len(thickness),
            H=thickness,
            g_prime=g_prime,
            lateral_viscosity=delta_M**3 * beta_hat,
            bottom_drag=delta_S * beta_hat,
            # The RHS applies the wind as tau0 * F / H[0], so the
            # dimensionless group tau_hat = tau0 L**2 / (U**2 H_1)
            # maps to a kwarg carrying the top-layer thickness.
            wind_amplitude=(beta_hat if wind_hat is None else wind_hat) * thickness[0],
            **create_kw,
        )
        # g is the *first interface's* reduced gravity, not standard
        # gravity: these scales describe the nondimensional model,
        # where the surface-mode gravity is g_prime[0]. Leaving it
        # at 9.81 would make scales.burger disagree with burger[0]
        # and put the thickness-anomaly scale f0 U L / g out by the
        # ratio between them.
        scales = Scales.advective(L=1.0, U=1.0, f0=f0, H=thickness[0], g=g_prime[0])

        if check_resolution:
            if delta_M > 0.0:
                check_munk_width(None, model)
            if delta_S > 0.0:
                check_stommel_width(None, model)
            check_deformation_radius(None, model)

        return model, scales

    @staticmethod
    def create(
        nx: int = 64,
        ny: int = 64,
        Lx: float = 4e6,
        Ly: float = 4e6,
        f0: float = 9.375e-5,
        beta: float = 1.754e-11,
        n_layers: int = 3,
        H: tuple[float, ...] = (400.0, 1100.0, 2600.0),
        g_prime: tuple[float, ...] = (9.81, 0.025, 0.0125),
        stratification: StratificationProfile | None = None,
        lateral_viscosity: float = 0.0,
        bottom_drag: float = 0.0,
        wind_amplitude: float = 0.0,
        wind_profile: str = "doublegyre",
        poisson_bc: str = "dst",
        mask: Mask2D | None = None,
    ) -> BaroclinicQG:
        """Convenience factory for the multilayer QG model.

        Args:
            nx: Number of interior cells in x.
            ny: Number of interior cells in y.
            Lx: Domain length in x (m).
            Ly: Domain length in y (m).
            f0: Reference Coriolis parameter (1/s).
            beta: Meridional gradient of f (1/(m*s)).
            n_layers: Number of layers (ignored if ``stratification`` given).
            H: Layer thicknesses (m), top to bottom
                (ignored if ``stratification`` given).
            g_prime: Reduced gravities (m/s^2) at each interface
                (ignored if ``stratification`` given).
            stratification: Pre-built ``StratificationProfile``, or None
                to build from ``H`` and ``g_prime``.
            lateral_viscosity: Harmonic viscosity (m^2/s).
            bottom_drag: Linear bottom drag (1/s).
            wind_amplitude: Wind forcing amplitude.
            wind_profile: Wind stress curl profile. ``"doublegyre"`` gives
                ``-sin(2*pi*y/Ly)``, ``"single"`` gives ``sin(pi*y/Ly)``.
            poisson_bc: Spectral solver BC type for PV inversion.
            mask: Optional Arakawa C-grid mask (``None`` = all-ocean).

        Returns:
            A ``BaroclinicQG`` model instance.

        Raises:
            ValueError: If ``n_layers``, ``H``, and ``g_prime`` have
                inconsistent lengths (when ``stratification`` is None).
        """
        grid = CartesianCGrid2D.from_interior(nx, ny, Lx, Ly)

        # Stratification
        if stratification is not None:
            strat = stratification
        else:
            if len(H) != n_layers or len(g_prime) != n_layers:
                msg = (
                    f"n_layers ({n_layers}), len(H) ({len(H)}), and "
                    f"len(g_prime) ({len(g_prime)}) must all be equal"
                )
                raise ConfigurationError(msg)
            strat = StratificationProfile.from_layers(H=list(H), g_prime=list(g_prime))

        nl = strat.nl

        # Modal transform (consts.f0 squared scales its eigenvalues)
        modal = ModalTransform.from_stratification(strat, f0)

        params = BaroclinicQGParams(
            lateral_viscosity=as_parameter(lateral_viscosity),
            bottom_drag=as_parameter(bottom_drag),
            wind_amplitude=as_parameter(wind_amplitude),
        )
        consts = BaroclinicQGPhysConsts(f0=f0, beta=beta, n_layers=nl)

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

        return BaroclinicQG(
            params=params,
            consts=consts,
            grid=grid,
            ops=GridOps(grid, mask),
            mask=mask,
            modal=modal,
            strat=strat,
            y_offset=y_offset,
            wind_forcing=wind_forcing,
            poisson_bc=poisson_bc,
        )
