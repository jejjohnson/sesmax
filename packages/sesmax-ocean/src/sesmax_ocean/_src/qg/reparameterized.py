"""The reparameterized quasi-geostrophic model: the multilayer SWM and a projection.

It steps the same state (u, v, h) as the multilayer shallow-water model, and
projects it on the geostrophic manifold after each step with P = G (Q G)⁻¹ Q,
following Thiry, Li, Mémin and Roullet (2024), "A Unified Formulation of
Quasi-Geostrophic and Shallow Water Equations via Projection", JAMES 16(10).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import einx
import equinox as eqx
import jax.numpy as jnp
from gridax import CartesianCGrid2D, GridOps, Mask2D, embed, interior
from gridax.schemes import Scheme
from jaxtyping import Array, Float, PyTree

from sesmax_core import (
    Diagnostics,
    ModalTransform,
    Scales,
    StratificationProfile,
    Term,
)
from sesmax_core.fields import placed, values
from sesmax_core.gfd import burger_to_g_prime, pv_inversion
from sesmax_core.validation import (
    reject_derived_kwargs,
    require_non_negative,
    require_positive,
)
from sesmax_ocean._src.errors import ConfigurationError
from sesmax_ocean._src.qg.coast import CoastInversion
from sesmax_ocean._src.resolution import (
    check_deformation_radius,
    check_munk_width,
    check_stommel_width,
)
from sesmax_ocean._src.swm._shared import UPWIND
from sesmax_ocean._src.swm.multilayer import (
    MultilayerShallowWater2D,
    MultilayerSW2DParams,
    MultilayerSW2DPhysConsts,
    MultilayerSW2DState,
)
from sesmax_ocean._src.terms import SumOfTerms


class ReparamQGDiagnostics(Diagnostics):
    """Diagnostics for the reparameterized QG model.

    Attributes:
        energy: The total energy of each layer, integrated over the domain.
        total_energy: The total energy, summed over the layers.
        enstrophy: The potential enstrophy of each layer.
        total_enstrophy: The potential enstrophy, summed over the layers.
        mass: ∫ hₖ dA, the volume of each layer (a flux-form invariant).
        cubic_casimir: ∫ hₖ qₖ³ dA, a Casimir of the PV of each layer.
        potential_vorticity: The PV of each layer.
        relative_vorticity: ζₖ, the relative vorticity of each layer.
        kinetic_energy_field: ½ (uₖ² + vₖ²) of each layer, at T.
        streamfunction: The streamfunction (the pressure) pₖ of each layer, at X.
        ageostrophic_zonal_velocity: uₖ − u_g,ₖ, the ageostrophic velocity at U.
        ageostrophic_meridional_velocity: vₖ − v_g,ₖ, the ageostrophic velocity at V.

    Examples:
        A layered ocean at rest is geostrophic, so nothing is ageostrophic:

        >>> import einx
        >>> import jax.numpy as jnp
        >>> from sesmax_ocean.qg import ReparameterizedQG
        >>> from sesmax_ocean.swm import MultilayerSW2DState
        >>> model = ReparameterizedQG.create(nx=8, ny=8)
        >>> depths = jnp.array([400.0, 1100.0, 2600.0])
        >>> h = einx.id("layer -> layer y x", depths, y=10, x=10)
        >>> rest = MultilayerSW2DState(
        ...     thickness=h,
        ...     zonal_velocity=jnp.zeros_like(h),
        ...     meridional_velocity=jnp.zeros_like(h),
        ... )
        >>> diagnostics = model.diagnose(rest)
        >>> float(jnp.abs(diagnostics.ageostrophic_zonal_velocity).max())
        0.0
        >>> sorted(diagnostics.invariants())
        ['cubic_casimir', 'mass', 'potential_enstrophy', 'total_energy']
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
    streamfunction: Float[Array, "layer y x"]
    ageostrophic_zonal_velocity: Float[Array, "layer y x"]
    ageostrophic_meridional_velocity: Float[Array, "layer y x"]

    def invariants(self) -> dict[str, Float[Array, ""]]:
        """The mass (tight), the total energy, the potential enstrophy, the Casimir.

        They are those of the shallow-water diagnostics: the reparameterized QG
        integrates the SWM vector field, so the same flux-form conservation of
        mass and the same implicit dissipation apply.
        """
        # Σₖ ∫ hₖ dA
        mass = einx.sum("[layer]", self.mass)
        # Σₖ ∫ hₖ qₖ³ dA
        casimir = einx.sum("[layer]", self.cubic_casimir)
        return {
            "mass": mass,
            "total_energy": self.total_energy,
            "potential_enstrophy": self.total_enstrophy,
            "cubic_casimir": casimir,
        }


class ReparameterizedQG(SumOfTerms):
    """The reparameterized QG model: the multilayer SWM and a geostrophic projection.

    It wraps a ``MultilayerShallowWater2D`` and applies the projection
    P = G (Q G)⁻¹ Q in ``apply_boundary_conditions``, which keeps the state on
    the geostrophic manifold at each step. The three operators are:

    - Q, the PV: q = ζ − f₀ η / H, with η = h − H;
    - (Q G)⁻¹, the Helmholtz solve, by vertical modes and the DST;
    - G, the geostrophic state of a pressure: p ↦ (u_g, v_g, h_g).

    q and p are at the corners X, as in the code of Thiry et al. (2024): ζ is
    there, the walls p = 0 run through them, and the velocities are plain
    differences of p. Only the thickness is averaged, η from the centres T to X
    in Q, and p from X to T in G.

    In the continuous equations P is idempotent (P P = P), so projecting before
    each evaluation of the right-hand side is the same as projecting after each
    step. The discrete P is not: a second projection of a random state moves
    it again.

    Attributes:
        swm: The underlying multilayer shallow water model.
        poisson_bc: Spectral solver BC type for Helmholtz.
        coast: The inversion with p = 0 on the coasts of the mask, islands included,
            or ``None`` if it has no land inside the walls.

    Examples:
        A three-layer double gyre: the state it steps is the shallow-water one,
        put on the geostrophic manifold by ``apply_boundary_conditions``:

        >>> import einx
        >>> import jax
        >>> import jax.numpy as jnp
        >>> from sesmax_ocean.qg import ReparameterizedQG
        >>> from sesmax_ocean.swm import MultilayerSW2DState
        >>> model = ReparameterizedQG.create(nx=8, ny=8)
        >>> keys = jax.random.split(jax.random.key(0), 3)
        >>> shape = (3, *model.grid.shape)
        >>> depths = jnp.array([400.0, 1100.0, 2600.0])
        >>> h = einx.id("layer -> layer y x", depths, y=10, x=10)
        >>> state = MultilayerSW2DState(
        ...     thickness=h + jax.random.normal(keys[0], shape),
        ...     zonal_velocity=0.1 * jax.random.normal(keys[1], shape),
        ...     meridional_velocity=0.1 * jax.random.normal(keys[2], shape),
        ... )
        >>> balanced = model.apply_boundary_conditions(state)
        >>> model.vector_field(0.0, balanced).zonal_velocity.shape
        (3, 10, 10)
    """

    swm: MultilayerShallowWater2D
    poisson_bc: str = eqx.field(static=True, default="dst")
    coast: CoastInversion | None = None

    # --- Delegate properties for convenience ---
    @property
    def params(self) -> MultilayerSW2DParams:
        """The parameters of the shallow water model."""
        return self.swm.params

    @property
    def consts(self) -> MultilayerSW2DPhysConsts:
        """The constants of the shallow water model."""
        return self.swm.consts

    @property
    def helmholtz_lambdas(self) -> Float[Array, " mode"]:
        """f₀² λₘ, the modal eigenvalues λₘ scaled by ``consts.coriolis_parameter``."""
        return self.consts.coriolis_parameter**2 * self.swm.modal.eigenvalues

    @property
    def grid(self) -> CartesianCGrid2D:
        """The grid."""
        return self.swm.grid

    @property
    def mask(self) -> Mask2D | None:
        """The mask."""
        return self.swm.mask

    @property
    def ops(self) -> GridOps:
        """gridax's operations on the grid and the mask."""
        return self.swm.ops

    @property
    def strat(self) -> StratificationProfile:
        """The stratification."""
        return self.swm.strat

    @property
    def modal(self) -> ModalTransform:
        """The modal transform."""
        return self.swm.modal

    def _solve_helmholtz(
        self, q: Float[Array, "layer y x"]
    ) -> Float[Array, "layer y x"]:
        """(Q G)⁻¹: the pressure of a PV, by one Helmholtz solve per mode, at X.

        (∇² − f₀² λₘ) p̃ₘ = q̃ₘ, with q̃ = C_lm q and p = C_ml p̃.
        """
        # q̃ = C_lm q
        modal_vorticity = self.modal.to_modal(q)
        # (∇² − f₀² λₘ) p̃ₘ = q̃ₘ
        if self.coast is not None:
            modal_pressure = self.coast(modal_vorticity, self.helmholtz_lambdas)
        else:
            modal_pressure = pv_inversion(
                modal_vorticity,
                self.grid.spacing("x"),
                self.grid.spacing("y"),
                lambda_=self.helmholtz_lambdas,
                bc=self.poisson_bc,
            )
        # p = C_ml p̃
        pressure = self.modal.to_layer(modal_pressure)
        # p = 0 on the ghost ring
        inside = interior(pressure, self.grid)
        return embed(inside, self.grid)

    def _potential_vorticity(self, state: PyTree) -> Float[Array, "layer y x"]:
        """Q: the PV anomaly q = ζ − f₀ η / H of a shallow-water state, at X."""
        thickness = values(state.thickness)
        # ζ = ∂ₓv − ∂ᵧu, at X
        relative_vorticity = self.ops.curl(
            values(state.zonal_velocity), values(state.meridional_velocity)
        )
        # η = h − H
        anomaly = einx.subtract(
            "layer y x, layer -> layer y x", thickness, self.strat.H
        )
        # η̄, the mean of the four cells around X
        anomaly_at_x = self.ops.interpolate(anomaly, src="T", dst="X")
        # f₀ η̄ / H
        stretching = einx.divide(
            "layer y x, layer -> layer y x",
            self.consts.coriolis_parameter * anomaly_at_x,
            self.strat.H,
        )
        # q = ζ − f₀ η̄ / H
        return relative_vorticity - stretching

    def project(self, state: PyTree) -> MultilayerSW2DState:
        """The geostrophic state of a shallow-water state, P = G (Q G)⁻¹ Q.

        Algorithm:
            1. Q: the PV anomaly q = ζ − f₀ η / H of (u, v, h), at X.
            2. (Q G)⁻¹: the pressure p of q at X, by a modal Helmholtz solve.
            3. G: the geostrophic (u_g, v_g, h_g) of p.

        Args:
            state: The state (h, u, v).

        Returns:
            The geostrophically balanced state.

        Examples:
            A state at rest is its own projection:

            >>> import einx
            >>> import jax.numpy as jnp
            >>> from sesmax_ocean.qg import ReparameterizedQG
            >>> from sesmax_ocean.swm import MultilayerSW2DState
            >>> model = ReparameterizedQG.create(nx=8, ny=8)
            >>> depths = jnp.array([400.0, 1100.0, 2600.0])
            >>> h = einx.id("layer -> layer y x", depths, y=10, x=10)
            >>> zeros = jnp.zeros_like(h)
            >>> balanced = model.project(
            ...     MultilayerSW2DState(
            ...         thickness=h, zonal_velocity=zeros, meridional_velocity=zeros
            ...     )
            ... )
            >>> (
            ...     bool(jnp.allclose(balanced.thickness, h)),
            ...     float(jnp.abs(balanced.zonal_velocity).max()),
            ... )
            (True, 0.0)
        """
        # --- Q ---
        potential_vorticity = self._potential_vorticity(state)

        # --- (Q G)⁻¹ ---
        pressure = self._solve_helmholtz(potential_vorticity)

        # --- G ---
        # (u_g, v_g) = (−∂ᵧp, ∂ₓp), at U and V
        zonal_velocity, meridional_velocity = self.ops.grad_perp(pressure, at="X")
        # p̄, the mean of the four corners of a cell, at T
        pressure_at_t = self.ops.interpolate(pressure, src="X", dst="T")
        # p̃ = C_lm p̄
        modal_pressure = self.modal.to_modal(pressure_at_t)
        # Λ p̃, with Λ = diag(λₘ)
        scaled = einx.multiply(
            "mode, mode y x -> mode y x", self.modal.eigenvalues, modal_pressure
        )
        # A p̄ = C_ml Λ C_lm p̄
        stretched = self.modal.to_layer(scaled)
        # h_g = H (1 + f₀ A p̄)
        thickness = einx.multiply(
            "layer, layer y x -> layer y x",
            self.strat.H,
            1.0 + self.consts.coriolis_parameter * stretched,
        )

        return MultilayerSW2DState(
            thickness=placed(thickness, state.thickness, "T"),
            zonal_velocity=placed(zonal_velocity, state.zonal_velocity, "U"),
            meridional_velocity=placed(
                meridional_velocity, state.meridional_velocity, "V"
            ),
        )

    @property
    def terms(self) -> Term:
        """The shallow water model's sum, dynamics + wind + viscosity + drag."""
        return self.swm.terms

    def vector_field(
        self, t: float, state: PyTree, args: PyTree | None = None
    ) -> MultilayerSW2DState:
        """The tendency of the shallow-water model."""
        return self.swm.vector_field(t, state, args)

    def apply_boundary_conditions(self, state: PyTree) -> MultilayerSW2DState:
        """The shallow-water boundary conditions, then the geostrophic projection."""
        filled = self.swm.apply_boundary_conditions(state)
        return self.project(filled)

    def diagnose(self, state: PyTree) -> ReparamQGDiagnostics:
        """The shallow-water diagnostics, the pressure and the ageostrophic velocity."""
        shallow_water = self.swm.diagnose(state)
        potential_vorticity = self._potential_vorticity(state)
        pressure = self._solve_helmholtz(potential_vorticity)
        # (u_g, v_g) = (−∂ᵧp, ∂ₓp), at U and V
        zonal_geostrophic, meridional_geostrophic = self.ops.grad_perp(pressure, at="X")
        # u − u_g
        zonal_ageostrophic = values(state.zonal_velocity) - zonal_geostrophic
        # v − v_g
        meridional_ageostrophic = (
            values(state.meridional_velocity) - meridional_geostrophic
        )

        return ReparamQGDiagnostics(
            energy=shallow_water.energy,
            total_energy=shallow_water.total_energy,
            enstrophy=shallow_water.enstrophy,
            total_enstrophy=shallow_water.total_enstrophy,
            mass=shallow_water.mass,
            cubic_casimir=shallow_water.cubic_casimir,
            potential_vorticity=shallow_water.potential_vorticity,
            relative_vorticity=shallow_water.relative_vorticity,
            kinetic_energy_field=shallow_water.kinetic_energy_field,
            streamfunction=pressure,
            ageostrophic_zonal_velocity=zonal_ageostrophic,
            ageostrophic_meridional_velocity=meridional_ageostrophic,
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
    ) -> tuple[ReparameterizedQG, Scales]:
        """Build the model from dimensionless numbers instead of SI coefficients.

        The scale set is advective (:meth:`sesmax_core.Scales.advective`), with
        L = U = 1, so that T = L/U = 1 and f₀ = 1/Ro: the same set
        :meth:`sesmax_ocean.qg.BarotropicQG.from_nondimensional` uses, plus the
        stratification. The dimensionless numbers and what each sets in ``create``:

        - ``rossby``: Ro = U/(f₀ L), which sets ``f0 = 1/Ro``.
        - ``beta_hat``: β̂ = β L²/U, which sets ``beta``.
        - ``burger``: Buₖ = g′ₖ Hₖ/(f₀ L)², which sets ``g_prime``.
        - ``delta_M``: δ_M = (ν/β)^(1/3)/L, which sets ``lateral_viscosity``.
        - ``delta_S``: δ_S = κ/(β L), which sets ``bottom_drag``.

        ``burger`` is the **per-interface** Burger number, which inverts
        to the stratification one-to-one. It is not the per-mode value:
        the deformation radius of vertical mode ``m`` is a combination
        of the interface numbers, and the built model reports the
        resulting radii as ``model.modal.rossby_radii``, already in
        units of L, so directly comparable with Δx.

        Args:
            nx: Interior cells in x.
            ny: Interior cells in y.
            rossby: The Rossby number Ro, which sets f₀ = 1/Ro.
            beta_hat: β̂, the dimensionless planetary vorticity gradient.
            burger: The Burger number Buₖ of each interface, top to bottom.
            thickness_ratio: Layer thicknesses relative to the depth
                scale. Same length as ``burger``.
            delta_M: δ_M, the Munk-layer width as a fraction of L.
            delta_S: δ_S, the Stommel-layer width as a fraction of L.
            wind_hat: The dimensionless wind amplitude τ̂ = τ₀ L/(U² H₁).
                One power of L, not two: this model's right-hand side is
                :class:`MultilayerShallowWater2D`'s *momentum* equation,
                whose tendency scale is U²/L. The L² group belongs to
                :class:`BaroclinicQG`, which advances a PV tendency
                instead. Defaults to β̂, the Sverdrup-balanced value.
            aspect: L_y / L_x; the domain is L_x = 1.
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

        Examples:
            Two layers with one interface Burger number each:

            >>> from sesmax_ocean.qg import ReparameterizedQG
            >>> model, scales = ReparameterizedQG.from_nondimensional(
            ...     nx=16,
            ...     ny=16,
            ...     rossby=0.1,
            ...     beta_hat=1.0,
            ...     burger=(1.0, 0.01),
            ...     thickness_ratio=(0.5, 0.5),
            ...     delta_M=0.0,
            ...     check_resolution=False,
            ... )
            >>> model.consts.num_layers, scales.kind
            (2, 'advective')
        """
        context = "ReparameterizedQG.from_nondimensional"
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
                # Derived from burger via g_prime[0]; a forwarded value
                # would contradict the stratification and the returned
                # scales.
                "g",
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

        # The wind group is a *stress* here, but the default is chosen
        # for a unit Sverdrup interior velocity, which balances the
        # stress *curl*: β v = curl τ / H₁. The underlying SWM profile
        # is τₓ = −cos(2πy / L_y) (or −cos(πy / L_y)), whose curl has
        # amplitude 2π / L_y (or π / L_y), so passing β̂ straight
        # through overshot by that factor.
        # ``BaroclinicQG`` needs no such division: its stored forcing
        # is already a curl.
        if wind_hat is None:
            profile = create_kw.get("wind_profile", "doublegyre")
            wavenumber = math.pi if profile == "single" else 2.0 * math.pi
            # τ̂ = β̂ L_y / k, with k = π for one gyre and 2π for two
            stress_hat = beta_hat * aspect / wavenumber
        else:
            stress_hat = wind_hat

        # ν = δ_M³ β̂
        viscosity = delta_M**3 * beta_hat
        # κ = δ_S β̂
        drag = delta_S * beta_hat
        # The RHS applies the wind as τ₀ F / H₁, so the dimensionless group
        # τ̂ = τ₀ L / (U² H₁) maps to a kwarg carrying the top-layer
        # thickness. (At unit scales the two spellings of the group coincide;
        # the power of L matters when converting a dimensional configuration.)
        wind_amplitude = stress_hat * thickness[0]
        model = ReparameterizedQG.create(
            nx=nx,
            ny=ny,
            Lx=1.0,
            Ly=aspect,
            coriolis_parameter=f0,
            coriolis_gradient=beta_hat,
            num_layers=len(thickness),
            H=thickness,
            g_prime=g_prime,
            lateral_viscosity=viscosity,
            bottom_drag=drag,
            wind_amplitude=wind_amplitude,
            # g is the first interface's reduced gravity here, as in
            # the returned scales. Left at the 9.81 default, the model
            # constants would disagree with its own stratification and
            # any diagnostic reading consts.gravity — the geostrophic
            # imbalance metric among them — would use the wrong
            # coefficient.
            g=g_prime[0],
            **create_kw,
        )
        # g is the *first interface's* reduced gravity, not standard
        # gravity: these scales describe the nondimensional model,
        # where the surface-mode gravity is g′₁. Leaving it at 9.81
        # would make scales.burger disagree with burger[0] and put the
        # thickness-anomaly scale f₀ U L / g out by the ratio between them.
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
        bc: str = "wall",
        scheme: Scheme = UPWIND,
        poisson_bc: str = "dst",
        mask: Mask2D | None = None,
    ) -> ReparameterizedQG:
        """Convenience factory for the reparameterized QG model.

        Accepts all arguments of ``MultilayerShallowWater2D.create()`` but
        ``seabed``, plus ``poisson_bc`` for the Helmholtz solver.

        Note:
            The geostrophic projection uses a Dirichlet (DST) Helmholtz
            solver and ``zero_boundaries``, so only wall/Dirichlet BCs
            are consistent. Periodic BCs are not supported.

        Args:
            nx: Number of interior cells in x.
            ny: Number of interior cells in y.
            Lx: Domain length in x (m).
            Ly: Domain length in y (m).
            g: The gravitational acceleration g (m/s²).
            coriolis_parameter: The reference Coriolis parameter f₀ (1/s).
            coriolis_gradient: β, the meridional gradient of f (1/(m s)).
            num_layers: The number of layers K.
            H: The layer thicknesses Hₖ (m).
            g_prime: The reduced gravities g′ₖ (m/s²).
            stratification: Pre-built ``StratificationProfile``.
            lateral_viscosity: The harmonic viscosity ν (m²/s).
            bottom_drag: The linear bottom drag κ (1/s).
            wind_amplitude: The amplitude τ₀ of the wind stress (m/s²).
            wind_profile: Wind stress pattern.
            bc: Boundary condition type (must be ``"wall"``).
            scheme: Scheme of the face values in the mass equation.
            poisson_bc: Spectral solver BC type for Helmholtz.
            mask: Optional Arakawa C-grid mask (``None`` = all-ocean). Its coasts are
                walls: p = 0 on each corner that touches a dry cell.

        Returns:
            A ``ReparameterizedQG`` model instance.

        Raises:
            ConfigurationError: If ``bc`` is not ``"wall"``, or the mask has land and
                ``poisson_bc`` is not ``"dst"``.

        Examples:
            >>> from sesmax_ocean.qg import ReparameterizedQG
            >>> model = ReparameterizedQG.create(nx=8, ny=8)
            >>> model.consts.num_layers, model.grid.shape
            (3, (10, 10))

            The projection needs walls:

            >>> ReparameterizedQG.create(
            ...     bc="periodic"
            ... )  # doctest: +IGNORE_EXCEPTION_DETAIL
            Traceback (most recent call last):
            ...
            ConfigurationError: ReparameterizedQG requires wall BCs
        """
        if bc != "wall":
            msg = (
                f"ReparameterizedQG requires wall BCs (got bc={bc!r}). "
                "The geostrophic projection uses Dirichlet Helmholtz "
                "inversion which is incompatible with periodic BCs."
            )
            raise ConfigurationError(msg)

        swm = MultilayerShallowWater2D.create(
            nx=nx,
            ny=ny,
            Lx=Lx,
            Ly=Ly,
            g=g,
            coriolis_parameter=coriolis_parameter,
            coriolis_gradient=coriolis_gradient,
            num_layers=num_layers,
            H=H,
            g_prime=g_prime,
            stratification=stratification,
            lateral_viscosity=lateral_viscosity,
            bottom_drag=bottom_drag,
            wind_amplitude=wind_amplitude,
            wind_profile=wind_profile,
            bc=bc,
            scheme=scheme,
            mask=mask,
        )

        coast = None
        if mask is not None:
            # f₀² λₘ
            lambdas = jnp.asarray(coriolis_parameter) ** 2 * swm.modal.eigenvalues
            coast = CoastInversion.build(mask, swm.grid, lambdas)
        if coast is not None and poisson_bc != "dst":
            raise ConfigurationError(
                f"a mask with land needs poisson_bc='dst', not {poisson_bc!r}"
            )

        return ReparameterizedQG(
            swm=swm,
            poisson_bc=poisson_bc,
            coast=coast,
        )
