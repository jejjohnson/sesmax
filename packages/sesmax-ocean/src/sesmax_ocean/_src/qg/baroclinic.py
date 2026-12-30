"""The baroclinic (multilayer) quasi-geostrophic model, its state and diagnostics.

∂ₜqₖ + J(ψₖ, qₖ + βy) = τ₀ F / H₁ δₖ₁ − κ ∇²ψ_K δₖK + ν ∇²qₖ in each layer k of K,
with q = (∇² − f₀² A) ψ, on a closed basin of an Arakawa C-grid. qₖ is the PV
anomaly of layer k, ψₖ its streamfunction, A the stretching matrix of the
stratification, Hₖ the layer depths, F the normalised curl of the wind stress
with amplitude τ₀, κ the bottom drag and ν the lateral viscosity. A sea floor of
height b adds f₀ b / H_K to the PV of the bottom layer that the flow carries, and a
coast with friction makes vorticity (`coast_vorticity`).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Sequence
from typing import Any, ClassVar, Literal, Self

import einx
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import paramax
from gridax import (
    CartesianCGrid2D,
    CField,
    GridOps,
    Mask2D,
    arakawa_jacobian,
    area_sum,
    divergence,
    embed,
    fill_ghosts,
    grad_perp,
    interior,
    reconstruct,
)
from gridax.schemes import WENO, Scheme
from jaxtyping import Array, ArrayLike, Float, PyTree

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
from sesmax_ocean._src.eval import kinetic_energy as sum_kinetic_energy
from sesmax_ocean._src.qg.coast import (
    WALLS,
    CoastInversion,
    SineInversion,
    WallSolution,
    Waters,
    coast_vorticity,
    hold_walls,
    solve_walls,
    through_the_coasts,
    wall_solution,
)
from sesmax_ocean._src.qg.geostrophic import geostrophic_velocity
from sesmax_ocean._src.qg.slow_maps import SlowMaps
from sesmax_ocean._src.resolution import (
    check_deformation_radius,
    check_munk_width,
    check_stommel_width,
)
from sesmax_ocean._src.terms import LateralViscosity, SumOfTerms, VorticityDrag


#: The default scheme of the total PV.
WENOZ9 = WENO(9, variant="z")


def _is_none(x: object) -> bool:
    """Whether ``x`` is ``None``, a node ``eqx.tree_at`` must replace."""
    return x is None


class BaroclinicQGState(State):
    """State for the multilayer quasi-geostrophic model.

    Attributes:
        potential_vorticity: The PV anomaly qₖ of each layer at T-points, with the
            ghost ring. The total PV of layer k is qₖ + β (y − y₀). The inversion solves
            (∇² − f₀² A) ψ = q across the layers, which decouples into one
            Helmholtz problem per vertical mode.

    Examples:
        One field per layer, as an array or a `gridax.CField`:

        >>> import jax.numpy as jnp
        >>> from gridax import CField
        >>> from sesmax_ocean.qg import BaroclinicQGState
        >>> BaroclinicQGState(
        ...     potential_vorticity=jnp.zeros((3, 6, 6))
        ... ).potential_vorticity.shape
        (3, 6, 6)
        >>> located = CField(jnp.zeros((3, 6, 6)), ("layer", "y", "x"), loc="T")
        >>> BaroclinicQGState(potential_vorticity=located).potential_vorticity.loc
        'T'
    """

    #: ``StateAffine`` scales a field by its kind, which the name no longer gives.
    scale_kinds: ClassVar[dict[str, str]] = {"potential_vorticity": "vorticity"}

    potential_vorticity: Float[Array, "layer y x"] | CField


class BaroclinicQGParams(Params):
    """Differentiable parameters for the multilayer QG model.

    Attributes:
        lateral_viscosity: The harmonic viscosity ν (m²/s).
        bottom_drag: The linear bottom drag κ (1/s).
        wind_amplitude: The amplitude τ₀ of the wind forcing.
        slip: The share of the current beside a coast that slips along it, 1 for free
            slip and 0 for no slip, or ``None`` for free slip with nothing to fit.

    Examples:
        ``create`` builds them as leaves that ``jax.grad`` reaches:

        >>> import jax.numpy as jnp
        >>> from sesmax_ocean.qg import BaroclinicQG
        >>> params = BaroclinicQG.create(nx=4, ny=4, bottom_drag=1e-7).params
        >>> bool(jnp.isclose(params.bottom_drag, 1e-7)), params.bottom_drag.shape
        (True, ())
    """

    lateral_viscosity: Float[Array, ""]
    bottom_drag: Float[Array, ""]
    wind_amplitude: Float[Array, ""]
    slip: Float[Array, ""] | None = None


class BaroclinicQGPhysConsts(PhysConsts):
    """Physical constants for the multilayer QG model.

    Attributes:
        coriolis_parameter: The reference Coriolis parameter f₀ (1/s).
        coriolis_gradient: β = ∂ᵧf, the meridional gradient of f (1/(m s)).
        num_layers: The number of layers K.

    Examples:
        >>> from sesmax_ocean.qg import BaroclinicQGPhysConsts
        >>> consts = BaroclinicQGPhysConsts(num_layers=3)
        >>> consts.num_layers, consts.coriolis_parameter.shape
        (3, ())
    """

    coriolis_parameter: Float[Array, ""] = eqx.field(
        converter=jnp.asarray, default=1e-4
    )
    coriolis_gradient: Float[Array, ""] = eqx.field(
        converter=jnp.asarray, default=1.6e-11
    )
    num_layers: int = eqx.field(static=True, default=2)


class BaroclinicQGDiagnostics(Diagnostics):
    """Diagnostics for the multilayer QG model.

    Attributes:
        streamfunction: The streamfunction ψₖ of each layer, at T.
        zonal_velocity: The geostrophic velocity uₖ = −∂ᵧψₖ of each layer, at V.
        meridional_velocity: The geostrophic velocity vₖ = ∂ₓψₖ of each layer, at U.
        kinetic_energy: ∫ ½ (uₖ² + vₖ²) dA of each layer, a sum over the faces.
        total_kinetic_energy: Σₖ ∫ ½ (uₖ² + vₖ²) dA.
        enstrophy: ∫ ½ qₖ² dA of each layer.
        total_enstrophy: Σₖ ∫ ½ qₖ² dA.
        relative_vorticity: ζₖ = ∇²ψₖ of each layer, the part of qₖ. With maps the
            curl of the velocity is about f₀/f times this.
        rossby_radii: The deformation radius of each vertical mode, with the f₀ and
            the stratification of the model, not its maps.

    Examples:
        A basin at rest has no energy, and one radius per mode:

        >>> import jax.numpy as jnp
        >>> from sesmax_ocean.qg import BaroclinicQG, BaroclinicQGState
        >>> model = BaroclinicQG.create(nx=4, ny=4)
        >>> rest = BaroclinicQGState(
        ...     potential_vorticity=jnp.zeros((3, *model.grid.shape))
        ... )
        >>> diagnostics = model.diagnose(rest)
        >>> float(diagnostics.total_kinetic_energy), diagnostics.rossby_radii.shape
        (0.0, (3,))
        >>> sorted(diagnostics.invariants())
        ['total_enstrophy', 'total_kinetic_energy']
    """

    streamfunction: Float[Array, "layer y x"]
    zonal_velocity: Float[Array, "layer y x"]
    meridional_velocity: Float[Array, "layer y x"]
    kinetic_energy: Float[Array, " layer"]
    total_kinetic_energy: Float[Array, ""]
    enstrophy: Float[Array, " layer"]
    total_enstrophy: Float[Array, ""]
    relative_vorticity: Float[Array, "layer y x"]
    rossby_radii: Float[Array, " mode"]

    def invariants(self) -> dict[str, Float[Array, ""]]:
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
    """Multilayer quasi-geostrophic model on an Arakawa C-grid.

    ∂ₜqₖ = −J(ψₖ, qₖ + βy) + ν ∇²qₖ in each layer k, plus the wind τ₀ F / H₁ on
    the top layer and the drag −κ ζ_K on the bottom one.

    Algorithm:
        1. Project the PV on the vertical modes: q̃ = C_lm q.
        2. Solve one Helmholtz problem per mode m: (∇² − f₀² λₘ) ψ̃ₘ = q̃ₘ.
        3. Add to each mode the constant αₘ on the walls and the coasts that keeps the
           volume of every layer, ∫ ψ̃ₘ dA = 0, as MQGeometry does
           (louity/MQGeometry), in each piece of water that land cuts off.
        4. Project back on the layers, ψ = C_ml ψ̃.
        5. Sum the terms, the drag reading the same ψ.

    An interface lies f₀ (ψₖ₊₁ − ψₖ) / g′ₖ₊₁ above its depth at rest, so water passes
    from one layer to the next unless ∫ (ψₖ₊₁ − ψₖ) dA is constant. With ψ = 0 on the
    walls nothing holds it, and a wind whose curl has one sign fills or drains the top
    layer. With the constraint ψₖ is one number on all the walls, coasts and islands of
    a piece of water, which varies in time: no water crosses them, and none flows on
    balance between two of them.

    Attributes:
        params: Differentiable parameters.
        consts: Physical constants, array leaves that ``jax.grad`` reaches.
        grid: 2D Arakawa C-grid.
        ops: gridax's operations on the grid. They need no mask: ψ and q are constant
            on the nodes of a coast, as they are on the walls.
        mask: Optional Arakawa C-grid mask (``None`` = all-ocean).
        coast: The inversion with ψ = 0 on the coasts of the mask, or ``None`` if it
            has no land inside the walls.
        sines: The inversion by matrices of sines, or ``None`` for the FFT.
        modal: Precomputed modal transform.
        strat: Stratification profile.
        y_offset: ``y - y0`` at the T-points, from the middle of the domain.
        wind_forcing: Normalised wind stress curl pattern.
        seabed: The height b of the sea floor above the base of the bottom layer (m),
            at the nodes, or ``None`` for a flat one.
        waters: The pieces of water that the land of the mask cuts apart.
        poisson_bc: Spectral solver BC type for PV inversion.
        walls: The solution that is one on the walls, with which the inversion keeps
            the volume of each layer, or ``None`` for ψ = 0 on the walls and coasts.
        scheme: Scheme of the face values of the total PV, WENO-Z of order 9 unless
            given, or ``None`` for Arakawa's Jacobian.
        maps: f(y) and the speed of the internal waves as maps (`with_maps`), or
            ``None`` for the numbers f₀ and β and one stratification.

    Examples:
        A three-layer double gyre, spun by the wind from rest:

        >>> import jax.numpy as jnp
        >>> from sesmax_ocean.qg import BaroclinicQG, BaroclinicQGState
        >>> model = BaroclinicQG.create(nx=8, ny=8, wind_amplitude=1e-9)
        >>> rest = BaroclinicQGState(
        ...     potential_vorticity=jnp.zeros((3, *model.grid.shape))
        ... )
        >>> tendency = model.vector_field(0.0, rest).potential_vorticity
        >>> tendency.shape
        (3, 10, 10)

        The wind reaches only the top layer:

        >>> (
        ...     bool(jnp.abs(tendency[0]).max() > 0.0),
        ...     float(jnp.abs(tendency[1:]).max()),
        ... )
        (True, 0.0)
    """

    params: BaroclinicQGParams
    consts: BaroclinicQGPhysConsts
    grid: CartesianCGrid2D
    ops: GridOps
    mask: Mask2D | None
    modal: ModalTransform
    strat: StratificationProfile
    y_offset: Float[Array, "y x"]
    wind_forcing: Float[Array, "y x"]
    waters: Waters
    poisson_bc: str = eqx.field(static=True, default="dst")
    seabed: Float[Array, "y x"] | None = None
    walls: WallSolution | None = None
    coast: CoastInversion | None = None
    sines: SineInversion | None = None
    maps: SlowMaps | None = None
    #: The streamfunction of the state that :meth:`vector_field` is summing
    #: the terms of, so that the dynamics and the drag share one inversion
    #: (``jax.grad`` does not merge two). ``None`` everywhere else.
    _psi: Float[Array, "layer y x"] | None = eqx.field(default=None, repr=False)
    #: An upwinded scheme damps the PV variance that the eddies bring to the grid
    #: scale. ``None`` is Arakawa's Jacobian, which conserves enstrophy and leaves
    #: that to the viscosity.
    scheme: Scheme | None = eqx.field(static=True, default=WENOZ9)

    @property
    def jacobian(self) -> str:
        """The discretisation of the advection J(ψ, q), which a manifest records.

        ``"arakawa_three_term"`` is Arakawa's (1966) average of three forms, which
        conserves energy and enstrophy in the discrete sum
        (``gridax.arakawa_jacobian``). The energy it conserves is −½ Σₖ Hₖ Σ (ψₖ −
        ψₖ(wall)) qₖ ΔA, kinetic plus available potential energy;
        ``diagnose().kinetic_energy`` is the first of the two. With β and free-slip
        walls the enstrophy Σ q² of the relative PV is not an invariant (β exchanges it
        with the planetary part), and the walls make the total PV's enstrophy
        non-conservative; with β = 0 both energy and enstrophy are conserved.

        ``"flux_form"`` is the flux ∇·(u (q + βy)) with the face values of
        :attr:`scheme`, which conserves neither.
        """
        return "arakawa_three_term" if self.scheme is None else "flux_form"

    @property
    def _fixed_maps(self) -> SlowMaps | None:
        """The maps as constants: a gradient in them would miss their solve."""
        return jax.lax.stop_gradient(self.maps)

    @property
    def beta_y(self) -> Float[Array, "y x"]:
        """The planetary vorticity β (y − y₀), with β = ``consts.coriolis_gradient``.

        With maps it is f − f₀.
        """
        if self._fixed_maps is not None:
            return self._fixed_maps.planetary_vorticity
        return self.consts.coriolis_gradient * self.y_offset

    @property
    def helmholtz_lambdas(self) -> Float[Array, " mode"]:
        """f₀² λₘ, the modal eigenvalues λₘ scaled by ``consts.coriolis_parameter``."""
        return self.consts.coriolis_parameter**2 * self.modal.eigenvalues

    @property
    def keep_volume(self) -> bool:
        """Whether the inversion keeps the volume of each layer."""
        return self.walls is not None

    @property
    def seabed_vorticity(self) -> Float[Array, "y x"]:
        """f₀ b / H_K (1/s), what the sea floor adds to the PV of the bottom layer.

        Zero if the floor is flat.
        """
        if self.seabed is None:
            return jnp.zeros_like(self.y_offset)
        return self.consts.coriolis_parameter * self.seabed / self.strat.H[-1]

    @property
    def _walls_have_vorticity(self) -> bool:
        """Whether q is anything but zero on the walls and the coasts."""
        return self.keep_volume or self.params.slip is not None

    def _solve_modes(
        self, q: Float[Array, "mode y x"], lambdas: Float[Array, " mode"]
    ) -> Float[Array, "mode y x"]:
        """ψ̃ₘ of (∇² − f₀² λₘ) ψ̃ₘ = q̃ₘ, zero on the walls, the coasts and the ghosts.

        With maps the screening is theirs, and ``lambdas`` is not read.
        """
        if self._fixed_maps is not None:
            modal_streamfunction = self._fixed_maps.streamfunction(q)
        elif self.coast is not None:
            modal_streamfunction = self.coast(q, lambdas)
        elif self.sines is not None:
            modal_streamfunction = self.sines(q, lambdas)
        else:
            modal_streamfunction = pv_inversion(
                q,
                self.grid.spacing("x"),
                self.grid.spacing("y"),
                lambda_=lambdas,
                bc=self.poisson_bc,
            )
        inside = interior(modal_streamfunction, self.grid)
        return embed(inside, self.grid)

    def _with_volume_kept(
        self, modal_streamfunction: Float[Array, "mode y x"]
    ) -> Float[Array, "mode y x"]:
        """ψ̃ₘ + αₘ hₘ, with αₘ of each piece of water such that ∫ dA = 0 over it.

        So the layers have the volume of the state of rest. With maps the thickness of
        a layer goes with ψ̃ₘ / c², which is under the integral instead of ψ̃ₘ.
        """
        if self._fixed_maps is None:
            homogeneous, integral = (
                wall_solution(self, self.helmholtz_lambdas),
                self.waters.integral,
            )
        else:
            homogeneous, thickness = (
                jax.lax.stop_gradient(self.walls.values),
                self._fixed_maps.thickness_factor,
            )

            def integral(field: Float[Array, "mode y x"]) -> Float[Array, "mode piece"]:
                return self.waters.integral(thickness * field)

        # αₘ = −∫ ψ̃ₘ dA / ∫ hₘ dA
        wall_value = -integral(modal_streamfunction) / integral(homogeneous)
        return modal_streamfunction + self.waters.everywhere(wall_value) * homogeneous

    def _invert_pv(self, q: Float[Array, "layer y x"]) -> Float[Array, "layer y x"]:
        """The streamfunction of each layer's PV anomaly.

        Algorithm:
            1. Project q on the vertical modes: q̃ = C_lm q.
            2. Solve per mode: (∇² − f₀² λₘ) ψ̃ₘ = q̃ₘ.
            3. With ``keep_volume``, add the constant on the walls that has ∫ ψ̃ₘ dA = 0.
            4. Project back on the layers, ψ = C_ml ψ̃, the ghosts being as the walls.
        """
        # q̃ = C_lm q
        modal_vorticity = self.modal.to_modal(q)
        # (∇² − f₀² λₘ) ψ̃ₘ = q̃ₘ
        modal_streamfunction = self._solve_modes(
            modal_vorticity, self.helmholtz_lambdas
        )
        if self.keep_volume:
            modal_streamfunction = self._with_volume_kept(modal_streamfunction)
        # ψ = C_ml ψ̃
        return self.modal.to_layer(modal_streamfunction)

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
    ) -> BaroclinicQGState:
        """The advection of the total PV in each layer, −J(ψₖ, qₖ + βy)."""
        potential_vorticity = values(state.potential_vorticity)
        streamfunction = self._streamfunction(potential_vorticity)
        if self._walls_have_vorticity:
            potential_vorticity = self._with_walls(potential_vorticity, streamfunction)
        # qₖ + βy, the total PV of each layer
        total_vorticity = self._total_vorticity(potential_vorticity)
        # ∂ₜqₖ = −J(ψₖ, qₖ + βy)
        advection = self._advection(streamfunction, total_vorticity)
        return BaroclinicQGState(
            potential_vorticity=placed(advection, state.potential_vorticity, "T")
        )

    def _advection(
        self,
        streamfunction: Float[Array, "layer y x"],
        total_vorticity: Float[Array, "layer y x"],
    ) -> Float[Array, "layer y x"]:
        """−J(ψₖ, qₖ + βy), with the scheme of the model.

        With maps it is −(f₀/f) [J(ψₖ, ζₖ) − Σⱼ Sₖⱼ J(ψₖ, ψⱼ)] − J(ψₖ, f), where
        S = f² A is the stretching of the place: its slope is no gradient of vorticity.
        The scheme carries ζ + f − f₀ and s = Σⱼ Aₖⱼ ψⱼ, so what it damps of the
        stretching is what it damps without maps.
        """
        if self._fixed_maps is None:
            return self._carried(streamfunction, total_vorticity)
        factor = self._fixed_maps.speed_factor
        # f² c̄² / c² over f₀², the external mode apart: η / H of its s is too small to
        # matter, so it stays in q
        local = self._on_edges(self._fixed_maps.thickness_factor[-1] / factor**2)
        stretched = self._on_edges(self._internal_stretching(streamfunction))
        relative = total_vorticity + local * stretched

        def planetary(psi: Float[Array, "y x"]) -> Float[Array, "y x"]:
            return (1.0 - factor) * arakawa_jacobian(psi, self.beta_y, self.grid)

        return (
            self._carried(streamfunction, relative)
            - local * self._carried(streamfunction, stretched)
            - jax.vmap(planetary)(streamfunction)
        )

    def _carried(
        self,
        streamfunction: Float[Array, "layer y x"],
        tracer: Float[Array, "layer y x"],
    ) -> Float[Array, "layer y x"]:
        """−u · ∇c of a field c, with the scheme of the model: u is f₀/f times ∇⊥ψ."""
        if self.scheme is None:
            carried = -arakawa_jacobian(streamfunction, tracer, self.grid)
        else:
            carried = self._flux_form(streamfunction, tracer, self.scheme)
        return (
            carried
            if self._fixed_maps is None
            else self._fixed_maps.speed_factor * carried
        )

    def _on_edges(
        self, field: Float[Array, "*layer y x"]
    ) -> Float[Array, "*layer y x"]:
        """What a part of q is on the edges, where q is that of ψ on the walls."""
        return field

    def _internal_stretching(
        self, streamfunction: Float[Array, "layer y x"]
    ) -> Float[Array, "layer y x"]:
        """f₀² A ψ of the internal modes alone, or of the only mode of one layer."""
        return self._stretching(self._fixed_maps.stretching, streamfunction)

    def _stretching(
        self, lambdas: Float[Array, " mode"], psi: Float[Array, "layer y x"]
    ) -> Float[Array, "layer y x"]:
        """C_ml Λ C_lm ψ, with one number of Λ per mode."""
        amplitudes = einx.multiply(
            "mode, mode y x -> mode y x", lambdas, self.modal.to_modal(psi)
        )
        return self.modal.to_layer(amplitudes)

    def _screened(self, psi: Float[Array, "layer y x"]) -> Float[Array, "layer y x"]:
        """f₀² A ψ, what the interfaces take from the vorticity, or f² A ψ with maps."""
        if self._fixed_maps is not None:
            modes = self.modal.to_modal(psi)
            return self.modal.to_layer(self._fixed_maps.screening * modes)
        # f₀² A ψ = f₀² C_ml Λ C_lm ψ
        return self._stretching(self.helmholtz_lambdas, psi)

    def _total_vorticity(
        self, q: Float[Array, "layer y x"]
    ) -> Float[Array, "layer y x"]:
        """The PV that the flow carries, qₖ + βy, and f₀ b / H_K in the bottom layer."""
        total = einx.add("layer y x, y x -> layer y x", q, self.beta_y)
        if self.seabed is None:
            return total
        return total.at[-1].add(self.seabed_vorticity)

    def _flux_form(
        self,
        streamfunction: Float[Array, "layer y x"],
        total_vorticity: Float[Array, "layer y x"],
        scheme: Scheme,
    ) -> Float[Array, "layer y x"]:
        """−∇·(uₖ (qₖ + βy)), with the face values of ``scheme``."""
        fluxes = self._face_fluxes(streamfunction, total_vorticity, scheme)
        return -divergence(*fluxes, self.grid)

    def _face_fluxes(
        self,
        streamfunction: Float[Array, "layer y x"],
        total_vorticity: Float[Array, "layer y x"],
        scheme: Scheme,
    ) -> tuple[Float[Array, "layer y x"], Float[Array, "layer y x"]]:
        """uₖ (qₖ + βy) and vₖ (qₖ + βy) on the faces between the nodes.

        A scheme reads several nodes to each side, and the array holds one behind a
        wall. ψ and q are odd about a free-slip wall and βy is linear, so a reflection
        of each through its value on the wall gives the others, and every face takes
        the widest stencil. ``advect(bc=)`` has the walls on the faces of the cells;
        here they are the nodes 0 and N. The total PV is reflected through a coast in
        the same way, along the normal of each face (`through_the_coasts`), so a
        straight coast gives the fluxes of a wall. ψ needs no reflection there: the
        faces of a node of water read it no further than the coast.
        """
        # what the scheme reads, and the outermost faces, which carry no flux
        width = scheme.halo(staggered=True) + 1

        def through_the_walls(
            field: Float[Array, "layer y x"],
        ) -> Float[Array, "layer north east"]:
            # f(−x) = 2 f(0) − f(x), from the nodes 0 … N
            nodes = field[..., :-1, :-1]
            pad = [(0, 0), (width, width), (width, width)]
            return jnp.pad(nodes, pad, mode="reflect", reflect_type="odd")

        extended_vorticity = through_the_walls(total_vorticity)
        extended_streamfunction = through_the_walls(streamfunction)
        # the same cells on a larger basin
        num_y, num_x = (size - 2 for size in extended_streamfunction.shape[-2:])
        wider = CartesianCGrid2D.from_interior(
            num_x,
            num_y,
            num_x * self.grid.spacing("x"),
            num_y * self.grid.spacing("y"),
        )
        # (uₖ, vₖ) = (−∂ᵧψₖ, ∂ₓψₖ), non-divergent on the faces of a cell
        zonal, meridional = grad_perp(extended_streamfunction, wider, at="T")

        def flux(
            carried: Callable[[Float[Array, "layer north east"]], Any],
            normal: Literal["x", "y"],
        ) -> Float[Array, "layer north east"]:
            """The flux on the faces with a normal, of the field each of them reads."""
            if self.coast is None:
                return carried(extended_vorticity)
            wet = jnp.pad(self.coast.wet[:-1, :-1] > 0.5, width)
            (even, odd), is_odd = through_the_coasts(extended_vorticity, wet, normal)
            return jnp.where(is_odd, carried(odd), carried(even))

        # uₖ (qₖ + βy) on the faces
        zonal_flux = flux(
            lambda q: reconstruct(q, zonal, wider, axis="x", scheme=scheme), "x"
        )
        meridional_flux = flux(
            lambda q: reconstruct(q, meridional, wider, axis="y", scheme=scheme), "y"
        )
        # back on the faces of the nodes 0 … N and the ghost
        nodes = (
            Ellipsis,
            slice(width, width + self.grid.Ny),
            slice(width, width + self.grid.Nx),
        )
        return zonal_flux[nodes], meridional_flux[nodes]

    @property
    def wind(self) -> ForcingTerm:
        """The wind on the top layer, τ₀ F / H₁, times f / f₀ with maps.

        The vorticity of the current is f₀/f times ∇²ψ, which the state holds.
        """
        # τ₀ F / H₁
        curl = self.params.wind_amplitude * self.wind_forcing / self.strat.H[0]
        if self._fixed_maps is not None:
            curl = curl / self._fixed_maps.speed_factor
        forcing = ConstantForcing(curl)
        return ForcingTerm(forcing, place=add_to("potential_vorticity", layer=0))

    @property
    def drag(self) -> VorticityDrag:
        """The bottom drag, −κ ∇²ψ_K on the bottom layer."""
        return VorticityDrag(self.params.bottom_drag, self._bottom_vorticity, layer=-1)

    @property
    def viscosity(self) -> LateralViscosity:
        """The lateral viscosity, ν ∇²qₖ in every layer."""
        return LateralViscosity(
            self.params.lateral_viscosity,
            self._laplacian,
            fields=(("potential_vorticity", "T"),),
        )

    def _bottom_vorticity(self, q: Float[Array, "layer y x"]) -> Float[Array, "y x"]:
        """ζ_K = ∇²ψ_K of the bottom layer, from the inversion of q."""
        streamfunction = self._streamfunction(q)
        # ζ_K = ∇²ψ_K
        return self.ops.laplacian(streamfunction[-1], at="T")

    def _laplacian(self, field: Any, at: str) -> Any:
        """The Laplacian of the viscosity, gridax's at ``at``, with q on the walls."""
        if self._walls_have_vorticity:
            field = self._with_walls(field, self._streamfunction(values(field)))
        return self.ops.laplacian(field, at=at)

    def vector_field(
        self, t: float, state: PyTree, args: PyTree | None = None
    ) -> BaroclinicQGState:
        """Compute PV anomaly tendency for all layers, the sum :attr:`terms`.

        ψ is inverted once here and shared by the dynamics and the drag.
        """
        # ψ from q, once
        streamfunction = self._invert_pv(values(state.potential_vorticity))
        shared = eqx.tree_at(
            lambda model: model._psi, self, streamfunction, is_leaf=_is_none
        )
        return shared.terms(t, state, args)

    def apply_boundary_conditions(self, state: PyTree) -> BaroclinicQGState:
        """q = 0 on the four walls, on the corners 0 and N, and on the coasts.

        With ``keep_volume`` or a ``slip`` the PV of the walls is not zero, and the
        tendency reads the one that follows from ψ (:meth:`_with_walls`), not this.
        """
        return BaroclinicQGState(
            potential_vorticity=hold_walls(
                state.potential_vorticity, self.grid, self.coast
            )
        )

    def _with_walls(self, q: Any, streamfunction: Float[Array, "layer y x"]) -> Any:
        """q with the PV of ψ on the walls and the coasts.

        ζ = 0 on a free-slip wall, so qₖ = −f₀² Σⱼ Aₖⱼ ψⱼ there, one number for each
        layer and piece of water, and q is odd about it behind. Friction along the
        coast adds its ζ on the nodes of the coast.
        """
        # −f₀² λₘ ψ̃ₘ, from ψ on the walls
        on_the_walls = -self._screened(self.waters.on_the_shore(streamfunction))
        free = self.waters.area == 1.0
        # ζ of the friction along the coast
        rubbed = self._slip_vorticity(streamfunction)

        def held(array: Float[Array, "layer y x"]) -> Float[Array, "layer y x"]:
            above = jnp.where(free, array - on_the_walls, 0.0)
            free_slip = on_the_walls + fill_ghosts(above, self.grid, WALLS, stagger="X")
            return free_slip if rubbed is None else free_slip + rubbed

        return each(held, q)

    def _slip_vorticity(
        self, streamfunction: Float[Array, "layer y x"]
    ) -> Float[Array, "layer y x"] | None:
        """ζ on the walls and the coasts from friction, ``None`` for free slip."""
        if self.params.slip is None:
            return None
        return coast_vorticity(streamfunction, self.grid, self.waters, self.params.slip)

    def diagnose(self, state: PyTree) -> BaroclinicQGDiagnostics:
        """The streamfunction, the velocity, the energy and the enstrophy per layer."""
        potential_vorticity = values(state.potential_vorticity)
        streamfunction = self._invert_pv(potential_vorticity)

        # (uₖ, vₖ) = (−∂ᵧψₖ, ∂ₓψₖ), at V and U
        zonal_velocity, meridional_velocity = geostrophic_velocity(
            streamfunction, self.ops
        )
        if self._fixed_maps is not None:
            # f of the node south or west of the face, half a cell away
            zonal_velocity = self._fixed_maps.speed_factor * zonal_velocity
            meridional_velocity = self._fixed_maps.speed_factor * meridional_velocity
        # ∫ ½ (uₖ² + vₖ²) dA over all the faces, those by the walls too
        kinetic_energy = sum_kinetic_energy(
            zonal_velocity, meridional_velocity, self.grid, interior=False
        )
        # ∫ ½ qₖ² dA
        enstrophy = area_sum(0.5 * potential_vorticity**2, self.grid)
        # Σₖ
        total_kinetic_energy = einx.sum("[layer]", kinetic_energy)
        total_enstrophy = einx.sum("[layer]", enstrophy)
        # ζₖ = ∇²ψₖ
        relative_vorticity = self.ops.laplacian(streamfunction, at="T")

        return BaroclinicQGDiagnostics(
            streamfunction=streamfunction,
            zonal_velocity=zonal_velocity,
            meridional_velocity=meridional_velocity,
            kinetic_energy=kinetic_energy,
            total_kinetic_energy=total_kinetic_energy,
            enstrophy=enstrophy,
            total_enstrophy=total_enstrophy,
            relative_vorticity=relative_vorticity,
            rossby_radii=self.modal.rossby_radii,
        )

    def with_maps(
        self,
        *,
        coriolis_parameter: Float[ArrayLike, " #y"] | None = None,
        wave_speed: Float[ArrayLike, "#y #x"] | None = None,
    ) -> Self:
        """The model with an f, a stratification or both that vary over the box.

        It solves, with f₀ ψ the pressure over the density and u = (f₀/f) ∇⊥ψ,

            ∂ₜqₖ = −(f₀/f) [J(ψₖ, ζₖ) − Σⱼ Sₖⱼ J(ψₖ, ψⱼ)] − J(ψₖ, f) + (f/f₀) τ₀ F / H₁
                   + friction,        q = ζ − S ψ,   ζ = ∇²ψ,   S = f² A,

        with f(y) and A(x, y) those of each place. The maps change over a thousand
        kilometres and an eddy over a hundred, so their slopes are left out (Deremble et
        al. 2023), but for that of f in J(ψ, f). Energy is then kept only as far as
        those slopes are small.

        The state still holds qₖ, and that of a flow is another with other maps: make
        it from ψ. The inversion is a multigrid solve per mode, built for the maps, so
        the maps are constants of the model, and so are f₀, β and the speeds of the
        modes: their gradients are zero.

        Args:
            coriolis_parameter: f (1/s) on each row of nodes, y = j Δy. Its slope takes
                the place of β. ``None`` keeps f₀ + β (y − y₀) in J(ψ, f) alone.
            wave_speed: c (m/s) of the first internal mode, a number or one value per
                node. The other internal modes keep their ratio to it. ``None`` is that
                of the stratification of the model, and where it is zero or NaN, on
                land, the nearest known value serves.

        Raises:
            ConfigurationError: If the model has a ``seabed`` or maps already, or is of
                another class, a cell is more than twice as long as wide, a map has
                another shape than the grid, f changes its sign, or c is not positive on
                water.

        Examples:
            A deformation radius that shrinks to the north, as f grows and c falls:

            >>> import jax.numpy as jnp
            >>> from sesmax_ocean.qg import BaroclinicQG, BaroclinicQGState
            >>> f = jnp.linspace(6e-5, 1.2e-4, 18)
            >>> c = jnp.broadcast_to(jnp.linspace(3.0, 2.0, 18)[:, None], (18, 18))
            >>> model = BaroclinicQG.create(nx=16, ny=16, wind_amplitude=1e-9)
            >>> model = model.with_maps(coriolis_parameter=f, wave_speed=c)
            >>> rest = BaroclinicQGState(potential_vorticity=jnp.zeros((3, 18, 18)))
            >>> model.vector_field(0.0, rest).potential_vorticity.shape
            (3, 18, 18)
        """
        if type(self) is not BaroclinicQG:
            raise ConfigurationError(
                f"maps are for a BaroclinicQG, not a {type(self).__name__}: give it a "
                "model that has them"
            )
        if self.seabed is not None:
            raise ConfigurationError("a seabed does not go with maps of f or c")
        if self.maps is not None:
            raise ConfigurationError("the model has maps: give both in one call")
        plain = paramax.unwrap(self)
        maps = SlowMaps.on(plain, coriolis_parameter, wave_speed)
        model = dataclasses.replace(self, maps=maps)
        if self.walls is None:
            return model
        # hₘ − 1 is zero on the walls, and (∇² − 1/L_d²) (hₘ − 1) = 1/L_d²
        homogeneous = 1.0 + eqx.filter_jit(maps.streamfunction)(maps.screening)
        walls = WallSolution(homogeneous, self.walls.lambdas)
        return dataclasses.replace(model, walls=walls)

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
            wind_hat: The dimensionless wind amplitude τ̂ = τ₀ L²/(U² H₁).
                Defaults to β̂, the Sverdrup-balanced value.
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

            >>> from sesmax_ocean.qg import BaroclinicQG
            >>> model, scales = BaroclinicQG.from_nondimensional(
            ...     nx=32,
            ...     ny=32,
            ...     rossby=0.1,
            ...     beta_hat=1.0,
            ...     burger=(1.0, 0.01),
            ...     thickness_ratio=(0.5, 0.5),
            ...     delta_M=0.0,
            ...     check_resolution=False,
            ... )
            >>> model.consts.num_layers, scales.kind
            (2, 'advective')

            The coefficients are derived, so passing one is refused:

            >>> BaroclinicQG.from_nondimensional(  # doctest: +IGNORE_EXCEPTION_DETAIL
            ...     rossby=0.1,
            ...     beta_hat=1.0,
            ...     burger=(1.0, 0.01),
            ...     thickness_ratio=(0.5, 0.5),
            ...     delta_M=0.0,
            ...     coriolis_parameter=1e-4,
            ... )
            Traceback (most recent call last):
            ...
            ValueError: coriolis_parameter is derived from the dimensionless numbers
        """
        context = "BaroclinicQG.from_nondimensional"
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

        # ν = δ_M³ β̂
        viscosity = delta_M**3 * beta_hat
        # κ = δ_S β̂
        drag = delta_S * beta_hat
        # The RHS applies the wind as τ₀ F / H₁, so the dimensionless group
        # τ̂ = τ₀ L² / (U² H₁) maps to a kwarg carrying the top-layer thickness.
        wind_group = beta_hat if wind_hat is None else wind_hat
        wind_amplitude = wind_group * thickness[0]
        model = BaroclinicQG.create(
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
        poisson_bc: str = "dst",
        scheme: Scheme | None = WENOZ9,
        keep_volume: bool = True,
        mask: Mask2D | None = None,
        sine_matrices: bool = False,
        slip: float | None = None,
        seabed: Float[ArrayLike, "y x"] | None = None,
    ) -> BaroclinicQG:
        """Convenience factory for the multilayer QG model.

        Args:
            nx: Number of interior cells in x.
            ny: Number of interior cells in y.
            Lx: Domain length in x (m).
            Ly: Domain length in y (m).
            coriolis_parameter: The reference Coriolis parameter f₀ (1/s).
            coriolis_gradient: β, the meridional gradient of f (1/(m s)).
            num_layers: The number of layers K (ignored if ``stratification``
                is given).
            H: The layer thicknesses Hₖ (m), top to bottom (ignored if
                ``stratification`` is given).
            g_prime: The reduced gravities g′ₖ (m/s²) at each interface
                (ignored if ``stratification`` is given).
            stratification: Pre-built ``StratificationProfile``, or None
                to build from ``H`` and ``g_prime``.
            lateral_viscosity: The harmonic viscosity ν (m²/s).
            bottom_drag: The linear bottom drag κ (1/s).
            wind_amplitude: The amplitude τ₀ of the wind forcing.
            wind_profile: The profile F of the curl of the wind stress.
                ``"doublegyre"`` gives −sin(2πy/L_y), ``"single"`` sin(πy/L_y).
            poisson_bc: Spectral solver BC type for PV inversion.
            scheme: Scheme of the face values of the total PV. The default,
                ``gridax.schemes.WENO(9, variant="z")``, damps noise at the grid
                scale. ``None`` is Arakawa's Jacobian, which conserves energy and
                enstrophy.
            keep_volume: Whether the inversion keeps the volume of each layer, which
                needs the walls of ``poisson_bc="dst"``. ``False`` has ψ = 0 on the
                walls, to repeat an older run.
            mask: Optional Arakawa C-grid mask (``None`` = all-ocean). Its coasts are
                walls: ψ is constant on the corners that touch a dry cell. The
                inversion is factorised for them here, for this ``f₀`` and
                stratification, so call ``create`` outside a transformation and
                differentiate the leaves of the model.
            sine_matrices: Whether the inversion takes its sine transforms by matrix
                products and not by FFT, which is faster on a box of up to some 200
                nodes a side. The results agree to rounding. With land inside the
                walls it changes nothing.
            slip: The share of the current beside a wall or a coast that slips along
                it, 1 for free slip and 0 for no slip. ``None`` is free slip. The
                friction makes vorticity on the coast, which the flow carries offshore
                and the viscosity diffuses.
            seabed: The height b of the sea floor above the base of the bottom layer
                (m), on the whole array at the nodes of ψ, the corners x = i Δx and
                y = j Δy. ``None`` is a flat floor. QG takes b to be small against
                H_K, so smooth a real one.

        Returns:
            A ``BaroclinicQG`` model instance.

        Raises:
            ConfigurationError: If ``num_layers``, ``H``, and ``g_prime`` have
                inconsistent lengths (when ``stratification`` is None), or a mask
                with land inside the walls, ``keep_volume``, ``sine_matrices`` or a
                ``slip`` comes with another ``poisson_bc`` than ``"dst"``, or ``slip``
                is not between 0 and 1, or ``seabed`` has another shape than the grid
                or rises above the bottom layer.

        Examples:
            >>> from sesmax_ocean.qg import BaroclinicQG
            >>> model = BaroclinicQG.create(nx=8, ny=8)
            >>> model.consts.num_layers, model.grid.shape
            (3, (10, 10))

            The layer depths and the reduced gravities must agree in length:

            >>> BaroclinicQG.create(num_layers=2)  # doctest: +IGNORE_EXCEPTION_DETAIL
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

        # The modal transform (f₀² scales its eigenvalues)
        modal = ModalTransform.from_stratification(strat, coriolis_parameter)

        coast = CoastInversion.of_modes(
            mask, grid, modal, coriolis_parameter, poisson_bc
        )

        if keep_volume and poisson_bc != "dst":
            raise ConfigurationError(
                f"keep_volume needs poisson_bc='dst', not {poisson_bc!r}"
            )

        if sine_matrices and poisson_bc != "dst":
            raise ConfigurationError(
                f"sine_matrices needs poisson_bc='dst', not {poisson_bc!r}"
            )

        if slip is not None:
            if poisson_bc != "dst":
                raise ConfigurationError(
                    f"slip needs poisson_bc='dst', not {poisson_bc!r}"
                )
            # a constrained parameter comes wrapped
            share = float(paramax.unwrap(slip))
            if not 0.0 <= share <= 1.0:
                raise ConfigurationError(f"slip is between 0 and 1, not {share}")

        if seabed is not None:
            seabed = jnp.asarray(seabed, dtype=float)
            if seabed.shape != grid.shape:
                raise ConfigurationError(
                    f"seabed has the shape {seabed.shape}, not {grid.shape}"
                )
            if bool((seabed > strat.H[-1]).any()):
                raise ConfigurationError(
                    f"seabed rises to {float(seabed.max()):.0f} m, above the bottom "
                    f"layer of {float(strat.H[-1]):.0f} m"
                )

        params = BaroclinicQGParams(
            lateral_viscosity=as_parameter(lateral_viscosity),
            bottom_drag=as_parameter(bottom_drag),
            wind_amplitude=as_parameter(wind_amplitude),
            slip=None if slip is None else as_parameter(slip),
        )
        consts = BaroclinicQGPhysConsts(
            coriolis_parameter=coriolis_parameter,
            coriolis_gradient=coriolis_gradient,
            num_layers=nl,
        )

        # y = j Δy
        northward = jnp.arange(grid.Ny) * grid.spacing("y")
        y_points = einx.id("y -> y x", northward, x=grid.Nx)
        # y − y₀, which consts.coriolis_gradient multiplies
        y_offset = y_points - Ly / 2.0

        # F, the normalised curl of the wind stress
        if wind_profile == "single":
            # F = sin(πy / L_y)
            wind_forcing = jnp.sin(jnp.pi * y_points / Ly)
        else:
            # F = −sin(2πy / L_y), the double gyre
            wind_forcing = -jnp.sin(2.0 * jnp.pi * y_points / Ly)

        model = BaroclinicQG(
            params=params,
            consts=consts,
            grid=grid,
            ops=GridOps(grid, None),
            mask=mask,
            modal=modal,
            strat=strat,
            y_offset=y_offset,
            wind_forcing=wind_forcing,
            waters=Waters.of(
                np.ones(grid.shape) if mask is None else np.asarray(mask.wet(at="T"))
            ),
            poisson_bc=poisson_bc,
            seabed=seabed,
            coast=coast,
            sines=SineInversion.on(grid) if sine_matrices and coast is None else None,
            scheme=scheme,
        )
        if not keep_volume:
            return model
        lambdas = model.helmholtz_lambdas
        walls = WallSolution(eqx.filter_jit(solve_walls)(model, lambdas), lambdas)
        return dataclasses.replace(model, walls=walls)
