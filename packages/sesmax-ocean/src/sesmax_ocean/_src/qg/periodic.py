"""The layered quasi-geostrophic model in a box that wraps around, on a steady current.

∂ₜqₖ = −J(ψₖ, qₖ) − Uₖ ∂ₓqₖ − Γₖ ∂ₓψₖ − κ ∇²ψ_K δₖK − r qₖ + ν ∇²qₖ − ν₄ ∇⁴qₖ in each
layer k of K, with q = (∇² − f₀² A) ψ. ψₖ and qₖ are departures from a background
current Uₖ to the east, whose vorticity has the gradient Γ = β + f₀² A U to the north.
A is the stretching matrix of the stratification.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import einx
import equinox as eqx
import jax
import jax.numpy as jnp
import paramax
from jaxtyping import Array, ArrayLike, Float, PyTree
from spectraldiffx import FourierGrid2D, SpectralDerivative2D, SpectralHelmholtzSolver2D

from sesmax_core import (
    ModalTransform,
    Params,
    StratificationProfile,
    Term,
    TermFn,
    as_parameter,
)
from sesmax_core.fields import each, placed, values
from sesmax_ocean._src.errors import ConfigurationError
from sesmax_ocean._src.qg.baroclinic import (
    BaroclinicQGDiagnostics,
    BaroclinicQGPhysConsts,
    BaroclinicQGState,
)
from sesmax_ocean._src.qg.open_edges import _layered
from sesmax_ocean._src.terms import LateralViscosity, SumOfTerms, VorticityDrag
from sesmax_param.parameterizations import RayleighRelaxation


__all__ = ["PeriodicBaroclinicQG", "PeriodicBaroclinicQGParams"]


class PeriodicBaroclinicQGParams(Params):
    """Differentiable parameters of the layered QG model in a periodic box.

    Attributes:
        background_current: Uₖ, the steady current of each layer to the east (m/s).
        bottom_drag: The linear bottom drag κ (1/s).
        relaxation: The rate r at which the vorticity of every layer fades (1/s).
        lateral_viscosity: The harmonic viscosity ν (m²/s).
        hyperviscosity: The biharmonic viscosity ν₄ (m⁴/s).

    Examples:
        >>> from sesmax_ocean.qg import PeriodicBaroclinicQG
        >>> model = PeriodicBaroclinicQG.create(nx=8, ny=8, bottom_drag=1e-7)
        >>> model.params.bottom_drag.shape, model.params.background_current.shape
        ((), (2,))
    """

    background_current: Float[Array, " layer"]
    bottom_drag: Float[Array, ""]
    relaxation: Float[Array, ""]
    lateral_viscosity: Float[Array, ""]
    hyperviscosity: Float[Array, ""]


class PeriodicBaroclinicQG(SumOfTerms):
    """Multilayer QG in a doubly periodic box, around a steady sheared current.

    ∂ₜqₖ = −J(ψₖ, qₖ) − Uₖ ∂ₓqₖ − Γₖ ∂ₓψₖ in each layer k, plus the drag −κ ζ_K on the
    bottom one, the relaxation −r qₖ and the viscosities ν ∇²qₖ − ν₄ ∇⁴qₖ, with
    q = (∇² − f₀² A) ψ and Γ = β + f₀² A U.

    It is the box for eddies that feed on a sheared current: there are no walls, and
    the statistics are the same everywhere. ψ and q are the departures from the
    background, so they wrap around although the background, ψ = −Uₖ y, does not. A
    diagnostic or an observable is of the departure too.

    The state is q on the ny × nx nodes x = i Δx, y = j Δy, with no ghost ring. The
    derivatives and the inversion are those of the Fourier series, and a product drops
    the waves it cannot hold (the 2/3 rule), so does ``apply_boundary_conditions``. With
    no friction and no background the energy −½ Σₖ Hₖ ∫ ψₖ qₖ dA and the enstrophy
    ½ Σₖ Hₖ ∫ qₖ² dA change only by the error of the time step. The enstrophy of one
    layer, and the sum without Hₖ that ``diagnose`` gives, hold for β = 0 only.

    Algorithm:
        1. Project q on the vertical modes.
        2. Divide each wave of mode m by −(κ_x² + κ_y² + f₀² λₘ), the mean set to zero.
        3. Project back on the layers, which gives ψ.
        4. Sum the terms, the drag reading the same ψ.

    Attributes:
        params: Differentiable parameters, the background current among them.
        consts: Physical constants, array leaves that ``jax.grad`` reaches.
        modal: Precomputed modal transform.
        strat: Stratification profile.
        grid: The nodes and the wavenumbers of the box.
        nonlinear: Whether J(ψₖ, qₖ) is there. Without it the model is linear and the
            same everywhere, so each wavenumber steps on its own.

    Examples:
        A single wave in water at rest does not advect itself, so with β = 0 it stays
        where it is:

        >>> import jax.numpy as jnp
        >>> from sesmax_ocean.qg import PeriodicBaroclinicQG
        >>> model = PeriodicBaroclinicQG.create(
        ...     nx=16, ny=16, Lx=1e6, Ly=1e6, coriolis_gradient=0.0
        ... )
        >>> x = jnp.arange(16) * 1e6 / 16
        >>> wave = jnp.broadcast_to(
        ...     1e3 * jnp.sin(2 * jnp.pi * x / 1e6), (2, 16, 16)
        ... )
        >>> state = model.state_of(wave)
        >>> tendency = model.vector_field(0.0, state).potential_vorticity
        >>> float(jnp.abs(tendency).max()) < 1e-16
        True

        The inversion gives its streamfunction back:

        >>> psi = model.diagnose(state).streamfunction
        >>> bool(jnp.allclose(psi, wave, atol=1e-2))
        True
    """

    params: PeriodicBaroclinicQGParams
    consts: BaroclinicQGPhysConsts
    modal: ModalTransform
    strat: StratificationProfile
    grid: FourierGrid2D = eqx.field(static=True)
    nonlinear: bool = eqx.field(static=True, default=True)
    #: The streamfunction of the state that :meth:`vector_field` is summing the terms
    #: of, so that the advection and the drag share one inversion.
    _psi: Float[Array, "layer y x"] | None = eqx.field(default=None, repr=False)

    @classmethod
    def create(
        cls,
        nx: int = 64,
        ny: int = 64,
        Lx: float = 1.0e6,
        Ly: float = 1.0e6,
        *,
        H: Sequence[float] = (500.0, 4000.0),
        g_prime: Sequence[float] = (9.81, 0.018),
        background_current: Float[ArrayLike, " layer"] | None = None,
        coriolis_parameter: float = 9.375e-5,
        coriolis_gradient: float = 1.754e-11,
        bottom_drag: float = 0.0,
        relaxation: float = 0.0,
        lateral_viscosity: float = 0.0,
        hyperviscosity: float = 0.0,
        nonlinear: bool = True,
    ) -> PeriodicBaroclinicQG:
        """The model from its box, its layers and its coefficients.

        Args:
            nx: The number of nodes in x.
            ny: The number of nodes in y.
            Lx: The length after which the box repeats in x (m).
            Ly: The length after which it repeats in y (m).
            H: The layer thicknesses Hₖ (m), top to bottom.
            g_prime: The reduced gravity g′ₖ (m/s²) at the top of each layer, the first
                being that of the surface.
            background_current: Uₖ of each layer (m/s), eastward, or ``None`` for water
                at rest.
            coriolis_parameter: The reference Coriolis parameter f₀ (1/s).
            coriolis_gradient: β, the meridional gradient of f (1/(m s)).
            bottom_drag: κ (1/s).
            relaxation: r (1/s).
            lateral_viscosity: ν (m²/s).
            hyperviscosity: ν₄ (m⁴/s).
            nonlinear: Whether the departures advect one another.

        Raises:
            ConfigurationError: If ``H``, ``g_prime`` and ``background_current`` do not
                have one value per layer.

        Examples:
            >>> from sesmax_ocean.qg import PeriodicBaroclinicQG
            >>> PeriodicBaroclinicQG.create(  # doctest: +IGNORE_EXCEPTION_DETAIL
            ...     H=(500.0, 4000.0), background_current=(0.1, 0.05, 0.0)
            ... )
            Traceback (most recent call last):
            ...
            ConfigurationError: background_current has the shape (3,), not (2,)
        """
        num_layers = len(H)
        if len(g_prime) != num_layers:
            raise ConfigurationError(
                f"len(H) ({num_layers}) and len(g_prime) ({len(g_prime)}) must be equal"
            )
        current = as_parameter(
            jnp.zeros(num_layers) if background_current is None else background_current
        )
        # a constrained parameter has its shape once it is unwrapped
        shape = jnp.shape(paramax.unwrap(current))
        if shape != (num_layers,):
            raise ConfigurationError(
                f"background_current has the shape {shape}, not ({num_layers},)"
            )
        strat = StratificationProfile.from_layers(H=list(H), g_prime=list(g_prime))
        return cls(
            params=PeriodicBaroclinicQGParams(
                background_current=current,
                bottom_drag=as_parameter(bottom_drag),
                relaxation=as_parameter(relaxation),
                lateral_viscosity=as_parameter(lateral_viscosity),
                hyperviscosity=as_parameter(hyperviscosity),
            ),
            consts=BaroclinicQGPhysConsts(
                coriolis_parameter=coriolis_parameter,
                coriolis_gradient=coriolis_gradient,
                num_layers=num_layers,
            ),
            modal=ModalTransform.from_stratification(strat, coriolis_parameter),
            strat=strat,
            grid=FourierGrid2D.from_N_L(nx, ny, Lx, Ly),
            nonlinear=nonlinear,
        )

    @property
    def helmholtz_lambdas(self) -> Float[Array, " mode"]:
        """f₀² λₘ, the modal eigenvalues λₘ scaled by ``consts.coriolis_parameter``."""
        return self.consts.coriolis_parameter**2 * self.modal.eigenvalues

    @property
    def background_gradient(self) -> Float[Array, " layer"]:
        """Γ = β + f₀² A U, the northward gradient of the background's vorticity."""
        model = paramax.unwrap(self)
        # Γ = β + f₀² A U
        stretching = model._stretching(model.params.background_current)
        return model.consts.coriolis_gradient + stretching

    def _stretching(
        self, field: Float[Array, "layer ..."]
    ) -> Float[Array, "layer ..."]:
        """f₀² A x, through the vertical modes, as the inversion has it."""
        stretched = einx.multiply(
            "mode, mode ... -> mode ...",
            self.helmholtz_lambdas,
            self.modal.to_modal(field),
        )
        return self.modal.to_layer(stretched)

    @property
    def _calculus(self) -> SpectralDerivative2D:
        """The derivatives of the Fourier series, of one layer."""
        return SpectralDerivative2D(self.grid)

    def _invert_pv(self, q: Float[Array, "layer y x"]) -> Float[Array, "layer y x"]:
        """ψ of (∇² − f₀² A) ψ = q, with the mean of each layer zero."""
        solver = SpectralHelmholtzSolver2D(self.grid)

        def solve(
            vorticity: Float[Array, "y x"], shift: Float[Array, ""]
        ) -> Float[Array, "y x"]:
            return solver.solve(vorticity, shift, zero_mean=True)

        # (∇² − f₀² λₘ) ψ̃ₘ = q̃ₘ
        modal = jax.vmap(solve)(self.modal.to_modal(q), self.helmholtz_lambdas)
        # ψ = C_ml ψ̃
        return self.modal.to_layer(modal)

    def _streamfunction(
        self, q: Float[Array, "layer y x"]
    ) -> Float[Array, "layer y x"]:
        """ψ of q: the one :meth:`vector_field` shares, or a new inversion."""
        return self._invert_pv(q) if self._psi is None else self._psi

    def state_of(
        self, streamfunction: Float[ArrayLike, "layer y x"]
    ) -> BaroclinicQGState:
        """The state of a flow, q = (∇² − f₀² A) ψ.

        Args:
            streamfunction: ψₖ of the departure from the background (m²/s), at the
                nodes. The mean of each layer is taken off, because it moves no water.

        Raises:
            ConfigurationError: If it does not have a value per layer and node.

        Examples:
            >>> import jax.numpy as jnp
            >>> from sesmax_ocean.qg import PeriodicBaroclinicQG
            >>> model = PeriodicBaroclinicQG.create(nx=8, ny=8)
            >>> rest = model.state_of(jnp.ones((2, 8, 8)))
            >>> float(jnp.abs(rest.potential_vorticity).max())
            0.0
        """
        model = paramax.unwrap(self)
        shape = (self.consts.num_layers, self.grid.Ny, self.grid.Nx)
        psi = _layered("streamfunction", streamfunction, shape)
        mean = einx.mean("layer [y x] -> layer", psi)
        departure = einx.subtract("layer y x, layer -> layer y x", psi, mean)
        # q = (∇² − f₀² A) ψ
        relative = jax.vmap(self._calculus.laplacian)(departure)
        vorticity = relative - model._stretching(departure)
        return BaroclinicQGState(potential_vorticity=vorticity)

    @property
    def terms(self) -> Term:
        """The sum of the advection, the drag, the relaxation and the viscosities."""
        return (
            TermFn(self.dynamics)
            + self.drag
            + self.relaxation
            + self.viscosity
            + self.hyperviscosity
        )

    def dynamics(
        self, t: float, state: PyTree, args: PyTree | None = None
    ) -> BaroclinicQGState:
        """The advection, −J(ψₖ, qₖ) − Uₖ ∂ₓqₖ − Γₖ ∂ₓψₖ."""
        vorticity = values(state.potential_vorticity)
        streamfunction = self._streamfunction(vorticity)
        calculus = self._calculus
        # Uₖ qₖ + Γₖ ψₖ
        carried = einx.multiply(
            "layer, layer y x -> layer y x", self.params.background_current, vorticity
        ) + einx.multiply(
            "layer, layer y x -> layer y x", self.background_gradient, streamfunction
        )
        # −∂ₓ(Uₖ qₖ + Γₖ ψₖ)
        tendency = -jax.vmap(lambda field: calculus.gradient(field)[0])(carried)
        if self.nonlinear:
            # −J(ψₖ, qₖ)
            tendency = tendency - jax.vmap(calculus.jacobian)(streamfunction, vorticity)
        return BaroclinicQGState(
            potential_vorticity=placed(tendency, state.potential_vorticity, "T")
        )

    @property
    def drag(self) -> VorticityDrag:
        """The bottom drag, −κ ∇²ψ_K on the bottom layer."""
        return VorticityDrag(self.params.bottom_drag, self._bottom_vorticity, layer=-1)

    @property
    def relaxation(self) -> RayleighRelaxation:
        """The relaxation, −r qₖ in every layer."""
        return RayleighRelaxation(
            self.params.relaxation, fields=("potential_vorticity",)
        )

    @property
    def viscosity(self) -> LateralViscosity:
        """The harmonic viscosity, ν ∇²qₖ in every layer."""
        return LateralViscosity(
            self.params.lateral_viscosity,
            self._laplacian,
            fields=(("potential_vorticity", "T"),),
        )

    @property
    def hyperviscosity(self) -> Term:
        """The biharmonic viscosity, −ν₄ ∇⁴qₖ in every layer."""
        return TermFn(self._biharmonic_damping)

    def _bottom_vorticity(self, q: Float[Array, "layer y x"]) -> Float[Array, "y x"]:
        """ζ_K = ∇²ψ_K of the bottom layer, from the inversion of q."""
        return self._calculus.laplacian(self._streamfunction(q)[-1])

    def _laplacian(self, field: Any, at: str) -> Any:
        """∇² of each layer; every field is at the nodes, whatever ``at`` says."""
        return each(jax.vmap(self._calculus.laplacian), field)

    def _biharmonic_damping(
        self, t: float, state: PyTree, args: PyTree | None = None
    ) -> BaroclinicQGState:
        """−ν₄ ∇⁴qₖ."""

        def damp(q: Float[Array, "layer y x"]) -> Float[Array, "layer y x"]:
            return -self.params.hyperviscosity * jax.vmap(self._calculus.biharmonic)(q)

        return BaroclinicQGState(
            potential_vorticity=each(damp, state.potential_vorticity)
        )

    def vector_field(
        self, t: float, state: PyTree, args: PyTree | None = None
    ) -> BaroclinicQGState:
        """The tendency of q, the sum :attr:`terms`, which share one inversion."""
        # ψ from q, once
        streamfunction = self._invert_pv(values(state.potential_vorticity))
        shared = eqx.tree_at(
            lambda model: model._psi,
            self,
            streamfunction,
            is_leaf=lambda leaf: leaf is None,
        )
        return shared.terms(t, state, args)

    def apply_boundary_conditions(self, state: PyTree) -> BaroclinicQGState:
        """q without the waves that a product cannot hold; no edge needs a value."""
        keep = jax.vmap(self._calculus.apply_dealias)
        return BaroclinicQGState(
            potential_vorticity=each(keep, state.potential_vorticity)
        )

    def diagnose(self, state: PyTree) -> BaroclinicQGDiagnostics:
        """The streamfunction, the velocity, the energy and the enstrophy per layer.

        They are of the departure from the background, all at the nodes.
        """
        vorticity = values(state.potential_vorticity)
        streamfunction = self._invert_pv(vorticity)
        # (uₖ, vₖ) = (−∂ᵧψₖ, ∂ₓψₖ)
        zonal_velocity, meridional_velocity = jax.vmap(
            self._calculus.velocity_from_streamfunction
        )(streamfunction)
        # dA = Δx Δy
        cell_area = self.grid.dx * self.grid.dy
        # ∫ ½ (uₖ² + vₖ²) dA
        speed_squared = zonal_velocity**2 + meridional_velocity**2
        kinetic_energy = (
            0.5 * cell_area * einx.sum("layer [y x] -> layer", speed_squared)
        )
        # ∫ ½ qₖ² dA
        enstrophy = 0.5 * cell_area * einx.sum("layer [y x] -> layer", vorticity**2)
        return BaroclinicQGDiagnostics(
            streamfunction=streamfunction,
            zonal_velocity=zonal_velocity,
            meridional_velocity=meridional_velocity,
            kinetic_energy=kinetic_energy,
            total_kinetic_energy=einx.sum("[layer]", kinetic_energy),
            enstrophy=enstrophy,
            total_enstrophy=einx.sum("[layer]", enstrophy),
            # ζₖ = ∇²ψₖ
            relative_vorticity=jax.vmap(self._calculus.laplacian)(streamfunction),
            rossby_radii=self.modal.rossby_radii,
        )
