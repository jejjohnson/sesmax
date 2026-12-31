"""One-layer QG of the sea level, in a box whose edges follow a series of maps.

The state is the sea level η, which is what an altimeter sees. A step carries it over a
block of a few hours with `OpenBaroclinicQG` around the map of the start of the block,
and then adds a flux. The flux is the control of the reduced-order 4D-Var of Le Guillou
et al., and the edges of the box take the maps of an earlier product. The same flow can
carry the sea-surface temperature along, and the temperature can act on the flow.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, ClassVar

import einx
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import paramax
from geophysix.constants import STANDARD
from gridax import CartesianCGrid2D, Mask2D, ssh_to_streamfn, streamfn_to_ssh
from gridax.schemes import Scheme, Upwind
from integrix.march import heun_step
from jaxtyping import Array, ArrayLike, Bool, Float, PyTree, ScalarLike

from sesmax_core import State, as_parameter
from sesmax_core.domain import Domain
from sesmax_core.fields import values
from sesmax_core.forcing import ForcingProtocol, InterpolatedForcing
from sesmax_ocean._src.errors import ConfigurationError
from sesmax_ocean._src.qg.baroclinic import BaroclinicQG, BaroclinicQGState
from sesmax_ocean._src.qg.open_edges import OpenBaroclinicQG
from sesmax_ocean._src.qg.slow_maps import SlowMaps
from sesmax_param.basis import flux_series


__all__ = [
    "SeaLevelQG",
    "SeaLevelQGState",
    "SeaLevelTemperatureState",
    "following_flux",
]

#: The default scheme of the total PV, that of Le Guillou et al.
UPWIND3 = Upwind(3)

#: How many rows of nodes of land hold a T that acts on the flow. The widest scheme,
#: WENO9, reads the PV five nodes away, and that PV reads ψ one node further.
INLAND = 6


class SeaLevelQGState(State):
    """The state of `SeaLevelQG`.

    Attributes:
        sea_level: η (m) at the nodes of ψ, on the whole array.

    Examples:
        >>> import jax.numpy as jnp
        >>> SeaLevelQGState(sea_level=jnp.zeros((6, 6))).sea_level.shape
        (6, 6)
    """

    scale_kinds: ClassVar[dict[str, str]] = {"sea_level": "height_anomaly"}

    sea_level: Float[Array, "y x"]


class SeaLevelTemperatureState(SeaLevelQGState):
    """The state of a `SeaLevelQG` that carries a sea-surface temperature.

    Attributes:
        sea_level: η (m) at the nodes of ψ, on the whole array.
        temperature: T (K) on the same nodes, the anomaly that the flow carries. What it
            holds on land is not read.

    Examples:
        >>> import jax.numpy as jnp
        >>> calm = jnp.zeros((6, 6))
        >>> SeaLevelTemperatureState(calm, temperature=calm + 1.0).temperature.shape
        (6, 6)
    """

    scale_kinds: ClassVar[dict[str, str]] = {
        "sea_level": "height_anomaly",
        "temperature": "tracer",
    }

    temperature: Float[Array, "y x"]


class SeaLevelQG(eqx.Module):
    """One-layer QG that steps the sea level in blocks, with a flux after each.

    Over a block from t to t + Δt, with η_b the map at t, ψ = g η / f₀ and
    L_d = c / f₀:

        q′ = (∇² − 1/L_d²)(ψ − ψ_b)
        ∂ₜq′ = −J(ψ, q_b + q′ + βy)
        η(t + Δt) = (f₀/g) ψ(t + Δt) + Δt F(t)

    The flow at the edges is that of η_b for the whole block, and the next block takes
    the next map. The nodes next to an edge keep the PV of the map too, so a jump of
    the edges from one map to the next does not enter the box as a line of vorticity.

    **A deep current.** One layer hides most of its mean flow from its eddies. The slope
    of a sea level with the current U makes a gradient of q too, so a wave of the
    wavenumber κ drifts east at only (U κ² − β) / (κ² + 1/L_d²): with L_d = 17 km and
    1/κ = 49 km, 11 % of U, less what β takes. ``deep_current`` is a steady current U_b
    that is the same at all depths. It makes no such gradient, so it carries the eddies
    at its full speed:

        ∂ₜq′ = −J(ψ, q_b + q′ + βy) − U_b · ∇(q_b + q′)

    The maps and the mean topography stay in ψ, so U_b is only what they do not hold.
    The sea level does not show it, nor do the currents taken from it.

    **Temperature.** With a ``temperature_background`` T_b(t) the state is a
    `SeaLevelTemperatureState`, with the anomaly T of the sea-surface temperature. The
    flow of the sea level carries it and it does not act on the flow:

        ∂ₜT = −J(ψ, T) − U_b · ∇T
        T(t + Δt) = T(end of the block) + Δt F_T(t)

    Images of the temperature then say something about the sea level between the tracks
    of the altimeters, because they show where the flow took the water. The flux F_T
    stands for what advection leaves out. Take a smooth field off the images first,
    since the heating of the seasons is no advection. The nodes on and next to an edge
    hold T_b, which is what flows in, and a node of the coast has the mean of the water
    beside it.

    **Thermal QG.** With a ``steric_height`` σ (m/K) the temperature acts on the flow
    too. T is then that of the whole moving layer, and σ, its depth times its thermal
    expansion, is how much one kelvin raises the sea level. Half of that rise does
    not drive the mean current of the layer, because the warm water is lighter from top
    to bottom:

        ψ = (g/f₀) (η − σ T / 2),      θ = (g/f₀) σ T / 2
        ∂ₜq′ = −J(ψ, q_b + q′ + βy) + J(ψ, θ) / L_d²

    These are the equations of Warneford and Dellar (2013), with ψ the flow averaged
    over the layer and ψ + θ the flow at the surface. Both carry T alike. A flow along
    the lines of equal temperature feels nothing, and without friction and flux the
    energy ½ ∫ (|∇ψ|² + ψ² / L_d²) dA stays. Where the current runs with the warm water
    on its right (in the north), as the Gulf Stream does, waves of all short lengths
    grow at up to √(∂ᵧψ ∂ᵧθ) / L_d, so the model needs an upwind scheme or a viscosity.
    A flux F_T heats the layer under a fixed sea level: the rise that comes with it
    belongs in F.

    **Maps of f and c.** Over ten degrees of latitude f changes by a quarter, and the
    speed c of the long waves falls across a front. `create` takes f(y) and c(x, y) as
    maps. With f₀ the mean of f, ψ = g η / f₀ and L_d = c / f of each place, the flow is
    that of the current u = (g/f) k × ∇η above a deep layer at rest:

        ∂ₜ(∇²ψ − ψ / L_d²) = −(f₀/f) J(ψ, ∇²ψ) − J(ψ, f)

    So a wide eddy drifts west at the β L_d² of its own latitude and water mass. Three
    things are left out. The slope of 1/L_d² is not a gradient of vorticity that the
    flow feels, as it would be in q′ above. The slope of f₀/f is left out beside that
    of an eddy, although u is no longer free of divergence: its divergence −β v / f is
    what makes J(ψ, f) here. And c is that of the ocean at rest, so an eddy that
    thickens the upper layer does not speed itself up.

    It has the ``step`` of a `sesmax_core.Model`, which `rollout` and an experiment's
    ``Problem`` call, and is not one: the flux arrives once per block, so there is no
    tendency to integrate. The step of a window is the block, such as six hours.

    Attributes:
        box: The one-layer model in the closed box, with its grid, scheme and friction.
        background: η_b(t) (m) on the grid, such as an `InterpolatedForcing` of daily
            maps.
        flux: F(t) (m/s) on the grid, or ``None``.
        substeps: The steps of the second-order Runge-Kutta scheme in a block.
        dynamics: Whether the flow moves the sea level. ``False`` leaves the flux alone,
            the run that says what the dynamics are worth.
        deep_current: U_b, (east, north) in m/s, a leaf that a fit may estimate, or
            ``None``.
        temperature_background: T_b(t) (K) on the grid, or ``None`` for a model without
            temperature.
        temperature_flux: F_T(t) (K/s) on the grid, or ``None``.
        steric_height: σ (m/K), a leaf that a fit may estimate, or ``None`` for a
            temperature that does not act on the flow.
        recompute: Whether a gradient runs each block again and does not store what
            happens inside it.

    Examples:
        An eddy on a box of 1000 km, moved for six hours in steps of 20 minutes, with
        edges at rest:

        >>> import jax.numpy as jnp
        >>> from sesmax_core.forcing import ConstantForcing
        >>> from sesmax_ocean.qg import SeaLevelQG
        >>> rest = ConstantForcing(jnp.zeros((22, 22)))
        >>> model = SeaLevelQG.create(
        ...     nx=20, ny=20, Lx=1e6, Ly=1e6, background=rest, substeps=18
        ... )
        >>> y, x = jnp.meshgrid(*model.domain.coords_axis, indexing="ij")
        >>> r2 = ((x - 5e5) ** 2 + (y - 5e5) ** 2) / 1e5**2
        >>> eddy = SeaLevelQGState(sea_level=0.3 * jnp.exp(-r2))
        >>> later = model.step(eddy, 21600.0)
        >>> bool(jnp.abs(later.sea_level - eddy.sea_level).max() < 0.01)
        True
    """

    box: BaroclinicQG
    background: ForcingProtocol
    flux: ForcingProtocol | None = None
    substeps: int = eqx.field(static=True, default=18)
    dynamics: bool = eqx.field(static=True, default=True)
    deep_current: Float[Array, " 2"] | None = None
    temperature_background: ForcingProtocol | None = None
    temperature_flux: ForcingProtocol | None = None
    steric_height: Float[Array, ""] | None = None
    recompute: bool = eqx.field(static=True, default=True)

    def __check_init__(self) -> None:
        if self.box.consts.num_layers != 1:
            raise ConfigurationError(
                f"SeaLevelQG: the box must have one layer, not "
                f"{self.box.consts.num_layers}"
            )
        if self.substeps < 1:
            raise ConfigurationError(
                f"SeaLevelQG: substeps must be positive, not {self.substeps}"
            )
        if self.temperature_flux is not None and self.temperature_background is None:
            raise ConfigurationError(
                "SeaLevelQG: a temperature_flux needs a temperature_background"
            )
        if self.steric_height is not None:
            if self.temperature_background is None:
                raise ConfigurationError(
                    "SeaLevelQG: a steric_height needs a temperature_background"
                )
            if self.maps is not None or self.deep_current is not None:
                raise ConfigurationError(
                    "SeaLevelQG: a steric_height does not go with a deep_current or "
                    "maps of f or c"
                )
        if self.maps is not None and self.deep_current is not None:
            raise ConfigurationError(
                "SeaLevelQG: a deep_current does not go with maps of f or c"
            )

    @classmethod
    def create(
        cls,
        *,
        nx: int,
        ny: int,
        Lx: float,
        Ly: float,
        background: ForcingProtocol,
        flux: ForcingProtocol | None = None,
        coriolis_parameter: float | Float[ArrayLike, " y"] = 9e-5,
        coriolis_gradient: float = 0.0,
        wave_speed: float | Float[ArrayLike, "y x"] = 2.7,
        scheme: Scheme | None = UPWIND3,
        lateral_viscosity: float = 0.0,
        mask: Mask2D | None = None,
        substeps: int = 18,
        dynamics: bool = True,
        deep_current: Float[ArrayLike, " 2"] | None = None,
        temperature_background: ForcingProtocol | None = None,
        temperature_flux: ForcingProtocol | None = None,
        steric_height: ScalarLike | None = None,
        recompute: bool = True,
        sine_matrices: bool = False,
    ) -> SeaLevelQG:
        """Build the model from the size of the box and the speed of the long waves.

        Args:
            nx: The number of cells in x.
            ny: The number of cells in y.
            Lx: The length of the box in x (m).
            Ly: The length of the box in y (m).
            background: η_b(t) (m) on the grid.
            flux: F(t) (m/s) on the grid, or ``None``.
            coriolis_parameter: f₀ (1/s), or f(y) on the rows of nodes y = j Δy, with
                j = 0 … ny + 1.
            coriolis_gradient: β (1/(m s)). Leave it out with f(y), whose slope it is.
            wave_speed: c (m/s), the speed of the first baroclinic long gravity wave,
                which sets the deformation radius L_d = c / f₀. Or c(x, y) on the grid,
                as the maps of ``background``. On a shallow shelf c falls to zero: keep
                L_d above a cell or two there. With a map of f or c a step takes
                several times as long.
            scheme: The scheme of the face values of the PV; ``None`` is Arakawa's
                Jacobian.
            lateral_viscosity: ν (m²/s), which acts on q′.
            mask: The land, or ``None``.
            substeps: The steps of the Runge-Kutta scheme in a block.
            dynamics: Whether the flow moves the sea level.
            deep_current: U_b, (east, north) in m/s, a steady current that is the same
                at all depths and in the whole box, or ``None``. There can be no land
                in the box with it.
            temperature_background: T_b(t) (K) on the grid, for a state with a
                temperature.
            temperature_flux: F_T(t) (K/s) on the grid, or ``None``.
            steric_height: σ (m/K), how much the sea level rises when the layer warms
                by one kelvin, which makes the model thermal QG. It is the depth of
                the layer times its thermal expansion: 0.05 for 250 m and 2e-4 per
                kelvin. ``None`` is a temperature that the
                flow only carries.
            recompute: Whether a gradient runs each block again, which saves memory.
                Every product with the tangent or the adjoint then runs the model once
                more, so ``False`` makes a Gauss-Newton solve faster where the steps
                of its window fit in memory.
            sine_matrices: Whether the inversion of the PV takes its sine transforms
                by matrix products, as in ``BaroclinicQG.create``.

        Returns:
            The model.
        """
        gravity = STANDARD.standard_gravity
        with_maps = np.ndim(coriolis_parameter) > 0 or np.ndim(wave_speed) > 0
        rows, speeds = coriolis_parameter, wave_speed
        if np.ndim(rows) > 0:
            if coriolis_gradient != 0.0:
                raise ConfigurationError(
                    "coriolis_gradient is the slope of the map coriolis_parameter; "
                    "give one of the two"
                )
            # f₀
            coriolis_parameter = float(np.mean(rows))
        if np.ndim(speeds) > 0:
            # the box needs one c, which the maps replace
            wave_speed = float(np.nanmax(speeds))
        box = BaroclinicQG.create(
            nx=nx,
            ny=ny,
            Lx=Lx,
            Ly=Ly,
            coriolis_parameter=coriolis_parameter,
            coriolis_gradient=coriolis_gradient,
            num_layers=1,
            # the equivalent depth c²/g under the gravity g
            H=(wave_speed**2 / gravity,),
            g_prime=(gravity,),
            lateral_viscosity=lateral_viscosity,
            scheme=scheme,
            keep_volume=False,
            mask=mask,
            sine_matrices=sine_matrices,
        )
        if with_maps:
            box = box.with_maps(coriolis_parameter=rows, wave_speed=speeds)
        current = None if deep_current is None else jnp.asarray(deep_current, float)
        return cls(
            box,
            background,
            flux,
            substeps=substeps,
            dynamics=dynamics,
            deep_current=current,
            temperature_background=temperature_background,
            temperature_flux=temperature_flux,
            steric_height=(
                None if steric_height is None else as_parameter(steric_height)
            ),
            recompute=recompute,
        )

    @property
    def maps(self) -> SlowMaps | None:
        """The maps of f and c that ``box`` has, or ``None`` for its numbers.

        They are constants, and so are f₀ and β with them: their gradients are zero.
        """
        return self.box.maps

    @property
    def grid(self) -> CartesianCGrid2D:
        """The grid of the box."""
        return self.box.grid

    @property
    def mask(self) -> Mask2D | None:
        """The land of the box."""
        return self.box.mask

    @property
    def domain(self) -> Domain:
        """The nodes of η, x = i Δx and y = j Δy, on which a basis is evaluated."""
        shape = self.grid.shape
        spacing = tuple(float(self.grid.spacing(axis)) for axis in ("y", "x"))
        far = tuple(
            (size - 1) * step for size, step in zip(shape, spacing, strict=True)
        )
        return Domain(xmin=(0.0, 0.0), xmax=far, dx=spacing, Nx=shape, Lx=far)

    def sampled_at(self, times: Float[Array, " block"]) -> SeaLevelQG:
        """The model with its fluxes computed ahead at the starts of its blocks.

        The flux of all the blocks then takes one matrix product before the run and not
        one per block, which is faster for a flux on a basis (`flux_series`). A
        ``TimeWindow`` calls this before it runs the model. Between the times the flux
        is read in a straight line, so step the result from these times only.

        Args:
            times: The starts t of the blocks, increasing.

        Returns:
            The model, which is this one if it has no flux or there is one block.
        """
        if len(times) < 2 or (self.flux is None and self.temperature_flux is None):
            return self

        def ahead(flux: ForcingProtocol | None) -> ForcingProtocol | None:
            if flux is None:
                return None
            series = flux_series(flux, times, self.grid)
            return InterpolatedForcing.from_data(times, series)

        return replace(
            self,
            flux=ahead(self.flux),
            temperature_flux=ahead(self.temperature_flux),
        )

    def step(
        self,
        state: PyTree,
        dt: ScalarLike,
        *,
        t0: ScalarLike = 0.0,
        adjoint: Any = None,
    ) -> SeaLevelQGState:
        """The sea level, and the temperature if there is one, a block later.

        A gradient stores the state of each block and runs the block again, so a long
        window fits in memory. With ``recompute=False`` it stores every step.

        Args:
            state: The sea level at ``t0``.
            dt: The length Δt of the block (s).
            t0: Its start, at which the map and the flux are read.
            adjoint: Unused. `rollout` passes the adjoint of a diffrax solve, and this
                step has none: it is differentiable in reverse and in forward mode.

        Returns:
            The state at ``t0 + dt``.

        Raises:
            ConfigurationError: If one of the state and the model has a temperature and
                the other has none.
        """
        del adjoint

        def block(
            model: SeaLevelQG, state: SeaLevelQGState, t: ScalarLike
        ) -> SeaLevelQGState:
            if model.dynamics:
                state = model._moved(state, model._edges(t), dt)
            # η + Δt F and T + Δt F_T
            return model._with_fluxes(state, t, dt)

        if self.recompute:
            block = eqx.filter_checkpoint(block)
        # the leaves of a constrained parameter are read unwrapped
        return block(self._unwrapped(), self._plain(state), t0)

    def step_back(
        self, state: PyTree, dt: ScalarLike, *, t0: ScalarLike = 0.0
    ) -> SeaLevelQGState:
        """The sea level one block earlier, which `step` would carry to ``state``.

        The flow is not run with a negative Δt, under which an upwind scheme amplifies
        the small scales it damps. With s = −t, ψ → −ψ, β → −β and U_b → −U_b the
        backward equation of the PV is the forward one,

            ∂ₛ(−q′) = −J(−ψ, −q_b − q′ − βy) + U_b · ∇(−q_b − q′),

        so the scheme and the friction damp in both directions, and a run back and
        forth returns to its start only as closely as they allow. The mirrored flow
        carries T as it is, and σ → −σ.

        Args:
            state: The sea level at ``t0``.
            dt: The length Δt of the block (s), positive.
            t0: Its end. The map and the flux are those of its start, ``t0 − dt``, as in
                the `step` that it undoes.

        Returns:
            The state at ``t0 − dt``.
        """
        model, start = self._unwrapped(), jnp.asarray(t0) - dt
        state = model._with_fluxes(self._plain(state), start, -1.0 * dt)
        if model.dynamics:
            # β → −β, and U_b → −U_b, σ → −σ and f − f₀ → f₀ − f, if there are any
            mirrored = eqx.tree_at(
                lambda tree: jax.tree.leaves(
                    (
                        tree.box.consts.coriolis_gradient,
                        tree.deep_current,
                        tree.steric_height,
                        None if tree.maps is None else tree.maps.planetary_vorticity,
                    )
                ),
                model,
                replace_fn=_minus,
            )
            around = _mirrored(model._edges(start))
            state = _mirrored(mirrored._moved(_mirrored(state), around, dt))
        return state

    def nudged(
        self, state: PyTree, weight: Float[Array, "y x"], target: Float[Array, "y x"]
    ) -> SeaLevelQGState:
        """The sea level after a pull on it, applied through the PV.

        The pull n = target − weight · η of `sesmax_experiment.mapping.GriddedPulls`
        acts on the thin line under a satellite. As a source of PV it moves the sea
        level by δη with

            (∇² − 1/L_d²) δη = −n / L_d²,

        which is n itself where n is wide, and spreads a line over about L_d. The rim,
        where the map holds the flow, takes no pull.

        Args:
            state: The sea level η.
            weight: The gain at each node, zero where nothing pulls.
            target: The gain times the observed sea level (m).

        Returns:
            The sea level η + δη, and the temperature as it was.
        """
        model = self._unwrapped()
        sea_level = values(state.sea_level)
        pull = target - weight * sea_level
        # water crosses the edges, so nothing keeps the volume of the box
        box = replace(model.box, walls=None)
        # −n / L_d²
        source = -_free_nodes(model.grid) * box._screened(_one_layer(pull))
        increment = box._invert_pv(source)[0]
        return replace(state, sea_level=sea_level + increment)

    def _unwrapped(self) -> SeaLevelQG:
        """The model with plain leaves, and with constants for its maps, f₀ and β.

        The multigrid solve is built for the maps, so a gradient in a leaf of theirs
        would miss it.
        """
        model = paramax.unwrap(self)
        if model.maps is None:
            return model
        fixed = jax.lax.stop_gradient((model.maps, model.box.consts))
        return eqx.tree_at(lambda tree: (tree.box.maps, tree.box.consts), model, fixed)

    def _plain(self, state: PyTree) -> SeaLevelQGState:
        """The state as arrays, with a temperature if the model has one."""
        temperature = getattr(state, "temperature", None)
        if (temperature is None) != (self.temperature_background is None):
            raise ConfigurationError(
                "SeaLevelQG: a SeaLevelTemperatureState goes with a model that has a "
                "temperature_background, and only with that"
            )
        return _state(
            values(state.sea_level),
            None if temperature is None else values(temperature),
        )

    def _edges(self, t: ScalarLike) -> SeaLevelQGState:
        """The maps η_b and T_b at t, which the edges hold for a block."""
        warm = self.temperature_background
        return _state(
            self.background(t, self.grid),
            None if warm is None else warm(t, self.grid),
        )

    def _with_fluxes(
        self, state: SeaLevelQGState, t: ScalarLike, dt: ScalarLike
    ) -> SeaLevelQGState:
        """η + Δt F(t) and T + Δt F_T(t)."""
        sea_level, temperature = state.sea_level, _temperature(state)
        if self.flux is not None:
            sea_level = sea_level + dt * self.flux(t, self.grid)
        if temperature is not None and self.temperature_flux is not None:
            temperature = temperature + dt * self.temperature_flux(t, self.grid)
        return _state(sea_level, temperature)

    def _moved(
        self, state: SeaLevelQGState, around: SeaLevelQGState, dt: ScalarLike
    ) -> SeaLevelQGState:
        """The state after a block of the dynamics between the maps ``around``."""
        f0 = self.box.consts.coriolis_parameter
        gravity = self.box.strat.g_prime[0]
        free = _free_nodes(self.grid)
        # the zero of the sea level says nothing. With maps it would be in q
        zero = 0.0
        if self.maps is not None:
            zero = jnp.mean(around.sea_level)
        dry = None if self.mask is None else _on_land(self.mask)

        def beside_land(temperature: Float[Array, "y x"]) -> Float[Array, "y x"]:
            # no heat crosses a coast, and what is stored on land stays there
            return temperature if dry is None else _filled(temperature, dry)

        def half_rise(
            temperature: Float[Array, "*layer y x"] | None,
        ) -> Float[Array, "*layer y x"] | float:
            # σ T / 2
            if temperature is None or self.steric_height is None:
                return 0.0
            return 0.5 * self.steric_height * temperature

        def streamfunction_of(
            sea_level: Float[Array, "y x"], temperature: Float[Array, "y x"] | None
        ) -> Float[Array, "layer y x"]:
            # ψ = (g/f₀) (η − σ T / 2)
            driving = sea_level - zero - half_rise(temperature)
            return _one_layer(ssh_to_streamfn(driving, f0, gravity))

        warm, entering = _temperature(state), _temperature(around)
        if warm is not None:
            # T_b flows in through the edges
            warm = jnp.where(free > 0.0, warm, entering)
            if dry is not None:
                # in ψ a step of T inland of the coast would be a line of vorticity
                rings = 1 if self.steric_height is None else INLAND
                entering = _filled(entering, dry, rings)
                warm = _filled(warm, dry, rings)
        flow = OpenBaroclinicQG.around(
            self.box,
            streamfunction_of(around.sea_level, entering),
            deep_current=self.deep_current,
        )
        # q′ = (∇² − 1/L_d²) (ψ − ψ_b), zero on the coasts
        streamfunction = streamfunction_of(state.sea_level, warm)
        start = free * values(flow.state_of(streamfunction).potential_vorticity)
        if warm is not None:
            warm = _one_layer(warm.astype(start.dtype))
        # the nodes whose temperature the flow changes
        water = free if dry is None else free * ~dry

        def rate(
            carried: tuple[Float[Array, "layer y x"], Float[Array, "layer y x"] | None],
        ) -> tuple[Float[Array, "layer y x"], Float[Array, "layer y x"] | None]:
            q, temperature = carried
            tendency = flow.vector_field(0.0, BaroclinicQGState(potential_vorticity=q))
            moving = free * values(tendency.potential_vorticity)
            if temperature is None:
                return moving, None
            # −J(ψ, T) − U_b · ∇T, with the ψ of this stage
            wet = _one_layer(beside_land(temperature[0]))
            advected = water * flow._carried(flow._invert_pv(q), wet)
            if self.steric_height is not None:
                # J(ψ, θ) / L_d² = −(−J(ψ, θ)) / L_d², with the faces of −J(ψ, T)
                source = ssh_to_streamfn(half_rise(advected), f0, gravity)
                moving = moving - self.box._screened(source)
            return moving, advected

        def advance(_: int, carried: PyTree) -> PyTree:
            return heun_step(carried, rate, dt / self.substeps)

        # a plain loop: its gradient took two thirds of the time of a diffrax solve
        end, warm = jax.lax.fori_loop(0, self.substeps, advance, (start, warm))
        if warm is not None:
            warm = warm[0]
            if dry is not None:
                warm = _filled(warm, dry, 1 if self.steric_height is None else INLAND)
        # η = (f₀/g) ψ + σ T / 2
        driving = streamfn_to_ssh(flow._invert_pv(end)[0], f0, gravity)
        return _state(zero + driving + half_rise(warm), warm)


@eqx.filter_jit
def following_flux(
    model: SeaLevelQG,
    *,
    n_blocks: int,
    dt: ScalarLike,
    share: ScalarLike,
    t0: ScalarLike = 0.0,
) -> InterpolatedForcing:
    """A share of the flux that would keep the model on the maps at its edges.

    Left alone, one-layer QG drifts away from the ocean within days. With η_b the maps
    of ``model.background`` and a the share, the flux of the block from t_k to t_k + Δt

        F_k = a (η_b(t_k + Δt) − QG(η_b(t_k))) / Δt

    makes the model step to QG(η) + a (η_b(t_k + Δt) − QG(η_b(t_k))). With a share of
    zero it is free. With one it stays on the maps if it starts there, and QG carries
    only what differs from them.

    The share is a setting to tune. A half helped a 4D-Var and a nudging run on the
    tracks of the Gulf Stream, while a share of one left the 4D-Var almost nothing to
    correct.

    Args:
        model: The model, whose own ``flux`` is left out of QG here.
        n_blocks: The number of blocks of the window, two or more.
        dt: Δt, the length of a block (s).
        share: a, from 0 to 1.
        t0: The start of the window (s).

    Returns:
        F (m/s), one map per block at its start. Step the model from these times only,
        because between them the flux is read in a straight line. Put it in
        ``model.flux``, or beside another control in a `sesmax_param.SumForcing`.

    Raises:
        ConfigurationError: If there are fewer than two blocks.

    Examples:
        An eddy that stands still in the maps, where QG alone would move it:

        >>> import equinox as eqx
        >>> import jax.numpy as jnp
        >>> from sesmax_core.forcing import ConstantForcing
        >>> from sesmax_ocean.qg import SeaLevelQG, SeaLevelQGState, following_flux
        >>> y, x = jnp.meshgrid(jnp.arange(22), jnp.arange(22), indexing="ij")
        >>> eddy = 0.3 * jnp.exp(-((x - 10) ** 2 + (y - 10) ** 2) / 4.0)
        >>> model = SeaLevelQG.create(
        ...     nx=20, ny=20, Lx=1e6, Ly=1e6, background=ConstantForcing(eddy)
        ... )
        >>> held = eqx.tree_at(
        ...     lambda m: m.flux,
        ...     model,
        ...     following_flux(model, n_blocks=2, dt=21600.0, share=1.0),
        ...     is_leaf=lambda leaf: leaf is None,
        ... )
        >>> later = held.step(SeaLevelQGState(sea_level=eddy), 21600.0)
        >>> bool(jnp.allclose(later.sea_level, eddy, atol=1e-6))
        True
    """
    if n_blocks < 2:
        raise ConfigurationError(
            f"following_flux: a flux in time takes two blocks or more, not {n_blocks}"
        )
    free = replace(model, flux=None, temperature_flux=None)
    if model.steric_height is None:
        # it does not act on the sea level
        free = replace(free, temperature_background=None)

    def missed(start: Float[Array, ""]) -> Float[Array, "y x"]:
        # η_b, and T_b where it acts on the flow
        here, there = (free._edges(t) for t in (start, start + dt))
        moved = free.step(here, dt, t0=start)
        return share * (there.sea_level - moved.sea_level) / dt

    starts = t0 + dt * jnp.arange(n_blocks, dtype=jnp.result_type(float))
    return InterpolatedForcing.from_data(starts, jax.lax.map(missed, starts))


def _state(
    sea_level: Float[Array, "y x"], temperature: Float[Array, "y x"] | None
) -> SeaLevelQGState:
    if temperature is None:
        return SeaLevelQGState(sea_level=sea_level)
    return SeaLevelTemperatureState(sea_level=sea_level, temperature=temperature)


def _temperature(state: SeaLevelQGState) -> Float[Array, "y x"] | None:
    return state.temperature if isinstance(state, SeaLevelTemperatureState) else None


def _on_land(mask: Mask2D) -> Bool[Array, "y x"]:
    """Whether a node touches a cell of land, which the walls of the box are not."""
    wet = jnp.asarray(mask.wet(at="T")) > 0.5
    # the ring of ghosts lies outside the box
    land = jnp.pad(~wet[1:-1, 1:-1], ((1, 2), (1, 2)))
    # node (j, i) is the north-eastern corner of cell (j, i)
    return land[:-1, :-1] | land[1:, :-1] | land[:-1, 1:] | land[1:, 1:]


def _filled(
    field: Float[Array, "y x"], dry: Bool[Array, "y x"], rings: int = 1
) -> Float[Array, "y x"]:
    """A field continued over ``rings`` rows of nodes of land, and 0 further inland.

    A node takes the mean of those around it that have a value already.
    """

    def around(array: Float[Array, "y x"]) -> Float[Array, "y x"]:
        # the sum over 3 x 3 nodes, and over those inside the array along its rim
        rows = jnp.pad(array, 1)
        rows = rows[:-2] + rows[1:-1] + rows[2:]
        return rows[:, :-2] + rows[:, 1:-1] + rows[:, 2:]

    for _ in range(rings):
        total = around(jnp.where(dry, 0.0, field))
        count = around(jnp.where(dry, 0.0, jnp.ones_like(field)))
        field = jnp.where(dry, total / jnp.maximum(count, 1.0), field)
        dry = dry & (count == 0.0)
    return field


def _mirrored(state: SeaLevelQGState) -> SeaLevelQGState:
    """The state whose flow runs backward: −η, and the same T."""
    return replace(state, sea_level=-state.sea_level)


def _minus(value: Float[Array, "*shape"]) -> Float[Array, "*shape"]:
    return -value


def _one_layer(field: Float[Array, "y x"]) -> Float[Array, "layer y x"]:
    return einx.id("y x -> layer y x", field, layer=1)


def _free_nodes(grid: CartesianCGrid2D) -> Float[Array, "y x"]:
    """One on the nodes 2 … N − 2, whose PV evolves, and zero on the rim."""
    num_y, num_x = grid.shape
    # the nodes 0, 1 and N − 1, N, and the ghost node N + 1
    return jnp.pad(jnp.ones((num_y - 5, num_x - 5)), (2, 3))
