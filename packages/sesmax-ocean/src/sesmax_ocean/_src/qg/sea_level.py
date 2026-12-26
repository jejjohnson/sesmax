"""One-layer QG of the sea level, in a box whose edges follow a series of maps.

The state is the sea level η, which is what an altimeter sees. A step carries it over a
block of a few hours with `OpenBaroclinicQG` around the map of the start of the block,
and then adds a flux. The flux is the control of the reduced-order 4D-Var of Le Guillou
et al., and the edges of the box take the maps of an earlier product.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, ClassVar

import einx
import equinox as eqx
import jax
import jax.numpy as jnp
import paramax
from geophysix.constants import STANDARD
from gridax import CartesianCGrid2D, Mask2D, ssh_to_streamfn, streamfn_to_ssh
from gridax.schemes import Scheme, Upwind
from integrix.march import heun_step
from jaxtyping import Array, ArrayLike, Float, PyTree, ScalarLike

from sesmax_core import State
from sesmax_core.domain import Domain
from sesmax_core.fields import values
from sesmax_core.forcing import ForcingProtocol, InterpolatedForcing
from sesmax_ocean._src.errors import ConfigurationError
from sesmax_ocean._src.qg.baroclinic import BaroclinicQG, BaroclinicQGState
from sesmax_ocean._src.qg.open_edges import OpenBaroclinicQG
from sesmax_param.basis import flux_series


__all__ = ["SeaLevelQG", "SeaLevelQGState", "following_flux"]

#: The default scheme of the total PV, that of Le Guillou et al.
UPWIND3 = Upwind(3)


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
        coriolis_parameter: float = 9e-5,
        coriolis_gradient: float = 0.0,
        wave_speed: float = 2.7,
        scheme: Scheme | None = UPWIND3,
        lateral_viscosity: float = 0.0,
        mask: Mask2D | None = None,
        substeps: int = 18,
        dynamics: bool = True,
        deep_current: Float[ArrayLike, " 2"] | None = None,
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
            coriolis_parameter: f₀ (1/s).
            coriolis_gradient: β (1/(m s)).
            wave_speed: c (m/s), the speed of the first baroclinic long gravity wave,
                which sets the deformation radius L_d = c / f₀.
            scheme: The scheme of the face values of the PV; ``None`` is Arakawa's
                Jacobian.
            lateral_viscosity: ν (m²/s), which acts on q′.
            mask: The land, or ``None``.
            substeps: The steps of the Runge-Kutta scheme in a block.
            dynamics: Whether the flow moves the sea level.
            deep_current: U_b, (east, north) in m/s, a steady current that is the same
                at all depths and in the whole box, or ``None``. There can be no land
                in the box with it.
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
        current = None if deep_current is None else jnp.asarray(deep_current, float)
        return cls(
            box,
            background,
            flux,
            substeps=substeps,
            dynamics=dynamics,
            deep_current=current,
            recompute=recompute,
        )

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
        """The model with its flux F computed ahead at the starts of its blocks.

        The flux of all the blocks then takes one matrix product before the run and not
        one per block, which is faster for a flux on a basis (`flux_series`). A
        ``TimeWindow`` calls this before it runs the model. Between the times the flux
        is read in a straight line, so step the result from these times only.

        Args:
            times: The starts t of the blocks, increasing.

        Returns:
            The model, which is this one if it has no flux or there is one block.
        """
        if self.flux is None or len(times) < 2:
            return self
        series = flux_series(self.flux, times, self.grid)
        return replace(self, flux=InterpolatedForcing.from_data(times, series))

    def step(
        self,
        state: PyTree,
        dt: ScalarLike,
        *,
        t0: ScalarLike = 0.0,
        adjoint: Any = None,
    ) -> SeaLevelQGState:
        """The sea level one block later.

        A gradient stores the state of each block and runs the block again, so a long
        window fits in memory. With ``recompute=False`` it stores every step.

        Args:
            state: The sea level at ``t0``.
            dt: The length Δt of the block (s).
            t0: Its start, at which the map and the flux are read.
            adjoint: Unused. `rollout` passes the adjoint of a diffrax solve, and this
                step has none: it is differentiable in reverse and in forward mode.

        Returns:
            The sea level at ``t0 + dt``.
        """

        del adjoint

        def block(
            model: SeaLevelQG, sea_level: Float[Array, "y x"], t: ScalarLike
        ) -> Float[Array, "y x"]:
            if model.dynamics:
                sea_level = model._moved(sea_level, model.background(t, model.grid), dt)
            if model.flux is None:
                return sea_level
            # η + Δt F
            return sea_level + dt * model.flux(t, model.grid)

        if self.recompute:
            block = eqx.filter_checkpoint(block)
        # the leaves of a constrained parameter are read unwrapped
        sea_level = block(paramax.unwrap(self), values(state.sea_level), t0)
        return SeaLevelQGState(sea_level=sea_level)

    def step_back(
        self, state: PyTree, dt: ScalarLike, *, t0: ScalarLike = 0.0
    ) -> SeaLevelQGState:
        """The sea level one block earlier, which `step` would carry to ``state``.

        The flow is not run with a negative Δt, under which an upwind scheme amplifies
        the small scales it damps. With s = −t, ψ → −ψ, β → −β and U_b → −U_b the
        backward equation of the PV is the forward one,

            ∂ₛ(−q′) = −J(−ψ, −q_b − q′ − βy) + U_b · ∇(−q_b − q′),

        so the scheme and the friction damp in both directions, and a run back and
        forth returns to its start only as closely as they allow.

        Args:
            state: The sea level at ``t0``.
            dt: The length Δt of the block (s), positive.
            t0: Its end. The map and the flux are those of its start, ``t0 − dt``, as in
                the `step` that it undoes.

        Returns:
            The sea level at ``t0 − dt``.
        """
        model, start = paramax.unwrap(self), jnp.asarray(t0) - dt
        sea_level = values(state.sea_level)
        if model.flux is not None:
            sea_level = sea_level - dt * model.flux(start, model.grid)
        if model.dynamics:
            # β → −β and U_b → −U_b, if there is one
            mirrored = eqx.tree_at(
                lambda tree: jax.tree.leaves(
                    (tree.box.consts.coriolis_gradient, tree.deep_current)
                ),
                model,
                replace_fn=_minus,
            )
            around = -model.background(start, model.grid)
            sea_level = -mirrored._moved(-sea_level, around, dt)
        return SeaLevelQGState(sea_level=sea_level)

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
            The sea level η + δη.
        """
        model = paramax.unwrap(self)
        sea_level = values(state.sea_level)
        pull = target - weight * sea_level
        # f₀² / (g H) = 1 / L_d²
        screening = model.box.helmholtz_lambdas[0]
        source = -screening * _free_nodes(model.grid) * pull
        # water crosses the edges, so nothing keeps the volume of the box
        box = replace(model.box, walls=None)
        increment = box._invert_pv(_one_layer(source))[0]
        return SeaLevelQGState(sea_level=sea_level + increment)

    def _moved(
        self,
        sea_level: Float[Array, "y x"],
        around: Float[Array, "y x"],
        dt: ScalarLike,
    ) -> Float[Array, "y x"]:
        """The sea level after a block of the dynamics around the map ``around``."""
        f0 = self.box.consts.coriolis_parameter
        gravity = self.box.strat.g_prime[0]
        reference = ssh_to_streamfn(around, f0, gravity)
        flow = OpenBaroclinicQG.around(
            self.box, _one_layer(reference), deep_current=self.deep_current
        )
        free = _free_nodes(self.grid)
        # q′ = (∇² − 1/L_d²) (ψ − ψ_b), zero on the coasts
        streamfunction = ssh_to_streamfn(sea_level, f0, gravity)
        start = free * values(
            flow.state_of(_one_layer(streamfunction)).potential_vorticity
        )

        def rate(q: Float[Array, "layer y x"]) -> Float[Array, "layer y x"]:
            tendency = flow.vector_field(0.0, BaroclinicQGState(potential_vorticity=q))
            return free * values(tendency.potential_vorticity)

        def advance(_: int, q: Float[Array, "layer y x"]) -> Float[Array, "layer y x"]:
            return heun_step(q, rate, dt / self.substeps)

        # a plain loop: its gradient took two thirds of the time of a diffrax solve
        end = jax.lax.fori_loop(0, self.substeps, advance, start)
        return streamfn_to_ssh(flow._invert_pv(end)[0], f0, gravity)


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
    free = replace(model, flux=None)

    def missed(start: Float[Array, ""]) -> Float[Array, "y x"]:
        here, there = (free.background(t, free.grid) for t in (start, start + dt))
        moved = free.step(SeaLevelQGState(sea_level=here), dt, t0=start)
        return share * (there - moved.sea_level) / dt

    starts = t0 + dt * jnp.arange(n_blocks, dtype=jnp.result_type(float))
    return InterpolatedForcing.from_data(starts, jax.lax.map(missed, starts))


def _minus(value: Float[Array, "*shape"]) -> Float[Array, "*shape"]:
    return -value


def _one_layer(field: Float[Array, "y x"]) -> Float[Array, "layer y x"]:
    return einx.id("y x -> layer y x", field, layer=1)


def _free_nodes(grid: CartesianCGrid2D) -> Float[Array, "y x"]:
    """One on the nodes 2 … N − 2, whose PV evolves, and zero on the rim."""
    num_y, num_x = grid.shape
    # the nodes 0, 1 and N − 1, N, and the ghost node N + 1
    return jnp.pad(jnp.ones((num_y - 5, num_x - 5)), (2, 3))
