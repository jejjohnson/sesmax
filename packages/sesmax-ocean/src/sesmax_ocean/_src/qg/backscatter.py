"""Layered QG that gives back the energy its numerics take from the eddies.

A grid that only just resolves the eddies damps them: an upwinded scheme and a
viscosity take their energy at the grid scale, where the ocean would send it back to
larger scales. Here that energy goes into a store of its own, and a negative viscosity
returns it to the flow (Jansen et al., 2015).
"""

from __future__ import annotations

from dataclasses import fields
from typing import Any, ClassVar

import einx
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import paramax
from functax.filter import gaussian_filter
from gridax import (
    BC,
    CField,
    Mask2D,
    advect,
    diffuse,
    diffusive_fluxes,
    grad_perp,
    interpolate,
)
from gridax.schemes import Upwind
from jaxtyping import Array, Float, PyTree

from sesmax_core import Term, TermFn, as_parameter
from sesmax_core.fields import each, placed, values
from sesmax_ocean._src.errors import ConfigurationError
from sesmax_ocean._src.qg.baroclinic import BaroclinicQG, BaroclinicQGState


__all__ = ["BackscatterQG", "BackscatterQGState"]


class BackscatterQGState(BaroclinicQGState):
    """The state of `BackscatterQG`: the PV, and the energy that is in the store.

    Attributes:
        potential_vorticity: The PV anomaly qₖ of each layer, as in `BaroclinicQGState`.
        eddy_energy: The energy e that the numerics took from the flow and that has not
            gone back, per unit mass of the column (m²/s²), at the nodes of ψ.

    Examples:
        One energy for the whole column:

        >>> from sesmax_ocean.qg import BackscatterQG, BaroclinicQG
        >>> state = BackscatterQG.around(BaroclinicQG.create(nx=8, ny=8)).at_rest()
        >>> state.potential_vorticity.shape, state.eddy_energy.shape
        ((3, 10, 10), (10, 10))
    """

    scale_kinds: ClassVar[dict[str, str]] = {
        **BaroclinicQGState.scale_kinds,
        "eddy_energy": "energy",
    }

    eddy_energy: Float[Array, "y x"] | CField


class BackscatterQG(BaroclinicQG):
    """`BaroclinicQG` with a store of eddy energy and a negative viscosity.

    The store ``e`` (m²/s²), per unit mass of the column, follows

        ∂ₜe = S(ė_loss) − ė_back − r e − ∇·(ū e − K ∇e),

    with ū the mean velocity over the depth. ``ė_loss`` is what the face values of the
    advection and the viscosity take from the resolved flow, from the same fluxes that
    act on the PV, and ``S`` spreads it. The flow gets back

        ∂ₜqₖ = … + ∇² G (ν G ζₖ),   ν = −c Δ · 2e / √(2e + ε²),

    with ζₖ = ∇²ψₖ. ``G`` averages over a few nodes, so that the energy goes to the
    eddies and not to the grid scale. It takes ``ė_back = −ν Σₖ (Hₖ/H) (G ζₖ)²`` out of
    the store, which is never negative and is zero where the store is empty.

    So the energy of the flow and the store together changes by the wind, the drag and
    the decay ``r e`` alone: summed over the basin, the rates close to rounding.

    At one node the loss is not of one sign, because it holds the error of the scheme in
    moving energy from node to node too, thirty times its mean in a gyre at 16 km. Used
    as it is, e falls below zero in places and the flow gets back more than it lost.
    ``S`` averages over ``reach``, with the same sum, which leaves the net loss.

    It is for a grid that carries the largest eddies and damps the smaller ones, with a
    spacing Δ below the deformation radius. It cannot make eddies that the grid does not
    hold. ``c`` and ``K`` are those of Jansen et al. (2015), who feed the store from the
    work of a biharmonic viscosity instead of an upwinded scheme. The decay was chosen
    on a gyre at 16 km against one at 8 km: a slower one drives the bottom layer too
    much, because one ν acts on all the layers.

    Attributes:
        efficiency: The coefficient ``c`` of the negative viscosity, a leaf.
        decay: The rate ``r`` (1/s) at which the store is lost for good, a leaf.
        spreading: The diffusivity ``K`` (m²/s) of the store, a leaf.
        floor: The guard ``ε`` (m/s): ν is linear in e below ``ε² / 2``.
        smoothing: The standard deviation of ``G``, in cells.
        reach: The standard deviation of ``S`` (m), a few times the radius of an eddy.
            Set it with `around`, which works out its size in cells.

    Examples:
        What the flow gets back leaves the store:

        >>> import jax
        >>> from sesmax_ocean.qg import BackscatterQG, BaroclinicQG
        >>> model = BackscatterQG.around(BaroclinicQG.create(nx=8, ny=8))
        >>> q = 1e-6 * jax.random.normal(jax.random.key(0), (3, *model.grid.shape))
        >>> budget = model.eddy_budget(model.state_of(q, eddy_energy=1e-2))
        >>> sorted(budget)
        ['decay', 'loss', 'return', 'transport']
        >>> bool(budget["return"].max() <= 0.0)
        True

    References:
        Jansen, M. F., Held, I. M., Adcroft, A. and Hallberg, R. (2015), Energy
        budget-based backscatter in an eddy permitting primitive equation model, Ocean
        Modelling 94, 15-26, doi:10.1016/j.ocemod.2015.07.015.
    """

    efficiency: Float[Array, ""] = eqx.field(
        converter=as_parameter, default=0.4, kw_only=True
    )
    decay: Float[Array, ""] = eqx.field(
        converter=as_parameter, default=3e-6, kw_only=True
    )
    spreading: Float[Array, ""] = eqx.field(
        converter=as_parameter, default=600.0, kw_only=True
    )
    floor: float = eqx.field(static=True, default=0.03, kw_only=True)
    smoothing: float = eqx.field(static=True, default=1.0, kw_only=True)
    reach: float = eqx.field(static=True, default=1e5, kw_only=True)
    #: The nodes of water, as the wet cells of a grid.
    _nodes: Mask2D = eqx.field(kw_only=True, repr=False)
    #: ``reach`` in cells, along y and x: the size of a kernel is fixed when it is
    #: compiled, and the spacing of the grid is a leaf.
    _reach_cells: tuple[float, float] = eqx.field(static=True, kw_only=True, repr=False)

    @classmethod
    def around(
        cls,
        model: BaroclinicQG,
        *,
        efficiency: float | Float[Array, ""] = 0.4,
        decay: float | Float[Array, ""] = 3e-6,
        spreading: float | Float[Array, ""] = 600.0,
        floor: float = 0.03,
        smoothing: float = 1.0,
        reach: float = 1e5,
    ) -> BackscatterQG:
        """``model`` with a store of eddy energy.

        The defaults are in SI units: for a model in others, give all of them but
        ``efficiency`` and ``smoothing``.

        Args:
            model: A model in a closed box, with its coast, wind and friction.
            efficiency: The coefficient c of the negative viscosity; 0 for a store that
                only fills.
            decay: The rate r (1/s) at which the store is lost for good.
            spreading: The diffusivity K (m²/s) of the store.
            floor: The guard ε (m/s) of the viscosity at an empty store.
            smoothing: The standard deviation, in cells, of the average that keeps the
                return off the grid scale.
            reach: The standard deviation (m) of the average of the loss.

        Raises:
            ConfigurationError: If ``model`` is of another class, such as
                `OpenBaroclinicQG`, or has maps, or ``floor``, ``smoothing`` or
                ``reach`` is not positive.
        """
        if type(model) is not BaroclinicQG:
            raise ConfigurationError(
                f"BackscatterQG is for a BaroclinicQG, not a {type(model).__name__}"
            )
        if model.maps is not None:
            raise ConfigurationError("backscatter does not go with maps of f or c")
        lengths = {"floor": floor, "smoothing": smoothing, "reach": reach}
        for name, value in lengths.items():
            if not value > 0:
                raise ConfigurationError(f"{name} must be positive, not {value}")
        free = np.asarray(model.waters.area) == 1.0
        return cls(
            **{item.name: getattr(model, item.name) for item in fields(model)},
            efficiency=efficiency,
            decay=decay,
            spreading=spreading,
            **lengths,
            _nodes=Mask2D.from_mask(free),
            _reach_cells=(
                reach / float(model.grid.spacing("y")),
                reach / float(model.grid.spacing("x")),
            ),
        )

    def state_of(
        self,
        potential_vorticity: Float[Array, "layer y x"] | CField,
        eddy_energy: float | Float[Array, "y x"] = 0.0,
    ) -> BackscatterQGState:
        """The state of a PV, such as that of a run without backscatter, and a store.

        Args:
            potential_vorticity: The PV anomaly of each layer.
            eddy_energy: The store e (m²/s²), one number or a field; empty by default.
        """
        store = jnp.broadcast_to(eddy_energy, self.grid.shape).astype(
            values(potential_vorticity).dtype
        )
        return self.apply_boundary_conditions(
            BackscatterQGState(
                potential_vorticity=potential_vorticity, eddy_energy=store
            )
        )

    def at_rest(self) -> BackscatterQGState:
        """No flow, and an empty store."""
        return self.state_of(jnp.zeros((self.consts.num_layers, *self.grid.shape)))

    def apply_boundary_conditions(self, state: PyTree) -> BackscatterQGState:
        """The conditions of `BaroclinicQG` on q, and no store on the coasts."""
        flow = super().apply_boundary_conditions(state)
        store = values(state.eddy_energy)
        return BackscatterQGState(
            potential_vorticity=flow.potential_vorticity,
            eddy_energy=placed(store * self._water(store), state.eddy_energy, "T"),
        )

    @property
    def terms(self) -> Term:
        """The terms of `BaroclinicQG`, and the exchange with the store."""
        return super().terms + TermFn(self.exchange)

    def dynamics(
        self, t: float, state: PyTree, args: PyTree | None = None
    ) -> BackscatterQGState:
        """The advection of the total PV, which leaves the store as it is."""
        flow = super().dynamics(t, state, args)
        return BackscatterQGState(
            potential_vorticity=flow.potential_vorticity,
            eddy_energy=each(jnp.zeros_like, state.eddy_energy),
        )

    def exchange(
        self, t: float, state: PyTree, args: PyTree | None = None
    ) -> BackscatterQGState:
        """What the flow gets back, and the whole tendency of the store."""
        returned, budget = self._budget(state)
        return BackscatterQGState(
            potential_vorticity=placed(returned, state.potential_vorticity, "T"),
            eddy_energy=placed(sum(budget.values()), state.eddy_energy, "T"),
        )

    def eddy_budget(self, state: PyTree) -> dict[str, Float[Array, "y x"]]:
        """Each part of ∂ₜe (m²/s³) at the nodes, by name.

        ``"loss"`` is S(ė_loss), ``"return"`` is −ė_back and never positive, ``"decay"``
        is −r e, and ``"transport"`` sums to zero over the basin. Their sum is the
        tendency of the store.
        """
        return paramax.unwrap(self)._budget(state)[1]

    def _budget(
        self, state: PyTree
    ) -> tuple[Float[Array, "layer y x"], dict[str, Float[Array, "y x"]]]:
        """The tendency of the PV by the return, and the parts of ∂ₜe."""
        q, store = values(state.potential_vorticity), values(state.eddy_energy)
        store = store * self._water(store)
        streamfunction = self._streamfunction(q)
        returned, spent = self._return(store, streamfunction)
        return returned, {
            "loss": self._spread(self._loss(q, streamfunction)),
            "return": -spent,
            "decay": -self.decay * store,
            "transport": self._transport(store, streamfunction),
        }

    def _water(self, like: Float[Array, "*field"]) -> Float[Array, "y x"]:
        """One on the nodes of water, zero on the walls, the coasts and the land."""
        return (self.waters.area == 1.0).astype(like.dtype)

    def _over_the_depth(self, field: Float[Array, "layer y x"]) -> Float[Array, "y x"]:
        """Σₖ (Hₖ/H) fₖ."""
        share = self.strat.H / einx.sum("[layer]", self.strat.H)
        return einx.dot("layer, layer y x -> y x", share.astype(field.dtype), field)

    def negative_viscosity(self, store: Float[Array, "y x"]) -> Float[Array, "y x"]:
        """ν = −c Δ · 2e / √(2e + ε²) (m²/s), zero where the store is empty.

        Args:
            store: The store e (m²/s²).
        """
        # a caller may hold a model with a constrained efficiency
        efficiency = paramax.unwrap(self.efficiency)
        twice = 2.0 * jnp.where(store > 0.0, store, 0.0)
        width = jnp.sqrt(self.grid.spacing("x") * self.grid.spacing("y"))
        return -efficiency * width * twice / jnp.sqrt(twice + self.floor**2)

    def _filtered(
        self, field: Float[Array, "*layer y x"], width: Any, **settings: Any
    ) -> Float[Array, "*layer y x"]:
        """A Gaussian average that reads and writes the water of one piece at a time.

        So nothing passes over the land between two pieces, and the average is its own
        adjoint.
        """
        total = jnp.zeros_like(field)
        for piece in range(self.waters.shore.shape[0]):
            own = self._water(field) * (self.waters.piece == piece)
            near = gaussian_filter(
                field * own, width, axes=(-2, -1), boundary="constant", **settings
            )
            total = total + near * own
        # without the barrier XLA does this again for every node that reads it
        return jax.lax.optimization_barrier(total)

    def _smooth(self, field: Float[Array, "layer y x"]) -> Float[Array, "layer y x"]:
        """G f, its own adjoint."""
        return self._filtered(field, self.smoothing)

    def _spread(self, field: Float[Array, "y x"]) -> Float[Array, "y x"]:
        """S f, the field over ``reach``, with the same sum over each piece of water."""

        def near(field: Float[Array, "y x"]) -> Float[Array, "y x"]:
            return self._filtered(field, self._reach_cells, truncate=3.0)

        # each node hands out all it has, to the water it reaches
        reached = near(jnp.ones_like(field))
        return near(field / jnp.where(reached > 0.0, reached, 1.0))

    def _return(
        self, store: Float[Array, "y x"], streamfunction: Float[Array, "layer y x"]
    ) -> tuple[Float[Array, "layer y x"], Float[Array, "y x"]]:
        """∇² G (ν G ζₖ), and the energy −ν Σₖ (Hₖ/H) (G ζₖ)² that it gives the flow.

        ∇² and G are their own adjoints between coasts where ψ is constant, so
        −Σ ψ ∇² G (ν G ∇²ψ) = −Σ ν (G ∇²ψ)² over the nodes.
        """
        viscosity = self.negative_viscosity(store)
        # G ζₖ
        vorticity = self._smooth(self.ops.laplacian(streamfunction, at="T"))
        source = einx.multiply("y x, layer y x -> layer y x", viscosity, vorticity)
        returned = self.ops.laplacian(self._smooth(source), at="T")
        energy = -viscosity * self._over_the_depth(vorticity**2)
        return returned * self._water(returned), energy

    def _loss(
        self, q: Float[Array, "layer y x"], streamfunction: Float[Array, "layer y x"]
    ) -> Float[Array, "y x"]:
        """Σₖ (Hₖ/H) Fₖ · ∇ψₖ at the nodes, what a flux F of the PV takes from the flow.

        The flow loses Σₖ Hₖ ψₖ ∂ₜqₖ = −Σₖ Hₖ ψₖ ∇·Fₖ, which is Σₖ Hₖ Fₖ · ∇ψₖ over the
        faces. Arakawa's Jacobian takes none.
        """
        if self._walls_have_vorticity:
            q = self._with_walls(q, streamfunction)

        def slopes(
            field: Float[Array, "layer y x"], kappa: Any
        ) -> tuple[Float[Array, "layer y x"], ...]:
            """κ ∇f on every face, those beside the walls too."""
            return diffusive_fluxes(field, self.grid, kappa=kappa, wall="open")

        # Fₖ = uₖ (qₖ + βy) − ν ∇qₖ
        fluxes = [-flux for flux in slopes(q, self.params.lateral_viscosity)]
        if self.scheme is not None:
            # XLA makes these one with the fluxes of the dynamics
            carried = self._face_fluxes(
                streamfunction, self._total_vorticity(q), self.scheme
            )
            fluxes = [a + b for a, b in zip(fluxes, carried, strict=True)]
        water = self._water(q)
        loss = jnp.zeros_like(water)
        for flux, slope, axis in zip(
            fluxes, slopes(streamfunction, 1.0), (-1, -2), strict=True
        ):
            work = self._over_the_depth(flux * slope)
            # half to the node on each side, or all of it to the only one of water
            ahead, behind = (1.0 + jnp.roll(water, shift, axis) for shift in (-1, 1))
            loss = loss + work / ahead + jnp.roll(work, 1, axis) / behind
        return loss * water

    def _transport(
        self, store: Float[Array, "y x"], streamfunction: Float[Array, "layer y x"]
    ) -> Float[Array, "y x"]:
        """−∇·(ū e − K ∇e), with no flux through a coast."""
        # ψ̄, less its value on the shore, so that it is zero there
        mean = self._over_the_depth(
            streamfunction - self.waters.on_the_shore(streamfunction)
        )
        # zero on a corner that touches a coast, so no water crosses the faces there
        inside = interpolate(mean, self.grid, src="T", dst="X", mask=self._nodes)
        velocity = grad_perp(inside, self.grid, at="X")
        carried = advect(
            store,
            *velocity,
            self.grid,
            scheme=Upwind(1),
            mask=self._nodes,
            bc=BC.no_flux("x", "y"),
        )
        return carried + diffuse(
            store, self.grid, kappa=self.spreading, mask=self._nodes
        )
