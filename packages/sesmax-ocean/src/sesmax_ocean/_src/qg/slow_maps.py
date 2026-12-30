"""One-layer QG whose Coriolis parameter and deformation radius vary over the box.

`SeaLevelQG` takes them as maps. They change over a thousand kilometres and an eddy over
a hundred, so the equations keep the maps and drop their slopes, except that of f, which
is β.
"""

from __future__ import annotations

from dataclasses import fields

import einx
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from gridax import arakawa_jacobian
from gridax.solvers import MultigridSolver, build_multigrid_solver
from jaxtyping import Array, ArrayLike, Float
from scipy import ndimage

from sesmax_ocean._src.errors import ConfigurationError
from sesmax_ocean._src.qg.baroclinic import BaroclinicQG
from sesmax_ocean._src.qg.open_edges import OpenBaroclinicQG


__all__ = ["MappedQG", "SlowMaps"]


class SlowMaps(eqx.Module):
    """f(y) and 1/L_d² of a box as maps, and the solve that goes with them.

    Attributes:
        planetary_vorticity: f − f₀ (1/s) at the nodes, whose slope is β.
        speed_factor: f₀ / f. The current is this times that of ψ = g η / f₀.
        screening: 1/L_d² = f² / c² (1/m²).
        solver: The multigrid solve of (∇² − 1/L_d²) ψ = q with ψ = 0 on the walls and
            the coasts.

    Examples:
        A deformation radius that shrinks to the north:

        >>> import jax.numpy as jnp
        >>> from sesmax_ocean._src.qg.slow_maps import SlowMaps
        >>> from sesmax_ocean.qg import BaroclinicQG
        >>> box = BaroclinicQG.create(
        ...     nx=8, ny=8, num_layers=1, H=(1.0,), g_prime=(9.8,)
        ... )
        >>> f = jnp.linspace(8e-5, 1e-4, 10)
        >>> maps = SlowMaps.on(box, f, wave_speed=2.5)
        >>> radius = maps.screening[:, 0] ** -0.5
        >>> round(float(radius[0])), round(float(radius[-1]))
        (31250, 25000)
    """

    planetary_vorticity: Float[Array, "y x"]
    speed_factor: Float[Array, "y x"]
    screening: Float[Array, "y x"]
    solver: MultigridSolver

    @classmethod
    def on(
        cls,
        box: BaroclinicQG,
        coriolis_parameter: Float[ArrayLike, " #y"],
        wave_speed: Float[ArrayLike, "#y #x"],
    ) -> SlowMaps:
        """The maps on the nodes of ``box``, whose f₀ and β go with a number f.

        Args:
            box: The one-layer model in the closed box, with its coast.
            coriolis_parameter: f (1/s), a number or one value per row of nodes.
            wave_speed: c (m/s), a number or one value per node. Where it is zero or
                NaN, on land, the nearest known value serves.

        Raises:
            ConfigurationError: If a map has another shape than the grid, f is zero
                somewhere or changes its sign, or c is not positive on water.
        """
        shape = box.grid.shape
        reference = float(box.consts.coriolis_parameter)
        rows = np.asarray(coriolis_parameter, dtype=float)
        speed = np.asarray(wave_speed, dtype=float)
        if rows.shape not in ((), shape[:1]):
            raise ConfigurationError(
                f"coriolis_parameter is a number or has one value for each of the "
                f"{shape[0]} rows of nodes, not the shape {rows.shape}"
            )
        if speed.shape not in ((), shape):
            raise ConfigurationError(
                f"wave_speed is a number or has the shape {shape} of the grid, not "
                f"{speed.shape}"
            )
        if not (rows * reference > 0.0).all():
            raise ConfigurationError(
                "coriolis_parameter must have one sign in the whole box"
            )
        # f(y) at each node
        coriolis = einx.id("y -> y x", np.broadcast_to(rows, shape[:1]), x=shape[1])
        # β (y − y₀) goes with a number f
        planetary = box.beta_y if rows.ndim == 0 else coriolis - reference

        # the nodes whose ψ is free: not the walls 0 and N, the ghosts or a coast
        free = np.zeros(shape)
        free[1:-2, 1:-2] = 1.0
        if box.coast is not None:
            free = free * np.asarray(box.coast.wet)
        speed = np.broadcast_to(speed, shape)
        known = np.isfinite(speed) & (speed > 0.0)
        if not known[free > 0.0].all():
            raise ConfigurationError("wave_speed must be positive on water")
        # land takes the c of the nearest water, so the map has no step at a coast
        nearest = ndimage.distance_transform_edt(
            ~known, return_distances=False, return_indices=True
        )
        # 1 / L_d² = f² / c²
        screening = (coriolis / speed[tuple(nearest)]) ** 2
        return cls(
            planetary_vorticity=jnp.asarray(planetary, dtype=float),
            speed_factor=jnp.asarray(reference / coriolis, dtype=float),
            screening=jnp.asarray(screening, dtype=float),
            solver=build_multigrid_solver(
                free,
                box.grid.spacing("x"),
                box.grid.spacing("y"),
                lambda_=screening,
            ),
        )

    def streamfunction(self, q: Float[Array, "layer y x"]) -> Float[Array, "layer y x"]:
        """ψ of (∇² − 1/L_d²) ψ = q, zero on the walls and the coasts."""
        return jax.vmap(self.solver)(q)


class MappedQG(OpenBaroclinicQG):
    """One-layer QG around a map of the sea, with f(y) and L_d(x, y) as maps.

    With ψ = g η / f₀ and q = ∇²ψ − ψ / L_d²:

        ∂ₜq = −(f₀/f) J(ψ, ∇²ψ) − J(ψ, f)

    This is the vorticity equation of a current u = (g/f) k × ∇η above a deep layer at
    rest, times f / f₀. A long wave drifts west at β L_d² of its own place.

    q holds ψ / L_d², and the flow does not carry its slope with 1/L_d²: that term is
    ψ J(ψ, 1/L_d²), which `OpenBaroclinicQG` would have. It is as small as what QG
    leaves out where the interface moves little against the depth of the upper layer. It
    would also depend on the zero of the sea level, which no altimeter knows, so a
    constant added to a map would change how fast its eddies drift. The slope of f₀/f is
    left out as well: u with f(y) is not free of divergence, and what that does beyond
    J(ψ, f) is smaller than β by the size of an eddy over that of the Earth.

    A temperature is carried by u, −(f₀/f) J(ψ, T).

    Attributes:
        maps: The maps, on the grid of the model.

    Examples:
        In a box of one f and one L_d it is `OpenBaroclinicQG`:

        >>> import jax.numpy as jnp
        >>> from sesmax_ocean._src.qg.slow_maps import MappedQG, SlowMaps
        >>> from sesmax_ocean.qg import BaroclinicQG, BaroclinicQGState
        >>> from sesmax_ocean.qg import OpenBaroclinicQG
        >>> box = BaroclinicQG.create(
        ...     nx=8, ny=8, num_layers=1, H=(0.7,), g_prime=(9.8,), scheme=None
        ... )
        >>> y, x = jnp.meshgrid(jnp.arange(10.0), jnp.arange(10.0), indexing="ij")
        >>> psi = 1e4 * (jnp.sin(x) * jnp.cos(y))[None]
        >>> flow = OpenBaroclinicQG.around(box, psi)
        >>> f0 = box.consts.coriolis_parameter
        >>> maps = SlowMaps.on(box, f0, wave_speed=(0.7 * 9.8) ** 0.5)
        >>> state = BaroclinicQGState(potential_vorticity=jnp.zeros((1, 10, 10)))
        >>> one = flow.vector_field(0.0, state).potential_vorticity
        >>> other = MappedQG.of(flow, maps).vector_field(0.0, state)
        >>> bool(abs(other.potential_vorticity - one).max() < 1e-4 * abs(one).max())
        True
    """

    maps: SlowMaps = eqx.field(kw_only=True)

    @classmethod
    def of(cls, flow: OpenBaroclinicQG, maps: SlowMaps) -> MappedQG:
        """``flow``, which has one layer, with the maps in place of its f₀, β and L_d.

        Raises:
            ConfigurationError: If the flow has a ``deep_current``.
        """
        if flow.deep_current is not None:
            raise ConfigurationError("a deep_current does not go with maps of f or c")
        leaves = {item.name: getattr(flow, item.name) for item in fields(flow)}
        return cls(**leaves, maps=maps)

    @property
    def beta_y(self) -> Float[Array, "y x"]:
        """f − f₀, what the planet adds to the vorticity."""
        return self.maps.planetary_vorticity

    def _solve_modes(
        self, q: Float[Array, "mode y x"], lambdas: Float[Array, " mode"]
    ) -> Float[Array, "mode y x"]:
        """ψ of (∇² − 1/L_d²) ψ = q. One layer has one mode, itself."""
        del lambdas
        return self.maps.streamfunction(q)

    def _screened(self, psi: Float[Array, "layer y x"]) -> Float[Array, "layer y x"]:
        """ψ / L_d²."""
        return einx.multiply("y x, layer y x -> layer y x", self.maps.screening, psi)

    def _carried(
        self,
        streamfunction: Float[Array, "layer y x"],
        tracer: Float[Array, "layer y x"],
    ) -> Float[Array, "layer y x"]:
        """−u · ∇c = −(f₀/f) J(ψ, c)."""
        return einx.multiply(
            "y x, layer y x -> layer y x",
            self.maps.speed_factor,
            super()._carried(streamfunction, tracer),
        )

    def _advection(
        self,
        streamfunction: Float[Array, "layer y x"],
        total_vorticity: Float[Array, "layer y x"],
    ) -> Float[Array, "layer y x"]:
        """−(f₀/f) J(ψ, ∇²ψ) − J(ψ, f), with the scheme of the model.

        The scheme carries ∇²ψ + f − f₀. It also carries ψ, by its own flow, which is
        zero but for what the scheme damps: with 1/L_d² in front that is what it damps
        of ψ / L_d² without maps, so even maps give the run of the numbers.

            −(f₀/f) [J(ψ, ∇²ψ + f) − J(ψ, ψ) / L_d²] − (1 − f₀/f) J(ψ, f)
        """
        factor, screening = self.maps.speed_factor, self.maps.screening

        # q has the value of the nearest node inside on the edges, so its parts do too
        def held(field: Float[Array, "*layer y x"]) -> Float[Array, "*layer y x"]:
            nodes = field[..., 1:-2, 1:-2]
            pad = [(0, 0)] * (field.ndim - 2) + [(1, 2), (1, 2)]
            return jnp.pad(nodes, pad, mode="edge")

        stretched, inner = held(screening), held(streamfunction)

        def planetary(psi: Float[Array, "y x"]) -> Float[Array, "y x"]:
            return (1.0 - factor) * arakawa_jacobian(psi, self.beta_y, self.grid)

        return (
            self._carried(streamfunction, total_vorticity + stretched * inner)
            - screening * self._carried(streamfunction, inner)
            - jax.vmap(planetary)(streamfunction)
        )
