"""A Coriolis parameter and a stratification that vary over the box of a QG model.

They change over a thousand kilometres and an eddy over a hundred, so the equations keep
the maps and drop their slopes, except that of f, which is β. This is the multiple-scale
QG of Pedlosky (1984) and Deremble et al. (2023).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import einx
import equinox as eqx
import jax.numpy as jnp
import numpy as np
from gridax.solvers import MultigridSolver, build_multigrid_solver
from jaxtyping import Array, ArrayLike, Float
from scipy import ndimage

from sesmax_ocean._src.errors import ConfigurationError
from sesmax_ocean._src.qg.coast import each_mode


if TYPE_CHECKING:
    from sesmax_ocean._src.qg.baroclinic import BaroclinicQG


__all__ = ["SlowMaps"]


class SlowMaps(eqx.Module):
    """f(y) and the speed c of the long waves as maps, and the solves that go with them.

    The vertical modes are those of the stratification of the model. The speed of every
    internal mode is multiplied by the same map, so the modes stay apart in the
    inversion. The external one, the wave of the surface, keeps its speed √(gH).

    Attributes:
        planetary_vorticity: f − f₀ (1/s) at the nodes, whose slope is β.
        coriolis: f (1/s) of each place, which has the βy of the model where the f given
            is one number.
        speed_factor: f₀ / f. The current is this times that of ψ, with f₀ ψ the
            pressure over the density.
        stretching: f₀² λₘ (1/m²) of the model the maps were made for, zero for the
            external mode.
        thickness_factor: What the maps make of each eigenvalue λₘ of the
            stratification: c̄² / c², and one for the external mode.
        screening: f² λₘ c̄² / c² (1/m²), 1 / L_d² of each mode.
        solvers: The multigrid solve of (∇² − 1/L_d²) ψ̃ = q̃ of each mode, with ψ̃ = 0
            on the walls and the coasts.

    Examples:
        A deformation radius that shrinks to the north:

        >>> import jax.numpy as jnp
        >>> from sesmax_ocean._src.qg.slow_maps import SlowMaps
        >>> from sesmax_ocean.qg import BaroclinicQG
        >>> box = BaroclinicQG.create(nx=8, ny=8)
        >>> f = jnp.linspace(8e-5, 1e-4, 10)
        >>> maps = SlowMaps.on(box, f, wave_speed=2.5)
        >>> radius = maps.screening[1, :, 0] ** -0.5
        >>> round(float(radius[0])), round(float(radius[-1]))
        (31250, 25000)
    """

    planetary_vorticity: Float[Array, "y x"]
    coriolis: Float[Array, "y x"]
    speed_factor: Float[Array, "y x"]
    stretching: Float[Array, " mode"]
    thickness_factor: Float[Array, "mode y x"]
    screening: Float[Array, "mode y x"]
    solvers: tuple[MultigridSolver, ...]

    @classmethod
    def on(
        cls,
        box: BaroclinicQG,
        coriolis_parameter: Float[ArrayLike, " #y"] | None = None,
        wave_speed: Float[ArrayLike, "#y #x"] | None = None,
    ) -> SlowMaps:
        """The maps on the nodes of ``box``.

        Args:
            box: The model in the closed box, with its coast.
            coriolis_parameter: f (1/s), one value per row of nodes, or a number, which
                goes with the β of ``box``. ``None`` is the f₀ of ``box``.
            wave_speed: c (m/s) of the first internal mode, or of the only mode of one
                layer, a number or one value per node. Where it is zero or NaN, on land,
                the nearest known value serves. ``None`` is that of ``box``.

        Raises:
            ConfigurationError: If a cell is more than twice as long as wide, a map has
                another shape than the grid, f is zero somewhere or changes its sign, or
                c is not positive on water.
        """
        shape = box.grid.shape
        dx, dy = box.grid.spacing("x"), box.grid.spacing("y")
        # the V-cycles leave 1e-5 of ψ at a ratio of 1.5, 4e-4 at 2 and 5e-3 at 4
        if max(dx / dy, dy / dx) > 2.0:
            raise ConfigurationError(
                f"maps need cells at most twice as long as wide, not {dx:g} by {dy:g} m"
            )
        reference = float(box.consts.coriolis_parameter)
        eigenvalues = np.asarray(box.modal.eigenvalues, dtype=float)
        first = 0 if eigenvalues.size == 1 else 1
        # c̄ = 1 / √λ₁
        own_speed = eigenvalues[first] ** -0.5
        rows = np.asarray(
            reference if coriolis_parameter is None else coriolis_parameter, dtype=float
        )
        speed = np.asarray(own_speed if wave_speed is None else wave_speed, dtype=float)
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
        place = coriolis + box.beta_y if rows.ndim == 0 else coriolis

        # the nodes whose ψ is free: not the walls 0 and N, the ghosts or a coast
        free = np.asarray(box.waters.area) == 1.0
        speed = np.broadcast_to(speed, shape)
        known = np.isfinite(speed) & (speed > 0.0)
        if not known[free].all():
            raise ConfigurationError("wave_speed must be positive on water")
        # land takes the c of the nearest water, so the map has no step at a coast
        nearest = ndimage.distance_transform_edt(
            ~known, return_distances=False, return_indices=True
        )
        # c̄² / c²
        slower = (own_speed / speed[tuple(nearest)]) ** 2
        thickness = np.stack(
            [
                np.ones(shape) if mode < first else slower
                for mode in range(eigenvalues.size)
            ]
        )
        internal = np.where(
            np.arange(eigenvalues.size) < first, 0.0, reference**2 * eigenvalues
        )
        # 1 / L_d² = f² λₘ c̄² / c²
        screening = einx.multiply(
            "y x, mode, mode y x -> mode y x", coriolis**2, eigenvalues, thickness
        )
        return cls(
            planetary_vorticity=jnp.asarray(planetary, dtype=float),
            coriolis=jnp.asarray(place, dtype=float),
            speed_factor=jnp.asarray(reference / coriolis, dtype=float),
            stretching=jnp.asarray(internal, dtype=float),
            thickness_factor=jnp.asarray(thickness, dtype=float),
            screening=jnp.asarray(screening, dtype=float),
            solvers=tuple(
                build_multigrid_solver(free.astype(float), dx, dy, lambda_=mode)
                for mode in screening
            ),
        )

    def streamfunction(self, q: Float[Array, "mode y x"]) -> Float[Array, "mode y x"]:
        """ψ̃ of (∇² − 1/L_d²) ψ̃ = q̃ of each mode, zero on the walls and the coasts."""
        return each_mode(self.solvers, q)
