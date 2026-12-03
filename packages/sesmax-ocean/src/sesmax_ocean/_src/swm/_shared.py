"""What the shallow-water models share: ghosts, free slip, the default scheme."""

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax.numpy as jnp
from gridax import (
    BC,
    CartesianCGrid2D,
    Dirichlet,
    Mask2D,
    Neumann,
    Periodic,
    SphericalCGrid2D,
    avg_xfwd_yfwd_2d,
    difference,
    fill_ghosts,
    laplacian,
)
from gridax.schemes import Upwind
from jaxtyping import Array, Bool, Float

from sesmax_core.fields import each, placed, values


#: The default scheme of the face values in the mass equation.
UPWIND = Upwind(1)

#: The point of each field of a shallow-water state.
POINTS = {"thickness": "T", "zonal_velocity": "U", "meridional_velocity": "V"}
_BOX = BC(x=Periodic(), y=Periodic())
_FLAT, _WALL = Neumann(), Dirichlet(0.0)
#: The boundary conditions of each ``bc_type``: the doubly periodic box, and
#: closed walls with no normal flow and free slip.
BCS = {
    "periodic": {
        "thickness": _BOX,
        "zonal_velocity": _BOX,
        "meridional_velocity": _BOX,
    },
    "wall": {
        "thickness": BC(x=_FLAT, y=_FLAT),
        "zonal_velocity": BC(x=_WALL, y=_FLAT),
        "meridional_velocity": BC(x=_FLAT, y=_WALL),
    },
}


#: The axes each ``bc_type`` closes.
WALLS = {"periodic": "", "wall": "xy"}

#: The faces of each ``bc_type`` a field wraps across.
WRAPS = {"periodic": _BOX, "wall": None}


def wrap(field: Any, grid: Any, bc: BC | None, at: str) -> Any:
    """``field`` with its ghosts filled on the periodic faces of the grid.

    For a product of a tendency, whose ghost ring an operator leaves at zero and
    the next one reads. Behind a wall no cell of the tendency reads it.

    Args:
        field: An array or a field at ``at``.
        grid: Its grid.
        bc: The periodic faces, or ``None`` for none.
        at: ``"T"``, ``"U"``, ``"V"`` or ``"X"``.

    Returns:
        The field.

    Examples:
        A periodic box copies the last interior row into the southern ghosts:

        >>> import einx
        >>> import jax.numpy as jnp
        >>> from gridax import CartesianCGrid2D
        >>> from sesmax_ocean._src.swm._shared import WRAPS, wrap
        >>> grid = CartesianCGrid2D.from_interior(4, 4, 4.0, 4.0)
        >>> rows, columns = 6.0 * jnp.arange(6.0), jnp.arange(6.0)
        >>> field = einx.add("y, x -> y x", rows, columns)
        >>> wrap(field, grid, WRAPS["periodic"], "T")[0]
        Array([28., 25., 26., 27., 28., 25.], dtype=float32)

        Behind a wall the field is left as it is:

        >>> bool((wrap(field, grid, WRAPS["wall"], "T") == field).all())
        True
    """
    return field if bc is None else fill_ghosts(field, grid, bc, stagger=at)


def velocity_laplacian(
    velocity: Any,
    grid: CartesianCGrid2D | SphericalCGrid2D,
    mask: Mask2D | None,
    at: str,
    *,
    thickness_bc: BC,
    wraps: BC | None,
) -> Any:
    """The Laplacian of a velocity component, with free slip along the coasts.

    ∇²u = (1/A) [δₓ(A_T δₓu) + δᵧ(A_X δᵧu)] for u at U, and the same for v at V
    with the axes swapped, where A is the cell area at each point (which carries
    the metric of the sphere). Along the component the gradients are at T, and
    the velocity on a coast is zero. Across it they are at X, and a coast has no
    shear: the gradient is zero on the corners without four wet cells.

    Args:
        velocity: An array or a field at ``at``, with its ghosts filled.
        grid: Its grid.
        mask: The wet cells, or ``None`` for all.
        at: ``"U"`` or ``"V"``.
        thickness_bc: The boundary condition of a field at T that is even about a
            wall, as a thickness and the divergence of a velocity are.
        wraps: The periodic faces, or ``None`` for none.

    Returns:
        The Laplacian at the same points, zero on the dry ones.

    Examples:
        A uniform flow has no Laplacian:

        >>> import jax.numpy as jnp
        >>> from gridax import CartesianCGrid2D
        >>> from sesmax_ocean._src.swm._shared import BCS, velocity_laplacian
        >>> grid = CartesianCGrid2D.from_interior(4, 4, 4.0, 4.0)
        >>> flow = jnp.ones(grid.shape)
        >>> laplacian = velocity_laplacian(
        ...     flow,
        ...     grid,
        ...     None,
        ...     "U",
        ...     thickness_bc=BCS["wall"]["thickness"],
        ...     wraps=None,
        ... )
        >>> laplacian.shape, float(jnp.abs(laplacian).max())
        ((6, 6), 0.0)
    """
    if mask is None:
        return laplacian(velocity, grid, at=at)
    along, across = ("x", "y") if at == "U" else ("y", "x")
    # Land holds no flow. The ghost ring is the boundary condition's.
    wet = jnp.asarray(mask.wet(at=at))
    wet = wet.at[[0, -1], :].set(True).at[:, [0, -1]].set(True)
    array = jnp.where(wet, values(velocity), 0.0)

    def flux(axis: str, dst: str) -> Float[Array, "y x"]:
        # A δu, at dst
        gradient = difference(array, grid, axis=axis, src=at, dst=dst, mask=mask)
        return grid.area(at=dst) * gradient

    normal = fill_ghosts(flux(along, "T"), grid, thickness_bc, stagger="T")
    shear = wrap(flux(across, "X"), grid, wraps, "X")
    # δ(A_T δu) along the component, at the velocity point
    along_term = difference(normal, grid, axis=along, src="T", dst=at, mask=mask)
    # δ(A_X δu) across it
    across_term = difference(shear, grid, axis=across, src="X", dst=at, mask=mask)
    # ∇²u = (1/A) [δ(A_T δu) + δ(A_X δu)], which on the sphere is (1/cos φ) δ(cos φ δu)
    total = along_term + across_term
    return placed(total / grid.area(at=at), velocity, at)


def hold_walls(tendency: Any, walls: str, at: str) -> Any:
    """The tendency of a velocity, zero on the wall faces normal to it.

    The integrator applies the boundary conditions to the input of a tendency,
    not to the state it returns, so a tendency on a wall would add up there.

    Args:
        tendency: An array or a field at ``at``.
        walls: The axes the box is closed along.
        at: ``"U"`` or ``"V"``.

    Returns:
        The tendency.

    Examples:
        The western wall face, and the eastern one with its ghost, hold still:

        >>> import jax.numpy as jnp
        >>> from sesmax_ocean._src.swm._shared import hold_walls
        >>> hold_walls(jnp.ones((6, 6)), "xy", "U")[0]
        Array([0., 1., 1., 1., 0., 0.], dtype=float32)

        A periodic axis has no wall:

        >>> bool((hold_walls(jnp.ones((6, 6)), "", "U") == 1.0).all())
        True
    """
    axis = "x" if at == "U" else "y"
    if axis not in walls:
        return tendency
    faces = jnp.array([0, -2, -1])
    where = (..., faces) if axis == "x" else (..., faces, slice(None))
    return each(lambda array: array.at[where].set(0.0), tendency)


def fill_box(state: Any, grid: CartesianCGrid2D, bc_type: str) -> Any:
    """A state with fields ``h``, ``u`` and ``v`` with its ghost ring filled.

    Args:
        state: A shallow-water state of arrays or fields.
        grid: The grid of the state.
        bc_type: ``"periodic"`` or ``"wall"``.

    Returns:
        A state of the same type.

    Examples:
        Free slip: no flow through a wall, no gradient of the thickness across it:

        >>> import jax.numpy as jnp
        >>> from gridax import CartesianCGrid2D
        >>> from sesmax_ocean._src.swm._shared import fill_box
        >>> from sesmax_ocean.swm import NonlinearSW2DState
        >>> grid = CartesianCGrid2D.from_interior(4, 4, 4.0, 4.0)
        >>> ones = jnp.ones(grid.shape)
        >>> filled = fill_box(
        ...     NonlinearSW2DState(
        ...         thickness=ones, zonal_velocity=ones, meridional_velocity=ones
        ...     ),
        ...     grid,
        ...     "wall",
        ... )
        >>> filled.zonal_velocity[:, 0]
        Array([0., 0., 0., 0., 0., 0.], dtype=float32)
        >>> filled.thickness[0]
        Array([1., 1., 1., 1., 1., 1.], dtype=float32)
    """
    filled = fill_ghosts(
        {name: getattr(state, name) for name in POINTS},
        grid,
        BCS[bc_type],
        stagger=POINTS,
    )
    return type(state)(**filled)


def corner_mean(field: Float[Array, "*batch y x"]) -> Float[Array, "*batch y x"]:
    """The mean of the four cells around each corner, the walls included.

    x̄ᵢⱼ = ¼ (xᵢⱼ + xᵢ₊₁ⱼ + xᵢⱼ₊₁ + xᵢ₊₁ⱼ₊₁) at each X-point. gridax's operators
    leave the ghost ring at zero, and the corners on the southern and western
    walls are in it. The last row and column, which have no cell beyond them, are
    zero.

    Examples:
        >>> import jax.numpy as jnp
        >>> from sesmax_ocean._src.swm._shared import corner_mean
        >>> corner_mean(jnp.ones((4, 4)))[-1]
        Array([0., 0., 0., 0.], dtype=float32)
        >>> corner_mean(jnp.ones((2, 4, 4))).shape
        (2, 4, 4)
    """
    batch = [(0, 0)] * (field.ndim - 2)
    # One row and one column of zeros to the south and west
    padded = jnp.pad(field, [*batch, (1, 0), (1, 0)])
    # x̄ = ¼ Σ of the four cells around the corner
    interior = avg_xfwd_yfwd_2d(padded)
    return jnp.pad(interior, [*batch, (0, 1), (0, 1)])


class FreeSlip(eqx.Module):
    """The potential vorticity on the walls and coasts that water slips along.

    The relative vorticity vanishes on a free-slip wall, so the potential
    vorticity there is q = f / h, with the thickness averaged over the wet cells
    around the corner.

    Attributes:
        corners: The corners on a wall or a coast that have a wet cell.
        wet: The wet cells, with their ghosts filled as the thickness's are.
        share: The wet share of the four cells around each corner.

    Examples:
        On the walls of a closed box, q = f / h:

        >>> import jax.numpy as jnp
        >>> from gridax import CartesianCGrid2D
        >>> from sesmax_ocean._src.swm._shared import BCS, FreeSlip
        >>> grid = CartesianCGrid2D.from_interior(4, 4, 4.0, 4.0)
        >>> coriolis = jnp.ones(grid.shape)
        >>> rule = FreeSlip.build(
        ...     grid, None, BCS["wall"]["thickness"], coriolis, walls="xy"
        ... )
        >>> vorticity = rule(jnp.zeros(grid.shape), 2.0 * coriolis, coriolis)
        >>> vorticity[0]
        Array([0.5, 0.5, 0.5, 0.5, 0.5, 0. ], dtype=float32)

        Inside the water q is left as it is:

        >>> float(vorticity[2, 2])
        0.0
    """

    corners: Bool[Array, "y x"]
    wet: Bool[Array, "y x"]
    share: Float[Array, "y x"]

    @classmethod
    def build(
        cls,
        grid: CartesianCGrid2D | SphericalCGrid2D,
        mask: Mask2D | None,
        bc: BC,
        f: Float[Array, "y x"],
        *,
        walls: str,
    ) -> FreeSlip:
        """Find the corners, once per model.

        Args:
            grid: The grid.
            mask: The wet cells, or ``None`` for all.
            bc: The boundary condition of the thickness.
            f: The Coriolis parameter at T-points, with its ghost ring; only its
                shape and dtype are read, since ``f`` is passed at each call.
            walls: The axes the box is closed along, ``"xy"``, ``"y"`` or ``""``.

        Returns:
            The rule for this domain.
        """
        wet = jnp.ones_like(f) if mask is None else mask.wet(at="T").astype(f.dtype)
        wet = fill_ghosts(wet, grid, bc, stagger="T")
        share = corner_mean(wet)
        # What gridax computes, and what is inside the water: the interior corners
        # off the walls with four wet cells.
        computed = jnp.zeros(share.shape, dtype=bool).at[1:-1, 1:-1].set(True)
        if "y" in walls:
            computed = computed.at[-2, :].set(False)
        if "x" in walls:
            computed = computed.at[:, -2].set(False)
        if mask is not None:
            computed = computed & mask.wet(at="X", kind="strict")
        return cls(
            corners=(share > 0.0) & ~computed,
            wet=wet > 0.5,
            share=share,
        )

    def __call__(
        self,
        q: Float[Array, "*batch y x"],
        h: Float[Array, "*batch y x"],
        f: Float[Array, "y x"],
    ) -> Float[Array, "*batch y x"]:
        """q, with f / h on the walls and coasts.

        Args:
            q: The potential vorticity at X-points.
            h: The thickness at T-points, with its ghosts filled.
            f: The Coriolis parameter at T-points, with its ghost ring.

        Returns:
            The potential vorticity.
        """
        # f̄ times the wet share of the corner
        numerator = corner_mean(f) * self.share
        # h̄, over the wet cells only
        wet_thickness = jnp.where(self.wet, h, 0.0)
        thickness = corner_mean(wet_thickness)
        # q = f / h, where it is defined
        safe_thickness = jnp.where(self.corners, thickness, 1.0)
        slip = numerator / safe_thickness
        return jnp.where(self.corners, slip, q)
