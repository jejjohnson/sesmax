"""What the shallow-water models share: ghosts, free slip, the default scheme."""

from __future__ import annotations

import operator
from typing import Any

import equinox as eqx
import gridax
import jax.numpy as jnp
from gridax import (
    BC,
    CartesianCGrid2D,
    Dirichlet,
    GridOps,
    Mask2D,
    Neumann,
    Periodic,
    SphericalCGrid2D,
    avg_xfwd_yfwd_2d,
    difference,
    fill_ghosts,
    laplacian,
)
from gridax.schemes import Centred, Scheme, Upwind
from jaxtyping import Array, Bool, Float

from sesmax_core.fields import each, placed, values
from sesmax_ocean._src.errors import GeometryError


#: The default scheme of the face values in the mass equation.
UPWIND = Upwind(1)

#: The point of each field of a shallow-water state.
POINTS = {"thickness": "T", "zonal_velocity": "U", "meridional_velocity": "V"}
#: The energy of the unresolved eddies, which a layered model may carry.
EDDY_ENERGY = "eddy_energy"
_BOX = BC(x=Periodic(), y=Periodic())
_FLAT, _WALL = Neumann(), Dirichlet(0.0)
#: The boundary conditions of each ``bc_type``: the doubly periodic box, and
#: closed walls with no normal flow and free slip.
BCS = {
    "periodic": {
        "thickness": _BOX,
        "zonal_velocity": _BOX,
        "meridional_velocity": _BOX,
        EDDY_ENERGY: _BOX,
    },
    "wall": {
        "thickness": BC(x=_FLAT, y=_FLAT),
        "zonal_velocity": BC(x=_WALL, y=_FLAT),
        "meridional_velocity": BC(x=_FLAT, y=_WALL),
        EDDY_ENERGY: BC(x=_FLAT, y=_FLAT),
    },
}


#: The axes each ``bc_type`` closes.
WALLS = {"periodic": "", "wall": "xy"}

#: The faces of each ``bc_type`` a field wraps across.
WRAPS = {"periodic": _BOX, "wall": None}


def points_of(state: Any) -> dict[str, str]:
    """The point of each field of a shallow-water state, by name.

    Examples:
        >>> from sesmax_ocean._src.swm._shared import points_of
        >>> from sesmax_ocean.swm import MultilayerShallowWater2D
        >>> model = MultilayerShallowWater2D.create(nx=4, ny=4)
        >>> list(points_of(model.at_rest()).values())
        ['T', 'U', 'V']
        >>> points_of(model.with_eddies().at_rest())["eddy_energy"]
        'T'
    """
    return POINTS | ({EDDY_ENERGY: "T"} if hasattr(state, EDDY_ENERGY) else {})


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


def hold_walls(tendency: Any, grid: CartesianCGrid2D, bc_type: str, at: str) -> Any:
    """The tendency of a velocity, zero on the wall faces normal to it.

    The integrator applies the boundary conditions to the input of a tendency,
    not to the state it returns, so a tendency on a wall would add up there.
    gridax writes zero on the wall faces and in the ghost beyond them, and
    leaves every other value as it is.

    Args:
        tendency: An array or a field at ``at``.
        grid: The grid.
        bc_type: ``"periodic"``, which holds nothing, or ``"wall"``.
        at: ``"U"`` or ``"V"``.

    Returns:
        The tendency.

    Examples:
        The western wall face, and the eastern one with its ghost, hold still:

        >>> import jax.numpy as jnp
        >>> from sesmax_ocean._src.swm._shared import hold_walls
        >>> grid = CartesianCGrid2D.from_interior(4, 4, 4.0, 4.0)
        >>> hold_walls(jnp.ones((6, 6)), grid, "wall", "U")[1]
        Array([0., 1., 1., 1., 0., 0.], dtype=float32)

        A periodic box has no wall:

        >>> bool((hold_walls(jnp.ones((6, 6)), grid, "periodic", "U") == 1.0).all())
        True
    """
    if bc_type != "wall":
        return tendency
    return fill_ghosts(tendency, grid, BC.wall_tendency(), stagger=at)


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
    points = points_of(state)
    filled = fill_ghosts(
        {name: getattr(state, name) for name in points},
        grid,
        {name: BCS[bc_type][name] for name in points},
        stagger=points,
    )
    return type(state)(**filled)


def filled_seabed(
    context: str,
    seabed: Float[Array, "y x"] | None,
    grid: CartesianCGrid2D | SphericalCGrid2D,
    bc: BC,
) -> Float[Array, "y x"] | None:
    """The seabed with its ghost ring filled as the thickness's is.

    An unfilled ring would push the water along the edge of the domain.

    Args:
        context: The factory, for the message.
        seabed: The height b of the seabed (m) on every point of the grid, or
            ``None`` for a flat one.
        grid: The grid.
        bc: The boundary condition of the thickness.

    Returns:
        The seabed, or ``None``.

    Raises:
        GeometryError: If the seabed has another shape than the grid.

    Examples:
        >>> import jax.numpy as jnp
        >>> from gridax import CartesianCGrid2D
        >>> from sesmax_ocean._src.swm._shared import BCS, filled_seabed
        >>> grid = CartesianCGrid2D.from_interior(4, 4, 4.0, 4.0)
        >>> inside = jnp.zeros(grid.shape).at[1:-1, 1:-1].set(2.0)
        >>> filled_seabed("demo", inside, grid, BCS["wall"]["thickness"])[0]
        Array([2., 2., 2., 2., 2., 2.], dtype=float32)
    """
    if seabed is None:
        return None
    seabed = jnp.asarray(seabed)
    if seabed.shape != grid.shape:
        raise GeometryError(
            f"{context}: seabed has shape {seabed.shape}; expected the grid with its "
            f"ghost ring, {grid.shape}"
        )
    return fill_ghosts(seabed, grid, bc, stagger="T")


def above_seabed(
    thickness: Float[Array, "*batch y x"], seabed: Float[Array, "y x"] | None
) -> Float[Array, "*batch y x"]:
    """h + b, the height of the surface over water of thickness h (m).

    The sum comes before any difference of it, so that a flat surface over a
    seamount has no slope but that of rounding.

    Examples:
        >>> import jax.numpy as jnp
        >>> from sesmax_ocean._src.swm._shared import above_seabed
        >>> above_seabed(jnp.array([[3.0, 1.0]]), jnp.array([[0.0, 2.0]])).tolist()
        [[3.0, 3.0]]
    """
    return thickness if seabed is None else thickness + seabed


def thickness_tendency(
    ops: GridOps,
    thickness: Any,
    zonal: Any,
    meridional: Any,
    seabed: Float[Array, "*layer y x"] | None,
    *,
    scheme: Scheme,
    bc: BC,
) -> Any:
    """−∇·(h u), with the scheme on the height h + b of the surface.

    An upwind scheme smears what it carries. On h itself over a slope that is the
    slope of the seabed, which is no signal: the flux of mass is then off by a part
    of order one from the h̄ u that turns the flow and the pressure works on, and
    the difference feeds the flow. Over the real Mediterranean a run at rest blew
    up in 60 hours, at any step. So the scheme gets h + b, and the seabed is taken
    off again with the mean of the two cells:

    −∇·(h u) = −∇·((h + b) u) + ∇·(b̄ u).

    Args:
        ops: gridax's operations on the grid and the mask.
        thickness: h at T, with its ghosts filled.
        zonal: u at U.
        meridional: v at V.
        seabed: b at T, with its ghosts filled, or ``None`` for a flat one.
        scheme: The scheme of the face values.
        bc: The boundary condition of the thickness at the edge faces.

    Returns:
        The tendency at T.

    Examples:
        A steady flow under a flat surface piles up what the depth takes away:

        >>> import jax.numpy as jnp
        >>> from gridax import CartesianCGrid2D, GridOps
        >>> from sesmax_ocean._src.swm._shared import (
        ...     BCS,
        ...     UPWIND,
        ...     thickness_tendency,
        ... )
        >>> grid = CartesianCGrid2D.from_interior(4, 4, 4.0, 4.0)
        >>> b = jnp.broadcast_to(jnp.array([0.0, 0.0, 0.0, 2.0, 2.0, 2.0]), (6, 6))
        >>> east = jnp.ones(grid.shape)
        >>> thickness_tendency(
        ...     GridOps(grid, None),
        ...     10.0 - b,
        ...     east,
        ...     0.0 * east,
        ...     b,
        ...     scheme=UPWIND,
        ...     bc=BCS["wall"]["thickness"],
        ... )[2, 1:-1].tolist()
        [0.0, 1.0, 1.0, 0.0]
    """
    if seabed is None:
        return ops.advect(thickness, zonal, meridional, scheme=scheme, bc=bc)
    surface = each(lambda h: h + seabed, thickness)
    # −∇·((h + b) u)
    carried = ops.advect(surface, zonal, meridional, scheme=scheme, bc=bc)
    # −∇·(b̄ u)
    under = ops.advect(
        placed(seabed, thickness, "T"), zonal, meridional, scheme=Centred(2), bc=bc
    )
    return each(operator.sub, carried, under)


def vortex_force(
    ops: GridOps,
    vorticity: Any,
    zonal_flux: Any,
    meridional_flux: Any,
    seabed: Float[Array, "y x"] | None,
) -> tuple[Any, Any]:
    """q (h v)‾ at U and −q (h u)‾ at V, which turn the flow.

    Over a flat bottom the averages are taken before the product (Sadourny 1975).
    That conserves no energy, which goes unseen while q = (ζ + f)/h is smooth. Over
    a seabed q jumps between two cells as h does, and a wave over the slopes of a
    real basin grew fourteen times in 60 days without a wind. There the scheme is
    that of Arakawa and Lamb (1981), whose turning does no work.

    Args:
        ops: gridax's operations on the grid and the mask.
        vorticity: q at X, with its ghosts filled.
        zonal_flux: h u at U, with its ghosts filled.
        meridional_flux: h v at V, with its ghosts filled.
        seabed: The seabed, or ``None`` for a flat bottom.

    Returns:
        The two accelerations.

    Examples:
        A uniform northward flux turns to the east by q h v in both:

        >>> import jax.numpy as jnp
        >>> from gridax import CartesianCGrid2D, GridOps
        >>> from sesmax_ocean._src.swm._shared import vortex_force
        >>> grid = CartesianCGrid2D.from_interior(4, 4, 4.0, 4.0)
        >>> ones = jnp.ones(grid.shape)
        >>> [
        ...     round(
        ...         float(
        ...             vortex_force(
        ...                 GridOps(grid, None),
        ...                 2.0 * ones,
        ...                 0.0 * ones,
        ...                 3.0 * ones,
        ...                 b,
        ...             )[0][2, 2]
        ...         ),
        ...         4,
        ...     )
        ...     for b in (None, ones)
        ... ]
        [6.0, 6.0]
    """
    if seabed is not None:
        return gridax.vortex_force(
            vorticity,
            zonal_flux,
            meridional_flux,
            ops.grid,
            form="arakawa_lamb",
            mask=ops.mask,
        )
    # q̄ (h v)‾, at U: v drives u through the rotation
    vorticity_at_u = ops.interpolate(vorticity, src="X", dst="U")
    cross_flux_at_u = ops.interpolate(meridional_flux, src="V", dst="U")
    # −q̄ (h u)‾, at V: u drives v
    vorticity_at_v = ops.interpolate(vorticity, src="X", dst="V")
    cross_flux_at_v = ops.interpolate(zonal_flux, src="U", dst="V")
    turn_x = each(operator.mul, vorticity_at_u, cross_flux_at_u)
    turn_y = each(lambda q, flux: -q * flux, vorticity_at_v, cross_flux_at_v)
    return turn_x, turn_y


def interface_heights(
    thickness: Float[Array, "layer ..."],
) -> Float[Array, "layer ..."]:
    """Σⱼ≥ᵢ hⱼ, the height above the seabed of the interface over layer i.

    Examples:
        >>> import jax.numpy as jnp
        >>> from sesmax_ocean._src.swm._shared import interface_heights
        >>> interface_heights(jnp.array([400.0, 1100.0, 2500.0])).tolist()
        [4000.0, 3600.0, 2500.0]
    """
    # einx has no cumulative sum
    return jnp.cumsum(thickness[::-1], axis=0)[::-1]


def under_the_lowest(
    seabed: Float[Array, "y x"], thickness: Float[Array, "*layer y x"]
) -> Float[Array, "*layer y x"]:
    """The height each layer stands on at rest: b for the lowest one, else zero.

    The heights of the interfaces between the layers are left out, since a constant
    has no slope and no spread. One layer without a layer axis stands on b.

    Examples:
        >>> import jax.numpy as jnp
        >>> from sesmax_ocean._src.swm._shared import under_the_lowest
        >>> under_the_lowest(
        ...     jnp.ones((1, 1)), jnp.zeros((3, 1, 1))
        ... ).ravel().tolist()
        [0.0, 0.0, 1.0]
    """
    if thickness.ndim == seabed.ndim:
        return seabed
    return jnp.zeros_like(thickness).at[-1].set(seabed)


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
