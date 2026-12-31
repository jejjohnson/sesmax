"""The geostrophic flow of a streamfunction in a basin whose walls are nodes."""

from __future__ import annotations

from gridax import CartesianCGrid2D, GridOps, Mask2D, grad_perp, interpolate
from jaxtyping import Array, Float


def geostrophic_velocity(
    streamfunction: Float[Array, "*layer y x"], ops: GridOps
) -> tuple[Float[Array, "*layer y x"], Float[Array, "*layer y x"]]:
    """u = −∂ᵧψ at V and v = ∂ₓψ at U, up to the walls.

    ``ops.difference`` leaves the first row and column at zero, as the ghost ring of
    a grid whose walls are faces. The solve for ψ has its walls on the nodes 0 and
    N, so there they are the faces between the southern and western walls and the
    first nodes inside, where the boundary currents run. With a mask, a face next to
    a dry point is zero.

    Args:
        streamfunction: ψ at T, zero on the walls.
        ops: gridax's operations on the grid and the mask.

    Returns:
        ``(u, v)``.

    Examples:
        ψ = x in a basin of unit cells, whose western wall is the node 0: the flow
        goes north, on the first face too.

        >>> import jax.numpy as jnp
        >>> from gridax import CartesianCGrid2D, GridOps
        >>> from sesmax_ocean._src.qg.geostrophic import geostrophic_velocity
        >>> ops = GridOps(CartesianCGrid2D.from_interior(4, 4, 4.0, 4.0), None)
        >>> psi = jnp.broadcast_to(jnp.arange(6.0), (6, 6))
        >>> _, v = geostrophic_velocity(psi, ops)
        >>> v[2].tolist()
        [1.0, 1.0, 1.0, 1.0, 1.0, 0.0]
    """
    # u = −∂ᵧψ, at V
    zonal = -ops.difference(streamfunction, axis="y", src="T", dst="V")
    # v = ∂ₓψ, at U
    meridional = ops.difference(streamfunction, axis="x", src="T", dst="U")
    # and on the first faces, between the nodes 0 and 1
    rise = streamfunction[..., 1, :] - streamfunction[..., 0, :]
    first_zonal = -rise / ops.grid.spacing("y")
    rise = streamfunction[..., :, 1] - streamfunction[..., :, 0]
    first_meridional = rise / ops.grid.spacing("x")
    if ops.mask is not None:
        wet = ops.mask.wet(at="T")
        first_zonal = first_zonal * (wet[0, :] * wet[1, :])
        first_meridional = first_meridional * (wet[:, 0] * wet[:, 1])
    zonal = zonal.at[..., 0, :].set(first_zonal)
    meridional = meridional.at[..., :, 0].set(first_meridional)
    return zonal, meridional


def velocity_around_nodes(
    streamfunction: Float[Array, "y x"], grid: CartesianCGrid2D, nodes: Mask2D
) -> tuple[Float[Array, "y x"], Float[Array, "y x"]]:
    """u at U and v at V, across the faces of the cell around each node.

    A tracer at the nodes moves with them. ψ goes to the corners of those cells, and is
    zero on a corner that touches a coast, so no water crosses the faces there.

    Args:
        streamfunction: ψ of one layer, less its value on the shore.
        grid: The grid.
        nodes: The nodes of water, as the wet cells of the grid.

    Examples:
        A current to the east, which turns back at the walls:

        >>> import jax.numpy as jnp
        >>> import numpy as np
        >>> from gridax import CartesianCGrid2D, Mask2D
        >>> grid = CartesianCGrid2D.from_interior(6, 6, 6.0, 6.0)
        >>> y = jnp.arange(8.0)[:, None] * jnp.ones(8)
        >>> nodes = Mask2D.from_mask(
        ...     np.pad(np.ones((5, 5), bool), ((1, 2), (1, 2)))
        ... )
        >>> from sesmax_ocean._src.qg.geostrophic import velocity_around_nodes
        >>> u, v = velocity_around_nodes(-y, grid, nodes)
        >>> float(u[3, 3]), float(v[3, 3])
        (1.0, 0.0)
    """
    corners = interpolate(streamfunction, grid, src="T", dst="X", mask=nodes)
    return grad_perp(corners, grid, at="X")
