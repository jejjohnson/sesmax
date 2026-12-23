"""The geostrophic flow of a streamfunction in a basin whose walls are nodes."""

from __future__ import annotations

import einx
from gridax import GridOps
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


def face_kinetic_energy(
    zonal: Float[Array, "*layer y x"],
    meridional: Float[Array, "*layer y x"],
    ops: GridOps,
) -> Float[Array, "*layer"]:
    """∫ ½ (u² + v²) dA, a sum over the faces, where the velocities are.

    With ψ = 0 on the walls and no mask it is −½ ∑ ψ ∇²ψ ΔA, the kinetic energy
    that Arakawa's Jacobian goes with. An average to the cells first would lose what
    changes from one face to the next.

    Args:
        zonal: u at V, from `geostrophic_velocity`.
        meridional: v at U.
        ops: gridax's operations on the grid.

    Returns:
        The energy of each layer.

    Examples:
        One face with a flow of 2 m/s, in cells of 1 m²:

        >>> import jax.numpy as jnp
        >>> from gridax import CartesianCGrid2D, GridOps
        >>> from sesmax_ocean._src.qg.geostrophic import face_kinetic_energy
        >>> ops = GridOps(CartesianCGrid2D.from_interior(4, 4, 4.0, 4.0), None)
        >>> still = jnp.zeros((6, 6))
        >>> float(face_kinetic_energy(still.at[2, 0].set(2.0), still, ops))
        2.0
    """
    cell = ops.grid.spacing("x") * ops.grid.spacing("y")
    # ½ (u² + v²), each on its own face
    density = 0.5 * (zonal**2 + meridional**2)
    return einx.sum("... [y x] -> ...", density) * cell
