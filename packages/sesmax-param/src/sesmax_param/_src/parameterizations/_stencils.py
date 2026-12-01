"""The C-grid stencils of linear drag, quadratic drag and Rayleigh relaxation.

Moved from ``sesmax_core._src.forcing_ops`` (``drag.py``, ``rayleigh.py``,
from gridax-jax 0.2.0) with the classes ``LinearDrag2D``, ``LinearDrag3D``,
``QuadraticDrag2D``, ``QuadraticDrag3D``, ``RayleighDamping2D`` and
``RayleighDamping3D`` turned into functions of their arguments, so that the
terms of :mod:`sesmax_param.parameterizations` give the same numbers
(sesmax#262). The arithmetic is unchanged:

    linear:     du[j, i+1/2] = -r_on_u[j, i+1/2] * u[j, i+1/2]
    quadratic:  du[j, i+1/2] = -Cd * |u|_on_u * u[j, i+1/2] / h_bot_on_u
    Rayleigh:   dq[j, i]     = -r[j, i] * (q[j, i] - q_ref[j, i])

A coefficient or a thickness given as a field is at T-points and is
interpolated to the faces with simple x/y averaging. On a 3-D grid (``k = 0``
bottom ghost, ``k = Nz - 1`` top ghost) the drag acts only on the bottom
interior level ``k = 1``, and the damping on every interior level.
Every output has a zero ghost ring, and a mask zeroes dry points with
``jnp.where``, so NaN-filled land never leaks.

References
----------
.. [1] Veros ocean model, ``veros/core/friction.py``, functions
       ``linear_bottom_friction``, ``quadratic_bottom_friction`` and
       ``rayleigh_friction``.
"""

from __future__ import annotations

import equinox as eqx
import jax.numpy as jnp
from gridax import CartesianCGrid2D, CartesianCGrid3D, Mask2D, Mask3D, interpolate
from gridax.stencils import interior
from jaxtyping import Array, Float

from sesmax_param._src._cgrid import (
    interior_or_scalar,
    mask_where,
    on_face_interior,
    safe_denominator,
    safe_speed,
)


# Bottom interior z-level: k = 0 is the bottom ghost on ArakawaCGrid3D.
K_BOT = 1


def linear_drag_2d(
    u: Float[Array, "Ny Nx"],
    v: Float[Array, "Ny Nx"],
    r: float | Float[Array, "Ny Nx"],
    grid: CartesianCGrid2D,
    mask: Mask2D | None,
) -> tuple[Float[Array, "Ny Nx"], Float[Array, "Ny Nx"]]:
    """Linear drag ``(-r_on_u u, -r_on_v v)`` on a 2-D C-grid, zero ghost ring."""
    if mask is not None:
        # Zero dry velocities first: NaN-filled land would otherwise give
        # NaN gradients through -r * u even where the output is masked.
        u = mask_where(u, mask.wet(at="U"))
        v = mask_where(v, mask.wet(at="V"))

    # r_on_u[j, i+1/2] = 1/2 * (r[j, i] + r[j, i+1])
    r_on_u = on_face_interior(r, grid, "U")
    # r_on_v[j+1/2, i] = 1/2 * (r[j, i] + r[j+1, i])
    r_on_v = on_face_interior(r, grid, "V")

    # du_drag[j, i+1/2] = -r_on_u * u
    du_drag = interior(-r_on_u * u[1:-1, 1:-1], u)
    # dv_drag[j+1/2, i] = -r_on_v * v
    dv_drag = interior(-r_on_v * v[1:-1, 1:-1], v)

    if mask is None:
        return du_drag, dv_drag
    return mask_where(du_drag, mask.wet(at="U")), mask_where(dv_drag, mask.wet(at="V"))


def quadratic_drag_2d(
    u: Float[Array, "Ny Nx"],
    v: Float[Array, "Ny Nx"],
    cd: float | Float[Array, "Ny Nx"],
    h_bot: float | Float[Array, "Ny Nx"],
    grid: CartesianCGrid2D,
    mu: Array | None,
    mv: Array | None,
) -> tuple[Float[Array, "Ny Nx"], Float[Array, "Ny Nx"]]:
    """Quadratic drag on a 2-D C-grid with explicit ``[Ny, Nx]`` face masks.

    The speed is evaluated at each face from the native component and the
    4-point average of the cross component, and is gradient-safe at rest.
    """
    # Zero dry velocities first (land velocity is zero): the 4-point
    # cross-face average at a wet coastal face reads dry neighbours, and
    # NaN-filled land would otherwise make the speed there NaN.
    u = mask_where(u, mu)
    v = mask_where(v, mv)

    # v_on_u[j, i+1/2] = 1/4*(v[j+1/2,i] + v[j-1/2,i] + v[j+1/2,i+1] + v[j-1/2,i+1])
    v_on_u = interpolate(v, grid, src="V", dst="U")[1:-1, 1:-1]
    # u_on_v[j+1/2, i] = 1/4*(u[j,i+1/2] + u[j+1,i+1/2] + u[j,i-1/2] + u[j+1,i-1/2])
    u_on_v = interpolate(u, grid, src="U", dst="V")[1:-1, 1:-1]
    u_in = u[1:-1, 1:-1]
    v_in = v[1:-1, 1:-1]

    # |u|_on_u[j, i+1/2] = sqrt(u^2 + v_on_u^2)
    speed_u = safe_speed(u_in, v_on_u)
    # |u|_on_v[j+1/2, i] = sqrt(v^2 + u_on_v^2)
    speed_v = safe_speed(v_in, u_on_v)

    cd_on_u = on_face_interior(cd, grid, "U")
    cd_on_v = on_face_interior(cd, grid, "V")
    # Swap in 1 at dry faces so a zero dry-cell thickness cannot give 0/0.
    h_on_u = safe_denominator(on_face_interior(h_bot, grid, "U"), mu)
    h_on_v = safe_denominator(on_face_interior(h_bot, grid, "V"), mv)

    # du_drag[j, i+1/2] = -Cd * |u|_on_u * u / h_bot_on_u
    du_drag = interior(-cd_on_u * speed_u * u_in / h_on_u, u)
    # dv_drag[j+1/2, i] = -Cd * |u|_on_v * v / h_bot_on_v
    dv_drag = interior(-cd_on_v * speed_v * v_in / h_on_v, v)

    return mask_where(du_drag, mu), mask_where(dv_drag, mv)


def _inject_bottom(
    du_2d: Float[Array, "Ny Nx"],
    dv_2d: Float[Array, "Ny Nx"],
    u: Float[Array, "Nz Ny Nx"],
    v: Float[Array, "Nz Ny Nx"],
) -> tuple[Float[Array, "Nz Ny Nx"], Float[Array, "Nz Ny Nx"]]:
    """Embed 2-D bottom tendencies at level ``k = 1`` of zero 3-D arrays."""
    du = jnp.zeros(u.shape, dtype=jnp.result_type(u, du_2d)).at[K_BOT].set(du_2d)
    dv = jnp.zeros(v.shape, dtype=jnp.result_type(v, dv_2d)).at[K_BOT].set(dv_2d)
    return du, dv


def linear_drag_3d(
    u: Float[Array, "Nz Ny Nx"],
    v: Float[Array, "Nz Ny Nx"],
    r: float | Float[Array, "Ny Nx"],
    grid: CartesianCGrid3D,
    mask: Mask3D | None,
) -> tuple[Float[Array, "Nz Ny Nx"], Float[Array, "Nz Ny Nx"]]:
    """Linear drag on the bottom interior level of a 3-D C-grid, zero elsewhere.

    The bottom is the lowest interior level everywhere; a per-column
    sea-floor index (e.g. ``Mask3D.k_bottom``) is not used.
    """
    u_k, v_k = u[K_BOT], v[K_BOT]
    if mask is not None:
        # Zero dry velocities first so NaN-filled land cannot give NaN
        # gradients through -r * u.
        u_k = mask_where(u_k, mask.wet(at="U")[K_BOT])
        v_k = mask_where(v_k, mask.wet(at="V")[K_BOT])
    # The inner 2-D stencil is mask-free; the per-level masks are applied here.
    du_2d, dv_2d = linear_drag_2d(u_k, v_k, r, grid.horizontal_grid(), None)
    if mask is not None:
        du_2d = mask_where(du_2d, mask.wet(at="U")[K_BOT])
        dv_2d = mask_where(dv_2d, mask.wet(at="V")[K_BOT])
    return _inject_bottom(du_2d, dv_2d, u, v)


def quadratic_drag_3d(
    u: Float[Array, "Nz Ny Nx"],
    v: Float[Array, "Nz Ny Nx"],
    cd: float | Float[Array, "Ny Nx"],
    h_bot: float | Float[Array, "Ny Nx"],
    grid: CartesianCGrid3D,
    mask: Mask3D | None,
) -> tuple[Float[Array, "Nz Ny Nx"], Float[Array, "Nz Ny Nx"]]:
    """Quadratic drag on the bottom interior level of a 3-D C-grid, zero elsewhere."""
    mu = None if mask is None else mask.wet(at="U")[K_BOT]
    mv = None if mask is None else mask.wet(at="V")[K_BOT]
    du_2d, dv_2d = quadratic_drag_2d(
        u[K_BOT], v[K_BOT], cd, h_bot, grid.horizontal_grid(), mu, mv
    )
    return _inject_bottom(du_2d, dv_2d, u, v)


def rayleigh_2d(
    q: Float[Array, "Ny Nx"],
    r: float | Float[Array, "Ny Nx"],
    q_ref: float | Float[Array, "Ny Nx"] | None,
    grid: CartesianCGrid2D,
    mask: Mask2D | None,
) -> Float[Array, "Ny Nx"]:
    """Rayleigh relaxation ``-r (q - q_ref)`` of a T-point field, zero ghost ring."""
    del grid  # the stencil is pointwise; the grid fixes only the ghost ring
    if mask is not None:
        # Zero dry cells first: NaN-filled land would otherwise give NaN
        # gradients through -r * (q - q_ref) even where dq is masked.
        q = mask_where(q, mask.wet())
        if q_ref is not None and jnp.ndim(q_ref) == 2:
            q_ref = mask_where(jnp.asarray(q_ref), mask.wet())

    q_in = q[1:-1, 1:-1]
    r_in = interior_or_scalar(r)
    if q_ref is None:
        # dq = -r * q
        dq_in = -r_in * q_in
    else:
        # dq[j, i] = -r[j, i] * (q[j, i] - q_ref[j, i])
        dq_in = -r_in * (q_in - interior_or_scalar(q_ref))
    dq = interior(dq_in, q)

    if mask is None:
        return dq
    return mask_where(dq, mask.wet())


def _level_axis(x: Array) -> int | None:
    """vmap axis for a coefficient: per level or broadcast."""
    return 0 if x.ndim in (1, 3) else None


def rayleigh_3d(
    q: Float[Array, "Nz Ny Nx"],
    r: float | Float[Array, ...],
    q_ref: float | Float[Array, ...] | None,
    grid: CartesianCGrid3D,
    mask: Mask3D | None,
) -> Float[Array, "Nz Ny Nx"]:
    """Rayleigh relaxation at every interior level of a 3-D C-grid.

    ``r`` and ``q_ref`` may each be a scalar, a per-level profile ``[Nz]``,
    a horizontal field ``[Ny, Nx]`` (broadcast over depth), or a full
    ``[Nz, Ny, Nx]`` field. The z-ghost slices are zero.
    """
    if mask is not None:
        # Zero dry cells first: NaN-filled land would otherwise give NaN
        # gradients through -r * (q - q_ref) even where dq is masked.
        q = mask_where(q, mask.wet())
        if q_ref is not None and jnp.ndim(q_ref) == 3:
            q_ref = mask_where(jnp.asarray(q_ref), mask.wet())

    # The inner 2-D stencil is mask-free; the 3-D mask is applied here.
    horizontal = grid.horizontal_grid()
    r_arr = jnp.asarray(r)
    if q_ref is None:
        dq = eqx.filter_vmap(
            lambda q_k, r_k: rayleigh_2d(q_k, r_k, None, horizontal, None),
            in_axes=(0, _level_axis(r_arr)),
        )(q, r_arr)
    else:
        ref_arr = jnp.asarray(q_ref)
        dq = eqx.filter_vmap(
            lambda q_k, r_k, ref_k: rayleigh_2d(q_k, r_k, ref_k, horizontal, None),
            in_axes=(0, _level_axis(r_arr), _level_axis(ref_arr)),
        )(q, r_arr, ref_arr)

    # Zero the z-ghost slices to match the 3-D ghost-ring convention.
    dq = dq.at[0].set(0.0).at[-1].set(0.0)

    if mask is None:
        return dq
    return mask_where(dq, mask.wet())
