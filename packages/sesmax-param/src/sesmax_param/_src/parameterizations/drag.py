"""Linear and quadratic drag as terms."""

from __future__ import annotations

import equinox as eqx
import jax.numpy as jnp
from gridax import CartesianCGrid2D, CartesianCGrid3D, Mask2D, Mask3D
from jaxtyping import Array, Float, PyTree

from sesmax_core import as_parameter
from sesmax_core.fields import tendency_of, values
from sesmax_param._src._cgrid import safe_speed
from sesmax_param._src.parameterizations._base import Parameterization
from sesmax_param._src.parameterizations._stencils import (
    K_BOT,
    linear_drag_2d,
    linear_drag_3d,
    quadratic_drag_2d,
    quadratic_drag_3d,
)


def _thickness(value: str | object) -> object:
    """A field name stays a name; a number becomes a leaf, like a coefficient."""
    return value if isinstance(value, str) else as_parameter(value)


def _pointwise_drag(r: Array, x: Array) -> Array:
    """``-r x``, and an exact zero wherever ``r`` is zero, even over NaN.

    A profile of rates that drags one layer is zero in the others, and a
    NaN there (land) would otherwise give a NaN tendency. Only a field that
    is not finite where ``r`` is zero is replaced, by zero, so the gradient
    in ``r`` is ``-x`` at ``r = 0`` (a learned rate that starts at zero
    moves), and a blow-up where the drag acts still shows as NaN.
    """
    # x = 0 where r = 0 and x is NaN or ±inf, else x
    x = jnp.where((r == 0) & ~jnp.isfinite(x), 0.0, x)
    # dx/dt = -r x
    return -r * x


def _check_pair(name: str, fields: tuple[str, ...], grid: object) -> None:
    if grid is not None and len(fields) != 2:
        raise ValueError(
            f"{name} on a C-grid needs two fields, the velocity at U and at V; "
            f"got {fields!r}."
        )


class LinearDrag(Parameterization):
    """Linear drag ``du/dt = -r u`` on each named field.

    Without a grid the drag is pointwise, ``-r x`` for every field in
    ``fields``, and ``r`` broadcasts against each field (a field of
    coefficients, or a profile that drags one layer). On a C-grid the two
    fields are the velocity at U and at V: ``r``, a number or a field at T,
    is averaged onto each face, the tendency has a zero ghost ring, and a
    mask zeroes dry faces. On a 3-D grid only the bottom interior level is
    dragged.

    It replaces ``LinearDrag2D``, ``LinearDrag3D``, ``linear_drag``
    and ``linear_drag_tendency`` of sesmax-core, with the same numbers.

    Attributes:
        coefficient: The rate ``r`` [1/s], a leaf (a number is stored as
            an array); store it with ``Reparametrised("softplus").parameter``
            (``gauss_flows_maps.reparam``) to keep it positive.
            Where ``r`` is zero the pointwise tendency is an exact zero,
            so a profile that drags one layer leaves NaN (land) in the
            other layers out.
        fields: The names of the fields it acts on.
        grid: A 2-D or 3-D C-grid, or ``None`` for a pointwise drag.
        mask: The wet points of ``grid``, or ``None``.

    Examples:
        >>> import equinox as eqx
        >>> import jax.numpy as jnp
        >>> from sesmax_param.parameterizations import LinearDrag
        >>> class Flow(eqx.Module):
        ...     u: jnp.ndarray
        ...     v: jnp.ndarray
        >>> drag = LinearDrag(coefficient=0.5)
        >>> drag(0.0, Flow(u=jnp.ones(2), v=-jnp.ones(2))).v.tolist()
        [0.5, 0.5]
    """

    coefficient: Float[Array, "*field"] = eqx.field(converter=as_parameter)
    fields: tuple[str, ...] = eqx.field(static=True, default=("u", "v"))
    grid: CartesianCGrid2D | CartesianCGrid3D | None = None
    mask: Mask2D | Mask3D | None = None

    def __check_init__(self) -> None:
        _check_pair("LinearDrag", self.fields, self.grid)

    def __call__(self, t: float, state: PyTree, args: PyTree | None = None) -> PyTree:
        """The drag tendency, zero in the fields it does not name."""
        r = self.coefficient
        if self.grid is None:
            return tendency_of(
                state,
                {f: _pointwise_drag(r, values(getattr(state, f))) for f in self.fields},
            )
        u, v = (values(getattr(state, f)) for f in self.fields)
        if isinstance(self.grid, CartesianCGrid3D):
            du, dv = linear_drag_3d(u, v, r, self.grid, self.mask)
        else:
            du, dv = linear_drag_2d(u, v, r, self.grid, self.mask)
        return tendency_of(state, dict(zip(self.fields, (du, dv), strict=True)))


class QuadraticDrag(Parameterization):
    """Quadratic drag ``du/dt = -C_d ‖u‖ u / h`` on the velocity.

    ``‖u‖`` is computed with a guard (``safe_speed``), so the gradient is
    finite at rest. Without a grid the two fields are collocated and the
    speed is pointwise. On a C-grid the speed at a U face uses the 4-point
    average of ``v`` there (and the other way round), ``C_d`` and ``h`` given
    as fields at T are averaged onto the faces, the tendency has a zero
    ghost ring, and a mask zeroes dry faces and guards a zero dry thickness.
    On a 3-D grid only the bottom interior level is dragged, and a 3-D
    thickness field is read at that level.

    It replaces ``QuadraticDrag2D``, ``QuadraticDrag3D`` and
    ``quadratic_drag_tendency`` of sesmax-core, with the same numbers.

    Attributes:
        coefficient: The dimensionless drag coefficient ``C_d``, a leaf (a
            number is stored as an array).
        fields: The velocity components, at U and at V on a C-grid.
        thickness: The name of the state field that holds the layer
            thickness ``h`` [m], or a constant thickness, stored as a leaf.
        grid: A 2-D or 3-D C-grid, or ``None`` for collocated fields.
        mask: The wet points of ``grid``, or ``None``.

    Examples:
        >>> import equinox as eqx
        >>> import jax.numpy as jnp
        >>> from sesmax_param.parameterizations import QuadraticDrag
        >>> class Flow(eqx.Module):
        ...     u: jnp.ndarray
        ...     v: jnp.ndarray
        >>> drag = QuadraticDrag(coefficient=1.0, thickness=5.0)
        >>> drag(0.0, Flow(u=jnp.array([3.0]), v=jnp.array([4.0]))).u.tolist()
        [-3.0]
    """

    coefficient: Float[Array, "*field"] = eqx.field(converter=as_parameter)
    fields: tuple[str, str] = eqx.field(static=True, default=("u", "v"))
    thickness: str | Float[Array, "*field"] = eqx.field(
        default="h", converter=_thickness
    )
    grid: CartesianCGrid2D | CartesianCGrid3D | None = None
    mask: Mask2D | Mask3D | None = None

    def __check_init__(self) -> None:
        if len(self.fields) != 2:
            raise ValueError(
                f"QuadraticDrag needs two velocity fields; got {self.fields!r}."
            )

    def __call__(self, t: float, state: PyTree, args: PyTree | None = None) -> PyTree:
        """The drag tendency, zero in the fields it does not name."""
        cd = self.coefficient
        h = (
            values(getattr(state, self.thickness))
            if isinstance(self.thickness, str)
            else self.thickness
        )
        u, v = (values(getattr(state, f)) for f in self.fields)
        if self.grid is None:
            speed = safe_speed(u, v)
            # du/dt = -C_d |u| u / h
            du, dv = -cd * speed * u / h, -cd * speed * v / h
        elif isinstance(self.grid, CartesianCGrid3D):
            if jnp.ndim(h) == 3:
                h = h[K_BOT]
            du, dv = quadratic_drag_3d(u, v, cd, h, self.grid, self.mask)
        else:
            mu = None if self.mask is None else self.mask.wet(at="U")
            mv = None if self.mask is None else self.mask.wet(at="V")
            du, dv = quadratic_drag_2d(u, v, cd, h, self.grid, mu, mv)
        return tendency_of(state, dict(zip(self.fields, (du, dv), strict=True)))
