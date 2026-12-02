"""A network as a term: the tendency of some fields from others (sesmax#144)."""

from __future__ import annotations

from collections.abc import Callable

import equinox as eqx
import gridax
import jax
import jax.numpy as jnp
from gridax import Mask2D, Mask3D
from gridax.stencils import interior
from jaxtyping import Array, PyTree

from sesmax_core.fields import placed, tendency_of, values
from sesmax_param._src._cgrid import mask_where
from sesmax_param._src.parameterizations._base import Parameterization


def _names(value: str | tuple[str, ...] | list[str]) -> tuple[str, ...]:
    return (value,) if isinstance(value, str) else tuple(value)


def _points(points: tuple[str, ...], fields: tuple[str, ...]) -> tuple[str, ...]:
    """One point per field: a single point is the point of every field."""
    return points * len(fields) if len(points) == 1 else points


def _zero_walls(y: Array, at: str) -> Array:
    """Zero the faces of a closed box that sit on its walls.

    With the ghost ring zero, the west, south and bottom wall faces are
    already zero (index 0); the east, north and top ones are the last
    interior index, ``-2``, of the axis the point is staggered along.
    """
    if at in ("U", "X"):
        # u[..., j, Nx-2] = 0   (east wall)
        y = y.at[..., -2].set(0.0)
    if at in ("V", "X"):
        # v[..., Ny-2, i] = 0   (north wall)
        y = y.at[..., -2, :].set(0.0)
    if at == "W":
        # w[Nz-2, j, i] = 0   (top wall)
        y = y.at[..., -2, :, :].set(0.0)
    return y


class NeuralTendency(Parameterization):
    """A network's tendency ``g(x; θ)`` of the named fields of the state.

    The fields in ``inputs`` are stacked into channels,
    ``x`` of shape ``(C_in, *grid)``, the network maps them to ``y`` of
    shape ``(C_out, *grid)``, and channel ``c`` of ``y`` is the tendency of
    ``outputs[c]``; every other field has a zero tendency. A network that
    sees the whole field (a convolution, a neural operator) is called once
    on the stack. With ``pointwise=True`` it is called on each point,
    ``(C_in,) → (C_out,)``, as an ``eqx.nn.MLP`` with ``in_size=C_in`` and
    ``out_size=C_out`` is, so it is local and the same everywhere.

    The network is any callable (no networks library is a dependency); an
    Equinox module, from ``eqx.nn`` or geonnax, keeps its weights as leaves
    of the term, so ``eqx.filter_grad`` reaches them through a model run,
    and a prior goes on a weight with ``with_prior`` as on a coefficient.
    The fields are stacked as they are, at their own points of a C-grid
    and with their ghost rings. ``input_locations`` and ``locations`` name
    those points (``"T"``, ``"U"``, ``"V"``, ``"X"``, or ``"W"`` in 3-D),
    one per field or one for all. On a grid the tendency's ghost ring is
    zero, as for the other terms, and a field at U, V, X or W is also zero
    on the faces that sit on the walls of the box, so the closure pushes
    no flow through a wall. A mask zeroes each input at its dry points
    before the network sees it (so NaN-filled land reaches neither the
    tendency nor its gradient) and each output at its dry points.

    A pointwise network pairs the values of its channels at one index, and
    on a C-grid the points U, V and T of one index are half a cell apart, so
    with ``pointwise=True`` every input and output must be at one point;
    ``mixed_points=True`` accepts the pairing anyway. To pair ``u`` and
    ``v`` at one point, interpolate them into the state first (as
    `QuadraticDrag` does inside), or use a network that sees the whole
    field.

    For a drag whose rate is learned point by point, use `LinearDrag` with a
    field of coefficients; this term is for a law whose form is learned.

    Attributes:
        network: The map ``(C_in, *grid) → (C_out, *grid)``, or
            ``(C_in,) → (C_out,)`` with ``pointwise=True``.
        inputs: The names of the fields it reads, one channel each.
        outputs: The names of the fields whose tendency it gives, one
            channel each.
        pointwise: Whether the network is applied to each point.
        locations: The point of each output field, or one point for all;
            ``"T"`` by default.
        input_locations: The point of each input field, or one point for
            all; ``"T"`` by default.
        mixed_points: With ``pointwise=True``, whether fields at different
            points may be paired; ``False`` refuses it.
        grid: A gridax grid whose ghost ring (and, at U, V, X and W, whose
            wall faces) the tendency leaves at zero, or ``None``.
        mask: The wet points of ``grid``, or ``None``.

    Examples:
        >>> import equinox as eqx
        >>> import jax
        >>> import jax.numpy as jnp
        >>> from sesmax_param.parameterizations import NeuralTendency
        >>> class Flow(eqx.Module):
        ...     u: jnp.ndarray
        ...     v: jnp.ndarray
        >>> net = eqx.nn.MLP(2, 1, width_size=8, depth=1, key=jax.random.key(0))
        >>> term = NeuralTendency(
        ...     net, inputs=("u", "v"), outputs="u", pointwise=True
        ... )
        >>> out = term(0.0, Flow(u=jnp.ones((3, 4)), v=jnp.zeros((3, 4))))
        >>> out.u.shape, out.v.tolist()[0]
        ((3, 4), [0.0, 0.0, 0.0, 0.0])
    """

    network: Callable[..., Array]
    inputs: tuple[str, ...] = eqx.field(static=True, converter=_names)
    outputs: tuple[str, ...] = eqx.field(static=True, converter=_names)
    pointwise: bool = eqx.field(static=True, default=False)
    locations: tuple[str, ...] = eqx.field(
        static=True, default=("T",), converter=_names
    )
    input_locations: tuple[str, ...] = eqx.field(
        static=True, default=("T",), converter=_names
    )
    mixed_points: bool = eqx.field(static=True, default=False)
    grid: object | None = None
    mask: Mask2D | Mask3D | None = None

    def __check_init__(self) -> None:
        if not self.inputs or not self.outputs:
            raise ValueError(
                "NeuralTendency needs at least one input and one output field; "
                f"got inputs={self.inputs!r} and outputs={self.outputs!r}."
            )
        for name, points, fields in (
            ("locations", self.locations, self.outputs),
            ("input_locations", self.input_locations, self.inputs),
        ):
            if len(points) not in (1, len(fields)):
                raise ValueError(
                    f"NeuralTendency's {name} needs one point, or one per field "
                    f"of {fields!r}; got {points!r}."
                )
        at = set(self.locations) | set(self.input_locations)
        if self.pointwise and len(at) > 1 and not self.mixed_points:
            raise ValueError(
                "A pointwise NeuralTendency pairs the values of every channel at "
                f"one index, but its fields are at the points {sorted(at)!r}, half "
                "a cell apart; put them at one point (interpolate them into the "
                "state first), use a network that sees the whole field, or pass "
                "mixed_points=True to pair them anyway."
            )

    def __call__(self, t: float, state: PyTree, args: PyTree | None = None) -> PyTree:
        """The network's tendency, zero in the fields it does not name."""
        fields = [jnp.asarray(values(getattr(state, f))) for f in self.inputs]
        if self.mask is not None:
            # x_c = 0 at the dry points of its location   (*grid)
            at_in = _points(self.input_locations, self.inputs)
            fields = [
                mask_where(f, self.mask.wet(at=a))
                for f, a in zip(fields, at_in, strict=True)
            ]
        # x = [x_1, …, x_C_in]   (C_in, *grid)
        x = jnp.stack(fields)
        if self.pointwise:
            # y[:, p] = g(x[:, p]) at each point p   (C_out, *grid)
            flat = x.reshape(x.shape[0], -1)
            y = jax.vmap(self.network, in_axes=1, out_axes=1)(flat)
            y = y.reshape(y.shape[0], *x.shape[1:])
        else:
            # y = g(x)   (C_out, *grid)
            y = self.network(x)
        expected = (len(self.outputs), *x.shape[1:])
        if y.shape != expected:
            raise ValueError(
                f"NeuralTendency's network returned shape {y.shape}; it must be "
                f"{expected}, one channel per output field {self.outputs!r} on "
                "the grid of the inputs."
            )
        at_out = _points(self.locations, self.outputs)
        if self.grid is not None:
            # zero ghost ring   (C_out, *grid)
            y = interior(gridax.interior(y, self.grid), y)
            # zero wall faces   (*grid) each
            y = [_zero_walls(yc, a) for yc, a in zip(y, at_out, strict=True)]
        if self.mask is not None:
            # y_c = 0 at the dry points of its location   (*grid) each
            y = [
                mask_where(yc, self.mask.wet(at=a))
                for yc, a in zip(y, at_out, strict=True)
            ]
        # a CField output keeps its point and dims, so the tendency has the
        # structure of the state
        out = {
            name: placed(yc, getattr(state, name), a)
            for name, yc, a in zip(self.outputs, y, at_out, strict=True)
        }
        return tendency_of(state, out)
