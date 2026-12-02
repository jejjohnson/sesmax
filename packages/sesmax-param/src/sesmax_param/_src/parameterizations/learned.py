"""A network as a term: the tendency of some fields from others (sesmax#144)."""

from __future__ import annotations

from collections.abc import Callable

import equinox as eqx
import gridax
import jax
import jax.numpy as jnp
from gridax.stencils import interior
from jaxtyping import Array, PyTree

from sesmax_param._src.parameterizations._base import Parameterization, tendency_of


def _names(value: str | tuple[str, ...] | list[str]) -> tuple[str, ...]:
    return (value,) if isinstance(value, str) else tuple(value)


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
    The fields are stacked as they are, at their own points of a C-grid and
    with their ghost rings; fill land before, since a NaN reaches every
    output a convolution sees it from. On a grid the tendency's ghost ring is
    zero, as for the other terms.

    For a drag whose rate is learned point by point, use `LinearDrag` with a
    field of coefficients; this term is for a law whose form is learned.

    Attributes:
        network: The map ``(C_in, *grid) → (C_out, *grid)``, or
            ``(C_in,) → (C_out,)`` with ``pointwise=True``.
        inputs: The names of the fields it reads, one channel each.
        outputs: The names of the fields whose tendency it gives, one
            channel each.
        pointwise: Whether the network is applied to each point.
        grid: A gridax grid whose ghost ring the tendency leaves at zero, or
            ``None``.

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
    grid: object | None = None

    def __check_init__(self) -> None:
        if not self.inputs or not self.outputs:
            raise ValueError(
                "NeuralTendency needs at least one input and one output field; "
                f"got inputs={self.inputs!r} and outputs={self.outputs!r}."
            )

    def __call__(self, t: float, state: PyTree, args: PyTree | None = None) -> PyTree:
        """The network's tendency, zero in the fields it does not name."""
        # x = [x_1, …, x_C_in]   (C_in, *grid)
        x = jnp.stack([jnp.asarray(getattr(state, f)) for f in self.inputs])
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
        if self.grid is not None:
            # zero ghost ring   (C_out, *grid)
            y = interior(gridax.interior(y, self.grid), y)
        return tendency_of(state, dict(zip(self.outputs, y, strict=True)))
