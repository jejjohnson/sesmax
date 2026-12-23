"""Claims about models on arrays of one fixed size, entry by entry.

noether cannot trace the models at a symbolic size (gridax plans its slices from
the length), so a claim is replayed on scalars, one per array entry. It then holds
for every value of those entries, at that size only.
"""

from __future__ import annotations

import inspect
import math
import operator
from collections.abc import Callable
from typing import Any
from unittest import mock

import equinox as eqx
import jax
import jax.numpy as jnp
import noether
import numpy as np
from noether import unroll


def _cumsum(x: Any, axis: int, reverse: bool) -> Any:
    """The running sum along one axis, from its end if ``reverse``."""
    if reverse:
        return np.flip(np.add.accumulate(np.flip(x, axis), axis), axis)
    return np.add.accumulate(x, axis)


_elementwise = unroll._elementwise


def _alone(cell: Any) -> Any:
    """An object array of one cell."""
    array = np.empty(1, dtype=object)
    array[0] = cell
    return array


def _known(value: Any, number: float) -> Any:
    """Whether a cell is a number that the trace knows, and this one."""
    return not isinstance(value, jax.core.Tracer) and np.asarray(value) == number


def _folded(prim: Any, args: list[Any], params: dict[str, Any]) -> Any:
    """``unroll._elementwise``, with what exact numbers need no computing for.

    A model asks at every point whether it is wet, which is known here, and gridax
    fills a corner ghost with ``q + (q - q) / 2``. So a choice already made, x - x,
    x + 0 and 1 x are taken out, which leaves statements a quarter as long.
    """
    args = np.broadcast_arrays(*args)
    out = np.empty(args[0].shape, dtype=object)
    for index in np.ndindex(out.shape):
        cells = [arg[index] for arg in args]
        first, last = cells[0], cells[-1]
        if prim is jax.lax.select_n_p and not isinstance(first, jax.core.Tracer):
            out[index] = cells[1 + int(np.asarray(first))]
        elif prim is jax.lax.sub_p and first is last:
            out[index] = unroll._cells(np.zeros((), first.dtype))[()]
        elif prim is jax.lax.add_p and _known(first, 0.0):
            out[index] = last
        elif prim is jax.lax.add_p and _known(last, 0.0):
            out[index] = first
        elif prim is jax.lax.mul_p and _known(first, 1.0):
            out[index] = last
        elif prim is jax.lax.mul_p and _known(last, 1.0):
            out[index] = first
        else:
            (out[index],) = _elementwise(prim, [_alone(cell) for cell in cells], params)
    return out


#: primitives that noether 0.3.1 cannot unroll, on object arrays of scalars
_MORE_PRIMITIVES = {
    "add_any": lambda x, y, **_: _elementwise(jax.lax.add_p, [x, y], {}),
    "cumsum": lambda x, axis, reverse: _cumsum(x, axis, reverse),
    "reduce_and": unroll._reduce(operator.and_),
    "reduce_or": unroll._reduce(operator.or_),
    "tile": lambda x, reps, **_: np.tile(x, reps),
}


def claim(
    *numbers: str,
    shapes: dict[str, tuple[int, ...]] | None = None,
    positive: tuple[str, ...] = (),
    never_positive: bool = False,
    false: bool = False,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Claim that the decorated function is 0 for every value of its arguments.

    noether collects what the decorator returns from the module's globals, so
    decorate at the top level.

    Args:
        *numbers: The arguments that are one number.
        shapes: The shape of each argument that is an array.
        positive: The arguments that are assumed positive, in every entry.
        never_positive: Claim that the function is ``<= 0`` instead.
        false: The claim does not hold, and its proof must fail.

    Returns:
        A decorator for a function of the arguments that returns a scalar.
    """
    every = {number: () for number in numbers} | (shapes or {})

    def register(residual: Callable[..., Any]) -> Callable[..., Any]:
        return _register(residual, every, positive, never_positive, false)

    return register


def _register(
    residual: Callable[..., Any],
    shapes: dict[str, tuple[int, ...]],
    positive: tuple[str, ...],
    never_positive: bool,
    false: bool,
) -> Callable[..., Any]:
    """Hand noether the scalar form of ``residual``, under its name."""
    name = residual.__name__
    entries = {
        argument: [f"{argument}{i}" for i in range(math.prod(shape))]
        if shape
        else [argument]
        for argument, shape in shapes.items()
    }
    names = [entry for group in entries.values() for entry in group]

    def on_scalars(*values: Any) -> Any:
        value = dict(zip(names, values, strict=True))
        arrays = {
            argument: jnp.stack([value[entry] for entry in entries[argument]]).reshape(
                shape
            )
            for argument, shape in shapes.items()
        }
        # what a guard rules out is an assumption of the claim
        with mock.patch.object(eqx, "error_if", lambda x, *_, **__: x):
            return residual(**arrays)

    def kernel(*args: Any, **kwargs: Any) -> Any:
        scalars = [*args, *(kwargs[entry] for entry in names[len(args) :])]
        # ``noether.unrolled``, without its second trace for the shape of the
        # result: that one keeps the arrays of a model as constants
        with (
            mock.patch.object(unroll, "_elementwise", _folded),
            mock.patch.dict(unroll._STRUCTURAL, _MORE_PRIMITIVES),
        ):
            closed = jax.make_jaxpr(on_scalars)(*scalars)
            cells = [unroll._cells(scalar) for scalar in scalars]
            (result,) = unroll._eval(closed.jaxpr, closed.consts, cells)
        return result[()]

    parameter = inspect.Parameter
    kernel.__name__ = name
    kernel.__signature__ = inspect.Signature(  # noether reads the names
        [parameter(entry, parameter.POSITIONAL_OR_KEYWORD) for entry in names]
    )

    def statement(scalar: Callable[..., Any], /, **scalars: Any) -> Any:
        compare = noether.le if never_positive else noether.eq
        return compare(scalar(**scalars), 0.0)

    def is_positive(entry: str) -> Callable[..., Any]:
        def hypothesis(**scalars: Any) -> Any:
            return noether.gt(scalars[entry], 0.0)

        hypothesis.__signature__ = inspect.Signature(
            [parameter(entry, parameter.POSITIONAL_OR_KEYWORD)]
        )
        return hypothesis

    key = "never_positive" if never_positive else "is_zero"
    # noether traces a claim in the precision it was declared in
    with jax.enable_x64(True):
        return noether.prove(
            kernel,
            noether.Custom(build=statement, name=key),
            shapes={entry: () for entry in names},
            assume=[is_positive(e) for argument in positive for e in entries[argument]],
            expect_fail=[f"{name}_{key}"] if false else [],
        )
