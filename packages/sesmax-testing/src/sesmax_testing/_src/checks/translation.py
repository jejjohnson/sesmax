"""The translation check: a shifted state has the shifted tendency."""

from __future__ import annotations

import dataclasses
from typing import Any

import jax
import jax.numpy as jnp
from pipekit_array.testing import equivariance_error

from sesmax_testing._src.checks.case import (
    Case,
    Report,
    float64,
    interior_slices,
    is_spatial,
    prepared,
)


__all__ = ["translation"]


def translation(case: Case, *, shift: int = 5, rtol: float = 1e-13) -> Report:
    """The relative error of f(S x) = S f(x), with S a roll along the periodic axes.

    S shifts the interior of every field by ``shift`` cells along each periodic
    axis, and the tendency fills the ghosts first, so a wrong ghost cell breaks
    the equality: the edge of the box moves relative to the state. The tendency
    is compared on the interior, as

        max |f(S x) - S f(x)| / max |f(x)|

    (``pipekit_array.testing.equivariance_error``). It needs no known solution,
    and runs in float64.

    Args:
        case: A case with at least one periodic axis and no mask (S would have to
            move the land too).
        shift: The number of cells to shift by, along every periodic axis.
        rtol: The largest relative error that passes.

    Returns:
        The report, checked as ``"translation"``.

    Raises:
        ValueError: If the case has no periodic axis, or has a mask.
    """
    if not case.periodic:
        raise ValueError(f"case {case.name!r} has no periodic axis to shift along")
    if case.mask is not None:
        raise ValueError(f"case {case.name!r} has a mask, which a shift would move")
    n_axes = len(case.axes)
    axes = tuple(case.axes.index(axis) - n_axes for axis in case.periodic)

    def interior(tree: Any) -> Any:
        return jax.tree.map(
            lambda leaf: (
                leaf[interior_slices(leaf, case)] if is_spatial(leaf, case) else leaf
            ),
            tree,
        )

    def roll(tree: Any) -> Any:
        return jax.tree.map(
            lambda leaf: (
                jnp.roll(leaf, shift, axes) if is_spatial(leaf, case) else leaf
            ),
            tree,
        )

    def roll_interior(tree: Any) -> Any:
        def one(leaf: Any) -> Any:
            if not is_spatial(leaf, case):
                return leaf
            inner = interior_slices(leaf, case)
            return leaf.at[inner].set(jnp.roll(leaf[inner], shift, axes))

        return jax.tree.map(one, tree)

    with float64():
        model, state = prepared(case)

        def tendency(x: Any) -> Any:
            return interior(model.vector_field(0.0, model.apply_boundary_conditions(x)))

        # Each field against its own largest tendency, so a small field (a
        # velocity beside a thickness) gets no allowance from a larger one.
        fields = {
            name: equivariance_error(
                lambda x, name=name: getattr(tendency(x), name),
                roll_interior,
                state,
                transform_out=roll,
            )
            for name in _field_names(state)
        }
    worst = max(fields, key=lambda name: fields[name])
    return Report(
        check="translation",
        case=case.name,
        value=fields[worst],
        tolerance=rtol,
        detail={"shift": float(shift), **{f"error_{k}": v for k, v in fields.items()}},
    )


def _field_names(state: Any) -> list[str]:
    """The names of a state's fields, in their order."""
    return [field.name for field in dataclasses.fields(state)]
