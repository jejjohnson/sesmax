"""Run a model beside its stored reference arrays.

`make_reference.py` writes the arrays with `compute_reference`, and the tests hold
the models to them with `assert_matches_reference`, on arrays and on located fields.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import diffrax as dfx
import equinox as eqx
import jax
import jax.numpy as jnp
from gridax import CField, Mask2D
from reference import (
    CASES,
    CHUNK,
    N_STEPS,
    RTOL,
    SIZE,
    assert_matches_reference,
    float64,
    island,
    load,
)

from sesmax_core import Model, State
from sesmax_core.fields import values


__all__ = [
    "CASES",
    "SIZE",
    "assert_reproduces_reference",
    "compute_chunk",
    "compute_reference",
    "float64",
    "initial_state",
    "island_mask",
    "load",
]


def island_mask() -> Mask2D:
    """The mask of the cases named ``island``, which does have land."""
    mask = Mask2D.from_mask(island())
    wet = int(mask.wet(at="T").sum())
    assert wet == int(island().sum()) < SIZE["nx"] * SIZE["ny"]
    return mask


def initial_state(
    state_class: type[State],
    family: str,
    case: str,
    points: dict[str, str],
    dims: tuple[str, ...] | None,
    *,
    kind: str = "init",
) -> State:
    """The state the reference starts from.

    Args:
        state_class: The class of the state.
        family: A family of `CASES`.
        case: One of its cases.
        points: The point of each field.
        dims: The dims of located fields, or ``None`` for arrays.
        kind: ``"init"``, or ``"given"`` for the state before its boundary
            conditions.

    Returns:
        The state, of arrays or of `gridax.CField`s.
    """
    fields = {}
    for name, at in points.items():
        array = jnp.asarray(load(family)[case][kind][name])
        fields[name] = array if dims is None else CField(array, dims, loc=at)
    return state_class(**fields)


@eqx.filter_jit
def compute_reference(
    model: Model, given: State, state: State, dt: float
) -> dict[str, Any]:
    """What the reference holds: the filled state, the tendency, the end, diagnostics.

    Args:
        model: The model of a case.
        given: The state before its boundary conditions.
        state: The state after them.
        dt: The step of the Heun scheme.

    Returns:
        ``kind -> state or diagnostics``, with the kinds ``init``, ``tendency``,
        ``end`` and ``diagnostics``.
    """
    # The steps of `integrate`, without the ghost fill it gives the saved states.
    solution = dfx.diffeqsolve(
        model.build_terms(),
        dfx.Heun(),
        t0=0.0,
        t1=N_STEPS * dt,
        dt0=dt,
        y0=model.apply_boundary_conditions(state),
    )
    return {
        "init": model.apply_boundary_conditions(given),
        "tendency": model.vector_field(0.0, state),
        "end": jax.tree.map(lambda x: x[-1], solution.ys),
        "diagnostics": model.diagnose(state),
    }


@eqx.filter_jit
def compute_chunk(model: Model, state: State, dt: float) -> State:
    """The end of a run config's first chunk, with the default Tsit5 stepper.

    The steps of `integrate`, without the ghost fill it gives the saved states.
    """
    solution = dfx.diffeqsolve(
        model.build_terms(), dfx.Tsit5(), 0.0, CHUNK * dt, dt, state
    )
    return jax.tree.map(lambda x: x[-1], solution.ys)


def assert_reproduces_reference(
    model: Model,
    given: State,
    state: State,
    family: str,
    case: str,
    *,
    rtol: float = RTOL,
) -> None:
    """The boundary conditions, the tendency, the end state, the diagnostics agree.

    Args:
        model: The model of the case.
        given: The state of `initial_state` before its boundary conditions.
        state: The state of `initial_state`.
        family: A family of `CASES`.
        case: One of its cases.
        rtol: The relative difference allowed over the interior.
    """
    expected = load(family)[case]
    got = compute_reference(model, given, state, CASES[family][1])
    for field in dataclasses.fields(state):
        located = isinstance(getattr(state, field.name), CField)
        assert isinstance(getattr(got["tendency"], field.name), CField) == located
    for kind, tree in got.items():
        for field in dataclasses.fields(tree):
            assert_matches_reference(
                values(getattr(tree, field.name)),
                expected[kind][field.name],
                f"{family}/{case}/{kind}/{field.name}",
                rtol=rtol,
            )
