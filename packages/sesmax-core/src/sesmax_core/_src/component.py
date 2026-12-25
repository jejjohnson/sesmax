"""How a component of the Earth system offers its models to a run."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Iterable, Mapping
from types import MappingProxyType
from typing import Any, Literal

from sesmax_core._src.layout import Layout
from sesmax_core._src.model import Model
from sesmax_core._src.observable import Observable
from sesmax_core._src.types import State


class AssertionFailedError(RuntimeError):
    """A run fails a check its spec asks for."""


@dataclasses.dataclass(frozen=True)
class BuiltRun:
    """A model and the state it starts from.

    Args:
        model: The model.
        state0: Its initial state.
        coordinates: Whether time and state are in SI units or in the units of
            the model's scales.
        layout: The dimensions, the coordinates and the units of the state, for the
            files of the run, or ``None`` for dimensions named by rank alone.
    """

    model: Model
    state0: State
    coordinates: Literal["si", "nondimensional"] = "si"
    layout: Layout | None = None


#: Builds a run from the ``scenario`` and ``model`` mappings of a run spec, and its
#: ``discretization`` if it has one, which :func:`on_grid` puts where they read it.
Builder = Callable[[Mapping[str, Any]], BuiltRun]
#: Called before a run with the run spec, the model and the parameters the spec
#: gives the check; raises :class:`AssertionFailedError` if the run fails it.
Check = Callable[..., None]

_EMPTY: Mapping[str, Any] = MappingProxyType({})


@dataclasses.dataclass(frozen=True)
class Component:
    """What a component registers: its models, and what it knows about them.

    A component holds one at module level and names it under the entry-point
    group ``sesmax.components``, so the run loop finds it and imports no
    component by name.

    Args:
        name: The component, e.g. ``"ocean"``.
        models: ``name -> builder``, the names a run spec may ask for.
        scenarios: ``name -> models it goes with``, the scenarios a run spec may ask
            for, where a component has named ones.
        checks: ``name -> check``, beyond the run loop's own.
        evaluate: Scalar metrics of a model and a state, or ``None``.
        field_units: ``model name -> field -> unit``, for logs and files.
        describe_numerics: What a manifest records of a model's numerics (its
            stepper, viscosity, scheme, …), or ``None``.
        priors: The priors of a model's state and of its own parameters, by
            path (``"state"``, ``"params.H"``), for a model and a background
            state, or ``None``. It returns an empty mapping for a model that is
            not the component's. An experiment merges them with the priors of
            the terms and holds none of its own.
        observables: The fields a model can show, by name (``"ssh"``, ``"u"``),
            each an :class:`Observable`, or ``None``. It returns an empty
            mapping for a model that is not the component's. Observations
            name an observable to be compared with the model.
        regrid: A state of a first model on the grid of a second, for
            ``(source, state, target)``, or ``None``. A run started from the state
            of a run on another grid calls it. It raises ``ValueError`` for two
            models between which it cannot move a state.
    """

    name: str
    models: Mapping[str, Builder]
    scenarios: Mapping[str, tuple[str, ...]] = _EMPTY
    checks: Mapping[str, Check] = _EMPTY
    evaluate: Callable[[Model, State], dict[str, float]] | None = None
    field_units: Mapping[str, Mapping[str, str]] = _EMPTY
    describe_numerics: Callable[[Model], dict[str, Any]] | None = None
    priors: Callable[[Model, State], Mapping[str, Any]] | None = None
    observables: Callable[[Model], Mapping[str, Observable]] | None = None
    regrid: Callable[[Model, State, Model], State] | None = None


#: ``option of a grid -> (block, key of the block, key)``, where a spec without a
#: ``discretization`` block has it and where a builder reads it.
_PLACES = {
    "nx": ("scenario", "grid", "nx"),
    "ny": ("scenario", "grid", "ny"),
    "scheme": ("model", "params", "method"),
}


def on_grid(
    spec: Mapping[str, Any], options: Iterable[str] = ("nx", "ny")
) -> dict[str, Any]:
    """The ``scenario`` and ``model`` of a run spec, with the grid it is run on.

    A run spec says how the domain is cut up in its ``discretization`` block, apart
    from what is simulated and the equations. A builder of a model on a grid reads
    ``nx`` and ``ny`` in ``scenario.grid`` and the scheme in ``model.params.method``,
    where a spec without the block still gives them.

    Args:
        spec: The ``scenario`` and ``model`` mappings of a run spec, and its
            ``discretization`` if it has one: ``kind``, which is ``"grid"`` unless
            given, and any of ``options``. It is not changed.
        options: What the model reads of a grid, of ``"nx"``, ``"ny"`` and
            ``"scheme"``.

    Returns:
        The two mappings, with every option of the block in its place.

    Raises:
        ValueError: If the block is of another kind, has a key that the model does
            not read, or gives what the scenario or the model gives as well.

    Examples:
        >>> from sesmax_core.component import on_grid
        >>> spec = {
        ...     "scenario": {"name": "ring"},
        ...     "model": {"name": "lorenz96"},
        ...     "discretization": {"kind": "grid", "nx": 12},
        ... }
        >>> on_grid(spec, ["nx"])["scenario"]
        {'name': 'ring', 'grid': {'nx': 12}}
    """
    blocks = {key: dict(spec[key]) for key in ("scenario", "model")}
    given = dict(spec.get("discretization") or {})
    if (kind := given.pop("kind", "grid")) != "grid":
        raise ValueError(f"discretization.kind={kind!r} is not a grid")
    supported = sorted(options)
    if unknown := sorted(set(given) - set(supported)):
        raise ValueError(
            f"discretization: the model {blocks['model']['name']!r} reads no "
            f"{unknown} of a grid; supported: {supported}"
        )
    for option, value in given.items():
        block, part, key = _PLACES[option]
        inner = dict(blocks[block].get(part) or {})
        if key in inner:
            raise ValueError(
                f"discretization.{option} and {block}.{part}.{key} are the same "
                "setting; give it in discretization only"
            )
        blocks[block][part] = {**inner, key: value}
    return blocks
