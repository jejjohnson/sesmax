"""Public surface for a component of the Earth system that can be run.

:class:`Component` is what a package of models registers under the entry-point
group ``sesmax.components``, and :class:`BuiltRun` what one of its builders
returns: a model and the state it starts from. :class:`Observable` is a field
a model can show, which a component names by ``Component.observables``.
:class:`Layout` says where the state is and in which units, for the files of a run.
:func:`on_grid` gives a builder the ``discretization`` of a run spec. They
sit in the core, so a component registers without importing
``sesmax_experiment``, which runs it.

Not re-exported from the top-level ``sesmax_core``.
"""

from __future__ import annotations

from sesmax_core._src.component import (
    AssertionFailedError,
    Builder,
    BuiltRun,
    Check,
    Component,
    on_grid,
)
from sesmax_core._src.layout import Labelled, Layout
from sesmax_core._src.observable import Observable


__all__ = [
    "AssertionFailedError",
    "Builder",
    "BuiltRun",
    "Check",
    "Component",
    "Labelled",
    "Layout",
    "Observable",
    "on_grid",
]
