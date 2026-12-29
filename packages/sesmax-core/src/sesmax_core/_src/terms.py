"""The term algebra of systemax, with the rule by which two located fields add.

`Term` and its algebra are systemax's (``systemax.core``), so a system without a
grid and a model of the ocean are built from the same objects. What sesmax adds
is `gridax.CField`: a tendency that knows its point on the grid adds only to one
on the same point.
"""

from __future__ import annotations

import operator
from typing import Any

from gridax import CField
from systemax.core import (
    Compose,
    Scaled,
    Sum,
    Term,
    TermFn,
    add_fields,
    build_diffrax_terms,
    explicit,
    implicit,
    partition,
)

from sesmax_core._src.fields import each


__all__ = [
    "Compose",
    "Scaled",
    "Sum",
    "Term",
    "TermFn",
    "build_diffrax_terms",
    "explicit",
    "implicit",
    "partition",
]


@add_fields.register(CField)
def _(left: Any, right: Any) -> Any:
    return each(operator.add, left, right)
