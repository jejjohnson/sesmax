"""Where the numbers of a state are, and in which units, for the files of a run."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

import numpy as np


_EMPTY: Mapping[str, Any] = MappingProxyType({})


@dataclasses.dataclass(frozen=True)
class Labelled:
    """The names of the dimensions of an array, and what it is.

    Attributes:
        dims: The name of each dimension, without the time.
        attrs: Its attributes: ``units``, ``long_name`` and the like.
        values: The array itself, for a coordinate; ``None`` for a field, whose
            values change.

    Examples:
        >>> from sesmax_core.component import Labelled
        >>> Labelled(("y", "x"), {"units": "m"}).dims
        ('y', 'x')
    """

    dims: tuple[str, ...]
    attrs: Mapping[str, Any] = _EMPTY
    values: np.ndarray | None = None


@dataclasses.dataclass(frozen=True)
class Layout:
    """The dimensions, the coordinates and the units of the state of a model.

    A component gives one with a run (``BuiltRun.layout``), and
    ``sesmax_core.io.apply_layout`` writes it on a dataset.

    Attributes:
        fields: ``name -> Labelled``, for each field of the state.
        coords: ``name -> Labelled`` with its values, on every point of the arrays,
            ghosts included.
        ghosts: ``dimension -> (before, after)``, how many points at its two ends are
            ghosts, which only the model reads. A dimension with none is left out.
        time_units: The units of time.

    Examples:
        Three cells between two ghosts:

        >>> import numpy as np
        >>> from sesmax_core.component import Labelled, Layout
        >>> layout = Layout(
        ...     fields={"h": Labelled(("x",), {"units": "m"})},
        ...     coords={"x": Labelled(("x",), {"units": "m"}, np.arange(5) - 0.5)},
        ...     ghosts={"x": (1, 1)},
        ... )
        >>> layout.fields["h"].attrs["units"], layout.time_units
        ('m', 's')
    """

    fields: Mapping[str, Labelled]
    coords: Mapping[str, Labelled] = _EMPTY
    ghosts: Mapping[str, tuple[int, int]] = _EMPTY
    time_units: str = "s"
