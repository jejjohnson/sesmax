"""Maps of a field from the tracks of altimeters, without a gradient.

:func:`optimal_interpolation` maps scattered points in moving windows under any
covariance, and :func:`blend_windows` joins windows that overlap into one series.
:func:`back_and_forth` runs a model over a window both ways while the
:func:`gridded_pulls` of the tracks draw it to them.
"""

from __future__ import annotations

from sesmax_experiment._src.mapping import (
    GriddedPulls,
    Nudgeable,
    back_and_forth,
    blend_windows,
    gridded_pulls,
    optimal_interpolation,
)


__all__ = [
    "GriddedPulls",
    "Nudgeable",
    "back_and_forth",
    "blend_windows",
    "gridded_pulls",
    "optimal_interpolation",
]
