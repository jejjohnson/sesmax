"""Maps of a field from the tracks of altimeters, without a gradient.

:func:`optimal_interpolation` maps scattered points in moving windows under any
covariance, and :func:`blend_windows` joins windows that overlap into one series.
:func:`back_and_forth` runs a model over a window both ways while the
:func:`gridded_pulls` of the tracks draw it to them. :func:`dynamic_interpolation`
fits the map at one time that a model carries to the points before and after it, with
an :func:`unresolved_covariance` for what the model leaves out, and
:func:`blend_places` joins such maps around several centres.
"""

from __future__ import annotations

from sesmax_experiment._src.mapping import (
    GriddedPulls,
    Nudgeable,
    Reversible,
    back_and_forth,
    blend_places,
    blend_windows,
    drift_covariance,
    dynamic_interpolation,
    gridded_pulls,
    optimal_interpolation,
    unresolved_covariance,
)


__all__ = [
    "GriddedPulls",
    "Nudgeable",
    "Reversible",
    "back_and_forth",
    "blend_places",
    "blend_windows",
    "drift_covariance",
    "dynamic_interpolation",
    "gridded_pulls",
    "optimal_interpolation",
    "unresolved_covariance",
]
