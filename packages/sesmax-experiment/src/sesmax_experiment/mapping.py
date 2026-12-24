"""Maps of a field from the tracks of altimeters, without a gradient.

:func:`optimal_interpolation` maps scattered points in moving windows under any
covariance, whose scales :func:`fit_covariance` finds from the points of several
windows, and :func:`blend_windows` joins windows that overlap into one series.
:func:`back_and_forth` runs a model over a window both ways while the
:func:`gridded_pulls` of the tracks draw it to them, or the :func:`pass_pulls` of a
:class:`CovariancePull`. :func:`dynamic_interpolation`
fits the map at one time that a model carries to the points before and after it, with
an :func:`unresolved_covariance` for what the model leaves out, and
:func:`blend_places` joins such maps around several centres.
"""

from __future__ import annotations

from sesmax_experiment._src.covariance_fit import (
    CovarianceFit,
    fit_covariance,
    log_evidence,
)
from sesmax_experiment._src.covariance_pull import (
    CovariancePull,
    PassPulls,
    pass_pulls,
)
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
    "CovarianceFit",
    "CovariancePull",
    "GriddedPulls",
    "Nudgeable",
    "PassPulls",
    "Reversible",
    "back_and_forth",
    "blend_places",
    "blend_windows",
    "drift_covariance",
    "dynamic_interpolation",
    "fit_covariance",
    "gridded_pulls",
    "log_evidence",
    "optimal_interpolation",
    "pass_pulls",
    "unresolved_covariance",
]
