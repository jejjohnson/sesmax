"""Maps of a field from the tracks of altimeters, without a gradient.

:func:`optimal_interpolation` maps scattered points in moving windows under any
covariance, whose scales :func:`fit_covariance` finds from the points of several
windows, faster if its parts are :class:`SeparableParts`, and :func:`blend_windows`
joins windows that overlap into one series. The points may be currents too, through the
:func:`geostrophic_slopes`.
:func:`back_and_forth` runs a model over a window both ways while the
:func:`gridded_pulls` of the tracks draw it to them, or the :func:`pass_pulls` of a
:class:`CovariancePull`. :func:`back_and_forth_ensemble` gives it error bars, and the
:func:`mean_correction` of such a run, or of a 4D-Var, shows what the model leaves out,
and :func:`correction_pattern` which part of it to change next.
:func:`dynamic_interpolation` fits the map at one time that a model carries to the
points before and after it, with an :func:`unresolved_covariance` for what the model
leaves out, and :func:`blend_places` joins such maps around several centres.
:func:`flow_smoother` fits all the maps of a period at once, on the :func:`box_sines` of
a box, with a model that carries them and an error of the model that lasts for days.
:func:`broad_map` fits the part of the field that is wider than a regional map to the
:func:`average_points` of a whole ocean, on :func:`broad_shapes` that go round land and
with the :class:`EddyError` that the eddies make. The regions map what is left.
"""

from __future__ import annotations

from sesmax_experiment._src.broad_map import (
    AveragedPoints,
    BroadMap,
    BroadSystem,
    EddyError,
    average_points,
    broad_map,
    broad_system,
)
from sesmax_experiment._src.broad_shapes import BroadShapes, broad_shapes
from sesmax_experiment._src.corrections import (
    CorrectionPattern,
    Explained,
    correction_pattern,
    explained_by,
    mean_correction,
)
from sesmax_experiment._src.covariance_fit import (
    CovarianceFit,
    SeparableParts,
    fit_covariance,
    log_evidence,
)
from sesmax_experiment._src.covariance_pull import (
    CovariancePull,
    PassPulls,
    pass_pulls,
)
from sesmax_experiment._src.flow_smoother import (
    BoxSines,
    FlowMaps,
    box_sines,
    flow_smoother,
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
    geostrophic_slopes,
    gridded_pulls,
    optimal_interpolation,
    unresolved_covariance,
)
from sesmax_experiment._src.nudging_ensemble import (
    MappedEnsemble,
    back_and_forth_ensemble,
)


__all__ = [
    "AveragedPoints",
    "BoxSines",
    "BroadMap",
    "BroadShapes",
    "BroadSystem",
    "CorrectionPattern",
    "CovarianceFit",
    "CovariancePull",
    "EddyError",
    "Explained",
    "FlowMaps",
    "GriddedPulls",
    "MappedEnsemble",
    "Nudgeable",
    "PassPulls",
    "Reversible",
    "SeparableParts",
    "average_points",
    "back_and_forth",
    "back_and_forth_ensemble",
    "blend_places",
    "blend_windows",
    "box_sines",
    "broad_map",
    "broad_shapes",
    "broad_system",
    "correction_pattern",
    "drift_covariance",
    "dynamic_interpolation",
    "explained_by",
    "fit_covariance",
    "flow_smoother",
    "geostrophic_slopes",
    "gridded_pulls",
    "log_evidence",
    "mean_correction",
    "optimal_interpolation",
    "pass_pulls",
    "unresolved_covariance",
]
