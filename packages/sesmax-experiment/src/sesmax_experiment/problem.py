"""The estimation half: a problem, its methods, ``simulate`` and ``estimate``.

A :class:`Problem` holds a model, the state a window starts from, the
:class:`TimeWindow`, the :class:`Observations` and the unknowns, each a path with
its prior (``{"state": Gaussian(background, 1.0), "params.F": Gaussian(7.0,
1.0)}``). Four kinds of work differ only in the unknowns, and several methods
solve one problem. :func:`estimate` runs an :class:`EstimationMethod` such as
:class:`Minimise`, :class:`LeastSquares`, :class:`Ensemble` or
:class:`VariationalMethod` and returns an :class:`EstimateResult`;
:func:`simulate` runs the window at the prior means. Observations scattered in
space and time are :class:`PointObservations`, read through ``h = m ∘ L ∘ o`` by
:func:`observation_operator` from an observable a component registers, and
:func:`track_observations` builds them from the tracks of altimeters.
:func:`twin` makes a truth, observations of it and an estimate, and scores
the estimate against the truth. :func:`default_priors` merges the defaults that
``sesmax_param`` and the components declare. ``Gaussian`` is re-exported from
``sesmax_param``, and so is :class:`MaskedGaussian`, an unknown on the active
cells of a field that is zero elsewhere, and :class:`OperatorGaussian`, a
prior ``z = μ + L ω`` whose scale L is a gaussx operator (a Kronecker
product, a low-rank update). An unknown may also be any
:class:`ControlMap`, a map ``z = g_dec(ω)`` with a penalty, such as a
reduced basis, and :class:`Ensemble` runs filterax's ``LatentETKF`` through
it. :func:`bilevel` learns scales of a problem, such as a prior standard
deviation set by :func:`with_prior_std`, by the gradient of an outer loss
such as the held-out :func:`misfit` through the estimate, with argminax's
``hypergradient``.
"""

from __future__ import annotations

from sesmax_experiment._src.problem.bilevel import (
    BilevelResult,
    bilevel,
    misfit,
    with_prior_std,
)
from sesmax_experiment._src.problem.estimate import (
    EstimateResult,
    EstimationMethod,
    Minimise,
    estimate,
    simulate,
)
from sesmax_experiment._src.problem.fit import FitCheckpointing, Iterate
from sesmax_experiment._src.problem.methods import (
    Ensemble,
    LeastSquares,
    VariationalMethod,
)
from sesmax_experiment._src.problem.observations import (
    PointObservations,
    observation_operator,
    track_observations,
)
from sesmax_experiment._src.problem.problem import (
    ControlMap,
    Observations,
    Problem,
    TimeWindow,
    default_priors,
)
from sesmax_experiment._src.problem.twin import TwinResult, twin
from sesmax_param.priors import Gaussian, MaskedGaussian, OperatorGaussian


__all__ = [
    "BilevelResult",
    "ControlMap",
    "Ensemble",
    "EstimateResult",
    "EstimationMethod",
    "FitCheckpointing",
    "Gaussian",
    "Iterate",
    "LeastSquares",
    "MaskedGaussian",
    "Minimise",
    "Observations",
    "OperatorGaussian",
    "PointObservations",
    "Problem",
    "TimeWindow",
    "TwinResult",
    "VariationalMethod",
    "bilevel",
    "default_priors",
    "estimate",
    "misfit",
    "observation_operator",
    "simulate",
    "track_observations",
    "twin",
    "with_prior_std",
]
