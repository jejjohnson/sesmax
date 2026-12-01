"""Public surface for sesmax-core's forcing slot.

A forcing is a field of time (:class:`ForcingProtocol`): constant, or
interpolated from data. :class:`ForcingTerm` places a forcing into a model's
tendency as a term, onto the components :func:`add_to` or
:func:`add_vector_to` name, and :class:`Covariates` holds the known fields a
term reads. The reduced-order bases, ``BasisForcing`` and the wind-stress
terms are in ``sesmax_param`` (sesmax#261). The drag and damping operators
are still here.

All names are also importable from the top-level ``sesmax_core``.
"""

from __future__ import annotations

from sesmax_core._src.covariates import Covariates
from sesmax_core._src.forcing import (
    ConstantForcing,
    ForcingProtocol,
    ForcingTerm,
    InterpolatedForcing,
    NoForcing,
    add_to,
    add_vector_to,
)
from sesmax_core._src.forcing_ops._base import (
    AbstractForcing,
    ForcingProduct,
    ForcingSum,
    TimeVaryingForcing,
)
from sesmax_core._src.forcing_ops.drag import (
    LinearDrag2D,
    LinearDrag3D,
    QuadraticDrag2D,
    QuadraticDrag3D,
)
from sesmax_core._src.forcing_ops.functional import (
    linear_drag_tendency,
    quadratic_drag_tendency,
    rayleigh_tendency,
)
from sesmax_core._src.forcing_ops.rayleigh import (
    RayleighDamping2D,
    RayleighDamping3D,
)
from sesmax_core._src.forcing_ops.relaxation import (
    linear_drag,
    rayleigh_relaxation,
)


__all__ = [
    "AbstractForcing",
    "ConstantForcing",
    "Covariates",
    "ForcingProduct",
    "ForcingProtocol",
    "ForcingSum",
    "ForcingTerm",
    "InterpolatedForcing",
    "LinearDrag2D",
    "LinearDrag3D",
    "NoForcing",
    "QuadraticDrag2D",
    "QuadraticDrag3D",
    "RayleighDamping2D",
    "RayleighDamping3D",
    "TimeVaryingForcing",
    "add_to",
    "add_vector_to",
    "linear_drag",
    "linear_drag_tendency",
    "quadratic_drag_tendency",
    "rayleigh_relaxation",
    "rayleigh_tendency",
]
