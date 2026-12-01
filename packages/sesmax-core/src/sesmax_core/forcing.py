"""Public surface for sesmax-core's forcing slot.

A forcing is a field of time (:class:`ForcingProtocol`): constant, or
interpolated from data. :class:`ForcingTerm` places a forcing into a model's
tendency as a term, onto the components :func:`add_to` or
:func:`add_vector_to` name, and :class:`Covariates` holds the known fields a
term reads. The reduced-order bases, ``BasisForcing`` and the wind-stress
terms are in ``sesmax_param`` (sesmax#261), and so are drag, damping and
diffusion, as terms (sesmax#262).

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


__all__ = [
    "ConstantForcing",
    "Covariates",
    "ForcingProtocol",
    "ForcingTerm",
    "InterpolatedForcing",
    "NoForcing",
    "add_to",
    "add_vector_to",
]
