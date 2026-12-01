"""Priors on the leaves of a model, read back by path.

:func:`with_prior` attaches a :class:`Gaussian` to a leaf and :func:`lognormal`
makes a positive leaf known to a factor, and :class:`MaskedGaussian` is a
prior on the active cells of a field, zero elsewhere; both return a :class:`WithPrior`,
a paramax wrapper that a ``Model`` unwraps before it computes, so the model
sees the plain value. :func:`priors` collects the priors of a model by the
path of each leaf, ``{"terms.terms.2.coefficient": Gaussian(...)}``, and a
leaf without one is fixed. The prior travels with its leaf through ``jit``,
``eqx.tree_at`` and an optimiser's partition (``trainable_mask`` leaves the
prior out of the update).

All names are also importable from the top-level ``sesmax_param``.
"""

from __future__ import annotations

from sesmax_param._src.priors import (
    Gaussian,
    MaskedGaussian,
    WithPrior,
    lognormal,
    path_name,
    priors,
    with_prior,
)


__all__ = [
    "Gaussian",
    "MaskedGaussian",
    "WithPrior",
    "lognormal",
    "path_name",
    "priors",
    "with_prior",
]
