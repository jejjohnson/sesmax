"""The residual of a coarse model against a fine one (sesmax#267).

:func:`residual` builds the subgrid tendency s(x) = R f(x) - f_c(R x) from a
fine model, a coarse model and a linear restriction R: the target a closure
is fitted to, and the diagnostic of how much the coarse model is missing.
It is step M2 of the multiscale design, face 1 (space).

All names are also importable from the top-level ``sesmax_param``.
"""

from __future__ import annotations

from sesmax_param._src.multiscale import residual


__all__ = ["residual"]
