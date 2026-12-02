"""Model error: a forcing in tendency units whose prior does not depend on the step.

:class:`ModelError` is η(s, t) = ∑_c ∑_d χ_c(t) A_cd φ_d(s), a separable
space-time basis with a Kronecker prior, added to a tendency like any other
forcing; :func:`bias` builds the one-mode, constant-in-time case. The bridge to
vardax, and the coloured kind over vardax's AR(1) prior, are in
:mod:`sesmax_param.da`.

All names are also importable from the top-level ``sesmax_param``.
"""

from __future__ import annotations

from sesmax_param._src.error import ModelError, bias


__all__ = ["ModelError", "bias"]
