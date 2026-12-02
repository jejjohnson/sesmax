"""Model error handed to vardax: :func:`to_vardax` and :func:`coloured`.

:func:`to_vardax` turns a :class:`~sesmax_param.error.ModelError`, a tendency,
into vardax's ``ModelErrorBasis``, whose model error is an increment after each
step, by folding the step into the temporal modes, so that the coefficients keep
their tendency units. :func:`coloured` builds a model error with an AR(1)
correlation in time from vardax's ``ModelErrorBasis.ar1``.

Importing this module needs vardax, an optional dependency that comes with
``sesmax-core[da]``; without it the import raises an ``ImportError`` that says
so. It is kept out of ``sesmax_param``'s top-level ``__init__`` so plain
``import sesmax_param`` never needs the DA stack.
"""

from __future__ import annotations


try:
    from sesmax_param._src.da import coloured, to_vardax
except ImportError as exc:
    raise ImportError(
        "sesmax_param.da requires vardax, an optional dependency. Install it "
        "with `pip install sesmax-core[da]` (or `uv sync --extra da`)."
    ) from exc


__all__ = ["coloured", "to_vardax"]
