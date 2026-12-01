"""What the term toys share: the term a wrapper holds."""

from __future__ import annotations

from sesmax_core import Term


def wrapped(term: Term) -> Term | None:
    """The term inside a wrapper (a ``Scaled`` or an IMEX tag), or ``None``.

    ``Scaled`` and the wrapper that `implicit` and `explicit` return both
    hold the term they wrap as ``term``.
    """
    inner = getattr(term, "term", None)
    return inner if isinstance(inner, Term) else None
