"""The base class of the terms that read the state."""

from __future__ import annotations

from sesmax_core.terms import Term


class Parameterization(Term):
    """A term that reads the state. Its parameters are leaves, with priors.

    A parameterization is the part ``p(x; θ)`` of a right-hand side
    ``dx/dt = f(x) + p(x; θ) + u(t) + η(t)`` whose form is ours to choose:
    drag, damping, diffusion, an eddy closure or a network. It is a `Term`,
    so it adds to the resolved dynamics with ``+`` and is integrated by a
    `TermModel`, and its tendency is zero in every field it does not name.

    A coefficient with a sign is stored through
    ``Reparametrised("softplus").parameter`` (``gauss_flows_maps.reparam``); a
    `TermModel` unwraps it before the term is called.
    """
