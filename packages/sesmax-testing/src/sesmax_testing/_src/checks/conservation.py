"""The conservation check: the tendency conserves each invariant of a case."""

from __future__ import annotations

from pipekit_array.testing import invariant_ratio

from sesmax_testing._src.checks.case import Case, Report, float64, prepared


__all__ = ["conservation"]


def conservation(case: Case, *, rtol: float = 1e-14) -> tuple[Report, ...]:
    """The conservation ratio of the tendency, one report per invariant.

    With g = ∇ₓC(x) from ``jax.grad`` and f = f(x) the tendency at the state,
    ghosts filled,

        rho = |∑ᵢ gᵢ fᵢ| / ∑ᵢ |gᵢ fᵢ|

    which lies in [0, 1], has no units, and is 0 in exact arithmetic for an
    invariant (``pipekit_array.testing.invariant_ratio``). One evaluation of the
    tendency is enough, and the time stepper plays no part. The ghost ring of the
    tendency is not defined, and an invariant that sums the interior (such as
    ``gridax.area_sum``) gives it no weight. A sum of n terms of mixed sign
    leaves an error near √n times the unit round-off, so the default suits
    float64, in which the check runs.

    Args:
        case: The case, with its ``invariants``.
        rtol: The largest rho that passes.

    Returns:
        One report per invariant, checked as ``"conservation:<name>"``; none for
        a case without invariants.
    """
    with float64():
        model, state = prepared(case)

        def field(x: object) -> object:
            return model.vector_field(0.0, x)

        return tuple(
            Report(
                check=f"conservation:{name}",
                case=case.name,
                value=invariant_ratio(
                    lambda x, c=functional: c(model, x), field, state
                ),
                tolerance=rtol,
            )
            for name, functional in case.invariants.items()
        )
