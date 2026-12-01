"""The boundary check: what a run returns satisfies its boundary conditions."""

from __future__ import annotations

import jax
import numpy as np
from pipekit_array.testing import oracle_error

from sesmax_testing._src.checks.case import (
    Case,
    Report,
    float64,
    in_float64,
    interior_mask,
    is_spatial,
    leaf_names,
    run,
)


__all__ = ["boundary"]


def boundary(case: Case, *, rtol: float = 1e-14) -> tuple[Report, Report]:
    """How far the end of a run is from a fixed point of its boundary conditions.

    With m the run of ``n_steps`` steps of ``dt`` and B the model's
    ``apply_boundary_conditions``, which is a projection, the state a run returns
    must satisfy B[m(x)] = m(x). On a C-grid this has two parts, reported apart.
    The interior is part of the state, and holds the wall faces through which the
    velocity is zero; the ghost ring is not, and is filled from the interior.
    Each part gives, per field, the relative error

        max |m(x) - B m(x)| / max |B m(x)|

    over its entries (``pipekit_array.testing.oracle_error``), and the report
    holds the largest. The run is in float64.

    Args:
        case: The case.
        rtol: The largest relative error that passes.

    Returns:
        The reports of the interior (``"boundary:interior"``) and of the ghost ring
        (``"boundary:ghosts"``), with the error of each field in ``detail``.
    """
    with float64():
        end = run(case)
        filled = in_float64(case.model).apply_boundary_conditions(end)
        names = leaf_names(end)
        inner: dict[str, float] = {}
        ghosts: dict[str, float] = {}
        for name, got, want in zip(
            names, jax.tree.leaves(end), jax.tree.leaves(filled), strict=True
        ):
            got, want = np.asarray(got), np.asarray(want)
            if not is_spatial(got, case):
                inner[name] = oracle_error(got, want)
                continue
            inside = interior_mask(got, case)
            inner[name] = oracle_error(got[inside], want[inside])
            if (~inside).any():
                ghosts[name] = oracle_error(got[~inside], want[~inside])
    return (
        Report(
            "boundary:interior",
            case.name,
            max(inner.values(), default=0.0),
            rtol,
            inner,
        ),
        Report(
            "boundary:ghosts",
            case.name,
            max(ghosts.values(), default=0.0),
            rtol,
            ghosts,
        ),
    )


def _largest(errors: dict[str, float]) -> float:
    """The largest error of the fields, 0 for none; NaN if one is."""
    return max(errors.values(), default=0.0)
