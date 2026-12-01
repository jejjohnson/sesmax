"""Checks that take any sesmax model and say whether its code keeps its equations.

A `Case` holds a model, a random state and what is known about them; each check
turns it into the arguments of a check of ``pipekit_array.testing`` and returns a
`Report` of what that check measured: a number, its tolerance and whether it
passed. So one function serves a test suite (``report.raise_if_failed()``), a
notebook and a run report (``print(report)``).

- `conservation`: rho = |∑ᵢ gᵢ fᵢ| / ∑ᵢ |gᵢ fᵢ|, with g = ∇C, per invariant.
- `translation`: max |f(S x) - S f(x)| / max |f(x)|, with S a periodic roll.
- `boundary`: max |m(x) - B m(x)| / max |B m(x)| after a run, on the interior
  and on the ghost ring.
- `contract`: the tendency's structure, ``jit``, ``vmap`` and gradients, and
  located fields against arrays.
- `reference`: max |x_T - x_ref| / max |x_ref| against `store_reference`.
- `adjoint`: |⟨M v, w⟩ - ⟨v, Mᵀ w⟩| / |⟨M v, w⟩| through a window, forward
  mode against reverse mode.
- `gradient`: the slope of log r(ε), the Taylor remainder of the reverse-mode
  gradient of a window, over a sweep of ε.
- `convergence`: p = log₂ e(Δ) / e(Δ/2) against a fine run or an exact
  solution, for a case with an ``order``.
- `horizon`: t_ε, the longest window over which the gradient agrees with a
  central difference of size ε; a measurement, not a report.
- `check_all`, `checks_for`, `run_id`: every check that applies to a case.
- `lorenz96_two_tier`: a ready case, the two-tier Lorenz-96 model at F = 20 on
  its attractor, with the growth rate of its coarse model.
"""

from __future__ import annotations

from sesmax_testing._src.checks.adjoint import adjoint
from sesmax_testing._src.checks.boundary import boundary
from sesmax_testing._src.checks.case import Case, Report
from sesmax_testing._src.checks.cases import lorenz96_two_tier
from sesmax_testing._src.checks.conservation import conservation
from sesmax_testing._src.checks.contract import contract
from sesmax_testing._src.checks.convergence import convergence
from sesmax_testing._src.checks.gradient import gradient
from sesmax_testing._src.checks.horizon import horizon
from sesmax_testing._src.checks.recipe import check_all, checks_for, run_id
from sesmax_testing._src.checks.reference import reference, store_reference
from sesmax_testing._src.checks.translation import translation


__all__ = [
    "Case",
    "Report",
    "adjoint",
    "boundary",
    "check_all",
    "checks_for",
    "conservation",
    "contract",
    "convergence",
    "gradient",
    "horizon",
    "lorenz96_two_tier",
    "reference",
    "run_id",
    "store_reference",
    "translation",
]
