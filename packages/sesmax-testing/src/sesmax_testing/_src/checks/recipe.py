"""The recipe: every check that applies to a case, and ids for a test suite."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from sesmax_testing._src.checks.boundary import boundary
from sesmax_testing._src.checks.case import Case, Report
from sesmax_testing._src.checks.conservation import conservation
from sesmax_testing._src.checks.contract import contract
from sesmax_testing._src.checks.translation import translation


__all__ = ["check_all", "checks_for", "run_id"]

#: A check: a case in, one report or several out.
Check = Callable[[Case], "Report | tuple[Report, ...]"]


def checks_for(case: Case) -> tuple[Check, ...]:
    """The checks that apply to a case, with their default tolerances.

    `conservation` when the case has invariants, `translation` when it has a
    periodic axis and no mask, and `boundary` and `contract` always. `reference`
    needs a stored run, so it is never among them.

    Args:
        case: The case.

    Returns:
        The checks, in that order.
    """
    checks: list[Check] = []
    if case.invariants:
        checks.append(conservation)
    if case.periodic and case.mask is None:
        checks.append(translation)
    checks.extend((boundary, contract))
    return tuple(checks)


def check_all(case: Case) -> tuple[Report, ...]:
    """Run every check of `checks_for` on a case.

    Args:
        case: The case.

    Returns:
        Every report, in the order of the checks.
    """
    reports: list[Report] = []
    for check in checks_for(case):
        found = check(case)
        reports.extend(found if isinstance(found, tuple) else (found,))
    return tuple(reports)


def run_id(value: Any) -> str:
    """A test id for a check or a case, for ``pytest.mark.parametrize(ids=...)``.

    Args:
        value: A check, a case, or anything else.

    Returns:
        The name of a check or of a case, or ``str(value)``.

    Examples:
        >>> run_id(check_all)
        'check_all'
    """
    if isinstance(value, Case):
        return value.name
    return getattr(value, "__name__", str(value))
