"""The reference check: a run gives the numbers of a stored run."""

from __future__ import annotations

from pathlib import Path

import jax
import numpy as np
from pipekit_array.testing import oracle_error

from sesmax_testing._src.checks.case import Case, Report, float64, leaf_names, run


__all__ = ["reference", "store_reference"]


def store_reference(case: Case, path: str | Path) -> Path:
    """Run a case and store its end state, for `reference` to compare with.

    The file is an ``.npz`` of the leaves of the end state, in the order of
    ``jax.tree.leaves``, as ``numpy.savez`` names them (``arr_0``, ``arr_1``, …).

    Args:
        case: The case.
        path: Where to write the file.

    Returns:
        The path written.
    """
    path = Path(path)
    with float64():
        leaves = [np.asarray(leaf) for leaf in jax.tree.leaves(run(case))]
    with path.open("wb") as file:
        np.savez(file, *leaves)
    return path


def reference(case: Case, stored: str | Path, *, rtol: float = 1e-12) -> Report:
    """The relative difference between a run and a stored one.

    With x_T the end of a run of ``n_steps`` steps of ``dt`` and x_ref the stored
    end state (written by `store_reference`), each field gives

        max |x_T - x_ref| / max |x_ref|

    (``pipekit_array.testing.oracle_error``), and the report holds the largest.
    It says nothing about the equations, and it is the check for a refactor.

    Args:
        case: The case.
        stored: The ``.npz`` file of the stored run.
        rtol: The largest relative difference that passes.

    Returns:
        The report, checked as ``"reference"``, with the difference of each field
        in ``detail``.

    Raises:
        ValueError: If the stored run has another number of fields.
        AssertionError: If a stored field has another shape.
    """
    with float64():
        end = run(case)
    leaves = jax.tree.leaves(end)
    with np.load(Path(stored)) as data:
        expected = [data[f"arr_{index}"] for index in range(len(data.files))]
    if len(expected) != len(leaves):
        raise ValueError(
            f"the stored run has {len(expected)} fields, the case {len(leaves)}"
        )
    errors = {
        name: oracle_error(np.asarray(got), want)
        for name, got, want in zip(leaf_names(end), leaves, expected, strict=True)
    }
    return Report(
        check="reference",
        case=case.name,
        value=max(errors.values(), default=0.0),
        tolerance=rtol,
        detail=errors,
    )
