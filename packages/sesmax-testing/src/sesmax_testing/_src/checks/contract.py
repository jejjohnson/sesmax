"""The contract check: the tendency is a well-behaved JAX function of the state."""

from __future__ import annotations

from typing import Any, ClassVar

import jax
import numpy as np
from pipekit_array.testing import oracle_error
from pipekit_jax import JaxOperator
from pipekit_jax.testing import check_jax_operator

from sesmax_core.fields import is_field, values
from sesmax_testing._src.checks.case import Case, Report, float64, prepared


__all__ = ["contract"]


class _Tendency(JaxOperator):
    """The tendency of a model at t = 0, as a pipekit operator of the state."""

    forbid_in_yaml: ClassVar[bool] = True

    model: Any

    def _apply(self, state: Any) -> Any:
        """f(x), the model's ``vector_field`` at t = 0."""
        return self.model.vector_field(0.0, state)


def contract(case: Case, *, rtol: float = 1e-12) -> Report:
    """Whether the tendency keeps the contract of a model, as a count of failures.

    Three properties of f(x), the model's ``vector_field`` at the state with its
    ghosts filled, in float64:

    - ``structure``: f(x) has the tree structure and the shapes of x.
    - ``jax``: f runs the same under ``eqx.filter_jit`` and ``jax.vmap``, and every
      floating leaf of the model gets a gradient
      (``pipekit_jax.testing.check_jax_operator``).
    - ``located``: where the state holds ``gridax.CField`` s, f of the bare
      arrays gives the same numbers, to ``rtol``
      (``pipekit_array.testing.oracle_error``); a state of arrays passes.

    Args:
        case: The case.
        rtol: The largest relative difference between located fields and arrays.

    Returns:
        The report, checked as ``"contract"``: its value is the number of
        properties that failed, its tolerance 0, ``detail`` holds 0 or 1 per
        property and ``note`` the messages of those that failed.
    """
    failures: dict[str, str] = {}
    with float64():
        model, state = prepared(case)
        tendency = model.vector_field(0.0, state)
        shapes = [np.shape(leaf) for leaf in jax.tree.leaves(state)]
        if jax.tree.structure(tendency) != jax.tree.structure(state):
            failures["structure"] = "the tendency has another tree structure"
        elif [np.shape(leaf) for leaf in jax.tree.leaves(tendency)] != shapes:
            failures["structure"] = "the tendency has other shapes"
        try:
            check_jax_operator(_Tendency(model=model), state)
        except AssertionError as error:
            failures["jax"] = str(error)
        except Exception as error:
            failures["jax"] = f"{type(error).__name__}: {error}"
        located = jax.tree.leaves(state, is_leaf=is_field)
        if any(is_field(leaf) for leaf in located) and "structure" not in failures:
            bare = jax.tree.map(values, state, is_leaf=is_field)
            on_arrays = jax.tree.leaves(model.vector_field(0.0, bare))
            error = max(
                oracle_error(np.asarray(got), np.asarray(want))
                for got, want in zip(on_arrays, jax.tree.leaves(tendency), strict=True)
            )
            if not error <= rtol:
                failures["located"] = (
                    f"arrays differ from located fields by {error:.3e}"
                )
    return Report(
        check="contract",
        case=case.name,
        value=float(len(failures)),
        tolerance=0.0,
        detail={
            name: float(name in failures) for name in ("structure", "jax", "located")
        },
        note="; ".join(f"{name}: {message}" for name, message in failures.items()),
    )
