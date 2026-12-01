"""What a check is given (`Case`), what it returns (`Report`), and their helpers.

A check turns a `Case` into the arguments of a check of
``pipekit_array.testing`` and makes a `Report` from the number that check
measures. The helpers here are what every check needs of a model: the switch to
float64, the interior of a field, and the names of a state's leaves.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from typing import Any

import equinox as eqx
import jax
import jax.flatten_util
import jax.numpy as jnp
import numpy as np
from gridax import Mask2D
from jaxtyping import Array, Float, PyTree

from sesmax_core import Model


__all__ = ["Case", "Report"]

#: An invariant: C[x], a scalar functional of the model and its state.
Invariant = Callable[[Any, Any], Float[Array, ""]]


class Case(eqx.Module):
    """A model, a state to check it at, and what is known about it.

    The state should be random in every field and in every cell: a smooth or
    balanced state hides a wrong stencil behind a small tendency, and a state at
    rest hides everything. The checks switch to float64 themselves, so build the
    model and the state under ``jax.enable_x64(True)`` for numbers that mean
    something at their tolerances.

    Attributes:
        name: The name of the case, in reports and test ids.
        model: The model under test.
        state: The state to check it at, ghost ring included.
        dt: The step of a run, for the checks that run the model.
        n_steps: The number of steps of a run.
        invariants: C[x] by name, one functional ``C(model, state)`` per
            quantity the tendency conserves.
        periodic: The axes along which the box repeats, from ``axes``; empty
            between walls.
        axes: The names of the spatial axes, which are the last axes of every
            field, in order.
        ghosts: The width of the ghost ring on each spatial axis; 0 for a state
            without one.
        mask: The land, which must hold at least one dry interior cell.
        order: The order of the scheme in time, ``None`` to skip convergence.
        growth_rate: The rate ``lambda`` per unit of time at which a small
            difference grows, ``|delta x(t)| ~ exp(lambda t)``, for a chaotic
            case; ``None`` when it is not recorded.

    Raises:
        ValueError: If an axis in ``periodic`` is not in ``axes``, or ``mask``
            has no dry interior cell (a Boolean field given to
            ``Mask2D.from_center`` has none, as that function looks for NaN).
    """

    name: str = eqx.field(static=True)
    model: Model
    state: PyTree
    dt: float = eqx.field(static=True)
    n_steps: int = eqx.field(static=True, default=12)
    invariants: Mapping[str, Invariant] = eqx.field(default_factory=dict)
    periodic: tuple[str, ...] = eqx.field(static=True, default=())
    axes: tuple[str, ...] = eqx.field(static=True, default=("y", "x"))
    ghosts: int = eqx.field(static=True, default=1)
    mask: Mask2D | None = None
    order: int | None = eqx.field(static=True, default=None)
    growth_rate: float | None = eqx.field(static=True, default=None)

    def __check_init__(self) -> None:
        """Refuse a periodic axis that is not an axis, and a mask with no land."""
        unknown = set(self.periodic) - set(self.axes)
        if unknown:
            raise ValueError(
                f"case {self.name!r}: periodic axes {sorted(unknown)} are not in "
                f"axes {self.axes}"
            )
        if self.mask is not None:
            wet = np.asarray(self.mask.wet(at="T"), dtype=bool)
            inner = wet[_interior_slices(wet.ndim, len(self.axes), self.ghosts)]
            if inner.all():
                raise ValueError(
                    f"case {self.name!r}: the mask has no dry interior cell, so "
                    "there is no land to check (Mask2D.from_center looks for NaN, "
                    "not False)"
                )


class Report(eqx.Module):
    """What one check measured: a number, its tolerance and the details.

    Attributes:
        check: The check, with the part it measured after a colon
            (``"conservation:mass"``).
        case: The name of the case.
        value: What the check measured, without units.
        tolerance: The largest value that passes.
        detail: More numbers, by name: one per field, or the settings.
        note: What failed, for a check whose value counts failures.

    Examples:
        >>> report = Report("translation", "toy", 0.0, 1e-13, {"shift": 5.0})
        >>> report.passed
        True
        >>> print(report)
        translation on toy: 0.000e+00 <= 1e-13, passed (shift=5)
    """

    check: str
    case: str
    value: float
    tolerance: float
    detail: Mapping[str, float] = eqx.field(default_factory=dict)
    note: str = ""

    @property
    def passed(self) -> bool:
        """Whether the value is at most the tolerance; NaN fails."""
        return bool(self.value <= self.tolerance)

    def raise_if_failed(self) -> None:
        """Raise unless the check passed.

        Raises:
            AssertionError: If it failed; the message holds the value, the
                tolerance and the details.
        """
        if not self.passed:
            raise AssertionError(str(self))

    def __str__(self) -> str:
        """One line: the check, the case, the value against the tolerance."""
        sign = "<=" if self.passed else ">"
        verdict = "passed" if self.passed else "FAILED"
        line = (
            f"{self.check} on {self.case}: {self.value:.3e} {sign} {self.tolerance:g}, "
            f"{verdict}"
        )
        if self.detail:
            line += " (" + ", ".join(f"{k}={v:.3g}" for k, v in self.detail.items())
            line += ")"
        return f"{line}: {self.note}" if self.note else line


@contextmanager
def float64() -> Iterator[None]:
    """Run in JAX's 64-bit mode, which every tolerance of the checks assumes."""
    with jax.enable_x64(True):
        yield


def in_float64(tree: Any) -> Any:
    """The tree with every floating array in float64; call under `float64`."""
    return jax.tree.map(
        lambda leaf: (
            jnp.asarray(leaf, jnp.float64) if eqx.is_inexact_array(leaf) else leaf
        ),
        tree,
    )


def prepared(case: Case) -> tuple[Any, Any]:
    """The model and the state in float64, with the state's ghosts filled."""
    model = in_float64(case.model)
    state = model.apply_boundary_conditions(in_float64(case.state))
    return model, state


def run(case: Case) -> Any:
    """The state after ``n_steps`` steps of ``dt``, as ``Model.integrate`` saves it."""
    model = in_float64(case.model)
    end = model.integrate(
        in_float64(case.state), t0=0.0, t1=case.n_steps * case.dt, dt=case.dt
    )
    return jax.tree.map(lambda leaf: leaf[-1], end.ys)


def is_spatial(leaf: Any, case: Case) -> bool:
    """Whether a leaf has the spatial axes of the case (a field, not a scalar)."""
    return jnp.ndim(leaf) >= len(case.axes)


def _interior_slices(ndim: int, n_axes: int, ghosts: int) -> tuple[slice, ...]:
    """The slices of the interior of an array whose last ``n_axes`` are spatial."""
    inner = slice(ghosts, -ghosts) if ghosts else slice(None)
    return (slice(None),) * (ndim - n_axes) + (inner,) * n_axes


def interior_slices(leaf: Any, case: Case) -> tuple[slice, ...]:
    """The slices of a field's interior, without its ghost ring."""
    return _interior_slices(jnp.ndim(leaf), len(case.axes), case.ghosts)


def interior_mask(leaf: Any, case: Case) -> np.ndarray:
    """``True`` on the interior of a field, ``False`` on its ghost ring."""
    inside = np.zeros(np.shape(leaf), dtype=bool)
    inside[interior_slices(leaf, case)] = True
    return inside


def leaf_names(tree: Any) -> list[str]:
    """The names of a tree's leaves, such as ``h`` or ``u``, in leaf order."""
    paths = jax.tree_util.tree_flatten_with_path(tree)[0]
    return [jax.tree_util.keystr(path).lstrip(".") or "x" for path, _ in paths]


def window_map(
    model: Any, state: Any, dt: float, n_steps: int, **kw: Any
) -> tuple[Callable[[Array], Array], Array]:
    """``m``: the flat state at the start of a window to the flat state at its end.

    Args:
        model: The model.
        state: The state at the start; its structure and the point.
        dt: The step.
        n_steps: The number of steps of the window.
        **kw: Passed to ``Model.integrate`` (``adjoint``, ``solver``).

    Returns:
        ``m`` on flat arrays, and the flat state.
    """
    flat, unravel = jax.flatten_util.ravel_pytree(state)

    def m(x: Array) -> Array:
        end = model.integrate(unravel(x), t0=0.0, t1=n_steps * dt, dt=dt, **kw)
        return jax.flatten_util.ravel_pytree(
            jax.tree.map(lambda leaf: leaf[-1], end.ys)
        )[0]

    return m, flat
