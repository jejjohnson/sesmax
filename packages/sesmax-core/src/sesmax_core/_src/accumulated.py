"""Means over an interval, carried by the solve.

A snapshot is ``g(x(t_k))``, one instant. What an observation product holds is
often the mean of ``g`` over an interval from ``t_a`` to ``t_b``. :class:`Accumulated`
adds to the state an accumulator ``a`` with ``a(t_a) = 0`` and ``∂ₜa = g(x)``
beside the model's own equation, so ``a(t_b) / (t_b - t_a)`` is the mean, with the
order and the step of the solver. The accumulator does not enter the model's
tendency, so the state is unchanged.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import diffrax as dfx
import equinox as eqx
import jax
import jax.numpy as jnp
import paramax
from jaxtyping import PyTree

from sesmax_core._src.model import Model


class AccumulatedState(eqx.Module):
    """The state of a model, and the integrals of :class:`Accumulated`.

    Attributes:
        state: The model's own state.
        integrals: ``name -> ∫ g(x) dt`` since the accumulators were last zero.
    """

    state: PyTree
    integrals: dict[str, PyTree]


class Accumulated(Model):
    """A model that also integrates functions of its state, for their means.

    The tendency of ``state`` is the inner model's, and that of each integral is
    its quantity ``g`` of the state, so a solve carries ``a(t) = ∫ g(x) dt`` with
    the order and the step of the solver. :meth:`means` divides by the length of
    the window, and :meth:`reset` sets the integrals to zero for the next one.

    It costs one evaluation of each ``g`` per stage of the solver and the memory
    of what the ``g`` return. The inner model's own ``build_terms`` is not used,
    so the inner model must integrate with one ``ODETerm`` (no IMEX, no SDE). With
    an adaptive step-size controller the integrals enter the error norm, so the
    steps, and the state, may differ from those of the inner model alone; with a
    fixed step the state is the inner model's, bit for bit.

    Attributes:
        inner: The model.
        names: The names of the quantities.
        quantities: Functions of the inner model's state, one per name, each
            returning an array or a pytree of arrays.

    Examples:
        >>> import jax
        >>> import jax.numpy as jnp
        >>> from sesmax_core import Accumulated
        >>> from sesmax_testing import L96State, Lorenz96
        >>> model = Lorenz96.create(F=8.0)
        >>> bar = Accumulated.create(model, {"x0": lambda s: s.x[0]})
        >>> state = bar.init(L96State(x=jnp.full(8, 8.0)))
        >>> solution = bar.integrate(state, 0.0, 2.0, 0.01)
        >>> end = jax.tree.map(lambda y: y[-1], solution.ys)
        >>> round(float(bar.means(end, 2.0)["x0"]), 6)
        8.0
    """

    inner: Model
    names: tuple[str, ...] = eqx.field(static=True)
    quantities: tuple[Callable[[PyTree], PyTree], ...] = eqx.field(static=True)

    @classmethod
    def create(
        cls, model: Model, quantities: Mapping[str, Callable[[PyTree], PyTree]]
    ) -> Accumulated:
        """Wrap a model, with the quantities to integrate by name.

        Args:
            model: The model.
            quantities: ``name -> g``, each ``g`` a function of the model's state.

        Returns:
            The wrapped model.

        Raises:
            ValueError: If there is no quantity.
        """
        if not quantities:
            raise ValueError("Accumulated needs at least one quantity to integrate")
        names = tuple(quantities)
        return cls(
            inner=model,
            names=names,
            quantities=tuple(quantities[name] for name in names),
        )

    def _integrands(self, state: PyTree) -> dict[str, PyTree]:
        return {
            name: g(state) for name, g in zip(self.names, self.quantities, strict=True)
        }

    def init(self, state: PyTree) -> AccumulatedState:
        """The state with every integral zero.

        Args:
            state: A state of the inner model.

        Returns:
            The state of this model.
        """
        shapes = jax.eval_shape(self._integrands, state)
        zeros = jax.tree.map(lambda s: jnp.zeros(s.shape, s.dtype), shapes)
        return AccumulatedState(state=state, integrals=zeros)

    def reset(self, state: AccumulatedState) -> AccumulatedState:
        """The same state with every integral zero, to start the next window."""
        zeros = jax.tree.map(jnp.zeros_like, state.integrals)
        return AccumulatedState(state=state.state, integrals=zeros)

    @staticmethod
    def means(state: AccumulatedState, span: float) -> dict[str, PyTree]:
        """The mean of each quantity over a window.

        Args:
            state: The state at the end of the window.
            span: The length of the window, ``t_b - t_a``, since the integrals were
                zero.

        Returns:
            ``name -> a(t_b) / (t_b - t_a)``.
        """
        return jax.tree.map(lambda a: a / span, state.integrals)

    def vector_field(
        self, t: float, state: PyTree, args: PyTree | None = None
    ) -> AccumulatedState:
        """The inner model's tendency, and each quantity of the state."""
        return AccumulatedState(
            state=self.inner.vector_field(t, state.state, args),
            integrals=self._integrands(state.state),
        )

    def apply_boundary_conditions(self, state: PyTree) -> AccumulatedState:
        """The inner model's boundary conditions; the integrals are left alone."""
        return AccumulatedState(
            state=self.inner.apply_boundary_conditions(state.state),
            integrals=state.integrals,
        )

    def diagnose(self, state: PyTree) -> Any:
        """The inner model's diagnostics of its own state."""
        return self.inner.diagnose(state.state)

    def build_terms(self) -> dfx.AbstractTerm:
        """One ``ODETerm`` over the state and the integrals.

        Raises:
            ValueError: If the inner model integrates with anything but one
                ``ODETerm``.
        """
        terms = paramax.unwrap(self.inner).build_terms()
        if not isinstance(terms, dfx.ODETerm):
            raise ValueError(
                f"Accumulated integrates its model as one ODETerm, and "
                f"{type(self.inner).__name__} integrates with "
                f"{type(terms).__name__} (IMEX or SDE); its split would be lost"
            )
        return super().build_terms()
