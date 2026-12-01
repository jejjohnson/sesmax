"""Core type definitions for sesmax models."""

from __future__ import annotations

from typing import Any, ClassVar

import equinox as eqx
import jax.numpy as jnp
import jax.tree_util as jtu
from jaxtyping import Array, ArrayLike, PyTree
from paramax import AbstractUnwrappable, NonTrainable, Parameterize

from sesmax_core._src.covariates import Covariates


class State(eqx.Module):
    """Base class for model state vectors.

    All model states should subclass this to enable interoperability
    with the sesmax model contract and JAX transformations.

    A field is an array, or a `gridax.CField`, which knows the point of the
    grid it sits on.

    One optional class attribute describes the fields to
    :class:`~sesmax_core._src.state_affine.StateAffine`. It is consulted
    before the name-based fallback, and it is per-state because a field
    name does not determine the answer: ``h`` is a total thickness in the
    nonlinear shallow-water models but a height anomaly in the linear ones.

    Attributes:
        scale_kinds: Field name to semantic kind — one of
            ``"velocity"``, ``"thickness"``, ``"height_anomaly"``,
            ``"vorticity"``, ``"streamfunction"``. Fixes how
            ``StateAffine.from_scales`` non-dimensionalises the field.
    """

    scale_kinds: ClassVar[dict[str, str]] = {}


class Params(eqx.Module):
    """Base class for differentiable model parameters.

    Fields on Params subclasses are visible to ``jax.grad`` by default.
    Use ``eqx.field(static=True)`` for non-differentiable parameters.

    Fields may also hold a ``paramax`` wrapper instead of a bare array.
    ``Reparametrised("softplus").parameter`` and
    ``Reparametrised("sigmoid", lower=a, upper=b).parameter`` (from
    ``gauss_flows_maps.reparam``) store a constrained value in an
    unconstrained space, and :func:`frozen` hides a value from gradients.
    A wrapped field is reconstituted by ``paramax.unwrap`` at RHS time —
    :meth:`sesmax_core.Model.build_terms` and
    :meth:`sesmax_core.Model.diagnose` both call it — so model code always
    sees the constrained value and never needs to know about the wrapper.

    Gradients of a wrapped field are taken **with respect to the
    unconstrained value**, not the constrained one. For a viscosity
    stored through ``Reparametrised("softplus")``, ``nu = softplus(r)``,
    the gradient lands on ``r``, so an optimiser stepping it can never
    drive ``nu`` negative. Chain-rule factors (``sigmoid(r)`` for
    ``softplus``) mean the
    magnitudes differ from those of an unwrapped parameterisation; that
    is the point, and optimiser learning rates should be set accordingly.

    Example::

        softplus = Reparametrised("softplus")
        params = MyParams(lateral_viscosity=softplus.parameter(100.0))
        paramax.unwrap(params).lateral_viscosity  # 100.0
    """


class PhysConsts(eqx.Module):
    """Base class for a model's physical constants.

    A physical constant (gravity, ``f0``, ``beta``, a planet's rate of rotation,
    a mean depth) is an array leaf, so ``jax.grad`` reaches it and a
    jitted step does not retrace when only its value changes. Declare each one
    with ``eqx.field(converter=jnp.asarray, default=...)``: the converter turns
    a Python float into a weakly typed array, which takes the dtype of the array
    it multiplies, as the float did. The array is created at the precision in
    force when the model is built, as the parameters are.

    A value that sets a shape or a branch (a number of layers, a boundary
    condition) stays ``eqx.field(static=True)``, and so does a value the grid
    was built from (a planet's radius): no step reads it from the constants,
    so as a leaf its gradient would be silently zero. Rebuild the model to
    change it.

    "Constant" means fixed in time, not frozen to an optimiser: wrap a constant
    with :func:`frozen` to hide it from gradients.
    """


class Diagnostics(eqx.Module):
    """Base class for on-demand diagnostic quantities.

    Computed from a model state via ``model.diagnose(state)``.
    """

    def invariants(self) -> dict[str, Array]:
        """Conserved quantities this model advertises for drift tracking.

        Maps an invariant name to a scalar (or per-layer vector) that is
        *conserved* by the continuous dynamics — mass, total energy,
        potential enstrophy, PV Casimirs, momentum, … — so a monitor can
        track the relative drift ``(I(t) - I(0)) / I(0)`` over a run without
        knowing model specifics (see
        :class:`sesmax_experiment.monitor.ConservationDriftMonitor`).

        The base implementation returns an empty dict; models override it to
        expose the invariants their ``Diagnostics`` subclass carries. Whether
        a given invariant is *exactly* conserved depends on the scheme (e.g.
        the Arakawa Jacobian conserves energy/enstrophy up to time-truncation
        error; finite-volume upwind PV advection conserves mass to machine
        precision but dissipates energy/enstrophy implicitly), so callers
        should treat non-mass invariants as drift signals, not zero targets.

        Returns:
            Mapping from invariant name to its current value. Empty by
            default.
        """
        return {}


def frozen(value: ArrayLike) -> NonTrainable:
    """Hide a parameter from gradients while keeping it a runtime value.

    The leaf stays in the pytree but is cut out of the backward pass,
    so it behaves like an ``eqx.field(static=True)`` constant without
    having to be hashable or known at trace time. Its gradient comes
    back as exact zero rather than being absent.

    Args:
        value: The value to freeze.

    Returns:
        A ``NonTrainable`` wrapper that unwraps to ``value``.
    """
    return NonTrainable(jnp.asarray(value))


def as_parameter(value: ArrayLike | Parameterize | NonTrainable) -> Any:
    """Coerce a factory argument into a ``Params`` leaf.

    Model factories take plain numbers and convert them with
    ``jnp.asarray``, which cannot convert a paramax wrapper — so
    ``BarotropicQG.create(lateral_viscosity=leaf)``, with ``leaf`` from
    ``Reparametrised("softplus").parameter(100.0)``, would fail, and a
    constrained model could only be built by surgery with ``eqx.tree_at``.
    Wrappers are passed through untouched; everything else is converted as
    before.

    Args:
        value: A number, array, or paramax wrapper.

    Returns:
        The wrapper unchanged, or ``jnp.asarray(value)``.
    """
    if isinstance(value, AbstractUnwrappable):
        return value
    return jnp.asarray(value)


def trainable_mask(tree: PyTree) -> PyTree:
    """Boolean pytree marking which leaves an optimiser may update.

    ``NonTrainable`` removes a leaf from the *backward* pass, so its
    gradient is exact zero — but a zero gradient is not the same as no
    update. A decoupled-weight-decay optimiser such as ``optax.adamw``
    computes its update from the parameter value as well as the
    gradient, so applying one to a whole model still drifts a
    :func:`frozen` constant. Pass this mask to ``optax.masked`` (or use
    it with ``eqx.partition``) to leave those leaves genuinely alone.

    Args:
        tree: Any pytree, typically a model.

    Returns:
        A pytree of the same structure whose leaves are ``True`` for
        trainable leaves and ``False`` under a ``NonTrainable`` or a
        ``Covariates`` (known data, never a parameter).

    Example::

        optimiser = optax.masked(optax.adamw(1e-3), trainable_mask(model))
    """

    def mark(leaf: Any) -> Any:
        if isinstance(leaf, NonTrainable | Covariates):
            return jtu.tree_map(lambda _: False, leaf)
        # ``False`` for anything an optimiser cannot update, not just
        # for frozen leaves. A ``Parameterize`` keeps its transform as
        # an ordinary pytree leaf, so a model that mixes a
        # ``Reparametrised`` leaf with ``frozen()`` would otherwise hand
        # ``optax.adamw`` a function to initialise state for.
        return eqx.is_array(leaf)

    return jtu.tree_map(
        mark, tree, is_leaf=lambda x: isinstance(x, NonTrainable | Covariates)
    )
