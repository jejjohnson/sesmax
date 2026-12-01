"""Base model contract for all sesmax models."""

from __future__ import annotations

import abc
import functools
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import diffrax as dfx
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.tree_util as jtu
import paramax
from integrix.march import DiffraxForwardModel
from jaxtyping import PyTree


if TYPE_CHECKING:
    from sesmax_core._src.terms import Term


#: Contract methods that read model parameters, and so must see them
#: unwrapped. :meth:`Model.__init_subclass__` wraps whichever of
#: these a subclass defines.
_UNWRAPPED_METHODS = ("vector_field", "diagnose", "apply_boundary_conditions")


def _unwrapping(implementation: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap a contract method so it runs against unwrapped parameters."""

    @functools.wraps(implementation)
    def wrapper(self, *args: Any, **kwargs: Any) -> Any:
        # Call the raw implementation on the unwrapped model rather
        # than the method, which would re-enter this wrapper.
        return implementation(paramax.unwrap(self), *args, **kwargs)

    wrapper._somax_unwrapping = True
    return wrapper


class _ModelVectorField(eqx.Module):
    """A model's right-hand side, as a pytree the transforms can see through.

    A closure would hide the model's leaves from ``eqx.filter_grad``, and as a
    new function in every call it would miss diffrax's compile cache.
    """

    model: Any

    def __call__(self, t: float, state: PyTree, args: PyTree | None = None) -> PyTree:
        model = paramax.unwrap(self.model)
        state = model.apply_boundary_conditions(state)
        return model.vector_field(t, state, args)


class _SaveWithBoundaries(eqx.Module):
    """A diffrax ``SaveAt(fn=...)`` that sees the state's boundary conditions."""

    model: Any
    fn: Callable[[Any, PyTree, Any], PyTree]

    def __call__(self, t: Any, state: PyTree, args: Any) -> PyTree:
        state = paramax.unwrap(self.model).apply_boundary_conditions(state)
        return self.fn(t, state, args)


def _with_boundaries(saveat: dfx.SaveAt, model: Any) -> dfx.SaveAt:
    """``saveat``, saving states with the model's boundary conditions."""

    def wrap(sub: dfx.SubSaveAt) -> dfx.SubSaveAt:
        return eqx.tree_at(lambda s: s.fn, sub, _SaveWithBoundaries(model, sub.fn))

    subs = jtu.tree_map(
        wrap, saveat.subs, is_leaf=lambda x: isinstance(x, dfx.SubSaveAt)
    )
    return eqx.tree_at(
        lambda s: s.subs, saveat, subs, is_leaf=lambda x: x is None or x is saveat.subs
    )


# These adjoints solve for the final state alone, and refuse a ``SaveAt(fn=...)``.
_BARE_SAVE = (dfx.ImplicitAdjoint, dfx.BacksolveAdjoint)


def _as_time(t: Any) -> Any:
    """A time as an array, so that a new one does not compile again.

    diffrax holds a Python number static, and compiles once per value.
    """
    if t is None or eqx.is_array(t):
        return t
    return jnp.asarray(t, dtype=jnp.result_type(float))


class Model(eqx.Module):
    """Abstract base class defining the sesmax model contract.

    All sesmax models follow this interface for interoperability with
    diffrax, ``jax.grad``, and downstream tools like fourdvarjax.

    Subclasses must implement:
        - ``vector_field``: the right-hand side of the ODE/PDE
        - ``apply_boundary_conditions``: boundary enforcement

    Constrained parameters (built with ``gauss_flows_maps.reparam``'s
    ``Reparametrised(...).parameter``) are unwrapped
    on the way into ``vector_field`` and ``diagnose``, so a constrained
    model behaves exactly like its plain equivalent however it is
    called — through ``integrate``, through ``build_terms``, or by
    evaluating the right-hand side directly, which is what the
    differentiable-model tooling does. Unwrapping happens per call
    rather than once up front so that gradients flow to the *stored*
    unconstrained values, and it is a no-op for a model whose
    parameters are plain arrays.
    """

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        for name in _UNWRAPPED_METHODS:
            implementation = cls.__dict__.get(name)
            if implementation is None or getattr(
                implementation, "_somax_unwrapping", False
            ):
                continue
            setattr(cls, name, _unwrapping(implementation))

    @abc.abstractmethod
    def vector_field(
        self, t: float, state: PyTree, args: PyTree | None = None
    ) -> PyTree:
        """Compute the right-hand side (tendency) of the ODE/PDE.

        This method is diffrax-compatible and can be wrapped in an
        ``ODETerm`` for time integration.
        """
        ...

    @abc.abstractmethod
    def apply_boundary_conditions(self, state: PyTree) -> PyTree:
        """Apply boundary conditions to the state."""
        ...

    def build_terms(self) -> dfx.AbstractTerm:
        """Build diffrax term(s) for integration.

        The default wraps ``vector_field`` in an ``ODETerm``, applying
        boundary conditions to the state before each RHS evaluation.
        Override for SDE (``MultiTerm``) or IMEX splitting.

        Constrained parameters are reconstituted per evaluation — see
        the class docstring.
        """
        return dfx.ODETerm(_ModelVectorField(self))

    def integrate(
        self,
        state0: PyTree,
        t0: float,
        t1: float,
        dt: float,
        **kw,
    ) -> dfx.Solution:
        """Forward integration using diffrax.

        Boundary conditions are applied to ``state0`` before starting,
        enforced at every RHS evaluation via ``build_terms``, and applied to
        every state that is saved, so ``diagnose`` may read the ghost cells of
        what this returns. Between two steps the integrator does not apply them.

        Repeated calls compile once: with the same model structure, state
        shapes, solver and controller, a call at other times or with other
        values of the parameters reuses the compiled solve.

        Args:
            state0: Initial state.
            t0: Start time.
            t1: End time.
            dt: Initial time step.
            **kw: Passed to ``diffrax.diffeqsolve``. Supports
                ``solver``, ``saveat``, ``stepsize_controller``.
        """
        state0 = self.apply_boundary_conditions(state0)
        solver = kw.pop("solver", dfx.Tsit5())
        saveat = kw.pop("saveat", dfx.SaveAt(t1=True))
        stepsize_controller = kw.pop("stepsize_controller", dfx.ConstantStepSize())
        bare_save = isinstance(kw.get("adjoint"), _BARE_SAVE)
        solution = dfx.diffeqsolve(
            terms=self.build_terms(),
            solver=solver,
            t0=_as_time(t0),
            t1=_as_time(t1),
            dt0=_as_time(dt),
            y0=state0,
            saveat=saveat if bare_save else _with_boundaries(saveat, self),
            stepsize_controller=stepsize_controller,
            **kw,
        )
        if bare_save:
            filled = jax.vmap(self.apply_boundary_conditions)(solution.ys)
            solution = eqx.tree_at(lambda s: s.ys, solution, filled)
        return solution

    def step(
        self,
        state: PyTree,
        dt: float,
        *,
        t0: float = 0.0,
        **kw,
    ) -> PyTree:
        """Advance ``state`` by one increment ``dt`` and return the new state.

        This is the stepping primitive of the
        :class:`pipekit_cycle.ForwardModel` contract. A model supplies
        ``step`` and :attr:`state_signature` directly; the third protocol
        member — a default ``dt`` — is an adapter concern (a bare model
        has no inherent step size), so full ``ForwardModel`` conformance
        is provided by the :mod:`sesmax_core.operators` Operator wrapper, which
        carries ``dt`` alongside the model. None of this imports pipekit:
        the model is usable by ``pipekit_cycle.Cycle`` and by
        data-assimilation libraries (vardax, filterax) purely
        structurally.

        Unlike :meth:`integrate`, which returns a diffrax ``Solution``
        carrying a leading time axis, ``step`` returns a bare state
        pytree with the same structure as ``state``.

        Args:
            state: Current state pytree.
            dt: Increment to advance by. Used as both the integration
                window (``t0 -> t0 + dt``) and the initial solver step.
            t0: Absolute start time of the step. Autonomous models can
                ignore it; models with time-dependent forcing should
                thread it through. Defaults to ``0.0``.
            **kw: Forwarded to :meth:`integrate` (e.g. ``solver``,
                ``stepsize_controller``).

        Returns:
            The state advanced to ``t0 + dt``.
        """
        sol = self.integrate(
            state,
            t0=t0,
            t1=t0 + dt,
            dt=dt,
            saveat=dfx.SaveAt(t1=True),
            **kw,
        )
        # ``SaveAt(t1=True)`` stacks a length-1 leading time axis onto
        # every leaf; drop it to recover a bare state pytree.
        return jtu.tree_map(lambda leaf: leaf[-1], sol.ys)

    def as_forward_model(
        self, *, dt: float, dt0: float, **settings: Any
    ) -> DiffraxForwardModel:
        """This model as an ``integrix.march.DiffraxForwardModel``.

        That object holds the solver, step controller, adjoint and step budget
        in one place, and satisfies ``pipekit_cycle.ForwardModel``. Its
        ``as_dynamics()`` gives the ``(state, t0, t1)`` form filterax uses. The
        model's boundary conditions and constrained parameters are handled as
        they are in :meth:`build_terms`.

        It differs from :meth:`step` in two ways. Its ``step`` integrates over
        ``[0, dt]``, so a model with time-dependent forcing needs
        ``as_dynamics()``. It also doesn't fill boundaries on the state it is
        given or returns, only in each evaluation of the right-hand side; apply
        ``model.apply_boundary_conditions`` to both to match :meth:`step` exactly.

        Args:
            dt: Window length that a cycle reads.
            dt0: Integrator step.
            **settings: Passed to ``DiffraxForwardModel``: ``solver``,
                ``stepsize_controller``, ``adjoint``, ``max_steps``, and
                ``diffusion`` with ``sde_key`` for an SDE. Use
                ``adjoint=diffrax.DirectAdjoint()`` for a solver that
                differentiates in forward mode.

        Returns:
            The forward model.

        Raises:
            ValueError: If :meth:`build_terms` gives anything but one
                ``ODETerm``, as an IMEX split or an SDE does. A
                ``DiffraxForwardModel`` holds one vector field, so it would
                silently advance stiff terms explicitly or drop the noise.
                Use :meth:`integrate` for those.

        Examples:
            A window through the forward model equals ``Model.step``:

            >>> import jax.numpy as jnp
            >>> from sesmax_testing import L96State, Lorenz96
            >>> model = Lorenz96.create(F=8.0)
            >>> state = L96State(x=jnp.linspace(-2.0, 2.0, 12))
            >>> forward = model.as_forward_model(dt=0.05, dt0=0.05)
            >>> final = forward.step(state, 0.05)
            >>> bool(jnp.allclose(final.x, model.step(state, 0.05).x))
            True

            The form filterax uses:

            >>> dynamics = forward.as_dynamics()
            >>> dynamics(state, 0.0, 0.05).x.shape
            (12,)
        """
        if not isinstance(self.build_terms(), dfx.ODETerm):
            raise ValueError(
                "as_forward_model: build_terms() does not give one ODETerm, and a "
                "DiffraxForwardModel holds one vector field. Use integrate() with "
                "the solver these terms need instead."
            )
        return DiffraxForwardModel(
            vector_field=_ModelVectorField(self), dt=dt, dt0=dt0, **settings
        )

    def diagnose(self, state: PyTree) -> PyTree:
        """Compute on-demand diagnostics from state.

        Override to return a ``Diagnostics`` instance.

        Overrides receive an already-unwrapped model, because callers
        reach this through :meth:`diagnostics`. Calling ``diagnose``
        directly on a model with constrained parameters is a mistake;
        it raises rather than returning a wrong number, since arithmetic
        on a ``paramax`` wrapper is a type error.
        """
        return {}

    def diagnostics(self, state: PyTree) -> PyTree:
        """Diagnostics with constrained parameters reconstituted.

        The entry point to prefer over :meth:`diagnose`: it applies
        ``paramax.unwrap`` first, so a model carrying wrapped
        parameters reports the same diagnostics as the equivalent model
        carrying plain arrays. A no-op for unwrapped models.

        Somax's own monitors and runners spell this out as
        ``paramax.unwrap(model).diagnose(state)`` instead, because they
        accept any object exposing ``diagnose`` rather than requiring a
        ``Model``.
        """
        return paramax.unwrap(self).diagnose(state)

    @property
    def state_signature(self) -> None:
        """No named-dimension signature — sesmax states are bare pytrees.

        Part of the :class:`pipekit_cycle.ForwardModel` contract (``step``,
        ``dt``, ``state_signature``). ``None`` means the model does not
        advertise a shape/dtype signature; structural, no pipekit import.
        Override to return a ``pipekit_ops.Signature`` if a model tracks named
        dimensions.
        """
        return None


class TermModel(Model):
    """A :class:`Model` whose RHS is an assembled :class:`Term` tree.

    Instead of hand-writing ``vector_field``, a ``TermModel`` carries a
    composed term (a :class:`~sesmax_core._src.terms.Sum` of physics
    contributions). ``vector_field`` evaluates the tree, and
    ``build_terms`` delegates to
    :func:`~sesmax_core._src.terms.build_diffrax_terms`, which returns a
    :class:`diffrax.MultiTerm` when the tree mixes explicit and implicit
    summands — so an IMEX solver can route each physics term through the
    appropriate stage.

    Subclasses still own ``apply_boundary_conditions``. The base
    implementation here is a pass-through; override it to enforce BCs.

    Args:
        terms: The assembled right-hand-side term tree.

    Example::

        rhs = AdvectionTerm(grid) + diffusivity * DiffusionTerm(grid)
        model = MyTermModel(terms=rhs)
        sol = model.integrate(state0, t0=0.0, t1=1.0, dt=0.01)
    """

    terms: Term

    def vector_field(
        self, t: float, state: PyTree, args: PyTree | None = None
    ) -> PyTree:
        """Evaluate the assembled term tree at ``(t, state, args)``."""
        return self.terms(t, state, args)

    def apply_boundary_conditions(self, state: PyTree) -> PyTree:
        """Pass-through by default; override to enforce boundary conditions."""
        return state

    def build_terms(self) -> dfx.AbstractTerm:
        """Build IMEX-aware diffrax terms from the term tree.

        Boundary conditions are applied before each term-tree evaluation,
        mirroring :meth:`Model.build_terms`. The explicit / implicit
        split (when present) is preserved so an IMEX solver integrates
        each part with the appropriate stage.
        """
        from sesmax_core._src.terms import build_diffrax_terms

        model = paramax.unwrap(self)
        return build_diffrax_terms(
            model.terms, state_fn=model.apply_boundary_conditions
        )
