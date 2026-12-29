"""The model contract of systemax, with the forward model of a pipekit cycle."""

from __future__ import annotations

from typing import Any

import diffrax as dfx
import systemax.core
from integrix.march import DiffraxForwardModel
from systemax.core import RightHandSide


__all__ = ["Model", "TermModel"]


class Model(systemax.core.Model):
    """The contract every sesmax model keeps, so that one solver runs them all.

    It is `systemax.core.Model` with :meth:`as_forward_model`: diffrax,
    ``jax.grad`` and the assimilation libraries (vardax, filterax) see this
    interface and never the model behind it.

    Subclasses must implement:
        - ``vector_field``: the right-hand side of the ODE/PDE
        - ``apply_boundary_conditions``: boundary enforcement

    Constrained parameters (built with ``gauss_flows_maps.reparam``'s
    ``Reparametrised(...).parameter``) are unwrapped on the way into
    ``vector_field`` and ``diagnose``, so a constrained model behaves exactly
    like its plain equivalent however it is called. Unwrapping happens per call
    so that gradients flow to the *stored* unconstrained values.
    """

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
            vector_field=RightHandSide(self), dt=dt, dt0=dt0, **settings
        )


class TermModel(systemax.core.TermModel, Model):
    """A :class:`Model` whose right-hand side is an assembled :class:`Term` tree.

    It is `systemax.core.TermModel` with :meth:`Model.as_forward_model`. A tree
    that mixes explicit and implicit summands gives a :class:`diffrax.MultiTerm`,
    so an IMEX solver can route each term through the appropriate stage.

    ``apply_boundary_conditions`` is a pass-through; override it to enforce
    boundary conditions.

    Args:
        terms: The assembled right-hand-side term tree.

    Example::

        rhs = AdvectionTerm(grid) + diffusivity * DiffusionTerm(grid)
        model = MyTermModel(terms=rhs)
        sol = model.integrate(state0, t0=0.0, t1=1.0, dt=0.01)
    """
