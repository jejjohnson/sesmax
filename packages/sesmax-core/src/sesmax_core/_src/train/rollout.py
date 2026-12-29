"""Jit-native rollouts and the rollout loss for training sesmax models.

Two ways to step a sesmax model many times, for two different jobs::

    host side (CLI runs, monitors between chunks)     in jit / grad (training, DA)
    ──────────────────────────────────────────         ────────────────────────────
    pipekit_cycle.Cycle                                pipekit_jax.Rollout / ScanCycle
    Python `for` loop: inspect state between          one `jax.lax.scan`: compile time
    steps, log, checkpoint, abort                      and program size flat in n_steps

Under ``jit`` a ``Cycle`` unrolls: the traced program, compile time and
memory grow linearly with the number of steps. That is fine for the CLI
(each chunk is jitted separately; the loop itself stays on the host) and
wrong for anything differentiated end to end. `rollout` and `rollout_loss`
are the jit-native path.

`rollout` carries the number of the step beside the state: every step
integrates from its own time ``tₙ`` (``model.step(state, dt, t0=tₙ)``), so
time-dependent forcing is evaluated at the right time — unlike a bare
``ForwardModel`` rollout, which restarts each substep from the same ``t0``.

The adjoint of each step's solve decides which derivatives a rollout has.
Diffrax's default, ``RecursiveCheckpointAdjoint``, gives reverse mode only,
which a gradient of a cost needs. ``DirectAdjoint`` gives reverse and forward
mode, which Gauss-Newton, Levenberg-Marquardt, Hessian-vector products and
the implicit gradient of a bilevel problem need.
Pass it as ``adjoint=`` to `rollout` or `rollout_loss`, either as a diffrax
adjoint or as a spec that `integrix.adjoint.to_diffrax_adjoint` resolves.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
from integrix.adjoint import to_diffrax_adjoint
from jaxtyping import Array, PyTree
from pipekit_jax import JaxOperator, Rollout

from sesmax_core._src.model import Model


class ModelStep(JaxOperator):
    """One model step as a carrier-only operator: ``(t, s) ↦ (t + Δt, step(s))``.

    The model is a field, so every leaf of the model (term coefficients,
    physical constants, the weights of an ``OperatorTerm`` closure) is a
    leaf of the step and reachable by ``eqx.filter_grad``.

    Args:
        model: A sesmax model (anything with ``step(state, dt, t0=...)``).
        dt: Step size.
        adjoint: The adjoint of each step's solve, a diffrax adjoint or a
            spec that `integrix.adjoint.to_diffrax_adjoint` resolves.
            ``None`` passes nothing, so the model's solve keeps its default
            (diffrax's ``RecursiveCheckpointAdjoint``, reverse mode only).
    """

    # The model holds grids and finitevolX operators: no JSON form.
    forbid_in_yaml: ClassVar[bool] = True

    model: Any
    dt: float = eqx.field(static=True)
    adjoint: Any = eqx.field(static=True, default=None)

    def _apply(self, carrier: tuple[Array, PyTree]) -> tuple[Array, PyTree]:
        t, state = carrier
        return t + self.dt, self.advance(state, self.dt, t)

    def advance(self, state: PyTree, dt: float | Array, t: Array) -> PyTree:
        """The state one step of ``dt`` after ``t``."""
        if self.adjoint is None:
            return self.model.step(state, dt, t0=t)
        adjoint = to_diffrax_adjoint(self.adjoint)
        return self.model.step(state, dt, t0=t, adjoint=adjoint)

    def get_config(self) -> dict[str, Any]:
        """Debug config: the model class, the step size and the adjoint."""
        adjoint = None if self.adjoint is None else type(self.adjoint).__name__
        return {
            "model_class": type(self.model).__name__,
            "dt": self.dt,
            "adjoint": adjoint,
        }


class _CountedStep(JaxOperator):
    """The step of `rollout`: ``(n, s) ↦ (n + 1, step(s))``, at tₙ = t₀ + n Δt.

    Adding Δt to a single-precision clock n times adds n roundings, all of one
    sign for most Δt. A count is exact, so tₙ is rounded once. A solve from tₙ to
    tₙ₊₁ goes between the two as they are stored, so the solves add up to the whole
    window. A model with a ``step`` of its own gets Δt as it was given.
    """

    forbid_in_yaml: ClassVar[bool] = True

    step: ModelStep
    t0: Array

    def _apply(self, carrier: tuple[Array, PyTree]) -> tuple[Array, PyTree]:
        count, state = carrier
        # tₙ and tₙ₊₁
        start = self.t0 + count * self.step.dt
        end = self.t0 + (count + 1) * self.step.dt
        solves = getattr(type(self.step.model), "step", None) is Model.step
        dt = end - start if solves else self.step.dt
        return count + 1, self.step.advance(state, dt, start)


def rollout(
    model: Any,
    state0: PyTree,
    *,
    dt: float,
    n_steps: int,
    save_every: int = 1,
    include_initial: bool = False,
    t0: float = 0.0,
    checkpoint: bool = False,
    adjoint: Any = None,
) -> PyTree:
    """Step ``model`` ``n_steps`` times in one ``jax.lax.scan``.

    ``sₖ = stepᵏ(s₀)``, recorded every ``save_every`` steps.

    Args:
        model: A sesmax model (``step(state, dt, t0=...)``).
        state0: Initial state.
        dt: Step size.
        n_steps: Number of steps; a multiple of ``save_every``.
        save_every: Record every ``save_every``-th state.
        include_initial: Also record ``s₀`` first.
        t0: Start time.
        checkpoint: Rematerialise each ``save_every`` block on the backward
            pass (memory O(n_steps / save_every + save_every) instead of
            O(n_steps)).
        adjoint: The adjoint of each step's solve (see the module
            docstring). ``None`` keeps the model's default, which supports
            reverse mode only; a forward-mode derivative (Gauss-Newton,
            Levenberg-Marquardt, an implicit gradient) needs
            ``diffrax.DirectAdjoint()``.

    Returns:
        The states, stacked along a new leading axis:
        ``[n_steps // save_every (+1), ...]`` per leaf.
    """
    t_start = jnp.asarray(t0, dtype=jnp.result_type(float))
    step = ModelStep(model=model, dt=dt, adjoint=adjoint)
    scan = Rollout(
        step=_CountedStep(step=step, t0=t_start),
        n_steps=n_steps,
        save_every=save_every,
        include_initial=include_initial,
        checkpoint=checkpoint,
    )
    _, trajectory = scan((jnp.asarray(0), state0))
    return trajectory


def state_mse(pred: PyTree, ref: PyTree) -> Array:
    """l(s, sʳᵉᶠ) = ∑_fields mean((s - sʳᵉᶠ)²) over the array leaves."""
    errs = jax.tree.map(lambda p, r: jnp.mean((p - r) ** 2), pred, ref)
    return sum(jax.tree.leaves(errs))


def rollout_loss(
    model: Any,
    state0: PyTree,
    ref_traj: PyTree,
    *,
    dt: float,
    stride: int = 1,
    loss: Callable[[PyTree, PyTree], Array] | None = None,
    t0: float = 0.0,
    checkpoint: bool = True,
    adjoint: Any = None,
) -> Array:
    """Mean per-snapshot loss of a rollout against a reference trajectory.

    L(θ) = (1/T) ∑ₜ l(s_{tk}(θ), sʳᵉᶠₜ),  t = 1 … T,  k = ``stride``

    where s_{tk} = stepᵗᵏ(s₀) and ``ref_traj`` holds sʳᵉᶠ₁ … sʳᵉᶠ_T stacked
    on a leading axis (s₀ excluded). Differentiate it with
    ``eqx.filter_grad(lambda m: rollout_loss(m, ...))(model)``.

    Observe the whole window, not only its end: a final-snapshot loss of a
    wave model has many local minima (a wave a full period ahead or behind
    matches as well), while a trajectory loss pins the phase.

    Args:
        model: A sesmax model (``step(state, dt, t0=...)``).
        state0: Initial state s₀.
        ref_traj: Reference states ``[T, ...]`` per leaf, one every
            ``stride`` steps after s₀.
        dt: Step size.
        stride: Steps between reference snapshots (k).
        loss: Per-snapshot loss l(state, ref_state); ``None`` is
            `state_mse`.
        t0: Start time.
        checkpoint: Rematerialise each block on the backward pass.
        adjoint: The adjoint of each step's solve, handed to `rollout`.

    Returns:
        The scalar loss L.

    Raises:
        ValueError: if ``ref_traj``'s leaves disagree on their length.
    """
    lengths = {leaf.shape[0] for leaf in jax.tree.leaves(ref_traj)}
    if len(lengths) != 1:
        raise ValueError(f"ref_traj leaves have different lengths: {sorted(lengths)}")
    (n_snapshots,) = lengths
    pred = rollout(
        model,
        state0,
        dt=dt,
        n_steps=stride * n_snapshots,
        save_every=stride,
        t0=t0,
        checkpoint=checkpoint,
        adjoint=adjoint,
    )
    per_snapshot = state_mse if loss is None else loss
    return jnp.mean(jax.vmap(per_snapshot)(pred, ref_traj))
