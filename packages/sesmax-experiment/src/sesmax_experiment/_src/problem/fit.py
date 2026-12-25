"""A fit watched as a run is: an iteration of a minimiser is a chunk.

A minimiser of ``J(w)`` is a loop with a state, ``(w_i, s_i) -> (w_{i+1},
s_{i+1})``, where ``s_i`` is its memory (a quasi-Newton approximation of the
Hessian, a trust-region radius). Stepped from the host, each iteration is a
chunk: the monitors of ``sesmax_experiment.monitor`` are asked with the problem
as the model, an :class:`Iterate` as the state and a ``ChunkInfo`` whose index
is the iteration, a ``MetricWriter`` writes a line of numbers, and a
:class:`FitCheckpointing` writes ``(w_i, s_i)``, so that a fit continued from its
checkpoint is the uninterrupted one.
"""

from __future__ import annotations

import dataclasses
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import optimistix as optx
from jaxtyping import Array, Bool, Float, PyTree
from pipekit_ops import Operator

from sesmax_experiment._src.monitor.protocol import ChunkInfo, MonitorVerdict
from sesmax_experiment._src.run.frame import ChunkFrame, RunStopped
from sesmax_experiment._src.sim.record import HealthRecord


class Iterate(eqx.Module):
    """One iteration of a fit: the control, the minimiser's memory, the cost.

    Attributes:
        index: The number of iterations taken.
        white: ``w_i``, the whitened control.
        solver_state: ``s_i``, the minimiser's state; a fit continued from
            ``w_i`` alone is another fit.
        cost: ``J(w_i)``.
        gradient_norm: ``||grad J(w_i)||``.
        n_obs: ``N_y`` of the problem, so ``J / (N_y / 2)`` can be read.
    """

    index: int = eqx.field(static=True)
    white: Float[Array, " control"]
    solver_state: PyTree
    cost: Float[Array, ""]
    gradient_norm: Float[Array, ""]
    n_obs: int = eqx.field(static=True)


@dataclasses.dataclass(frozen=True)
class FitCheckpointing:
    """Writes ``(w_i, s_i)`` of a fit when ``due`` says, under ``directory``.

    Each checkpoint is written under a partial name and renamed to its own
    (``fit-000190.eqx``), so a checkpoint on disk is whole. :meth:`latest`
    reads the newest back into the structure of an iterate.

    Args:
        due: When to write, as ``every_chunks(50)``; an iteration is a chunk.
        directory: Where.
    """

    due: Operator
    directory: Path

    def write(self, iterate: Iterate) -> Path:
        """Write one iterate; returns its path."""
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / f"fit-{iterate.index:06d}.eqx"
        partial = path.with_suffix(".partial")
        with partial.open("wb") as file:
            eqx.tree_serialise_leaves(file, (jnp.asarray(iterate.index), iterate))
        partial.rename(path)
        return path

    def latest(self, like: Iterate) -> Iterate | None:
        """The newest checkpoint, read into the structure of ``like``, or ``None``.

        Args:
            like: An iterate of the same fit, such as ``Minimise.initial``'s.
        """
        paths = sorted(self.directory.glob("fit-*.eqx"))
        if not paths:
            return None
        index = int(paths[-1].stem.removeprefix("fit-"))
        template = dataclasses.replace(like, index=index)
        with paths[-1].open("rb") as file:
            _, iterate = eqx.tree_deserialise_leaves(file, (jnp.asarray(0), template))
        return iterate


_TAGS: frozenset[object] = frozenset()


def _cost_fn(problem: Any) -> Any:
    """``J`` in the form optimistix's solvers step: ``(f, aux)`` of ``(w, args)``."""

    def fn(white: Array, args: Any) -> tuple[Array, None]:
        del args
        return problem.cost(white), None

    return fn


@eqx.filter_jit
def _value_and_grad(problem: Any, white: Array) -> tuple[Array, Array]:
    return jax.value_and_grad(problem.cost)(white)


@eqx.filter_jit
def _advance(
    problem: Any, solver: optx.AbstractMinimiser, white: Array, state: PyTree
) -> tuple[Array, PyTree, Array, Array]:
    """The iterate after one step, and whether the solver is done and successful."""
    fn = _cost_fn(problem)
    new_white, new_state, _ = solver.step(fn, white, None, {}, state, _TAGS)
    # optimistix asks to terminate with the iterate before the step
    done, result = solver.terminate(fn, white, None, {}, new_state, _TAGS)
    return new_white, new_state, done, result == optx.RESULTS.successful


def initial_iterate(
    problem: Any,
    solver: optx.AbstractMinimiser,
    white: Float[Array, " control"] | None = None,
) -> Iterate:
    """The minimiser's state at ``white`` (``w = 0`` by default), before a step.

    A fit started here from the ``w_i`` of another fit has none of that fit's
    memory, so it is another fit.
    """
    white = jnp.zeros(problem.size) if white is None else jnp.asarray(white)
    fn = _cost_fn(problem)
    f_struct = jax.ShapeDtypeStruct((), white.dtype)
    state = solver.init(fn, white, None, {}, f_struct, None, _TAGS)
    cost, gradient = _value_and_grad(problem, white)
    return Iterate(
        index=0,
        white=white,
        solver_state=state,
        cost=cost,
        gradient_norm=jnp.linalg.norm(gradient),
        n_obs=problem.count,
    )


def _finite(iterate: Iterate) -> bool:
    """Whether the cost and the control of ``iterate`` are finite."""
    return bool(jnp.isfinite(iterate.cost) & jnp.all(jnp.isfinite(iterate.white)))


def _combine(verdicts: dict[str, MonitorVerdict]) -> tuple[str | None, bool, bool]:
    """The reason to stop, if any monitor asks, whether the state is good, and whether
    the fit has reached what it was for."""
    asking = {name: v for name, v in verdicts.items() if v.terminate}
    if not asking:
        return None, False, False
    reason = "; ".join(f"{name}: {v.reason}" for name, v in asking.items())
    return (
        reason,
        all(v.resumable for v in asking.values()),
        all(v.complete for v in asking.values()),
    )


def best_iterate(monitors: Sequence[Any], last: Iterate) -> Iterate:
    """The iterate that a monitor kept as the best, or the last one.

    Raises:
        ValueError: If more than one monitor kept one.
    """
    kept = [each for m in monitors if (each := getattr(m, "best", None)) is not None]
    if len(kept) > 1:
        raise ValueError("a fit takes one monitor that keeps the best iterate")
    return kept[0] if kept else last


def stepped_minimise(
    problem: Any,
    solver: optx.AbstractMinimiser,
    *,
    max_steps: int,
    monitors: Sequence[Any] = (),
    record: Any = None,
    checkpointing: FitCheckpointing | None = None,
    start: Iterate | None = None,
) -> tuple[Iterate, Bool[Array, ""]]:
    """Minimise ``J`` an iteration at a time, from the host.

    The loop is optimistix's own (``init``, then ``step`` and ``terminate``
    until it terminates or ``max_steps`` iterations are taken), so the control
    equals that of one compiled ``optx.minimise``. After each iteration every
    monitor is asked, the record gets a line and the checkpoint is written if
    due; the fit stops with ``RunStopped`` if a monitor asks, or ends here, not
    converged, if every monitor that asks says it is complete. As in
    optimistix's loop, a non-finite control stops the fit as failed, and so
    does a non-finite cost.

    Returns:
        The last iterate and whether the minimiser converged.

    Raises:
        RunStopped: If a monitor asks to stop and is not complete; its
            ``frame.state`` is the iterate, which may be continued from when
            ``resumable``.
    """
    fn = _cost_fn(problem)
    iterate = initial_iterate(problem, solver) if start is None else start

    # the record of a run, with an iteration for a chunk and its count for t
    health = None if record is None else HealthRecord(record, t1=float(max_steps))
    done, result = solver.terminate(
        fn, iterate.white, None, {}, iterate.solver_state, _TAGS
    )
    done, ok = bool(done), result == optx.RESULTS.successful
    if not _finite(iterate):
        done, ok = True, jnp.asarray(False)
    for monitor in monitors:
        monitor.on_run_start(problem, iterate, spec=None)
    while not done and iterate.index < max_steps:
        tick = time.perf_counter()
        white, state, done_, ok_ = _advance(
            problem, solver, iterate.white, iterate.solver_state
        )
        cost, gradient = _value_and_grad(problem, white)
        iterate = Iterate(
            index=iterate.index + 1,
            white=white,
            solver_state=state,
            cost=cost,
            gradient_norm=jnp.linalg.norm(gradient),
            n_obs=iterate.n_obs,
        )
        done, ok = bool(done_), ok_
        if not _finite(iterate):
            # optimistix's RESULTS.nonfinite: stop, and the fit has failed
            done, ok = True, jnp.asarray(False)
        info = ChunkInfo(
            index=iterate.index - 1,
            n_chunks=max_steps,
            t0=float(iterate.index - 1),
            t1=float(iterate.index),
            wall_seconds=time.perf_counter() - tick,
            is_snapshot=False,
        )
        verdicts = {
            monitor.name: monitor.on_chunk_end(problem, iterate, info)
            for monitor in monitors
        }
        metrics = {
            "cost": float(iterate.cost),
            "grad_norm": float(iterate.gradient_norm),
            "cost_ratio": float(iterate.cost) / (0.5 * iterate.n_obs),
        }
        for name, verdict in verdicts.items():
            metrics.update(
                {f"{name}.{k}": float(v) for k, v in verdict.metrics.items()}
            )
        frame = ChunkFrame(state=iterate, info=info, metrics=metrics)
        if health is not None:
            health(frame)
        if checkpointing is not None and checkpointing.due(frame):
            checkpointing.write(iterate)
        reason, resumable, complete = _combine(verdicts)
        if complete:
            break
        if reason is not None:
            for monitor in monitors:
                monitor.on_run_end(problem, iterate, ok=False)
            raise RunStopped(reason, frame, resumable=resumable)
    converged = jnp.asarray(done) & ok
    for monitor in monitors:
        monitor.on_run_end(problem, iterate, ok=bool(converged))
    return iterate, converged
