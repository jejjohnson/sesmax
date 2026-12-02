"""Stability as the share of an ensemble that survives a long run."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import Any

import jax
import numpy as np
from jaxtyping import Bool, Float, PyTree

from sesmax_core import Model
from sesmax_experiment._src.monitor.base import BaseMonitor
from sesmax_experiment._src.monitor.protocol import ChunkInfo, MonitorVerdict
from sesmax_experiment._src.run.chunks import run_chunks
from sesmax_experiment._src.run.frame import RunStopped
from sesmax_experiment._src.run.timeline import Timeline


# Chunks of a run whose ``chunk`` is not given: the failure times are then known
# to about a tenth of the run, in whole steps.
_DEFAULT_CHUNKS = 10


def is_finite(state: PyTree) -> bool:
    """Whether every number of a state is finite.

    Args:
        state: One member's state.

    Returns:
        ``True`` if no field holds a NaN or an infinity.

    Examples:
        >>> import jax.numpy as jnp
        >>> from sesmax_experiment.run import is_finite
        >>> (
        ...     is_finite({"x": jnp.ones(3)}),
        ...     is_finite({"x": jnp.array([1.0, jnp.nan])}),
        ... )
        (True, False)
    """
    return all(bool(np.all(np.isfinite(leaf))) for leaf in jax.tree.leaves(state))


@dataclasses.dataclass(frozen=True)
class Survival:
    """How many members of an ensemble ran to the end, and when the others failed.

    A statistic computed afterwards over the survivors alone is one over a selected
    sample: the members that failed are the ones the model handles worst, so the
    survivors' mean error, spectrum or drift is better than the ensemble's would
    have been. Report it with ``n_survived`` of ``n_members``.

    Args:
        n_survived: ``N_s``, the members that were healthy at ``t1``.
        n_members: ``N_E``, the denominator.
        failure_time: ``(N_E,)``, the end of the chunk in which each member
            failed, ``t0`` for a member that was not healthy at the start, and
            ``NaN`` for a member that survived.
        resolution: The length of a chunk: a member with failure time ``t``
            after ``t0`` failed in ``(t - resolution, t]``. The last chunk may be
            shorter.
        t1: The end of the run.
    """

    n_survived: int
    n_members: int
    failure_time: Float[np.ndarray, " member"]
    resolution: float
    t1: float

    @property
    def fraction(self) -> float:
        """``N_s / N_E``."""
        return self.n_survived / self.n_members

    @property
    def survived(self) -> Bool[np.ndarray, " member"]:
        """``(N_E,)``, whether each member survived."""
        return np.isnan(self.failure_time)

    def __str__(self) -> str:
        return (
            f"{self.n_survived} of {self.n_members} members survived to t={self.t1:g}"
        )


class _Healthy(BaseMonitor):
    """Fail a member whose state is not healthy."""

    name = "healthy"

    def __init__(self, is_healthy: Callable[[PyTree], bool]) -> None:
        self.is_healthy = is_healthy

    def on_chunk_end(self, model: Any, state: Any, info: ChunkInfo) -> MonitorVerdict:
        if self.is_healthy(state):
            return MonitorVerdict()
        return MonitorVerdict(terminate=True, reason="the state is not healthy")


def _chunk_length(t0: float, t1: float, dt: float, chunk: float | None) -> float:
    """A chunk of whole steps of ``dt``, so that each step is the one asked for."""
    run = t1 - t0
    if dt <= 0 or dt > run * (1 + 1e-9):
        raise ValueError(f"dt must be positive and at most the run {run:g}; got {dt:g}")
    if chunk is None:
        return dt * max(1, round(run / dt / _DEFAULT_CHUNKS))
    chunk = float(chunk)
    ratio = chunk / dt
    if abs(ratio - round(ratio)) > 1e-9 * max(1.0, ratio):
        raise ValueError(
            f"chunk must be a whole number of steps of dt={dt:g}; got {chunk:g}"
        )
    return chunk


def survival_fraction(
    model: Model,
    ensemble: PyTree,
    *,
    t1: float,
    dt: float,
    t0: float = 0.0,
    chunk: float | None = None,
    is_healthy: Callable[[PyTree], bool] = is_finite,
    **integrate_kwargs: Any,
) -> Survival:
    """Run an ensemble of initial states and count the members that stay healthy.

    One trajectory that runs to the end says little about stability; the share of
    an ensemble that does, with its denominator, says more. The ensemble is one
    run of :func:`run_chunks` with ``members=``: each chunk is one compiled call
    mapped over the members, solved with ``throw=False``, and after each chunk
    every member still alive is checked with ``is_healthy``. A member fails if its
    solve does not succeed or its state is not healthy; it is then held and the
    others go on. Its failure time is the end of the chunk in which it failed, so
    it is known to the length of a chunk. A member that is not healthy at ``t0``
    fails there, with failure time ``t0``.

    A ``guard_*`` in a tendency raises through ``equinox.error_if``, and under
    ``vmap`` that error ends every member at once. Run with ``EQX_ON_ERROR=nan``
    in the environment (read when equinox is imported) so that a guard turns its
    member's state to NaN instead, and the member fails alone.

    The survivors are a selected sample: a statistic computed over them alone
    describes the members the model handled best, and must be reported with the
    denominator (see :class:`Survival`).

    Args:
        model: The model.
        ensemble: The initial states, with the members on the leading axis of
            every field. One state is not an ensemble: its first axis would be
            read as the members.
        t1: The end of the run.
        dt: The time step.
        t0: The start of the run.
        chunk: The time between two checks, which is the resolution of the
            failure times; a whole number of steps of ``dt``. By default about a
            tenth of the run, rounded to whole steps and at least one step.
        is_healthy: Whether one member's state, on the host, is healthy; by
            default whether it is finite.
        **integrate_kwargs: Passed to ``Model.integrate`` (``solver``,
            ``stepsize_controller``, …).

    Returns:
        The survivors, the denominator and the failure times.

    Raises:
        ValueError: If ``dt`` is not positive or exceeds the run, or ``chunk`` is
            not a whole number of steps of ``dt``.

    Examples:
        >>> import jax.numpy as jnp
        >>> from sesmax_testing import L96State, Lorenz96
        >>> from sesmax_experiment.run import survival_fraction
        >>> model = Lorenz96.create(F=8.0)
        >>> x = 8.0 + jnp.sin(jnp.arange(4.0))[:, None] + jnp.zeros((4, 12))
        >>> result = survival_fraction(
        ...     model,
        ...     L96State(x=x.at[2, 0].set(jnp.nan)),
        ...     t1=1.0,
        ...     dt=0.01,
        ...     chunk=0.25,
        ... )
        >>> print(result)
        3 of 4 members survived to t=1
        >>> result.failure_time.tolist()
        [nan, nan, 0.0, nan]
    """
    leaves = jax.tree.leaves(ensemble)
    members = int(np.shape(leaves[0])[0]) if leaves and np.ndim(leaves[0]) else 0
    chunk = _chunk_length(t0, t1, dt, chunk)
    timeline = Timeline.build(t0, t1, chunk=chunk)
    # A member that starts unhealthy fails at t0, which no chunk end checks.
    unhealthy = np.array(
        [
            not is_healthy(jax.tree.map(lambda leaf, i=i: leaf[i], ensemble))
            for i in range(members)
        ],
        dtype=bool,
    )
    try:
        frame = run_chunks(
            model,
            ensemble,
            timeline,
            dt=dt,
            monitors=[_Healthy(is_healthy)],
            on_snapshot=lambda _: None,
            members=members,
            **integrate_kwargs,
        ).frame
    except RunStopped as stop:
        # The one monitor fails members and asks for no other stop, so the run
        # stops only when every member has failed.
        frame = stop.frame
    failure_time = np.asarray(frame.failure_time, dtype=float)
    failure_time[unhealthy] = float(t0)
    return Survival(
        n_survived=int(np.isnan(failure_time).sum()),
        n_members=members,
        failure_time=failure_time,
        resolution=chunk,
        t1=float(t1),
    )
