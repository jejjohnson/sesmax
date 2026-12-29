"""When a stage of a run is due: schedules on a frame, as pipekit operators.

Each schedule here is a ``pipekit_ops.Operator`` from a :class:`ChunkFrame` to a
``bool`` that reads only the frame, so it keeps no count and one schedule can be
shared by several stages. Put one in a ``pipekit_ops.Branch``, combine several
with ``pipekit_ops.AnyOf`` and ``pipekit_ops.AllOf``, and use
``pipekit_ops.EveryWallSeconds``, which :func:`every_wall_seconds` returns, for
wall time.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from typing import Any, ClassVar, NoReturn

from pipekit_ops import EveryWallSeconds, Operator

from sesmax_experiment._src.run.frame import ChunkFrame


class FrameSchedule(Operator):
    """A schedule that reads a frame; ``|`` and ``&`` are refused.

    ``|`` on an operator is a pipe, so ``a | b`` would hand ``a``'s answer to
    ``b``; ``pipekit_ops.AnyOf(a, b)`` and ``AllOf(a, b)`` are "or" and "and".
    """

    traceable: ClassVar[bool] = False

    def __or__(self, other: Any) -> NoReturn:
        raise TypeError(
            "`|` on an operator is a pipe, not 'or': combine schedules with "
            "pipekit_ops.AnyOf(a, b)"
        )

    def __and__(self, other: Any) -> NoReturn:
        raise TypeError(
            "`&` does not combine operators: combine schedules with "
            "pipekit_ops.AllOf(a, b)"
        )


class AtSnapshots(FrameSchedule):
    """Due at the snapshots of the run's timeline."""

    def _apply(self, frame: ChunkFrame) -> bool:
        return bool(frame.info.is_snapshot)


class EveryChunks(FrameSchedule):
    """Due after every ``n``-th chunk of a run, by the frame's index.

    Args:
        n: A positive number of chunks.

    Raises:
        ValueError: If ``n`` is not positive.
    """

    def __init__(self, n: int) -> None:
        if n < 1:
            raise ValueError(f"every_chunks needs a positive number, got {n}")
        self.n = n

    def _apply(self, frame: ChunkFrame) -> bool:
        return (frame.info.index + 1) % self.n == 0


class EverySimSeconds(FrameSchedule):
    """Due after the chunk in which a multiple of ``interval`` is reached.

    Args:
        interval: A positive simulation time.
        t0: The time the multiples count from.

    Raises:
        ValueError: If ``interval`` is not positive.
    """

    def __init__(self, interval: float, t0: float = 0.0) -> None:
        if not interval > 0.0:
            raise ValueError(f"every_sim_seconds needs a positive time, got {interval}")
        self.interval = interval
        self.t0 = t0

    def _count(self, t: float) -> int:
        # the rounding of a time near t is larger than that of a short interval
        reached = t - self.t0 + 4.0 * math.ulp(max(abs(t), abs(self.t0)))
        return math.floor(reached / self.interval * (1.0 + 1e-9))

    def _apply(self, frame: ChunkFrame) -> bool:
        return self._count(frame.info.t1) > self._count(frame.info.t0)


def at_snapshots() -> AtSnapshots:
    """Due at the snapshots of the run's timeline."""
    return AtSnapshots()


def every_chunks(n: int) -> EveryChunks:
    """Due after every ``n``-th chunk.

    Args:
        n: A positive number of chunks.

    Returns:
        The schedule.

    Raises:
        ValueError: If ``n`` is not positive.

    Examples:
        >>> from pipekit_ops import AnyOf
        >>> from sesmax_experiment.run import every_chunks, every_wall_seconds
        >>> checkpoint_due = AnyOf(every_chunks(20), every_wall_seconds(1800.0))
        >>> checkpoint_due
        AnyOf(EveryChunks(n=20), EveryWallSeconds(seconds=1800.0))
    """
    return EveryChunks(n)


def every_sim_seconds(interval: float, *, t0: float = 0.0) -> EverySimSeconds:
    """Due after the chunk in which a multiple of ``interval`` is reached.

    Args:
        interval: A positive simulation time.
        t0: The time the multiples count from.

    Returns:
        The schedule.

    Raises:
        ValueError: If ``interval`` is not positive.
    """
    return EverySimSeconds(interval, t0=t0)


def every_wall_seconds(
    interval: float, *, clock: Callable[[], float] = time.monotonic
) -> EveryWallSeconds:
    """Due after the first chunk that ends ``interval`` seconds of wall time later.

    For checkpoints and health records, which are not results: a snapshot must not
    depend on how fast the machine ran. It is ``pipekit_ops.EveryWallSeconds``,
    which holds the time it was last due, so give each stage its own.

    Args:
        interval: A positive wall time. The clock starts when the schedule is made,
            and again each time it is due.
        clock: The clock, for tests.

    Returns:
        The schedule.

    Raises:
        ValueError: If ``interval`` is not positive.
    """
    if not interval > 0.0:
        raise ValueError(f"every_wall_seconds needs a positive time, got {interval}")
    return EveryWallSeconds(interval, clock=clock)
