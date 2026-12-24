"""Built-in monitors shipped with the :mod:`sesmax_experiment.monitor` protocol.

These reproduce the observability that used to be inline in the runner's
chunk step (the non-finite abort and the energy-growth warning) as pluggable
monitors, and add new ones that consume the conservation invariants
(:meth:`sesmax_core.Diagnostics.invariants`) and the diffrax solver stats.

Severity per monitor:

============================ ==================
Monitor                      Severity
============================ ==================
``NonFiniteMonitor``         FAIL-HARD
``EnergyGrowthMonitor``      MONITOR (-> FAIL-HARD with ``hard_factor``)
``ConservationDriftMonitor`` MONITOR (-> FAIL-HARD with ``rtol_fail``)
``SolverHealthMonitor``      MONITOR
``ThroughputMonitor``        MONITOR
``WatchdogMonitor``          FAIL-HARD
``TendencyMonitor``          MONITOR (record only)
``SpectralTailMonitor``      MONITOR (record only)
``SteadyStateMonitor``       ENDS EARLY, complete
``SignalMonitor``            STOPS, resumable
``CostMonitor``              FAIL-HARD on a non-finite cost (a fit)
``ExpectedCostMonitor``      MONITOR (a fit)
``InnovationMonitor``        MONITOR (a fit)
``HeldOutMonitor``           ENDS EARLY, complete (a fit)
============================ ==================

Monitors read the state and the model's diagnostics on the host, between
jitted chunks. Under a JAX trace (``jax.grad``, ``jax.jit`` or ``jax.vmap``
of a run) there is nothing concrete to read, so ``NonFiniteMonitor``,
``EnergyGrowthMonitor``, ``ConservationDriftMonitor``, ``SteadyStateMonitor``,
``TendencyMonitor`` and ``SpectralTailMonitor`` raise a
``TypeError`` that names the monitor instead of passing a state they never
looked at. A differentiable window is `sesmax_core.train.rollout`, not the
run loop.
"""

from __future__ import annotations

import dataclasses
import math
import signal
import time
from collections.abc import Sequence
from typing import Any

import equinox as eqx
import jax
import jax.core
import jax.numpy as jnp
import numpy as np
import paramax
from gridax import SphericalCGrid2D
from pipekit_ops import Stop, StopOnSignal

from sesmax_core.fields import is_field, values
from sesmax_experiment._src.monitor.base import BaseMonitor
from sesmax_experiment._src.monitor.protocol import ChunkInfo, MonitorVerdict


def _refuse_traced(monitor: BaseMonitor, *trees: Any) -> None:
    """Raise if any leaf of ``trees`` is a JAX tracer.

    A monitor that cannot read its input must not report a pass.

    Raises:
        TypeError: Naming the monitor and the reason.
    """
    for tree in trees:
        if any(isinstance(leaf, jax.core.Tracer) for leaf in jax.tree.leaves(tree)):
            msg = (
                f"monitor {monitor.name!r} ({type(monitor).__name__}) got a traced "
                "value: monitors read the state on the host between jitted "
                "chunks, so under jax.grad, jax.jit or jax.vmap they can check "
                "nothing. Run without monitors there, or differentiate a "
                "window with sesmax_core.train.rollout."
            )
            raise TypeError(msg)


def _state_field_arrays(state: Any) -> dict[str, np.ndarray]:
    """Best-effort map of state field name -> numpy array (eqx.Module)."""
    out: dict[str, np.ndarray] = {}
    if not dataclasses.is_dataclass(type(state)):
        return out
    # Not ``__dataclass_fields__``: it also lists the ``ClassVar``
    # metadata a state declares, which are dicts rather than arrays.
    for name in (f.name for f in dataclasses.fields(type(state))):
        try:
            value = getattr(state, name)
            arr = np.asarray(value)
        except (TypeError, ValueError):
            continue
        if np.issubdtype(arr.dtype, np.number):
            out[name] = arr
    return out


def _scalarize(value: Any) -> float | None:
    """Reduce an invariant value to a single float for drift tracking.

    ``Diagnostics.invariants()`` may return a scalar or a per-layer vector
    (the contract allows both). Extensive invariants (mass, energy,
    enstrophy, Casimirs) sum across layers, so a vector is reduced with
    ``sum`` to a total; a 0-d value passes through. Returns ``None`` if the
    value can't be coerced to a finite float.
    """
    try:
        arr = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        return None
    total = float(arr.sum()) if arr.ndim > 0 else float(arr)
    return total if np.isfinite(total) else None


def _diagnostic(
    monitor: BaseMonitor, model: Any, state: Any, keys: tuple[str, ...]
) -> float | None:
    """The first of ``keys`` the model's diagnostics offer, as one float.

    The invariants come first, then a field of the ``Diagnostics``. ``None`` if
    there is none, or it is not finite.
    """
    _refuse_traced(monitor, model, state)
    try:
        diag = paramax.unwrap(model).diagnose(state)
    except Exception:
        return None
    try:
        invariants = diag.invariants()
    except Exception:
        invariants = {}
    for key in keys:
        if key in invariants:
            return _scalarize(invariants[key])
    for key in keys:
        field = getattr(diag, key, None)
        if field is not None:
            return _scalarize(field)
    return None


class NonFiniteMonitor(BaseMonitor):
    """FAIL-HARD: terminate the run if any state field holds NaN/Inf.

    The pluggable form of the runner's original non-finite abort. A
    non-finite state makes everything downstream meaningless, so this always
    requests termination.

    It needs a concrete state: on a traced one (inside ``jax.grad`` or
    ``jax.jit``) it raises a ``TypeError`` rather than pass a state it could
    not read.
    """

    name = "non_finite"

    def on_chunk_end(self, model: Any, state: Any, info: ChunkInfo) -> MonitorVerdict:
        _refuse_traced(self, state)
        bad = [
            name
            for name, arr in _state_field_arrays(state).items()
            if not np.all(np.isfinite(arr))
        ]
        if bad:
            return MonitorVerdict(
                terminate=True,
                reason=f"non-finite values in state field(s): {', '.join(sorted(bad))}",
            )
        return MonitorVerdict()


class EnergyGrowthMonitor(BaseMonitor):
    """MONITOR (optionally FAIL-HARD): flag large energy jumps between chunks.

    Warns when the run's energy-like scalar grows by more than ``factor``
    relative to the previous chunk — an early instability signal before a NaN
    appears. If ``hard_factor`` is set, growth beyond it requests termination.

    Args:
        factor: Warn when ``|E(t)| > factor * |E(t-1)|``. Defaults to 10.0.
        hard_factor: If not ``None``, terminate when growth exceeds this.
    """

    name = "energy_growth"
    _ENERGY_KEYS = (
        "total_energy",
        "energy",
        "total_kinetic_energy",
        "kinetic_energy",
    )

    def __init__(self, factor: float = 10.0, hard_factor: float | None = None):
        self.factor = factor
        self.hard_factor = hard_factor
        self._prev: float | None = None

    def _energy(self, model: Any, state: Any) -> float | None:
        # Source an energy-like scalar from the model's diagnostics. Prefer the
        # advertised invariants(), but fall back to any top-level scalar field
        # named like an energy on the Diagnostics object — this matches the
        # legacy inline warning, which read the flattened diagnostics, so the
        # early-warning still fires for models that do not override
        # invariants() (Lorenz, linear SWM, Navier-Stokes, Burgers, ...).
        return _diagnostic(self, model, state, self._ENERGY_KEYS)

    def on_run_start(self, model: Any, state0: Any, *, spec: Any) -> None:
        self._prev = self._energy(model, state0)

    def on_chunk_end(self, model: Any, state: Any, info: ChunkInfo) -> MonitorVerdict:
        cur = self._energy(model, state)
        prev = self._prev
        if cur is not None:
            self._prev = cur
        if prev is None or cur is None or abs(prev) == 0.0:
            return MonitorVerdict()
        growth = abs(cur) / abs(prev)
        hard = self.hard_factor is not None and growth > self.hard_factor
        # The hard limit is checked on its own, so a hard_factor below the
        # warning factor still terminates.
        if growth <= self.factor and not hard:
            return MonitorVerdict()
        msg = f"energy grew {growth:.1f}x from previous chunk"
        if hard:
            return MonitorVerdict(
                metrics={"energy_growth": growth},
                messages=(msg,),
                terminate=True,
                reason=f"{msg} (> hard_factor {self.hard_factor})",
            )
        return MonitorVerdict(metrics={"energy_growth": growth}, messages=(msg,))


class ConservationDriftMonitor(BaseMonitor):
    """MONITOR (optionally FAIL-HARD): track drift of conserved invariants.

    Records the relative drift ``|I(t) - I(0)| / |I(0)|`` for every invariant
    the model advertises via :meth:`sesmax_core.Diagnostics.invariants`. Warns above
    ``rtol_warn``; if ``rtol_fail`` is set, terminates when the worst drift
    exceeds it.

    Mass is conserved to machine precision (set a tight tolerance); energy /
    enstrophy / Casimirs drift under implicit numerical dissipation, so use a
    generous ``rtol_warn`` and read the metric as "quantify the dissipation",
    not "drive to zero".

    Args:
        rtol_warn: Relative-drift warning threshold. Defaults to 1e-2.
        rtol_fail: If not ``None``, terminate when the worst drift exceeds it.
    """

    name = "conservation"

    def __init__(self, rtol_warn: float = 1e-2, rtol_fail: float | None = None):
        self.rtol_warn = rtol_warn
        self.rtol_fail = rtol_fail
        self._ref: dict[str, float] = {}

    def _invariants(self, model: Any, state: Any) -> dict[str, float]:
        _refuse_traced(self, model, state)
        try:
            raw = paramax.unwrap(model).diagnose(state).invariants()
        except Exception:
            return {}
        # Reduce each invariant to a scalar total (per-layer vectors are
        # summed) so drift tracking works for the full invariants() contract,
        # not just scalar-valued invariants. Drop any that won't coerce.
        out: dict[str, float] = {}
        for key, value in raw.items():
            scalar = _scalarize(value)
            if scalar is not None:
                out[key] = scalar
        return out

    def on_run_start(self, model: Any, state0: Any, *, spec: Any) -> None:
        self._ref = self._invariants(model, state0)

    def on_chunk_end(self, model: Any, state: Any, info: ChunkInfo) -> MonitorVerdict:
        cur = self._invariants(model, state)
        metrics: dict[str, float] = {}
        messages: list[str] = []
        worst = 0.0
        for key, ref in self._ref.items():
            if abs(ref) < 1e-30 or key not in cur:
                continue
            drift = abs(cur[key] - ref) / abs(ref)
            metrics[f"drift_{key}"] = drift
            worst = max(worst, drift)
            if drift > self.rtol_warn:
                messages.append(f"{key} drifted {drift:.2%}")
        terminate = self.rtol_fail is not None and worst > self.rtol_fail
        return MonitorVerdict(
            metrics=metrics,
            messages=tuple(messages),
            terminate=terminate,
            reason=(f"conservation drift {worst:.2%}" if terminate else None),
        )


class SolverHealthMonitor(BaseMonitor):
    """MONITOR: surface diffrax per-chunk solver statistics.

    Consumes the solver stats the runner now threads onto :class:`ChunkInfo`
    (via a per-chunk ``stats`` attribute set by the runner). Reports the
    rejected-step rate — often the earliest blow-up signal, before any field
    check trips — and flags a non-success diffrax result.
    """

    name = "solver_health"
    per_member = False

    def on_chunk_end(self, model: Any, state: Any, info: ChunkInfo) -> MonitorVerdict:
        stats = info.stats
        if not stats:
            return MonitorVerdict()
        accepted = stats.get("num_accepted_steps")
        rejected = stats.get("num_rejected_steps")
        metrics: dict[str, float] = {}
        messages: list[str] = []
        if accepted is not None and rejected is not None:
            total = float(accepted) + float(rejected)
            if total > 0:
                rate = float(rejected) / total
                metrics["rejected_step_rate"] = rate
                if rate > 0.5:
                    messages.append(f"high rejected-step rate {rate:.0%}")
        if stats.get("result_successful") is False:
            messages.append("solver reported a non-successful result")
        return MonitorVerdict(metrics=metrics, messages=tuple(messages))


class ThroughputMonitor(BaseMonitor):
    """MONITOR: report simulated seconds per wallclock second per chunk.

    A sudden drop flags a recompilation or a host-side stall.
    """

    name = "throughput"
    per_member = False

    def on_chunk_end(self, model: Any, state: Any, info: ChunkInfo) -> MonitorVerdict:
        if info.wall_seconds <= 0:
            return MonitorVerdict()
        sim_span = info.t1 - info.t0
        throughput = sim_span / info.wall_seconds
        return MonitorVerdict(metrics={"sim_s_per_wall_s": throughput})


class WatchdogMonitor(BaseMonitor):
    """Stop the run, resumably, if cumulative wallclock exceeds a ceiling.

    A wallclock budget for the whole run. The runner already ticks an
    alive-thread; this enforces a hard ceiling and stops cleanly at the next
    chunk boundary rather than running indefinitely. The state is good, so
    ``sesmax_experiment.sim`` writes a checkpoint to restart from.

    Args:
        max_wall_s: Maximum cumulative wallclock seconds before termination.
    """

    name = "watchdog"
    per_member = False

    def __init__(self, max_wall_s: float):
        self.max_wall_s = max_wall_s
        self._t0: float | None = None

    def on_run_start(self, model: Any, state0: Any, *, spec: Any) -> None:
        self._t0 = time.perf_counter()

    def on_chunk_end(self, model: Any, state: Any, info: ChunkInfo) -> MonitorVerdict:
        if self._t0 is None:
            return MonitorVerdict()
        elapsed = time.perf_counter() - self._t0
        if elapsed > self.max_wall_s:
            return MonitorVerdict(
                metrics={"elapsed_wall_s": elapsed},
                terminate=True,
                reason=(
                    f"wallclock {elapsed:.0f}s exceeded ceiling {self.max_wall_s:.0f}s"
                ),
                resumable=True,
            )
        return MonitorVerdict(metrics={"elapsed_wall_s": elapsed})


class SteadyStateMonitor(BaseMonitor):
    """End the run, as complete, once a diagnostic has stopped changing.

    With ``E_k`` the diagnostic after chunk ``k``, the run is steady when
    ``|E_k - E_{k-1}| / |E_k| < rtol`` for ``patience`` chunks in a row, and a
    chunk above ``rtol`` starts the count again. The verdict is complete, so
    ``sesmax_experiment.sim`` writes the final state and the metrics, with
    ``status: "finished"`` and the reason. It is the run's ``EarlyStopping``, for
    a spin-up that has settled. It is not one of :func:`default_monitors`, since a
    run for a trajectory must go to its end.

    If ``E_k = 0`` the change counts as zero when ``E_{k-1} = 0`` too, and as
    large otherwise. A chunk whose diagnostic is not finite starts the count
    again, and leaves the run to ``NonFiniteMonitor``.

    Args:
        metric: The diagnostic: a key of the model's
            :meth:`sesmax_core.Diagnostics.invariants` or a field of its
            ``Diagnostics``, summed over layers. ``"energy"`` takes the first of
            ``total_energy``, ``energy``, ``total_kinetic_energy`` and
            ``kinetic_energy``, as ``EnergyGrowthMonitor`` does.
        rtol: The relative change per chunk below which a chunk is steady.
        patience: How many steady chunks in a row end the run.

    Raises:
        ValueError: If ``rtol`` or ``patience`` is not positive, or, at the start
            of a run, the model offers no finite ``metric``.

    Examples:
        >>> from sesmax_experiment.monitor import ChunkInfo, SteadyStateMonitor
        >>> class Diagnostics:
        ...     def __init__(self, energy):
        ...         self.energy = energy
        ...
        ...     def invariants(self):
        ...         return {"energy": self.energy}
        >>> class Model:
        ...     def diagnose(self, state):
        ...         return Diagnostics(state)
        >>> monitor = SteadyStateMonitor(rtol=1e-3, patience=2)
        >>> monitor.on_run_start(Model(), 1.0, spec=None)
        >>> info = ChunkInfo(0, 10, 0.0, 1.0, 0.0, False)
        >>> [
        ...     monitor.on_chunk_end(Model(), e, info).terminate
        ...     for e in (2.0, 2.0, 2.0)
        ... ]
        [False, False, True]
    """

    name = "steady_state"

    def __init__(
        self, metric: str = "energy", rtol: float = 1e-4, patience: int = 10
    ) -> None:
        if not rtol > 0.0:
            raise ValueError(f"rtol must be positive, got {rtol}")
        if patience < 1:
            raise ValueError(f"patience must be positive, got {patience}")
        self.metric = metric
        self.rtol = rtol
        self.patience = patience
        energy = EnergyGrowthMonitor._ENERGY_KEYS
        self._keys = energy if metric == "energy" else (metric,)
        self._prev: float | None = None
        self._steady = 0

    def on_run_start(self, model: Any, state0: Any, *, spec: Any) -> None:
        self._steady = 0
        self._prev = _diagnostic(self, model, state0, self._keys)
        if self._prev is None:
            raise ValueError(
                f"monitor {self.name!r}: the model offers no finite {self.metric!r} "
                "in its diagnostics, so the run could never be seen to settle"
            )

    def on_chunk_end(self, model: Any, state: Any, info: ChunkInfo) -> MonitorVerdict:
        cur = _diagnostic(self, model, state, self._keys)
        prev, self._prev = self._prev, cur
        if cur is None or prev is None:
            self._steady = 0
            return MonitorVerdict()
        if cur != 0.0:
            change = abs(cur - prev) / abs(cur)
        else:
            change = 0.0 if prev == 0.0 else math.inf
        self._steady = self._steady + 1 if change < self.rtol else 0
        metrics = {"relative_change": change}
        if self._steady < self.patience:
            return MonitorVerdict(metrics=metrics)
        return MonitorVerdict(
            metrics=metrics,
            terminate=True,
            complete=True,
            reason=(
                f"{self.metric} changed by less than {self.rtol:g} per chunk for "
                f"{self.patience} chunks in a row"
            ),
        )


class SignalMonitor(BaseMonitor):
    """Stop the run, resumably, at the next edge after a signal.

    A scheduler that takes a node back sends a signal, not a wall-time budget. The
    handlers installed at the start of the run only note the signal, and the next
    chunk edge stops the run with a resumable verdict, so a stop is at most one
    chunk late. The state is good, so ``sesmax_experiment.sim`` writes a checkpoint
    and ``sesmax-experiment`` exits with 75; the rest of the run, from that
    checkpoint, takes the steps of the uninterrupted one.

    The handlers are those of ``pipekit_ops.StopOnSignal``, opened at the start of
    the run and closed at its end, which puts back the handlers that were there
    before. A handler can only be installed from the main thread of the
    interpreter, so a run elsewhere raises ``ValueError`` at its start. In a
    pipeline of your own, put ``StopOnSignal`` in the stages instead.
    ``sesmax-experiment`` installs this monitor on every run; ``simulate`` called
    from Python does not, unless it is given one.

    Args:
        signals: The signals that stop the run.

    Examples:
        >>> import os, signal
        >>> from sesmax_experiment.monitor import ChunkInfo, SignalMonitor
        >>> monitor = SignalMonitor()
        >>> monitor.on_run_start(None, None, spec=None)
        >>> info = ChunkInfo(0, 10, 0.0, 1.0, 0.0, False)
        >>> monitor.on_chunk_end(None, None, info).terminate
        False
        >>> os.kill(os.getpid(), signal.SIGTERM)
        >>> verdict = monitor.on_chunk_end(None, None, info)
        >>> verdict.terminate, verdict.resumable, verdict.reason
        (True, True, 'received SIGTERM')
        >>> monitor.on_run_end(None, None, ok=False)
    """

    name = "signal"
    per_member = False

    def __init__(
        self, signals: Sequence[signal.Signals] = (signal.SIGTERM, signal.SIGINT)
    ) -> None:
        self._guard = StopOnSignal(signals)
        self.signals = self._guard.signals

    def on_run_start(self, model: Any, state0: Any, *, spec: Any) -> None:
        self._guard.open()

    def on_chunk_end(self, model: Any, state: Any, info: ChunkInfo) -> MonitorVerdict:
        try:
            self._guard(state)
        except Stop as stop:
            return MonitorVerdict(terminate=True, reason=stop.reason, resumable=True)
        return MonitorVerdict()

    def on_run_end(self, model: Any, final_state: Any, *, ok: bool) -> None:
        self._guard.close(ok)


class CostMonitor(BaseMonitor):
    """Watches a fit move: the cost ``J(w_i)`` and the gradient norm of each iteration.

    A fit monitor: ``Minimise`` asks it after each iteration with the problem
    as the model and an ``Iterate`` as the state. It stops the fit, not
    resumable, when the cost or the gradient is not finite.

    Severity: FAIL-HARD on a non-finite cost, MONITOR otherwise.
    """

    name = "cost"

    def on_chunk_end(self, model: Any, state: Any, info: ChunkInfo) -> MonitorVerdict:
        """The cost and the gradient norm; stop if either is not finite."""
        _refuse_traced(self, state)
        cost, norm = float(state.cost), float(state.gradient_norm)
        metrics = {"cost": cost, "grad_norm": norm}
        if not (math.isfinite(cost) and math.isfinite(norm)):
            return MonitorVerdict(
                metrics=metrics,
                terminate=True,
                reason=(
                    f"the cost or its gradient is not finite at iteration {state.index}"
                ),
            )
        return MonitorVerdict(metrics=metrics)


class ExpectedCostMonitor(BaseMonitor):
    """Compares the cost of a fit with its expectation at the minimum, ``N_y / 2``.

    For a deterministic window with right priors ``E[J_min] = N_y / 2``, so
    ``J(w_i) / (N_y / 2)`` near 1 at the end says the error model is right.

    Args:
        n_obs: ``N_y``, the number of values that carry weight.

    Severity: MONITOR.
    """

    name = "expected_cost"

    def __init__(self, n_obs: int) -> None:
        self.expected = 0.5 * n_obs

    def on_chunk_end(self, model: Any, state: Any, info: ChunkInfo) -> MonitorVerdict:
        """``J(w_i) / (N_y / 2)``."""
        _refuse_traced(self, state)
        return MonitorVerdict(metrics={"ratio": float(state.cost) / self.expected})


class InnovationMonitor(BaseMonitor):
    """The chi-squared of the innovations of a fit at each iteration.

    With the innovation ``d = r(0)`` of the prior mean and the residual
    ``r(w_i)``, both in units of ``sigma_eps``, ``chi2 = d^T r(w_i) / N_y``
    (the statistic of filterax's ``chi2_normalized``) tends to the
    Desroziers et al. (2005) statistic of the analysis, ``chi2`` of
    ``EstimateResult.diagnose``, which is near 1 when the priors and the error are
    right. It reads ``d`` at the start of the fit and runs the window once
    per iteration.

    Severity: MONITOR.
    """

    name = "innovation"

    def on_run_start(self, model: Any, state0: Any, *, spec: Any) -> None:
        """Read ``d = r(0)`` and ``N_y`` of the problem."""
        _refuse_traced(self, state0)
        self._misfit = eqx.filter_jit(lambda white: model.misfit(white))
        self._innovation = self._misfit(jnp.zeros_like(state0.white))
        self._n_obs = model.count

    def on_chunk_end(self, model: Any, state: Any, info: ChunkInfo) -> MonitorVerdict:
        """``chi2`` at ``w_i``."""
        _refuse_traced(self, state)
        residual = self._misfit(state.white)
        chi2 = float(jnp.dot(self._innovation, residual)) / self._n_obs
        return MonitorVerdict(metrics={"chi2": chi2})


class HeldOutMonitor(BaseMonitor):
    """Ends a fit when observations that it does not see get worse.

    A fit with a prior that is too wide goes on to fit the noise, and its estimate gets
    worse while the cost still falls. With ``N_out`` values held out, this follows

        c_i = ‖(y_out − h_out(w_i)) / σ_ε‖² / N_out,

    keeps the iterate with the smallest one in ``best``, from the start on, and ends
    the fit as complete once ``c_i`` has been more than a share ``rtol`` above that for
    ``patience`` iterations in a row. A curve that has gone flat, as with a right prior,
    does not end it, unless it wavers by more. ``Minimise`` returns ``best``,
    whether or not the fit ended early.

    The observations held out are used by the choice of the iterate, so they cannot
    also score the estimate: keep a third set for that. A resumed fit starts to compare
    again at the iterate it resumes from.

    It runs the window once per iteration, without a gradient.

    Args:
        held_out: The observations, which are not among those of the problem, such as
            the track of one satellite.
        patience: How many iterations to wait. The curve is noisy, so a few are not
            enough.
        rtol: How far above its smallest value ``c_i`` still counts as no worse.

    Severity: ENDS EARLY, complete.
    """

    name = "held_out"

    def __init__(self, held_out: Any, patience: int = 10, rtol: float = 0.05) -> None:
        if patience < 1 or rtol < 0.0:
            raise ValueError(
                "HeldOutMonitor: patience must be positive and rtol not negative, not "
                f"{patience} and {rtol}"
            )
        self.held_out = held_out
        self.patience = patience
        self.rtol = rtol
        self.best: Any = None

    def on_run_start(self, model: Any, state0: Any, *, spec: Any) -> None:
        """Read the misfit at the start, which is the best so far."""
        _refuse_traced(self, state0)
        if any(
            path.split(".")[0] == "observations" for path in model.resolved_unknowns()
        ):
            raise ValueError(
                "HeldOutMonitor: an unknown of the observations of the problem says "
                "nothing about those held out"
            )
        unseen = dataclasses.replace(model, observations=self.held_out)
        if unseen.count == 0:
            raise ValueError("HeldOutMonitor: no value held out carries weight")
        self._count = unseen.count
        self._misfit = eqx.filter_jit(lambda white: jnp.sum(unseen.misfit(white) ** 2))
        self.best, self._smallest = state0, self._read(state0)
        self._good = state0.index

    def on_chunk_end(self, model: Any, state: Any, info: ChunkInfo) -> MonitorVerdict:
        """``c_i``; end the fit if it has been worse for ``patience`` iterations."""
        _refuse_traced(self, state)
        misfit = self._read(state)
        if misfit < self._smallest:
            self.best, self._smallest = state, misfit
        if misfit <= (1.0 + self.rtol) * self._smallest:
            self._good = state.index
        metrics = {"misfit": misfit, "best": float(self.best.index)}
        waited = state.index - self._good
        if waited < self.patience:
            return MonitorVerdict(metrics=metrics)
        return MonitorVerdict(
            metrics=metrics,
            terminate=True,
            reason=(
                f"the misfit held out was smallest at iteration {self.best.index}, and "
                f"larger by more than {self.rtol:.1%} in the last {waited}"
            ),
            resumable=True,
            complete=True,
        )

    def _read(self, state: Any) -> float:
        """``c_i``, infinite where it is not a number."""
        misfit = float(self._misfit(state.white)) / self._count
        return misfit if math.isfinite(misfit) else math.inf


def _named_arrays(tree: Any) -> dict[str, np.ndarray]:
    """Map each field of a state (or a tendency) to its numeric array.

    A state's dataclass fields come by name, with a `gridax.CField` read as its
    array; any other tree comes leaf by leaf, named by its path (``"state"`` for
    a single array).
    """
    if dataclasses.is_dataclass(type(tree)):
        out: dict[str, np.ndarray] = {}
        for name in (f.name for f in dataclasses.fields(type(tree))):
            value = getattr(tree, name)
            try:
                arr = np.asarray(values(value))
            except (TypeError, ValueError):
                continue
            if np.issubdtype(arr.dtype, np.number):
                out[name] = arr
        return out
    leaves = jax.tree_util.tree_flatten_with_path(tree, is_leaf=is_field)[0]
    out = {}
    for path, leaf in leaves:
        arr = np.asarray(values(leaf))
        if np.issubdtype(arr.dtype, np.number):
            out[jax.tree_util.keystr(path).lstrip(".") or "state"] = arr
    return out


def _interior(arr: np.ndarray, ghost: int, spatial_dims: int) -> np.ndarray:
    """``arr`` without a ghost ring ``ghost`` cells wide on its spatial axes."""
    if ghost <= 0:
        return arr
    lead = (slice(None),) * (arr.ndim - spatial_dims)
    return arr[(*lead, *(slice(ghost, -ghost),) * spatial_dims)]


def _ghost_width(model: Any, ghost: int | None) -> int:
    """``ghost``, or the ghost width of ``model.grid`` (0 without one)."""
    if ghost is not None:
        return ghost
    width = getattr(getattr(paramax.unwrap(model), "grid", None), "ghost", 0)
    return int(width) if isinstance(width, int) else 0


def _tail_share(
    field: np.ndarray,
    cutoff_fraction: float,
    *,
    periodic: bool | tuple[bool, ...] = True,
    spatial_dims: int | None = None,
) -> float:
    r"""The share of a field's variance above a fraction of its largest wavenumber.

    With the transform x̂ of ``field`` on its last ``spatial_dims`` axes, each
    wavenumber divided by the largest one its axis resolves, κ the norm of those
    and c the cutoff fraction::

        r = Σ_{κ > c} |x̂(κ)|² / Σ_{κ > 0} |x̂(κ)|²

    The mean (κ = 0) is left out, so ``r`` is a share of the variance. Leading
    axes (layers) add to both sums. A periodic axis takes an FFT; an axis between
    walls takes an orthonormal DCT-II, because an FFT would read the jump between
    its opposite edges as high-wavenumber variance.

    Args:
        field: The values, interior cells only.
        cutoff_fraction: c, in ``(0, 1]``.
        periodic: Whether each spatial axis is periodic, in axis order (``(y, x)``
            for a 2-D field); one bool for all of them. A tuple longer than the
            spatial axes gives its last entries to them.
        spatial_dims: The trailing axes that are space; ``min(field.ndim, 2)``
            by default.

    Returns:
        ``r`` in ``[0, 1]``; 0 for a field with no variance, and nan for a field
        whose variance is not finite.

    Examples:
        >>> import numpy as np
        >>> x = np.arange(16)
        >>> low = np.cos(2 * np.pi * 2 * x / 16)
        >>> high = np.cos(2 * np.pi * 7 * x / 16)
        >>> round(_tail_share(low + high, 2 / 3, spatial_dims=1), 6)
        0.5
        >>> _tail_share(np.ones(16), 2 / 3)
        0.0
    """
    arr = np.asarray(field, dtype=float)
    dims = min(arr.ndim, 2) if spatial_dims is None else spatial_dims
    axes = tuple(range(arr.ndim - dims, arr.ndim))
    flags = (periodic,) * dims if isinstance(periodic, bool) else periodic[-dims:]
    if len(flags) != dims:
        msg = f"periodic names {len(flags)} axes, and the field has {dims}."
        raise ValueError(msg)
    walled = tuple(a for a, wraps in zip(axes, flags, strict=True) if not wraps)
    wrapped = tuple(a for a, wraps in zip(axes, flags, strict=True) if wraps)
    coeffs: Any = arr
    if walled:
        coeffs = np.asarray(jax.scipy.fft.dctn(coeffs, axes=walled, norm="ortho"))
    if wrapped:
        coeffs = np.fft.fftn(coeffs, axes=wrapped)
    power = np.abs(coeffs) ** 2
    scaled = [
        np.abs(np.fft.fftfreq(arr.shape[a])) * 2.0
        if wraps
        else np.arange(arr.shape[a]) / arr.shape[a]
        for a, wraps in zip(axes, flags, strict=True)
    ]
    kappa = np.sqrt(sum(k**2 for k in np.meshgrid(*scaled, indexing="ij")))
    kappa = np.broadcast_to(kappa, power.shape)
    total = float(power[kappa > 0].sum())
    if not np.isfinite(total):
        return math.nan
    if total <= 0.0:
        return 0.0
    return float(power[kappa > cutoff_fraction].sum()) / total


class TendencyMonitor(BaseMonitor):
    r"""MONITOR: record the largest local tendency of each state field.

    Evaluates the model's ``vector_field`` once at the end of each chunk, at
    ``t1``, on the state with its boundary conditions applied, and records
    ``max |∂x/∂t|`` over the interior cells of each field as
    ``max_tendency_<field>``. A local instability shows here before it grows
    into a global signal such as the energy. It records only, and never stops a
    run.

    The tendency is evaluated without the ``args`` the run's ``integrate_kwargs``
    may pass, and without a ``jit``: its cost per chunk is one eager evaluation
    of the right-hand side. On a traced state it raises a ``TypeError``.

    Args:
        ghost: The width of the ghost ring to drop from each field, or ``None``
            to read ``model.grid.ghost`` (0 for a model without a grid).

    Examples:
        >>> import equinox as eqx
        >>> import jax.numpy as jnp
        >>> from sesmax_experiment.monitor import ChunkInfo, TendencyMonitor
        >>> class State(eqx.Module):
        ...     h: jnp.ndarray
        >>> class Model(eqx.Module):
        ...     def apply_boundary_conditions(self, state):
        ...         return state
        ...
        ...     def vector_field(self, t, state, args=None):
        ...         return State(h=-2.0 * state.h)
        >>> info = ChunkInfo(0, 1, 0.0, 1.0, 0.0, False)
        >>> TendencyMonitor().on_chunk_end(
        ...     Model(), State(h=jnp.array([1.0, -3.0])), info
        ... ).metrics
        {'max_tendency_h': 6.0}
    """

    name = "tendency"

    def __init__(self, ghost: int | None = None) -> None:
        self.ghost = ghost

    def on_chunk_end(self, model: Any, state: Any, info: ChunkInfo) -> MonitorVerdict:
        _refuse_traced(self, model, state)
        if not hasattr(model, "vector_field"):
            msg = (
                f"monitor {self.name!r} needs a model with a vector_field, and "
                f"{type(model).__name__} has none: use it on a sesmax_core.Model."
            )
            raise TypeError(msg)
        ghost = _ghost_width(model, self.ghost)
        bc = getattr(model, "apply_boundary_conditions", lambda s: s)
        tendency = model.vector_field(info.t1, bc(state), None)
        metrics: dict[str, float] = {}
        for name, arr in _named_arrays(tendency).items():
            inner = _interior(arr, ghost, min(arr.ndim, 2))
            if inner.size:
                metrics[f"max_tendency_{name}"] = float(np.max(np.abs(inner)))
        return MonitorVerdict(metrics=metrics)


#: Each axis periodic or not for a model's ``bc_type``.
_BC_TYPES = {"periodic": True, "wall": False}

#: Each axis periodic or not for the spectral inversion a QG model names.
_POISSON_BCS = {"fft": True, "dst": False, "dct": False}


class SpectralTailMonitor(BaseMonitor):
    r"""MONITOR: record the share of each field's variance in its highest wavenumbers.

    At the end of each chunk, records the tail share of the interior
    cells of each state field above ``cutoff_fraction`` of the largest resolved
    wavenumber, as ``tail_share_<field>``. Variance piling up at the grid scale
    is an early sign of an instability. It records only, and never stops a run.
    The last two axes of a field are space (the last one of a 1-D field); any
    axis before them, such as layers, adds to both sums. On a traced state it
    raises a ``TypeError``.

    Args:
        cutoff_fraction: c, the fraction of the largest resolved wavenumber above
            which variance counts as the tail. Defaults to 2/3, the cutoff of the
            two-thirds dealiasing rule.
        periodic: Whether each spatial axis is periodic (an FFT) or between
            walls (a DCT-II): one bool for every axis, or one per axis in array
            order, ``(y, x)``. ``None`` reads it from the model: its ``bc_type``
            (``"periodic"`` or ``"wall"``), its ``periodic`` flag, its
            ``poisson_bc`` (``"fft"`` is periodic, ``"dst"`` and ``"dct"`` are
            walls, as in the QG models), or a spherical grid (periodic in
            longitude, walled in latitude). A model that states none of these
            raises a ``ValueError`` asking for ``periodic=``.
        ghost: The width of the ghost ring to drop from each field, or ``None``
            to read ``model.grid.ghost`` (0 for a model without a grid).

    Examples:
        >>> import equinox as eqx
        >>> import jax.numpy as jnp
        >>> from sesmax_experiment.monitor import ChunkInfo, SpectralTailMonitor
        >>> class State(eqx.Module):
        ...     h: jnp.ndarray
        >>> x = jnp.arange(16)
        >>> h = jnp.cos(2 * jnp.pi * 7 * x / 16)[None, :] * jnp.ones((8, 1))
        >>> info = ChunkInfo(0, 1, 0.0, 1.0, 0.0, False)
        >>> monitor = SpectralTailMonitor(periodic=True)
        >>> verdict = monitor.on_chunk_end(None, State(h=h), info)
        >>> round(verdict.metrics["tail_share_h"], 6)
        1.0
    """

    name = "spectral_tail"

    def __init__(
        self,
        cutoff_fraction: float = 2.0 / 3.0,
        periodic: bool | tuple[bool, ...] | None = None,
        ghost: int | None = None,
    ) -> None:
        if not 0.0 < cutoff_fraction <= 1.0:
            msg = f"cutoff_fraction must be in (0, 1], got {cutoff_fraction}."
            raise ValueError(msg)
        self.cutoff_fraction = cutoff_fraction
        self.periodic = periodic
        self.ghost = ghost

    def _periodic(self, model: Any) -> bool | tuple[bool, ...]:
        """Whether each spatial axis is periodic, ``(y, x)``, as the model says."""
        if self.periodic is not None:
            return self.periodic
        model = paramax.unwrap(model)
        bc_type = getattr(model, "bc_type", None)
        if isinstance(bc_type, str) and bc_type in _BC_TYPES:
            return _BC_TYPES[bc_type]
        flag = getattr(model, "periodic", None)
        if isinstance(flag, bool):
            return flag
        poisson_bc = getattr(model, "poisson_bc", None)
        if isinstance(poisson_bc, str) and poisson_bc in _POISSON_BCS:
            return _POISSON_BCS[poisson_bc]
        if isinstance(getattr(model, "grid", None), SphericalCGrid2D):
            # Longitude wraps; latitude ends at its bounds.
            return (False, True)
        msg = (
            f"monitor {self.name!r} cannot tell whether the domain of "
            f"{type(model).__name__} is periodic: it states no bc_type, periodic "
            f"flag, poisson_bc or spherical grid. Pass periodic= (one bool, or "
            f"one per axis as (y, x))."
        )
        raise ValueError(msg)

    def on_chunk_end(self, model: Any, state: Any, info: ChunkInfo) -> MonitorVerdict:
        _refuse_traced(self, model, state)
        ghost = _ghost_width(model, self.ghost)
        periodic = self._periodic(model)
        metrics: dict[str, float] = {}
        for name, arr in _named_arrays(state).items():
            dims = min(arr.ndim, 2)
            inner = _interior(arr, ghost, dims)
            if dims == 0 or inner.size == 0:
                continue
            metrics[f"tail_share_{name}"] = _tail_share(
                inner, self.cutoff_fraction, periodic=periodic, spatial_dims=dims
            )
        return MonitorVerdict(metrics=metrics)


def default_monitors() -> list[BaseMonitor]:
    """The runner's default monitor set — preserves legacy behavior.

    ``NonFiniteMonitor`` (the original abort) plus ``EnergyGrowthMonitor`` (the
    original 10x warning), now pluggable. ``ConservationDriftMonitor``,
    ``SolverHealthMonitor`` and ``ThroughputMonitor`` add record-only
    diagnostics on top without changing run outcomes.
    """
    return [
        NonFiniteMonitor(),
        EnergyGrowthMonitor(factor=10.0),
        ConservationDriftMonitor(),
        SolverHealthMonitor(),
        ThroughputMonitor(),
    ]
