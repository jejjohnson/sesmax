"""Public surface for sesmax-experiment's in-process simulation monitors.

A :class:`Monitor` observes a run at three lifecycle points —
run start, each diagnostic-chunk boundary, and run end — and may request a
clean termination. This is the architectural unlock for DURING-simulation
observability: the runner's non-finite abort and energy-growth warning are
now pluggable :class:`NonFiniteMonitor` / :class:`EnergyGrowthMonitor`
monitors, and users add their own (conservation drift, solver health,
throughput, wallclock watchdog, or a custom :class:`BaseMonitor` subclass)
without editing the runner.

Monitors run host-side *between* JIT-compiled integration chunks, so they may
hold ordinary Python state. A fit watched by ``Minimise`` is a run whose
chunks are iterations: :class:`CostMonitor`, :class:`ExpectedCostMonitor`,
:class:`InnovationMonitor` and :class:`HeldOutMonitor` watch it, with the problem as
the model and a ``sesmax_experiment.problem.Iterate`` as the state. Pair them with
:mod:`sesmax_core.guards` (in-JIT fail-fast tripwires) for halts that must
happen *at* the offending step.

Example::

    from sesmax_experiment.monitor import (
        BaseMonitor,
        MonitorVerdict,
        default_monitors,
    )


    class MaxSpeedMonitor(BaseMonitor):
        name = "max_speed"

        def __init__(self, ceiling=50.0):
            self.ceiling = ceiling

        def on_chunk_end(self, model, state, info):
            umax = float(jnp.nanmax(jnp.abs(state.zonal_velocity)))
            if umax > self.ceiling:
                return MonitorVerdict(
                    metrics={"u_max": umax},
                    terminate=True,
                    reason=f"|u|={umax:.1f} > {self.ceiling}",
                )
            return MonitorVerdict(metrics={"u_max": umax})


    monitors = [*default_monitors(), MaxSpeedMonitor(ceiling=20.0)]
"""

from sesmax_experiment._src.monitor import (
    BaseMonitor,
    ChunkInfo,
    ConservationDriftMonitor,
    CostMonitor,
    EnergyGrowthMonitor,
    ExpectedCostMonitor,
    HeldOutMonitor,
    InnovationMonitor,
    Monitor,
    MonitorVerdict,
    NonFiniteMonitor,
    SignalMonitor,
    SolverHealthMonitor,
    SpectralTailMonitor,
    SteadyStateMonitor,
    TendencyMonitor,
    ThroughputMonitor,
    WatchdogMonitor,
    default_monitors,
)


__all__ = [
    "BaseMonitor",
    "ChunkInfo",
    "ConservationDriftMonitor",
    "CostMonitor",
    "EnergyGrowthMonitor",
    "ExpectedCostMonitor",
    "HeldOutMonitor",
    "InnovationMonitor",
    "Monitor",
    "MonitorVerdict",
    "NonFiniteMonitor",
    "SignalMonitor",
    "SolverHealthMonitor",
    "SpectralTailMonitor",
    "SteadyStateMonitor",
    "TendencyMonitor",
    "ThroughputMonitor",
    "WatchdogMonitor",
    "default_monitors",
]
