"""Unit tests for the sesmax_experiment.monitor protocol and built-in monitors.

These exercise the monitor objects directly with lightweight fakes — no
diffrax integration — so they run in the fast PR lane.
"""

from __future__ import annotations

import os
import signal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sesmax_experiment.monitor import (
    BaseMonitor,
    ChunkInfo,
    ConservationDriftMonitor,
    EnergyGrowthMonitor,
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


class _FakeState(eqx.Module):
    u: jnp.ndarray


class _FakeDiagnostics(eqx.Module):
    invs: dict

    def invariants(self) -> dict:
        return self.invs


class _FakeModel(eqx.Module):
    """Model whose ``diagnose`` returns caller-controlled invariants."""

    invs: dict = eqx.field(static=True)

    def diagnose(self, state):
        return _FakeDiagnostics(invs=self.invs)


class _PlainModel:
    """Non-eqx fake so invariant values can be JAX arrays (vector tests)."""

    def __init__(self, invs: dict) -> None:
        self._invs = invs

    def diagnose(self, state):
        return _FakeDiagnostics(invs=self._invs)


def _info(index=0, n_chunks=4, t0=0.0, t1=1.0, wall=0.1, snap=True, stats=None):
    return ChunkInfo(
        index=index,
        n_chunks=n_chunks,
        t0=t0,
        t1=t1,
        wall_seconds=wall,
        is_snapshot=snap,
        stats=stats or {},
    )


class TestProtocolConformance:
    def test_base_monitor_is_monitor(self) -> None:
        assert isinstance(BaseMonitor(), Monitor)

    def test_builtins_are_monitors(self) -> None:
        for mon in default_monitors():
            assert isinstance(mon, Monitor)

    def test_base_monitor_inert_defaults(self) -> None:
        verdict = BaseMonitor().on_chunk_end(None, None, _info())
        assert verdict == MonitorVerdict()
        assert not verdict.terminate


class TestNonFiniteMonitor:
    def test_clean_state_passes(self) -> None:
        v = NonFiniteMonitor().on_chunk_end(None, _FakeState(u=jnp.ones(4)), _info())
        assert not v.terminate

    def test_nan_state_terminates(self) -> None:
        state = _FakeState(u=jnp.array([1.0, jnp.nan]))
        v = NonFiniteMonitor().on_chunk_end(None, state, _info())
        assert v.terminate
        assert v.reason is not None and "non-finite" in v.reason


class TestEnergyGrowthMonitor:
    def test_warns_above_factor(self) -> None:
        mon = EnergyGrowthMonitor(factor=10.0)
        model_lo = _FakeModel(invs={"total_energy": 1.0})
        model_hi = _FakeModel(invs={"total_energy": 100.0})
        mon.on_run_start(model_lo, None, spec=None)
        v = mon.on_chunk_end(model_hi, None, _info())
        assert v.messages and "grew" in v.messages[0]
        assert not v.terminate  # no hard_factor

    def test_hard_factor_terminates(self) -> None:
        mon = EnergyGrowthMonitor(factor=2.0, hard_factor=10.0)
        mon.on_run_start(_FakeModel(invs={"total_energy": 1.0}), None, spec=None)
        v = mon.on_chunk_end(_FakeModel(invs={"total_energy": 50.0}), None, _info())
        assert v.terminate

    def test_hard_factor_below_the_warning_factor_still_terminates(self) -> None:
        """Growth past hard_factor stops the run even under factor (review)."""
        mon = EnergyGrowthMonitor(hard_factor=2.0)  # warning factor stays 10
        mon.on_run_start(_FakeModel(invs={"total_energy": 1.0}), None, spec=None)
        v = mon.on_chunk_end(_FakeModel(invs={"total_energy": 5.0}), None, _info())
        assert v.terminate

    def test_stable_energy_no_warning(self) -> None:
        mon = EnergyGrowthMonitor(factor=10.0)
        mon.on_run_start(_FakeModel(invs={"total_energy": 1.0}), None, spec=None)
        v = mon.on_chunk_end(_FakeModel(invs={"total_energy": 1.1}), None, _info())
        assert not v.messages and not v.terminate

    def test_falls_back_to_diagnostics_field(self) -> None:
        """Models without an energy invariant still get the early warning via
        a top-level scalar ``energy`` field on the Diagnostics object."""

        class _DiagWithEnergyField(eqx.Module):
            energy: jnp.ndarray

            def invariants(self) -> dict:
                return {}  # no energy in invariants -> must fall back

        class _ModelEnergyField(eqx.Module):
            e: float = eqx.field(static=True)

            def diagnose(self, state):
                return _DiagWithEnergyField(energy=jnp.asarray(self.e))

        mon = EnergyGrowthMonitor(factor=10.0)
        mon.on_run_start(_ModelEnergyField(e=1.0), None, spec=None)
        v = mon.on_chunk_end(_ModelEnergyField(e=100.0), None, _info())
        assert v.messages and "grew" in v.messages[0]

    def test_vector_energy_invariant_summed(self) -> None:
        """A per-layer vector energy invariant is summed, not float()'d."""
        mon = EnergyGrowthMonitor(factor=10.0)
        mon.on_run_start(
            _PlainModel(invs={"total_energy": jnp.array([0.5, 0.5])}), None, spec=None
        )
        v = mon.on_chunk_end(
            _PlainModel(invs={"total_energy": jnp.array([60.0, 60.0])}), None, _info()
        )
        assert v.messages and "grew" in v.messages[0]


class TestConservationDriftMonitor:
    def test_records_drift(self) -> None:
        mon = ConservationDriftMonitor(rtol_warn=1e-2)
        mon.on_run_start(_FakeModel(invs={"mass": 100.0}), None, spec=None)
        v = mon.on_chunk_end(_FakeModel(invs={"mass": 101.0}), None, _info())
        assert v.metrics["drift_mass"] == 0.01
        assert not v.terminate

    def test_warns_above_rtol(self) -> None:
        mon = ConservationDriftMonitor(rtol_warn=1e-3)
        mon.on_run_start(_FakeModel(invs={"mass": 100.0}), None, spec=None)
        v = mon.on_chunk_end(_FakeModel(invs={"mass": 110.0}), None, _info())
        assert v.messages

    def test_fail_terminates(self) -> None:
        mon = ConservationDriftMonitor(rtol_warn=1e-3, rtol_fail=0.05)
        mon.on_run_start(_FakeModel(invs={"mass": 100.0}), None, spec=None)
        v = mon.on_chunk_end(_FakeModel(invs={"mass": 200.0}), None, _info())
        assert v.terminate

    def test_zero_reference_skipped(self) -> None:
        mon = ConservationDriftMonitor()
        mon.on_run_start(_FakeModel(invs={"x": 0.0}), None, spec=None)
        v = mon.on_chunk_end(_FakeModel(invs={"x": 5.0}), None, _info())
        assert "drift_x" not in v.metrics

    def test_vector_invariant_summed_not_crash(self) -> None:
        """Per-layer vector invariants are summed, not float()'d (no crash)."""
        mon = ConservationDriftMonitor(rtol_warn=1e-2)
        mon.on_run_start(
            _PlainModel(invs={"mass": jnp.array([60.0, 40.0])}), None, spec=None
        )
        # total 100 -> 101 = 1% drift
        v = mon.on_chunk_end(
            _PlainModel(invs={"mass": jnp.array([61.0, 40.0])}), None, _info()
        )
        assert v.metrics["drift_mass"] == 0.01
        assert not v.terminate


class TestSolverHealthMonitor:
    def test_no_stats_inert(self) -> None:
        v = SolverHealthMonitor().on_chunk_end(None, None, _info(stats={}))
        assert v == MonitorVerdict()

    def test_rejected_rate(self) -> None:
        stats = {"num_accepted_steps": 8, "num_rejected_steps": 2}
        v = SolverHealthMonitor().on_chunk_end(None, None, _info(stats=stats))
        assert v.metrics["rejected_step_rate"] == 0.2

    def test_high_rejection_warns(self) -> None:
        stats = {"num_accepted_steps": 1, "num_rejected_steps": 9}
        v = SolverHealthMonitor().on_chunk_end(None, None, _info(stats=stats))
        assert v.messages

    def test_unsuccessful_result_warns(self) -> None:
        v = SolverHealthMonitor().on_chunk_end(
            None, None, _info(stats={"result_successful": False})
        )
        assert v.messages


class TestThroughputMonitor:
    def test_reports_throughput(self) -> None:
        v = ThroughputMonitor().on_chunk_end(
            None, None, _info(t0=0.0, t1=100.0, wall=2.0)
        )
        assert v.metrics["sim_s_per_wall_s"] == 50.0

    def test_zero_wall_inert(self) -> None:
        v = ThroughputMonitor().on_chunk_end(None, None, _info(wall=0.0))
        assert v == MonitorVerdict()


class TestWatchdogMonitor:
    def test_terminates_past_ceiling(self) -> None:
        mon = WatchdogMonitor(max_wall_s=-1.0)  # already exceeded
        mon.on_run_start(None, None, spec=None)
        v = mon.on_chunk_end(None, None, _info())
        assert v.terminate

    def test_within_budget_ok(self) -> None:
        mon = WatchdogMonitor(max_wall_s=1e9)
        mon.on_run_start(None, None, spec=None)
        v = mon.on_chunk_end(None, None, _info())
        assert not v.terminate


class TestSignalMonitor:
    def test_quiet_without_a_signal(self) -> None:
        mon = SignalMonitor()
        mon.on_run_start(None, None, spec=None)
        try:
            assert mon.on_chunk_end(None, None, _info()) == MonitorVerdict()
        finally:
            mon.on_run_end(None, None, ok=True)

    @pytest.mark.parametrize("number", [signal.SIGTERM, signal.SIGINT])
    def test_a_signal_is_a_resumable_stop(self, number: signal.Signals) -> None:
        mon = SignalMonitor()
        mon.on_run_start(None, None, spec=None)
        try:
            os.kill(os.getpid(), number)
            verdict = mon.on_chunk_end(None, None, _info())
        finally:
            mon.on_run_end(None, None, ok=False)
        assert verdict.terminate and verdict.resumable
        assert verdict.reason == f"received {number.name}"

    def test_the_handlers_of_before_are_put_back(self) -> None:
        before = signal.getsignal(signal.SIGTERM)
        mon = SignalMonitor(signals=(signal.SIGTERM,))
        mon.on_run_start(None, None, spec=None)
        assert signal.getsignal(signal.SIGTERM) != before
        mon.on_run_end(None, None, ok=True)
        assert signal.getsignal(signal.SIGTERM) == before


def test_default_monitors_membership() -> None:
    names = {m.name for m in default_monitors()}
    assert {"non_finite", "energy_growth", "conservation"} <= names
    assert not {"steady_state", "signal"} & names


class _Energy:
    """A model whose energy is its state, a number."""

    def diagnose(self, state):
        return _FakeDiagnostics(invs={"energy": state})


class TestSteadyStateMonitor:
    def _verdicts(self, energies, **kwargs) -> list[MonitorVerdict]:
        mon = SteadyStateMonitor(**kwargs)
        mon.on_run_start(_Energy(), energies[0], spec=None)
        return [mon.on_chunk_end(_Energy(), e, _info()) for e in energies[1:]]

    def test_it_ends_after_exactly_patience_steady_chunks(self) -> None:
        verdicts = self._verdicts([1.0, 2.0, 2.0, 2.0, 2.0], rtol=1e-3, patience=3)
        assert [v.terminate for v in verdicts] == [False, False, False, True]
        last = verdicts[-1]
        assert last.complete and last.reason is not None
        assert "3 chunks in a row" in last.reason

    def test_one_chunk_above_rtol_starts_the_count_again(self) -> None:
        energies = [1.0, 1.0, 1.0, 1.5, 1.5, 1.5]
        verdicts = self._verdicts(energies, rtol=1e-3, patience=2)
        assert [v.terminate for v in verdicts] == [False, True, False, False, True]

    def test_it_records_the_relative_change(self) -> None:
        (verdict,) = self._verdicts([1.0, 2.0])
        assert verdict.metrics == {"relative_change": 0.5}

    @pytest.mark.parametrize(("prev", "steady"), [(0.0, True), (1.0, False)])
    def test_a_zero_energy(self, prev: float, steady: bool) -> None:
        (verdict,) = self._verdicts([prev, 0.0], patience=1)
        assert verdict.terminate == steady

    def test_a_model_without_the_metric_is_refused(self) -> None:
        with pytest.raises(ValueError, match="no finite 'enstrophy'"):
            SteadyStateMonitor(metric="enstrophy").on_run_start(
                _Energy(), 1.0, spec=None
            )

    @pytest.mark.parametrize("bad", [{"rtol": 0.0}, {"patience": 0}])
    def test_its_numbers_are_positive(self, bad: dict) -> None:
        with pytest.raises(ValueError, match="must be positive"):
            SteadyStateMonitor(**bad)


class _EnergyModel(eqx.Module):
    """Diagnostics computed from the state, as a real model's are."""

    def diagnose(self, state):
        return _FakeDiagnostics(invs={"total_energy": 0.5 * jnp.sum(state.u**2)})


class TestTracedInputs:
    """A monitor that cannot read a traced input raises; it never passes (#277)."""

    @pytest.mark.parametrize("transform", ["grad", "jit"])
    def test_non_finite_raises_on_a_traced_state(self, transform) -> None:
        mon = NonFiniteMonitor()

        def f(u):
            mon.on_chunk_end(None, _FakeState(u=u), _info())
            return jnp.sum(u)

        traced = jax.grad(f) if transform == "grad" else jax.jit(f)
        with pytest.raises(TypeError, match=r"monitor 'non_finite'.*traced"):
            traced(jnp.ones(3))

    def test_energy_growth_raises_on_a_traced_state(self) -> None:
        mon = EnergyGrowthMonitor()
        mon.on_run_start(_EnergyModel(), _FakeState(u=jnp.ones(3)), spec=None)

        def f(u):
            mon.on_chunk_end(_EnergyModel(), _FakeState(u=u), _info())
            return jnp.sum(u)

        with pytest.raises(TypeError, match=r"monitor 'energy_growth'"):
            jax.grad(f)(jnp.ones(3))

    def test_conservation_drift_raises_on_a_traced_state(self) -> None:
        mon = ConservationDriftMonitor()

        def f(u):
            mon.on_run_start(_EnergyModel(), _FakeState(u=u), spec=None)
            return jnp.sum(u)

        with pytest.raises(TypeError, match=r"monitor 'conservation'"):
            jax.jit(f)(jnp.ones(3))

    def test_steady_state_raises_on_a_traced_state(self) -> None:
        mon = SteadyStateMonitor()
        mon.on_run_start(_EnergyModel(), _FakeState(u=jnp.ones(3)), spec=None)

        def f(u):
            mon.on_chunk_end(_EnergyModel(), _FakeState(u=u), _info())
            return jnp.sum(u)

        with pytest.raises(TypeError, match=r"monitor 'steady_state'"):
            jax.jit(f)(jnp.ones(3))

    def test_concrete_states_give_the_verdicts_of_before(self) -> None:
        mon = NonFiniteMonitor()
        assert mon.on_chunk_end(None, _FakeState(u=jnp.ones(3)), _info()) == (
            MonitorVerdict()
        )
        bad = mon.on_chunk_end(None, _FakeState(u=jnp.array([1.0, jnp.inf])), _info())
        assert bad.terminate
        assert bad.reason is not None and "u" in bad.reason


class _LinearDecay(eqx.Module):
    """``du/dt = -rate * u``, so the tendency's peak is known."""

    rate: float = 2.0

    def apply_boundary_conditions(self, state):
        return state

    def vector_field(self, t, state, args=None):
        return _FakeState(u=-self.rate * state.u)


class TestTendencyMonitor:
    def test_records_a_known_peak(self) -> None:
        state = _FakeState(u=jnp.array([0.5, -4.0, 1.0]))
        verdict = TendencyMonitor().on_chunk_end(_LinearDecay(), state, _info())
        assert verdict.metrics == {"max_tendency_u": pytest.approx(8.0)}
        assert not verdict.terminate

    def test_drops_the_ghost_ring(self) -> None:
        u = jnp.zeros((5, 5)).at[0, 0].set(100.0).at[2, 2].set(1.0)
        verdict = TendencyMonitor(ghost=1).on_chunk_end(
            _LinearDecay(), _FakeState(u=u), _info()
        )
        assert verdict.metrics["max_tendency_u"] == pytest.approx(2.0)

    def test_a_model_without_a_vector_field_raises(self) -> None:
        with pytest.raises(TypeError, match="vector_field"):
            TendencyMonitor().on_chunk_end(
                _FakeModel(invs={}), _FakeState(u=jnp.ones(3)), _info()
            )

    def test_raises_on_a_traced_state(self) -> None:
        mon = TendencyMonitor()

        def f(u):
            mon.on_chunk_end(_LinearDecay(), _FakeState(u=u), _info())
            return jnp.sum(u)

        with pytest.raises(TypeError, match=r"monitor 'tendency'.*traced"):
            jax.jit(f)(jnp.ones(3))


class TestSpectralTailMonitor:
    @pytest.mark.parametrize(("mode", "share"), [(2, 0.0), (7, 1.0)])
    def test_a_single_fourier_mode_has_a_known_tail_share(self, mode, share) -> None:
        x = np.arange(32)
        u = jnp.asarray(np.sin(2 * np.pi * mode * x / 32)[None, :] * np.ones((16, 1)))
        # Mode 7 of 32 points is 7/16 of the Nyquist wavenumber: below 2/3,
        # above 0.4.
        verdict = SpectralTailMonitor(cutoff_fraction=0.4, periodic=True).on_chunk_end(
            None, _FakeState(u=u), _info()
        )
        assert verdict.metrics["tail_share_u"] == pytest.approx(share, abs=1e-12)
        assert not verdict.terminate

    def test_two_equal_modes_split_the_variance(self) -> None:
        x = np.arange(64)
        u = np.cos(2 * np.pi * 3 * x / 64) + np.cos(2 * np.pi * 30 * x / 64)
        verdict = SpectralTailMonitor(periodic=True).on_chunk_end(
            None, _FakeState(u=jnp.asarray(u)), _info()
        )
        assert verdict.metrics["tail_share_u"] == pytest.approx(0.5)

    def test_a_smooth_field_between_walls_has_no_tail(self) -> None:
        # A ramp is smooth between walls, but periodic it jumps at the edges.
        ramp = jnp.linspace(0.0, 1.0, 64)[None, :] * jnp.ones((64, 1))
        wall = SpectralTailMonitor(periodic=False).on_chunk_end(
            None, _FakeState(u=ramp), _info()
        )
        box = SpectralTailMonitor(periodic=True).on_chunk_end(
            None, _FakeState(u=ramp), _info()
        )
        assert wall.metrics["tail_share_u"] < 1e-3
        assert box.metrics["tail_share_u"] > 10 * wall.metrics["tail_share_u"]

    def test_a_constant_field_has_no_tail(self) -> None:
        verdict = SpectralTailMonitor(periodic=True).on_chunk_end(
            None, _FakeState(u=jnp.ones((4, 4))), _info()
        )
        assert verdict.metrics["tail_share_u"] == 0.0

    def test_a_non_finite_field_has_a_nan_tail(self) -> None:
        # A blown-up run must not read as "no tail".
        u = jnp.ones((4, 4)).at[1, 2].set(jnp.inf)
        verdict = SpectralTailMonitor(periodic=True).on_chunk_end(
            None, _FakeState(u=u), _info()
        )
        assert np.isnan(verdict.metrics["tail_share_u"])

    def test_each_axis_takes_its_own_transform(self) -> None:
        # Smooth between walls in y, a single low Fourier mode in x.
        y = np.linspace(0.0, 1.0, 32)[:, None]
        x = np.arange(32)[None, :]
        u = jnp.asarray(y + np.cos(2 * np.pi * 2 * x / 32))
        mixed = SpectralTailMonitor(periodic=(False, True)).on_chunk_end(
            None, _FakeState(u=u), _info()
        )
        box = SpectralTailMonitor(periodic=True).on_chunk_end(
            None, _FakeState(u=u), _info()
        )
        assert mixed.metrics["tail_share_u"] < 1e-3
        assert box.metrics["tail_share_u"] > 10 * mixed.metrics["tail_share_u"]

    def test_a_model_that_states_no_boundary_raises(self) -> None:
        with pytest.raises(ValueError, match=r"periodic="):
            SpectralTailMonitor().on_chunk_end(
                None, _FakeState(u=jnp.ones((4, 4))), _info()
            )

    def test_cutoff_outside_the_unit_interval_raises(self) -> None:
        with pytest.raises(ValueError, match="cutoff_fraction"):
            SpectralTailMonitor(cutoff_fraction=0.0)

    def test_raises_on_a_traced_state(self) -> None:
        mon = SpectralTailMonitor(periodic=True)

        def f(u):
            mon.on_chunk_end(None, _FakeState(u=u), _info())
            return jnp.sum(u)

        with pytest.raises(TypeError, match=r"monitor 'spectral_tail'.*traced"):
            jax.grad(f)(jnp.ones((4, 4)))


@pytest.mark.parametrize("bc", ["periodic", "wall"])
def test_tendency_and_tail_run_host_side_on_a_built_model(bc) -> None:
    from sesmax_testing import LinearShallowWater2D, LinearSW2DState

    model = LinearShallowWater2D.create(nx=16, ny=12, bc=bc)
    shape = (model.grid.Ny, model.grid.Nx)
    y, x = np.meshgrid(np.arange(shape[0]), np.arange(shape[1]), indexing="ij")
    h = jnp.asarray(np.exp(-((x - 8.5) ** 2 + (y - 6.5) ** 2) / 8.0))
    zeros = jnp.zeros(shape)
    state = LinearSW2DState(h=h, u=zeros, v=zeros)
    info = _info()
    tendency = TendencyMonitor().on_chunk_end(model, state, info).metrics
    tail = SpectralTailMonitor().on_chunk_end(model, state, info).metrics
    assert set(tendency) == {"max_tendency_h", "max_tendency_u", "max_tendency_v"}
    # A height bump at rest drives the velocities, not the height.
    assert tendency["max_tendency_h"] == 0.0
    assert tendency["max_tendency_u"] > 0.0
    assert 0.0 <= tail["tail_share_thickness"] < 0.05


def test_tail_reads_the_walls_of_a_qg_basin() -> None:
    from sesmax_ocean.qg import BarotropicQG, BarotropicQGState

    model = BarotropicQG.create(nx=32, ny=32)
    centres = (np.arange(32) + 0.5) / 32
    q = np.zeros((34, 34))
    # Smooth in the basin, but not zero on its east and west walls.
    q[1:-1, 1:-1] = np.cos(np.pi * centres)[None, :] * np.sin(np.pi * centres)[:, None]
    state = BarotropicQGState(potential_vorticity=jnp.asarray(q))
    tail = SpectralTailMonitor().on_chunk_end(model, state, _info()).metrics
    assert tail["tail_share_potential_vorticity"] < 1e-4


def test_tail_wraps_only_longitude_on_the_sphere() -> None:
    from sesmax_ocean.spherical import SphericalSWM, SphericalSWMState

    model = SphericalSWM.create(nx=32, ny=16)
    assert SpectralTailMonitor()._periodic(model) == (False, True)
    shape = (model.grid.Ny, model.grid.Nx)
    lat = np.linspace(0.0, 1.0, shape[0] - 2)[:, None]
    lon = np.arange(shape[1] - 2)[None, :]
    h = np.zeros(shape)
    # A ramp in latitude, one low zonal mode in longitude.
    h[1:-1, 1:-1] = lat + np.cos(2 * np.pi * lon / (shape[1] - 2))
    zeros = jnp.zeros(shape)
    state = SphericalSWMState(
        thickness=jnp.asarray(h), zonal_velocity=zeros, meridional_velocity=zeros
    )
    tail = SpectralTailMonitor().on_chunk_end(model, state, _info()).metrics
    assert tail["tail_share_thickness"] < 1e-3
