"""Tests for the QG balance residual and invariant wiring in eval metrics.

Model construction + a few diagnose/inversion calls — no integration, fast
PR lane.

Moved from somax 9cb19b3: ``tests/eval/test_qg_balance.py``.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
from diagnostix import skill
from gridax import Mask2D

from sesmax_ocean._src.eval import pv_unknowns
from sesmax_ocean.eval import compute_eval_metrics, qg_balance_residual
from sesmax_ocean.qg import BarotropicQG, BarotropicQGState
from sesmax_ocean.swm import MultilayerShallowWater2D, MultilayerSW2DState


def _barotropic():
    return BarotropicQG.create(nx=32, ny=32, lateral_viscosity=100.0)


class TestQGBalanceResidual:
    def test_equals_the_norm_ratio_it_replaced(self) -> None:
        """diagnostix's RMS ratio is the old norm ratio on the unknowns.

        Oracle: the formula of the version that preceded diagnostix, written
        out here. The only numeric change is the dropped ``eps = 1e-30`` in the
        denominator, which is far below float64 round-off for any nonzero PV.
        """
        model = _barotropic()
        rng = np.random.default_rng(0)
        # The model's own bump would sit at machine-eps; add a perturbation so
        # the residual is a number, not noise.
        q = jnp.asarray(rng.normal(size=(model.grid.Ny, model.grid.Nx))) * 1e-5
        q_hat = model.ops.laplacian(model._invert_pv(q), at="T")
        trim = pv_unknowns(model)
        old = jnp.linalg.norm((q_hat - q)[trim]) / (jnp.linalg.norm(q[trim]) + 1e-30)
        new = qg_balance_residual(model, BarotropicQGState(potential_vorticity=q))
        np.testing.assert_allclose(float(new), float(old), rtol=1e-6, atol=1e-12)

    def test_unbalanced_state_matches_the_norm_ratio(self) -> None:
        """A state that does not close its inversion gives the same O(1) number."""
        model = _barotropic()
        rng = np.random.default_rng(1)
        q = jnp.asarray(rng.normal(size=(model.grid.Ny, model.grid.Nx)))
        psi = model._invert_pv(q)
        # Break the balance: score a PV that is not the Laplacian of psi.
        skewed = 1.25 * model.ops.laplacian(psi, at="T")
        trim = pv_unknowns(model)
        resid = model.ops.laplacian(psi, at="T") - skewed
        old = jnp.linalg.norm(resid[trim]) / (jnp.linalg.norm(skewed[trim]) + 1e-30)
        np.testing.assert_allclose(float(old), 0.2, rtol=1e-6)
        new = skill.qg_balance_residual(
            skewed,
            psi,
            model.grid,
            f0=1.0,
            mask=Mask2D.from_center(jnp.full(skewed.shape, jnp.nan).at[trim].set(1.0)),
        )
        np.testing.assert_allclose(float(new), float(old), rtol=1e-6)

    def test_zero_pv_is_zero_residual(self) -> None:
        model = _barotropic()
        state = BarotropicQGState(
            potential_vorticity=jnp.zeros((model.grid.Ny, model.grid.Nx))
        )
        assert float(qg_balance_residual(model, state)) == 0.0

    def test_inverted_state_closes_round_trip(self) -> None:
        """psi from inversion, then q = laplacian(psi) is self-consistent."""
        model = _barotropic()
        # A nonzero interior PV bump.
        q = jnp.zeros((model.grid.Ny, model.grid.Nx)).at[16, 16].set(1e-5)
        state = BarotropicQGState(potential_vorticity=q)
        # The residual measures ||laplacian(invert(q)) - q|| / ||q||; for a
        # consistent elliptic operator this is small.
        assert float(qg_balance_residual(model, state)) < 1e-3


class TestComputeEvalMetricsQG:
    def test_qg_model_reports_balance_and_invariants(self) -> None:
        model = _barotropic()
        q = jnp.zeros((model.grid.Ny, model.grid.Nx)).at[16, 16].set(1e-5)
        metrics = compute_eval_metrics(model, BarotropicQGState(potential_vorticity=q))
        assert "qg_balance_residual" in metrics
        assert "invariant_kinetic_energy" in metrics
        assert "invariant_enstrophy" in metrics
        # QG models do NOT report the velocity-divergence metrics.
        assert "rms_divergence" not in metrics

    def test_swm_model_reports_invariants(self) -> None:
        model = MultilayerShallowWater2D.create(
            nx=16, ny=16, num_layers=2, H=(500.0, 1500.0), g_prime=(9.81, 0.02)
        )
        sh = (2, model.grid.Ny, model.grid.Nx)
        h = model.strat.H[:, None, None] * jnp.ones(sh)
        state = model.apply_boundary_conditions(
            MultilayerSW2DState(
                thickness=h,
                zonal_velocity=jnp.zeros(sh),
                meridional_velocity=jnp.zeros(sh),
            )
        )
        metrics = compute_eval_metrics(model, state)
        assert "invariant_mass" in metrics
        assert "invariant_total_energy" in metrics
        # 3D multilayer state -> velocity-divergence metrics do not apply.
        assert "rms_divergence" not in metrics
