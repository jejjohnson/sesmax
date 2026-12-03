"""The scenario of decaying 2-D turbulence, on BarotropicQG with beta = 0."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import jax
import numpy as np
import pytest
import yaml

from sesmax_ocean.qg import BarotropicQG, BarotropicQGState
from sesmax_ocean.scenarios import (
    ForcingFields,
    IncompatiblePairError,
    build_ocean_run,
    build_scenario,
    check_compatible,
    compatible_models,
)


CONFIG = (
    Path(__file__).resolve().parents[2] / "configs" / "decaying_turbulence_bt_qg.yaml"
)
INTERIOR = (slice(1, -1), slice(1, -1))


def _block(**blocks: Any) -> dict[str, Any]:
    return {"name": "decaying_turbulence", "grid": {"nx": 32, "ny": 32}, **blocks}


def _run(nu: float, **initial: Any) -> Any:
    scenario = _block(initial_condition={"params": initial}) if initial else _block()
    model = {"name": "barotropic_qg", "params": {"lateral_viscosity": nu}}
    return build_ocean_run({"scenario": scenario, "model": model})


def test_the_scenario_has_no_beta_and_no_forcing() -> None:
    scenario = build_scenario(_block())
    assert scenario.constants.coriolis_gradient == 0.0
    assert scenario.forcing == ForcingFields()
    assert dict(scenario.forcing_params) == {}
    assert scenario.initial_condition.kind == "random_vorticity"
    assert scenario.geometry.Lx == scenario.geometry.Ly == 1.0e6


def test_it_runs_on_the_barotropic_model_only() -> None:
    check_compatible("decaying_turbulence", "barotropic_qg")
    assert compatible_models("decaying_turbulence") == ("barotropic_qg",)
    with pytest.raises(IncompatiblePairError, match="barotropic_qg"):
        check_compatible("decaying_turbulence", "nonlinear_swm")


@pytest.mark.parametrize(
    ("blocks", "match"),
    [
        ({"grid": {"nx": 8, "ny": 8, "Lz": 1.0}}, "Lz"),
        ({"consts": {"coriolis_gradient": 1.6e-11}}, "coriolis_gradient"),
        ({"forcing": {"wind_amplitude": 1.0e-12}}, "forcing"),
        ({"nondim": {"rossby": 0.1}}, "beta_hat"),
        ({"initial_condition": {"type": "vortex"}}, "vortex"),
    ],
)
def test_a_block_it_does_not_take_is_refused(
    blocks: dict[str, Any], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        build_scenario(_block() | blocks)


def test_the_start_is_random_vorticity_of_its_amplitude() -> None:
    q = np.asarray(_run(50.0, amplitude=2.0e-5, seed=3).state0.potential_vorticity)
    np.testing.assert_allclose(np.sqrt(np.mean(q[INTERIOR] ** 2)), 2.0e-5, rtol=1e-5)
    # Zero on the walls, which lie on the corners 0 and N.
    for wall in (q[0], q[-2], q[:, 0], q[:, -2]):
        assert float(np.abs(wall).max()) == 0.0


def test_the_seed_sets_the_start() -> None:
    first, again = (
        np.asarray(_run(50.0, seed=1).state0.potential_vorticity) for _ in range(2)
    )
    np.testing.assert_array_equal(first, again)
    assert not np.array_equal(
        first, np.asarray(_run(50.0, seed=2).state0.potential_vorticity)
    )


def test_the_config_builds_a_moving_start() -> None:
    spec = yaml.safe_load(CONFIG.read_text("utf-8"))
    spec["scenario"]["grid"] |= spec["debug"]["scenario"]["grid"]
    run = build_ocean_run(spec)
    assert isinstance(run.model, BarotropicQG)
    assert run.model.consts.coriolis_gradient == 0.0
    assert float(np.abs(np.asarray(run.state0.potential_vorticity)).max()) > 0.0


def _tendency(beta: float, q: np.ndarray) -> np.ndarray:
    model = BarotropicQG.create(
        nx=64, ny=64, coriolis_gradient=beta, lateral_viscosity=50.0
    )
    state = model.apply_boundary_conditions(BarotropicQGState(potential_vorticity=q))
    return np.asarray(model.vector_field(0.0, state).potential_vorticity)


@pytest.mark.slow
def test_the_tendency_is_linear_in_beta() -> None:
    """beta = 0 removes a term exactly linear in beta, and nothing else."""
    with jax.enable_x64(True):
        q = 1.0e-5 * np.random.default_rng(0).standard_normal((66, 66))
        at_zero = _tendency(0.0, q)
        once = _tendency(1.6e-11, q) - at_zero
        twice = _tendency(3.2e-11, q) - at_zero
    # Round-off in float64 of the beta term, which is far from zero.
    np.testing.assert_allclose(
        twice, 2.0 * once, rtol=0, atol=1e-12 * np.abs(once).max()
    )
    assert np.abs(once).max() > 0.0


@pytest.mark.slow
@pytest.mark.parametrize("nu", [0.0, 50.0])
def test_energy_and_enstrophy_decay_only_with_viscosity(nu: float) -> None:
    """The Arakawa Jacobian keeps both; viscosity takes both away.

    The rates are the tendency's projections, ``dZ/dt = sum q dq/dt`` and
    ``dE/dt = -sum psi dq/dt`` over the interior, relative to the sums of their
    magnitudes. Without viscosity they are round-off in float64 (about 1e-17).
    """
    with jax.enable_x64(True):
        run = _run(nu)
        model, state = run.model, run.state0
        q = np.asarray(state.potential_vorticity)[INTERIOR]
        dq = np.asarray(model.vector_field(0.0, state).potential_vorticity)[INTERIOR]
        psi = np.asarray(model.diagnose(state).streamfunction)[INTERIOR]
    enstrophy_rate = np.sum(q * dq) / np.sum(np.abs(q * dq))
    energy_rate = -np.sum(psi * dq) / np.sum(np.abs(psi * dq))
    if nu == 0.0:
        assert abs(enstrophy_rate) < 1e-12
        assert abs(energy_rate) < 1e-12
    else:
        assert enstrophy_rate < 0.0
        assert energy_rate < 0.0
