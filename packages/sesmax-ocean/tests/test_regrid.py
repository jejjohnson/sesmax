"""A state of a coarse grid starts a run on a finer one."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import einx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sesmax_ocean.qg import BarotropicQG, BarotropicQGState
from sesmax_ocean.regrid import regrid_state
from sesmax_ocean.scenarios import build_ocean_run
from sesmax_ocean.swm import NonlinearShallowWater2D, NonlinearSW2DState


MODELS = (
    "barotropic_qg",
    "multilayer_qg",
    "nonlinear_swm",
    "multilayer_nonlinear_swm",
    "reparam_multilayer_qg",
)


def _spec(name: str, n: int, length: float = 1.0e6) -> dict[str, Any]:
    layers = {"H": [500.0, 4500.0], "g_prime": [9.81, 0.025]}
    walls = {"bc": "wall"} if "qg" not in name else {}
    return {
        "scenario": {
            "name": "double_gyre",
            "grid": {"Lx": length, "Ly": length},
            "forcing": {"wind_amplitude": 1.0e-12},
        },
        "model": {
            "name": name,
            "stratification": layers if "multilayer" in name else {},
            "params": {"lateral_viscosity": 500.0, **walls},
        },
        "discretization": {"kind": "grid", "nx": n, "ny": n},
    }


def _basin(n: int, **kwargs: Any) -> BarotropicQG:
    return BarotropicQG.create(nx=n, ny=n, **kwargs)


def _vorticity(model: BarotropicQG) -> BarotropicQGState:
    """Noise in the basin, which any grid holds at its own nodes only."""
    q = jax.random.normal(jax.random.key(0), model.grid.shape)
    return model.apply_boundary_conditions(BarotropicQGState(potential_vorticity=q))


@pytest.mark.parametrize("name", MODELS)
def test_every_model_on_a_plane_gets_a_state_of_its_grid(name: str) -> None:
    with jax.enable_x64(True):
        coarse, fine = (build_ocean_run(_spec(name, n)) for n in (8, 12))
        state = regrid_state(coarse.model, coarse.state0, fine.model)
        # Rest stays rest, layers and ghosts included.
        for got, wanted in zip(
            jax.tree.leaves(state), jax.tree.leaves(fine.state0), strict=True
        ):
            np.testing.assert_allclose(got, wanted, rtol=1e-5, atol=1e-6)


def test_the_vorticity_is_kept_at_the_shared_corners() -> None:
    coarse, fine = _basin(6), _basin(12)
    state = _vorticity(coarse)
    q = np.asarray(state.potential_vorticity)[:7, :7]
    refined = np.asarray(regrid_state(coarse, state, fine).potential_vorticity)
    np.testing.assert_allclose(refined[:13:2, :13:2], q, atol=1e-6)
    # Halfway between two corners, their mean.
    between = 0.5 * (q[:, :-1] + q[:, 1:])
    np.testing.assert_allclose(refined[:13:2, 1:13:2], between, atol=1e-6)


def test_the_same_grid_changes_nothing() -> None:
    model = _basin(6)
    state = _vorticity(model)
    same = regrid_state(model, state, model)
    np.testing.assert_array_equal(same.potential_vorticity, state.potential_vorticity)


def _box(n: int, **kwargs: Any) -> NonlinearShallowWater2D:
    kwargs = {"Lx": 1.0, "Ly": 1.0, "mean_depth": 10.0, "bc": "wall", **kwargs}
    return NonlinearShallowWater2D.create(nx=n, ny=n, **kwargs)


def _slopes(n: int) -> NonlinearSW2DState:
    """h, u and v linear in x and y, each at its own points."""
    face = jnp.arange(n + 2.0) / n
    cell = face - 0.5 / n
    plane = lambda y, x: einx.add("y, x -> y x", 2.0 * y, 3.0 * x)
    return NonlinearSW2DState(
        thickness=10.0 + plane(cell, cell),
        zonal_velocity=plane(cell, face),
        meridional_velocity=plane(face, cell),
    )


def test_each_field_is_read_at_its_own_points() -> None:
    coarse, fine = _box(8), _box(12)
    state = regrid_state(coarse, _slopes(8), fine)
    # Away from the walls, whose ghosts are not on the slope.
    inside = (slice(3, 10), slice(3, 10))
    for name in ("thickness", "zonal_velocity", "meridional_velocity"):
        got, wanted = getattr(state, name), getattr(_slopes(12), name)
        np.testing.assert_allclose(got[inside], wanted[inside], rtol=1e-5)


@pytest.mark.parametrize("n", [12, 16])
def test_the_volume_is_kept_and_the_walls_are_closed(n: int) -> None:
    with jax.enable_x64(True):
        coarse, fine = _box(8), _box(n)
        noise = jax.random.uniform(jax.random.key(1), coarse.grid.shape)
        state = NonlinearSW2DState(
            thickness=10.0 + noise, zonal_velocity=noise, meridional_velocity=noise
        )
        refined = regrid_state(coarse, state, fine)
        mean = lambda h: float(jnp.mean(h[1:-1, 1:-1]))
        assert mean(refined.thickness) == pytest.approx(mean(state.thickness), rel=1e-6)
        assert not np.any(np.asarray(refined.zonal_velocity)[:, [0, n]])
        assert not np.any(np.asarray(refined.meridional_velocity)[[0, n]])


def test_a_nearly_dry_layer_stays_positive() -> None:
    """Reading 3 cells at 4 adds volume here, and taking it off is not a shift."""
    coarse, fine = _box(3), _box(4)
    rest = jnp.zeros(coarse.grid.shape)
    state = NonlinearSW2DState(
        thickness=(rest + 0.01).at[:, 1].set(100.0),
        zonal_velocity=rest,
        meridional_velocity=rest,
    )
    refined = regrid_state(coarse, state, fine).thickness
    assert float(refined[1:-1, 1:-1].min()) > 0.0


@pytest.mark.parametrize("wanted", [14, 15])
def test_a_periodic_flow_stays_uniform(wanted: int) -> None:
    """In float32 the last face of 7 -> 14 rounds to beyond the box."""
    coarse, fine = _box(7, bc="periodic"), _box(wanted, bc="periodic")
    ones = jnp.ones(coarse.grid.shape)
    state = NonlinearSW2DState(
        thickness=ones, zonal_velocity=ones, meridional_velocity=ones
    )
    for field in jax.tree.leaves(regrid_state(coarse, state, fine)):
        np.testing.assert_allclose(field, 1.0, rtol=1e-6)


def _layered(depths: list[float]) -> Any:
    spec = _spec("multilayer_qg", 8)
    gravities = [9.81, 0.025, 0.0125][: len(depths)]
    spec["model"]["stratification"] = {"H": depths, "g_prime": gravities}
    return build_ocean_run(spec).model


@pytest.mark.parametrize(
    ("source", "target", "reason"),
    [
        (lambda: _basin(8), lambda: _basin(6), "fewer cells"),
        (lambda: _basin(6), lambda: _basin(8, Lx=2.0e6), "another domain"),
        (lambda: _basin(6), lambda: _box(8), "one model"),
        (
            lambda: _box(6),
            lambda: _box(8, seabed=jnp.ones((10, 10))),
            "coast or a seabed",
        ),
        (lambda: _box(6), lambda: _box(8, bc="periodic"), "bc='wall'"),
        (
            lambda: _layered([400.0, 3600.0]),
            lambda: _layered([400.0, 1100.0, 2600.0]),
            "layers",
        ),
    ],
)
def test_what_cannot_be_read_point_by_point_is_refused(
    source: Any, target: Any, reason: str
) -> None:
    model = source()
    with pytest.raises(ValueError, match=reason):
        regrid_state(model, None, target())


@pytest.mark.integration
def test_a_coarse_spin_up_starts_a_fine_run(tmp_path: Path) -> None:
    """It is much nearer the fine run's own circulation than a start from rest."""
    sim = pytest.importorskip("sesmax_experiment.sim")

    def spec(n: int, days: float) -> Any:
        times = {"t0": 0.0, "t1": days * 86400.0, "dt": 3600.0}
        blocks = _spec("barotropic_qg", n)
        blocks["model"]["params"] |= {"lateral_viscosity": 4000.0, "bottom_drag": 5e-7}
        return sim.RunSpec.from_dict(
            {**blocks, "timestepping": {**times, "save_interval": times["t1"]}}
        )

    sim.spinup(spec(16, 200.0), tmp_path / "coarse")
    reference = sim.spinup(spec(32, 210.0), tmp_path / "fine").state
    short = sim.simulate(spec(32, 10.0), tmp_path / "rest").state
    started = sim.restart(
        spec(32, 10.0),
        tmp_path / "started",
        restart_from=tmp_path / "coarse" / "final_state.zarr",
        regrid=True,
    ).state

    def distance(state: Any) -> float:
        apart = state.potential_vorticity - reference.potential_vorticity
        return float(jnp.linalg.norm(apart))

    assert distance(started) < 0.1 * distance(short)
    parent = json.loads((tmp_path / "started" / "manifest.json").read_text())["parent"]
    assert parent["regridded"] is True and parent["t"] is None
