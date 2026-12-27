"""DYMOST as one fit of a period, with the one-layer QG of `sesmax_ocean`, on a twin.

Here, and not with a package: the ocean and the experiment do not import each other.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import kernellib as kl
import numpy as np
import pytest
from gridax import Mask2D

from sesmax_core.forcing import InterpolatedForcing
from sesmax_experiment.mapping import box_sines, flow_smoother
from sesmax_experiment.problem import PointObservations
from sesmax_ocean.qg import SeaLevelQG, SeaLevelQGState


BLOCK, DAY, DAYS = 21600.0, 86400.0, 8
BETA = 1.8e-11


@pytest.fixture(autouse=True)
def _float64() -> Any:
    with jax.enable_x64(True):
        yield


def _around(beta: float, land: np.ndarray | None = None, **changes: Any) -> Any:
    """From maps and the steps in a block to QG on a box of 600 km."""

    def model(maps: Any, substeps: int) -> SeaLevelQG:
        return SeaLevelQG.create(
            nx=24,
            ny=24,
            Lx=6e5,
            Ly=6e5,
            background=InterpolatedForcing.from_data(
                DAY * jnp.arange(float(len(maps))), jnp.asarray(maps)
            ),
            coriolis_gradient=beta,
            mask=None if land is None else Mask2D.from_mask(~land),
            substeps=substeps,
            **changes,
        )

    return model


def _two_eddies(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Two eddies, which turn around each other."""
    return sum(
        0.5 * np.exp(-((x - east) ** 2 + (y - 3e5) ** 2) / 7e4**2)
        for east in (2.4e5, 3.6e5)
    )


def _run(model: SeaLevelQG, level: np.ndarray) -> np.ndarray:
    """The sea level at the start of every block."""
    step = jax.jit(lambda level: model.step(SeaLevelQGState(level), BLOCK).sea_level)
    levels = [level]
    for _ in range(4 * DAYS):
        levels.append(np.asarray(step(levels[-1])))
    return np.stack(levels)


@pytest.mark.slow
@pytest.mark.parametrize("coast", [False, True])
def test_the_flow_lowers_the_error_of_the_maps_even_without_beta(coast: bool) -> None:
    grid = _around(0.0)(np.zeros((2, 26, 26)), 1).domain
    y, x = np.meshgrid(*grid.coords_axis, indexing="ij")
    land = (y > 4.2e5) & (x < 2.5e5) if coast else None
    around = _around(BETA, land)

    # --- a truth ---
    still = np.zeros((DAYS + 1, *y.shape))
    level = _two_eddies(y, x)
    model = around(still, 12)
    if coast:
        level = np.where(land, 0.0, level)
    truth = _run(model, level)

    # --- a few points at the starts of blocks and on nodes ---
    rng = np.random.default_rng(0)
    block = rng.integers(0, len(truth), 60)
    row, column = rng.integers(5, 19, (2, 60))
    held = np.ones(60, dtype=bool) if land is None else ~land[row, column]
    seen = PointObservations(
        values=jnp.asarray(truth[block, row, column] + 0.005 * rng.normal(size=60)),
        std=0.005,
        coords=jnp.asarray(np.column_stack([y[row, 0], x[0, column]])),
        times=jnp.asarray(BLOCK * block),
        valid=jnp.asarray(held),
        observable="ssh",
    )
    sines = box_sines(*grid.coords_axis, shortest=7e4)
    kernel = kl.RBF(lengthscale=jnp.array([5e4, 5e4]), variance=0.02)

    def error(model_around: Any) -> float:
        maps = flow_smoother(
            model_around,
            seen,
            sines,
            jnp.asarray(still),
            [(kernel, 6.0 * DAY)],
            state_of=SeaLevelQGState,
            dt=BLOCK,
            repeats=2,
            fade=8e4,
            model_on_open_water=None if land is None else _around(0.0),
        ).on_nodes()
        missed = np.asarray(maps) - truth[::4]
        if land is not None:
            missed = missed[:, ~land]
        return float(np.sqrt(np.mean(missed**2)))

    # the fit does not know that f varies
    carried, still_water = error(_around(0.0, land)), error(None)
    assert carried < 0.85 * still_water


@pytest.mark.slow
def test_the_points_choose_the_deformation_radius_of_the_ocean_they_come_from() -> None:
    speed = 2.7  # m/s, a radius c / f₀ of 30 km
    still = np.zeros((DAYS + 1, 26, 26))
    model = _around(BETA, wave_speed=speed)(still, 12)
    y, x = np.meshgrid(*model.domain.coords_axis, indexing="ij")
    truth = _run(model, _two_eddies(y, x))

    rng = np.random.default_rng(0)
    block = rng.integers(0, len(truth), 400)
    row, column = rng.integers(5, 19, (2, 400))
    seen = PointObservations(
        values=jnp.asarray(truth[block, row, column] + 0.005 * rng.normal(size=400)),
        std=0.005,
        coords=jnp.asarray(np.column_stack([y[row, 0], x[0, column]])),
        times=jnp.asarray(BLOCK * block),
        valid=jnp.ones(400, dtype=bool),
        observable="ssh",
    )
    sines = box_sines(*model.domain.coords_axis, shortest=9e4)

    def fit(model_around: Any, first_maps: Any) -> Any:
        return flow_smoother(
            model_around,
            seen,
            sines,
            first_maps,
            # what the model gets wrong lasts. Where it changes in days, it explains
            # the points as well as the flow does, and they no longer tell the radii
            # apart
            [(kl.RBF(lengthscale=jnp.array([5e4, 5e4]), variance=0.02), 20.0 * DAY)],
            state_of=SeaLevelQGState,
            dt=BLOCK,
            # around the same maps for every radius, which makes the evidence fair
            repeats=0,
            fade=8e4,
        )

    first = fit(None, jnp.asarray(still)).on_nodes()
    half, right, twice = (
        float(fit(_around(BETA, wave_speed=c), first).log_evidence)
        for c in (0.5 * speed, speed, 2.0 * speed)
    )
    # it leads by 20 or more with each of three draws of the points
    assert right > max(half, twice) + 10.0
