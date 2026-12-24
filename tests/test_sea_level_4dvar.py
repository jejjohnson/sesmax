"""Maps of the sea level from tracks, each method from its parts, on a twin.

A reduced-order 4D-Var, optimal interpolation, MIOST and back-and-forth nudging.

The flux on wave packets of `sesmax_param`, the one-layer QG of `sesmax_ocean` and the
problem of `sesmax_experiment`, put together as the experiment of Le Guillou et al. is.
Here, and not with a package: the ocean and the experiment do not import each other.
"""

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import optimistix as optx
import paramax
import pytest

import sesmax_experiment.problem as sxe
from sesmax_core.forcing import InterpolatedForcing
from sesmax_experiment.mapping import (
    back_and_forth,
    gridded_pulls,
    optimal_interpolation,
)
from sesmax_ocean.qg import SeaLevelQG, SeaLevelQGState
from sesmax_param import priors, wave_packet_covariance, wave_packet_forcing


BLOCK = 21600.0
DAY = 86400.0
DAYS = 5
START = np.datetime64("2012-10-01")


@pytest.fixture(autouse=True)
def _float64() -> Any:
    with jax.enable_x64(True):
        yield


def _model() -> SeaLevelQG:
    """A box of 600 km around a jet whose edges change from day to day."""
    size = {"nx": 24, "ny": 24, "Lx": 6e5, "Ly": 6e5}
    y = np.arange(26) * 2.5e4
    jet = np.broadcast_to(-0.3 * np.tanh((y - 3e5) / 8e4)[:, None], (26, 26))
    maps = np.stack([jet * (1.0 + 0.02 * day) for day in range(DAYS + 1)])
    background = InterpolatedForcing.from_data(
        DAY * jnp.arange(DAYS + 1.0), jnp.asarray(maps)
    )
    still = SeaLevelQG.create(**size, background=background, substeps=12)
    # lifetimes and the window in seconds, so the flux is in m/s
    flux = wave_packet_forcing(
        still.domain,
        wavelengths=(2.0e5, 3.0e5),
        lifetime=lambda wavelength, centers: 5 * DAY * (wavelength / 3e5) ** 0.5,
        std=lambda wavelength, centers: 0.05 * (wavelength / 3e5) ** 2,
        duration=DAYS * DAY,
        directions=4,
    )
    return eqx.tree_at(
        lambda model: model.flux, still, flux, is_leaf=lambda leaf: leaf is None
    )


def _tracks(rng: np.random.Generator) -> list[dict[str, np.ndarray]]:
    """Two satellites, each with a straight pass across the box every 8 hours."""
    tracks = []
    for slope, first in ((0.4, 2.0), (-0.4, 6.0)):
        hours = np.arange(first, 24.0 * DAYS, 8.0)
        along = np.linspace(0.0, 5.75e5, 24)
        x = rng.uniform(0.0, 5.75e5, hours.size)[:, None] + slope * (along - 3e5)
        date = START + (hours * 3600).astype("timedelta64[s]")
        tracks.append(
            {
                "time": np.repeat(date, along.size),
                "lon": x.ravel(),
                "lat": np.tile(along, hours.size),
                "ssh": np.zeros(x.size),
            }
        )
    return tracks


def _twin() -> tuple[sxe.Problem, SeaLevelQGState]:
    """The problem of the control, with noisy tracks of a truth, and that truth."""
    rng = np.random.default_rng(0)
    model = _model()
    window = sxe.TimeWindow(dt=BLOCK, n_steps=4 * DAYS)
    start = SeaLevelQGState(sea_level=model.background(0.0, model.grid))
    seen = sxe.track_observations(
        _tracks(rng),
        value="ssh",
        std=0.01,
        start=START,
        length=DAYS * DAY,
        place=lambda lon, lat: (lat, lon),
        box=((0.0, 6e5), (0.0, 6e5)),
        block=BLOCK,
    )
    problem = sxe.Problem(
        model=model,
        state=start,
        window=window,
        observations=seen,
        unknowns=priors(model),
    )
    assert problem.size == sum(prior.mean.size for prior in priors(model).values())

    # a truth from the prior, and the tracks across it
    drawn = problem.decode(jnp.asarray(rng.normal(size=problem.size)))
    truth = eqx.tree_at(
        lambda m: [scale.coeffs.stored for scale in m.flux.forcings],
        model,
        list(drawn.values()),
    )
    path = window.run(truth, start)
    values = sxe.observation_operator(seen, truth, window)(path)
    noise = 0.01 * rng.normal(size=values.shape)
    seen = eqx.tree_at(lambda s: s.values, seen, values + noise)
    return eqx.tree_at(lambda p: p.observations, problem, seen), path


def _error(sea_level: Any, path: SeaLevelQGState) -> float:
    """The RMS error over the last three days, away from the edges."""
    misfit = (sea_level - path.sea_level)[8:, 4:-5, 4:-5]
    return float(jnp.sqrt(jnp.mean(misfit**2)))


@pytest.mark.integration
def test_the_flux_brings_the_sea_level_to_the_truth() -> None:
    problem, path = _twin()
    model, window, start = problem.model, problem.window, problem.state
    result = sxe.estimate(
        problem,
        method=sxe.Minimise(
            optx.OptaxMinimiser(optax.lbfgs(), rtol=1e-3, atol=1e-3),
            max_steps=60,
            posterior=False,
        ),
    )

    fitted = paramax.unwrap(
        eqx.tree_at(
            lambda m: [scale.coeffs.stored for scale in m.flux.forcings],
            model,
            list(result.estimate.values()),
        )
    )
    without = _error(window.run(model, start).sea_level, path)
    with_flux = _error(window.run(fitted, start).sea_level, path)
    assert without > 0.03
    assert with_flux < 0.4 * without


@pytest.mark.integration
def test_the_methods_without_a_gradient_map_the_tracks() -> None:
    """Each finds the departure from the maps of the edges, which is their mean."""
    problem, path = _twin()
    model, seen = problem.model, problem.observations
    times = BLOCK * np.arange(4 * DAYS + 1)
    # the states of a window start after its first step
    states = slice(len(times) - len(path.sea_level), None)
    mean = jnp.stack([model.background(time, model.grid) for time in times])
    without = _error(mean[states], path)

    reading = sxe.observation_operator(seen, model, problem.window)
    departures = eqx.tree_at(
        lambda s: s.values,
        seen,
        seen.values - reading(SeaLevelQGState(sea_level=mean[states])),
    )
    scales = jnp.array([5 * DAY, 8e4, 8e4])

    def gaussian(a: Any, b: Any) -> Any:
        lags = (a[:, None] - b[None]) / scales
        return 0.1**2 * jnp.exp(-jnp.sum(lags**2, axis=-1))

    packets = wave_packet_covariance(
        model.domain,
        wavelengths=(2.0e5, 3.0e5),
        lifetime=lambda wavelength, centers: 5 * DAY * (wavelength / 3e5) ** 0.5,
        std=lambda wavelength, centers: 0.03 * (wavelength / 3e5) ** 2,
        duration=DAYS * DAY,
        directions=4,
    )
    mapped = {
        name: mean
        + optimal_interpolation(
            departures, covariance, model.domain.coords, times, reach=reach, group=group
        ).reshape(mean.shape)
        for name, covariance, reach, group in (
            ("oi", gaussian, 3 * DAY, 1),
            ("miost", packets, DAYS * DAY, len(times)),
        )
    }
    pulls = gridded_pulls(seen, model.domain.coords_axis, times, gain=0.7, fade=DAY)
    still = eqx.tree_at(lambda m: m.flux, model, None)
    first = SeaLevelQGState(sea_level=mapped["oi"][0])
    mapped["bfn"] = back_and_forth(still, first, pulls, dt=BLOCK).sea_level

    errors = {name: _error(maps[states], path) for name, maps in mapped.items()}
    assert max(errors.values()) < 0.5 * without, (errors, without)
