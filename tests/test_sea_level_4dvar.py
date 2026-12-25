"""Maps of the sea level from tracks, each method from its parts, on a twin.

A reduced-order 4D-Var, optimal interpolation, MIOST and back-and-forth nudging.

The flux on wave packets of `sesmax_param`, the one-layer QG of `sesmax_ocean` and the
problem of `sesmax_experiment`, put together as the experiment of Le Guillou et al. is.
Here, and not with a package: the ocean and the experiment do not import each other.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import kernellib as kl
import numpy as np
import optax
import optimistix as optx
import paramax
import pytest
import vardax
from argminax.solve import GaussNewtonCG

import sesmax_experiment.problem as sxe
from sesmax_core.forcing import InterpolatedForcing
from sesmax_experiment.mapping import (
    CovariancePull,
    back_and_forth,
    back_and_forth_ensemble,
    dynamic_interpolation,
    explained_by,
    gridded_pulls,
    mean_correction,
    optimal_interpolation,
    pass_pulls,
)
from sesmax_ocean.qg import SeaLevelQG, SeaLevelQGState
from sesmax_param import (
    BasisForcing,
    HatInTime,
    SpatialBasis,
    packet_centers,
    priors,
    spatial_from_wave_packets,
    wave_packet_covariance,
    wave_packet_forcing,
)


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


def _rise(domain: Any) -> BasisForcing:
    """A plane over the box, whose height and slopes change over days (m)."""
    y, x = (domain.coords.T - 3e5) / 3e5
    return BasisForcing(
        coeffs=jnp.zeros((3, 3)),
        spatial=SpatialBasis.from_array(jnp.stack([jnp.ones_like(x), x, y], axis=1)),
        temporal=HatInTime(knots=DAY * jnp.asarray([0.0, 2.5, 5.0])),
        grid_shape=(26, 26),
    )


@pytest.mark.integration
def test_a_rise_beside_the_model_leaves_the_eddies_alone() -> None:
    """The sea warms by up to 10 cm, which QG can not make."""
    problem, path = _twin()
    rise = _rise(problem.model.domain)
    heights = jnp.asarray([[0.02, 0.01, 0.0], [0.06, 0.02, 0.01], [0.10, 0.02, 0.02]])
    warmed = eqx.tree_at(lambda r: r.coeffs, rise, heights)
    raised = jax.vmap(warmed)(problem.window.times)
    points = problem.observations
    read = sxe.observation_operator(points, problem.model, problem.window)
    seen = eqx.tree_at(
        lambda s: s.values,
        points,
        points.values + read(SeaLevelQGState(sea_level=raised)),
    )
    method = sxe.Minimise(
        optx.OptaxMinimiser(optax.lbfgs(), rtol=1e-3, atol=1e-3),
        max_steps=60,
        posterior=False,
    )

    def fit(**beside: Any) -> tuple[sxe.Problem, Any]:
        whole = dataclasses.replace(problem, observations=seen, **beside)
        return whole, sxe.estimate(whole, method=method).white

    alone, white = fit()
    without = _error(alone.run(white).sea_level, path)
    both, white = fit(
        rest={"sea_level": rise},
        unknowns={
            **problem.unknowns,
            "rest.sea_level.coeffs": sxe.Gaussian(jnp.zeros((3, 3)), 0.1),
        },
    )
    eddies = _error(both.run(white).sea_level, path)
    found = both.rest_path(white)["sea_level"]
    rest = _error(found, SeaLevelQGState(sea_level=raised))
    size = float(jnp.sqrt(jnp.mean(raised[8:] ** 2)))
    # 7.6 cm without the rest and 2.0 cm with it; the rise is found to 0.2 of 8.2 cm
    assert eddies < 0.4 * without
    assert rest < 0.1 * size


@pytest.mark.integration
def test_gauss_newton_fits_the_flux_and_the_starting_map() -> None:
    """The start is off by an eddy, which wave packets without a time can take away."""
    problem, path = _twin()
    model, start = problem.model, problem.state
    wavelength = 3.0e5
    packets = spatial_from_wave_packets(
        model.domain,
        packet_centers(model.domain, 1.75 * wavelength),
        wavelength=wavelength,
        directions=4,
        std=0.05,
    )
    eddy = 0.1 * jnp.exp(
        -jnp.sum((model.domain.coords - 3e5) ** 2, axis=-1) / (2 * 6e4**2)
    )
    wrong = start.sea_level + eddy.reshape(start.sea_level.shape)
    basis = vardax.linear_basis(packets.Phi, variance=packets.std**2)
    problem = sxe.Problem(
        model=model,
        state=SeaLevelQGState(sea_level=wrong),
        window=problem.window,
        observations=problem.observations,
        unknowns={
            **priors(model),
            "state.sea_level": vardax.LinearParameterization(basis, wrong),
        },
    )
    result = sxe.estimate(
        problem,
        method=sxe.LeastSquares(
            GaussNewtonCG(
                rtol=1e-2, atol=1e-2, max_cg_steps=30, cg_rtol=1e-2, cg_atol=1e-2
            ),
            max_steps=3,
            posterior=False,
        ),
    )

    def start_error(sea_level: Any) -> float:
        misfit = (sea_level - path.sea_level[0])[4:-5, 4:-5]
        return float(jnp.sqrt(jnp.mean(misfit**2)))

    # 2.6 cm before and 1.8 cm after: few passes cross the eddy while it is new
    assert start_error(result.estimate["state.sea_level"]) < 0.8 * start_error(wrong)
    fitted = problem.run(result.white)
    assert _error(fitted.sea_level, path) < 0.03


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
    gaussian = kl.RBF(lengthscale=scales / jnp.sqrt(2.0), variance=0.1**2)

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
            departures, kernel, model.domain.coords, times, reach=reach, group=group
        ).reshape(mean.shape)
        for name, kernel, reach, group in (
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


@pytest.mark.integration
def test_one_map_carried_by_the_model_explains_the_tracks() -> None:
    """DYMOST on a truth that the model makes from the packets of one wavelength."""
    problem, _ = _twin()
    model = eqx.tree_at(lambda m: m.flux, problem.model, None)
    seen, window = problem.observations, problem.window
    reference = 2 * DAYS
    times = BLOCK * np.arange(4 * DAYS + 1)
    background = SeaLevelQGState(
        sea_level=jnp.stack([model.background(time, model.grid) for time in times])
    )
    packets = spatial_from_wave_packets(
        model.domain,
        packet_centers(model.domain, 5.25e5),
        wavelength=3.0e5,
        directions=4,
        std=0.05,
    )
    reading = sxe.observation_operator(seen, model, window)

    def read(states: SeaLevelQGState) -> Any:
        # the states of a window start after its first step
        return reading(SeaLevelQGState(sea_level=states.sea_level[1:]))

    settings = {"reference": reference, "dt": BLOCK, "fade": 14 * DAY}
    nothing, count = jnp.zeros(seen.values.size), seen.values.size
    draw = np.random.default_rng(1).normal(size=packets.std.shape)
    # with no prior spread the fit is the background plus these amplitudes
    drawn = eqx.tree_at(
        lambda b: b.sea_level,
        background,
        background.sea_level.at[reference].add(
            (packets.Phi @ (packets.std * draw)).reshape(model.domain.Nx)
        ),
    )
    truth = dynamic_interpolation(
        model,
        drawn,
        packets.Phi[:, :1],
        jnp.zeros(1),
        read,
        nothing,
        jnp.eye(count),
        iterations=1,
        **settings,
    )
    fitted = dynamic_interpolation(
        model,
        background,
        packets.Phi,
        packets.std,
        read,
        read(truth),
        0.01**2 * jnp.eye(count),
        **settings,
    )
    left = (fitted.sea_level - truth.sea_level)[reference]
    start = (background.sea_level - truth.sea_level)[reference]
    assert float(jnp.std(left)) < 0.3 * float(jnp.std(start))


def _with_beta(model: SeaLevelQG, beta: float) -> SeaLevelQG:
    return eqx.tree_at(lambda m: m.box.consts.coriolis_gradient, model, beta)


def _free_twin(seed: int, beta: float = 0.0) -> tuple[SeaLevelQG, Any, Any]:
    """The model without a flux, a truth that it makes, and tracks across it.

    The truth starts as the jet with six eddies, which a map of the jet leaves out.
    """
    rng = np.random.default_rng(seed)
    model = _with_beta(eqx.tree_at(lambda m: m.flux, _model(), None), beta)
    y, x = np.meshgrid(*model.domain.coords_axis, indexing="ij")
    start = model.background(0.0, model.grid)
    signs, places = rng.choice([-0.12, 0.12], 6), rng.uniform(1e5, 5e5, (6, 2))
    for sign, (north, east) in zip(signs, places, strict=True):
        apart = (y - north) ** 2 + (x - east) ** 2
        start = start + sign * np.exp(-apart / (2 * 6e4**2))
    window = sxe.TimeWindow(dt=BLOCK, n_steps=4 * DAYS)
    after = window.run(model, SeaLevelQGState(sea_level=start))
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
    values = sxe.observation_operator(seen, model, window)(after)
    noise = 0.01 * rng.normal(size=values.shape)
    seen = eqx.tree_at(lambda s: s.values, seen, values + noise)
    return model, seen, jnp.concatenate([start[None], after.sea_level])


@pytest.mark.integration
def test_a_pull_with_a_covariance_beats_one_with_a_gain() -> None:
    """Each at its best on the oceans 0 to 2, out of nine settings.

    There the errors were 6.3, 5.6 and 6.1 mm against 7.3, 6.2 and 6.5 mm.
    """
    model, seen, truth = _free_twin(0)
    axes, times = model.domain.coords_axis, BLOCK * np.arange(4 * DAYS + 1)
    first = SeaLevelQGState(sea_level=model.background(0.0, model.grid))
    by_gain = back_and_forth(
        model,
        first,
        gridded_pulls(seen, axes, times, gain=0.7, fade=2 * DAY),
        dt=BLOCK,
    )
    by_covariance = back_and_forth(
        CovariancePull(model, axes, kl.RBF(lengthscale=6e4), 0.3),
        first,
        pass_pulls(seen, times),
        dt=BLOCK,
    )

    def error(path: Any) -> float:
        misfit = (path - truth)[:, 4:-5, 4:-5]
        return float(jnp.sqrt(jnp.mean(misfit**2)))

    without = error(jnp.stack([model.background(time, model.grid) for time in times]))
    assert error(by_covariance.sea_level) < 0.95 * error(by_gain.sea_level)
    assert error(by_covariance.sea_level) < 0.2 * without


@pytest.mark.integration
def test_the_mean_correction_shows_a_beta_that_the_model_lacks() -> None:
    """Nudging, on three oceans of five days, with a β five times that of 40° N.

    With the β of 40° N the correlations were 0.68, 0.58 and -0.01, against 0.50, 0.14
    and -0.26 for the right model: five days of six eddies are then too short to tell.
    """
    beta = 1e-10
    times = BLOCK * np.arange(4 * DAYS + 1)

    axes = _model().domain.coords_axis

    @eqx.filter_jit
    def explained(model: SeaLevelQG, seen: Any, start: Any) -> Any:
        path, increments = back_and_forth(
            CovariancePull(model, axes, kl.RBF(lengthscale=6e4), 0.3),
            SeaLevelQGState(sea_level=start),
            seen,
            dt=BLOCK,
            return_increments=True,
        )
        with_it, without = _with_beta(model, beta), _with_beta(model, 0.0)

        def drift(state: Any, time: Any) -> Any:
            """What β adds to the sea level in a block, per second."""
            ends = [m.step(state, BLOCK, t0=time).sea_level for m in (with_it, without)]
            return (ends[0] - ends[1]) / BLOCK

        starts = jax.tree.map(lambda leaf: leaf[:-1], path)
        process = jnp.mean(jax.vmap(drift)(starts, jnp.asarray(times[:-1])), axis=0)
        mean = mean_correction(increments.sea_level, BLOCK)
        return explained_by(mean, process, rim=5).correlation

    found = {"without": [], "right": []}
    for seed in range(3):
        model, seen, truth = _free_twin(seed, beta)
        pulls = pass_pulls(seen, times)
        for name, each in (("without", _with_beta(model, 0.0)), ("right", model)):
            each = _with_beta(each, jnp.asarray(each.box.consts.coriolis_gradient))
            found[name].append(float(explained(each, pulls, truth[0])))
    # 0.87, 0.92 and 0.62 against 0.49, 0.07 and -0.23
    assert np.mean(found["without"]) > 0.7, found
    assert abs(np.mean(found["right"])) < 0.3, found


def _drawn_starts(
    model: SeaLevelQG, seen: Any, count: int, rng: np.random.Generator
) -> Any:
    """Draws from the optimal interpolation of the start, given the tracks.

    Matheron's rule: a draw f of the prior, at the nodes and the points together, plus
    the map of what the tracks say beyond it, y + ε − f(S).
    """
    times = BLOCK * np.arange(1, 4 * DAYS + 1)
    edges = jnp.stack([model.background(time, model.grid) for time in times])
    window = sxe.TimeWindow(dt=BLOCK, n_steps=4 * DAYS)
    known = sxe.observation_operator(seen, model, window)(
        SeaLevelQGState(sea_level=edges)
    )
    values = np.asarray(seen.values - known)
    # the covariance of the eddies of _free_twin
    kernel = kl.RBF(lengthscale=jnp.array([4 * DAY, 8.5e4, 8.5e4]), variance=0.08**2)
    nodes = np.asarray(model.domain.coords)
    points = np.concatenate(
        [np.insert(nodes, 0, 0.0, axis=1), np.column_stack([seen.times, seen.coords])]
    )
    gram = np.asarray(kernel.gram(jnp.asarray(points)))
    root = np.linalg.cholesky(gram + 1e-9 * np.eye(len(points)))

    def of_one() -> np.ndarray:
        prior = root @ rng.normal(size=len(points))
        noisy = values + 0.01 * rng.normal(size=values.size)
        beyond = eqx.tree_at(
            lambda s: s.values, seen, jnp.asarray(noisy - prior[len(nodes) :])
        )
        maps = optimal_interpolation(beyond, kernel, nodes, [0.0], reach=6 * DAY)
        return prior[: len(nodes)] + maps[0]

    draws = np.stack([of_one() for _ in range(count)])
    start = model.background(0.0, model.grid)
    return SeaLevelQGState(sea_level=start + draws.reshape(count, *start.shape))


@pytest.mark.integration
def test_the_truth_is_within_the_error_bars_of_nudging() -> None:
    """At two standard deviations, with a model that is right."""
    model, seen, truth = _free_twin(0)
    axes, times = model.domain.coords_axis, BLOCK * np.arange(4 * DAYS + 1)
    found = back_and_forth_ensemble(
        CovariancePull(model, axes, kl.RBF(lengthscale=6e4), 0.3),
        _drawn_starts(model, seen, 30, np.random.default_rng(9)),
        seen,
        lambda tracks: pass_pulls(tracks, times),
        dt=BLOCK,
        key=jax.random.key(1),
    )
    inside = (slice(None), slice(4, -5), slice(4, -5))
    misfit = jnp.abs(found.mean.sea_level - truth)[inside]
    share = float(jnp.mean(misfit < 2.0 * found.std.sea_level[inside]))
    # 92 %, and 94 and 91 % on the oceans 1 and 2
    assert 0.90 < share < 0.98
