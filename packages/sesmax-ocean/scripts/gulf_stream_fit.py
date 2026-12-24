"""Fit the start of a Gulf Stream hindcast to the sea level of the days before it.

    uv run --script scripts/gulf_stream_data.py --starts 2018-01-01 2018-02-01 \\
        --days 60 --before 10 --out data/hindcast/gulf_stream.zarr
    uv run python scripts/gulf_stream_fit.py \\
        --data data/hindcast/gulf_stream.zarr --out data/hindcast/fitted.zarr

``gulf_stream_hindcast.py`` starts the model from one day. Here the model runs through
the days before the start as well, and 4D-Var picks the flow of the first of them so
that its sea level follows the maps of all of them. The forecast then starts from where
that run ends, and it is scored in the same way. The first guess is the reanalysis of
the first day. What is fitted is its error, a sum of smooth bumps in each layer. The
edges and the coast keep the flow of the start day through the whole run.

Only maps dated up to the start are used. They are analyses made after the fact, so the
last of them have seen some satellite passes of the days that follow. That is why the
trend of the last two days, carried on and dying out, is scored too: it is the rival to
beat over the first days. The settings were chosen on four starts of 2019.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import batched
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optimistix as optx
import xarray as xr
from functax.basis.local import rbf_basis
from gulf_stream_hindcast import (
    DAY,
    H,
    away_from_the_edges,
    box,
    centred,
    errors,
    finite,
    forecast,
    opened,
    report,
    smoothed,
)
from integrix.march import rk3_ssp_step
from jaxtyping import Array, Float, PRNGKeyArray
from scipy.ndimage import distance_transform_edt

from sesmax_experiment.problem import (
    Minimise,
    Observations,
    Problem,
    TimeWindow,
    estimate,
)
from sesmax_ocean.qg import BaroclinicQGState, OpenBaroclinicQG


SPACING = 1.0e5  # m between the bumps, which are 1.7 times as wide (FWHM)
RIM = 1.0e5  # m from the edges and the coast over which the start may differ
SPREAD = (0.10, 0.05, 0.03)  # m of sea level, the standard deviation in each layer
EVERY = 2  # days between the maps that are fitted
COARSEN = 4  # nodes between the points that are fitted
TREND = 2.0  # days, the span of the trend and the time in which it dies out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smooth", type=float, default=120.0, help="FWHM, km")
    parser.add_argument("--error", type=float, default=0.05, help="of a map, m")
    parser.add_argument("--iterations", type=int, default=15, help="of L-BFGS")
    parser.add_argument("--fade", type=float, default=30.0, help="days")
    parser.add_argument("--step", type=float, default=7200.0, help="of a forecast, s")
    parser.add_argument("--threads", type=int, default=3, help="starts run at once")
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)

    data = xr.open_zarr(args.data, consolidated=False).load().astype(float)
    if data["day"][0] > -TREND:
        raise ValueError(
            "the fit needs days before the start: gather them, --before 10"
        )
    closed = box(data.attrs, data["wet"].values > 0)
    scored = away_from_the_edges(closed, data.attrs["side"])

    def run(start: int) -> xr.Dataset:
        one = data.isel(start=start)
        model, surface = opened(closed, one, scored, args.smooth * 1e3)
        problem = window(model, surface, one, scored, args.smooth * 1e3, args.error)
        search = optx.LBFGS(rtol=1e-3, atol=1e-3)
        method = Minimise(search, max_steps=args.iterations, posterior=False)
        result = estimate(problem, method=method)
        last = jax.tree.map(lambda leaf: leaf[-1], problem.run(result.white))
        before, after = (
            args.error * float(jnp.sqrt(jnp.mean(residual**2)))
            for residual in (result.innovation, result.analysis_residual)
        )
        print(f"{one['start'].values:.10}  {before:.3f} m to {after:.3f} m", flush=True)
        ahead = one["ssh"].sel(day=slice(0, None))
        out = forecast(
            model, surface, last.potential_vorticity, ahead, scored, args.step
        )
        return out.assign(misfit_first_guess=before, misfit=after)

    done = []
    for batch in batched(range(data.sizes["start"]), args.threads):
        with ThreadPoolExecutor(args.threads) as pool:
            done += pool.map(run, batch)
        # every start compiles its own fit, and twelve of them fill the memory map
        jax.clear_caches()
    runs = xr.concat(done, dim="start")
    ahead = data.sel(day=slice(0, None))
    out = runs.assign_coords(ahead.coords)
    out["observed"] = centred(ahead["ssh"], scored)
    out["mean"] = centred(data["mean_ssh"], scored)
    out["scored"] = scored
    finite(out)
    out = xr.merge([out, errors(out, args.fade)])
    out["error_trend"] = trend_error(centred(data["ssh"], scored), scored)
    out.attrs = {**data.attrs, "smooth_km": args.smooth, "fade_days": args.fade}
    out.astype("float32").to_zarr(args.out, mode="w", zarr_format=3, consolidated=False)
    report(out)
    trend = 100 * np.sqrt((out["error_trend"] ** 2).mean("start"))
    leads = [day for day in (1, 3, 5, 7, 10, 15, 20, 30) if day < trend.size]
    print("trend", *(f"day {day}: {float(trend[day]):.1f}" for day in leads), sep="  ")


class Stepped(eqx.Module):
    """The model under a fixed SSP-RK3 step, whose gradient recomputes each stage.

    The gradient of the diffrax solve in ``model.step``, with its default solver and
    adjoint, took several times as long here, and as much more memory.
    """

    model: OpenBaroclinicQG

    def step(
        self, state: BaroclinicQGState, dt: float, *, t0: float = 0.0, **_: object
    ) -> BaroclinicQGState:
        @jax.checkpoint
        def tendency(state: BaroclinicQGState) -> BaroclinicQGState:
            return self.model.vector_field(t0, state)

        return rk3_ssp_step(state, tendency, dt)


class Bumps(eqx.Module):
    """The first state: a first guess and a sum of bumps in the ψ of each layer.

    ψ = ψᵣ + m (ψ₀ − ψᵣ + Σₐᵦ sₖ Yₐ(y) Xᵦ(x) ωₖₐᵦ), with ω ~ N(0, I). The model holds
    the reference flow ψᵣ on the edges and the coast, so m rises from 0 there to 1 at
    ``RIM``: a step in ψ would be a jet one cell wide.
    """

    model: OpenBaroclinicQG
    first_guess: Float[Array, "layer y x"]
    fade_in: Float[Array, "y x"]
    spread: Float[Array, " layer"]
    along_y: Float[Array, "y row"]
    along_x: Float[Array, "x column"]

    def decode(
        self, weights: Float[Array, "layer row column"], t: float | None = None
    ) -> BaroclinicQGState:
        error = jnp.einsum(
            "k, ya, xb, kab -> kyx", self.spread, self.along_y, self.along_x, weights
        )
        reference = self.model.reference_streamfunction
        departure = self.first_guess - reference + error
        return self.model.state_of(reference + self.fade_in * departure)

    def penalty(self, weights: Float[Array, "layer row column"]) -> Float[Array, ""]:
        return 0.5 * jnp.sum(weights**2)

    def init_control(
        self, *, key: PRNGKeyArray | None = None
    ) -> Float[Array, "layer row column"]:
        shape = (len(H), self.along_y.shape[1], self.along_x.shape[1])
        return jnp.zeros(shape)


def bumps(nodes: int, side: float) -> Array:
    """Gaussians along one axis, whose sum has a variance of at most 1."""
    x = jnp.arange(nodes) * side
    centres = jnp.arange(SPACING / 2, x[-1], SPACING)
    sigma = 1.7 * SPACING / np.sqrt(8 * np.log(2))
    basis = rbf_basis(x[:, None], centres[:, None], jnp.full(centres.size, sigma))
    return basis / jnp.sqrt((basis**2).sum(axis=1).max())


def fade_in(model: OpenBaroclinicQG, side: float) -> np.ndarray:
    """0 on the edges and the coast, and 1 from ``RIM`` on."""
    free = np.asarray(model.coast.wet) > 0.5
    # the last node is a ghost, past the edge
    free[[0, -2, -1]] = False
    free[:, [0, -2, -1]] = False
    return np.clip(distance_transform_edt(free) * side / RIM, 0.0, 1.0)


def window(
    model: OpenBaroclinicQG,
    surface: float,
    data: xr.Dataset,
    scored: xr.DataArray,
    width: float,
    error: float,
) -> Problem:
    """The flow of the first day, given the maps from there to the start."""
    side = data.attrs["side"]
    first = int(data["day"][0])
    # back from the start, whose state is the last one
    days = np.arange(0, first, -EVERY)[::-1]
    maps = data["ssh"].sel(day=days)

    points = np.zeros(scored.shape, dtype=bool)
    points[::COARSEN, ::COARSEN] = True
    points &= scored.values
    weights = jnp.asarray(scored.values / scored.values.sum())

    def sea_level(state: BaroclinicQGState) -> Float[Array, " point"]:
        height = surface * model.diagnose(state).streamfunction[0]
        return (height - jnp.sum(weights * height))[points]

    observed = centred(maps.copy(data=smoothed(maps, scored, width / side)), scored)
    return Problem(
        model=Stepped(model),
        state=BaroclinicQGState(
            potential_vorticity=jnp.zeros((len(H), *model.grid.shape))
        ),
        window=TimeWindow(dt=10800.0, ts=[float(day - first) * DAY for day in days]),
        observations=Observations(
            values=jnp.asarray(observed.values[:, points]),
            std=error,
            operator=sea_level,
        ),
        unknowns={
            "state": Bumps(
                model=model,
                first_guess=jnp.asarray(
                    smoothed(data["psi_before"], scored, width / side)
                ),
                fade_in=jnp.asarray(fade_in(model, side)),
                spread=jnp.asarray(SPREAD) / surface,
                along_y=bumps(scored.sizes["y"], side),
                along_x=bumps(scored.sizes["x"], side),
            )
        },
    )


def trend_error(ssh: xr.DataArray, scored: xr.DataArray) -> xr.DataArray:
    """The RMS error (m) of the trend of the last days, carried on and dying out."""
    first = ssh.sel(day=0, drop=True)
    ahead = ssh.sel(day=slice(0, None))
    rate = (first - ssh.sel(day=-TREND, drop=True)) / TREND
    trend = first + rate * TREND * (1.0 - np.exp(-ahead["day"] / TREND))
    return np.sqrt(((trend - ahead) ** 2).where(scored).mean(("y", "x")))


if __name__ == "__main__":
    main()
