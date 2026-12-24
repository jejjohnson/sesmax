"""Forecast the sea level of the Gulf Stream from one real day, and score it.

    uv run python scripts/gulf_stream_hindcast.py \\
        --data data/hindcast/gulf_stream.zarr --out data/hindcast/forecasts.zarr

Each start of ``gulf_stream_data.py`` runs in the three-layer QG model, in a box whose
edges stay open to the flow of that day. The forecast of the sea level is the observed
map of the start plus the change of the model's. Its error is set beside those of
persistence (the first map, unchanged) and of a fade (the first map, relaxing to the
long-term mean), and of the forecast with the same fade. The states of the model are
kept beside the forecasts, a day apart, for a later run to start from.

The start is smoothed: the maps of DUACS resolve about 150 km, so the model cannot be
right about finer eddies, and their motion only adds error. The width of the smoothing
and the time of the fade were chosen on the starts of January and July 2019, so score
other years. The day of the start is an analysis made after the fact, not what a
forecaster had on the day.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import xarray as xr
from gridax import Mask2D
from gridax.schemes import WENO
from scipy.ndimage import gaussian_filter

from sesmax_core.train import rollout
from sesmax_ocean.qg import BaroclinicQG, BaroclinicQGState, OpenBaroclinicQG


DAY = 86400.0
H = (400.0, 1100.0, 2600.0)  # m, the layers gulf_stream_data.py averages over
G_PRIME = (9.81, 0.025, 0.0125)  # m/s²
UNSCORED = 1.0e5  # m from the edges, which hold the flow of the first day


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--days", type=int, help="all the days of the data")
    parser.add_argument("--smooth", type=float, default=120.0, help="FWHM, km")
    parser.add_argument("--fade", type=float, default=30.0, help="days")
    parser.add_argument("--step", type=float, default=7200.0, help="s")
    parser.add_argument("--threads", type=int, default=2, help="starts run at once")
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)

    data = xr.open_zarr(args.data, consolidated=False).load().astype(float)
    data = data.sel(day=slice(0, args.days))
    closed = box(data.attrs, data["wet"].values > 0)
    scored = away_from_the_edges(closed, data.attrs["side"])

    def run(start: int) -> xr.Dataset:
        one = data.isel(start=start)
        model, surface = opened(closed, one, scored, args.smooth * 1e3)
        rest = jnp.zeros((len(H), *model.grid.shape))
        return forecast(model, surface, rest, one["ssh"], scored, args.step)

    with ThreadPoolExecutor(args.threads) as pool:
        runs = xr.concat(pool.map(run, range(data.sizes["start"])), dim="start")
    out = runs.assign_coords(data.coords)
    out["observed"] = centred(data["ssh"], scored)
    out["mean"] = centred(data["mean_ssh"], scored)
    out["scored"] = scored
    finite(out)
    out = xr.merge([out, errors(out, args.fade)])
    out.attrs = {**data.attrs, "smooth_km": args.smooth, "fade_days": args.fade}
    out.astype("float32").to_zarr(args.out, mode="w", zarr_format=3, consolidated=False)
    report(out)


def box(numbers: dict, nodes: np.ndarray) -> BaroclinicQG:
    """The model with its walls and its coast; a cell is water if its corners are."""
    corners = nodes[:-1, :-1]
    cells = corners[:-1, :-1] & corners[1:, :-1] & corners[:-1, 1:] & corners[1:, 1:]
    nx, ny, side = int(numbers["nx"]), int(numbers["ny"]), float(numbers["side"])
    return BaroclinicQG.create(
        nx=nx,
        ny=ny,
        Lx=nx * side,
        Ly=ny * side,
        coriolis_parameter=float(numbers["coriolis_parameter"]),
        coriolis_gradient=float(numbers["coriolis_gradient"]),
        H=H,
        g_prime=G_PRIME,
        bottom_drag=1e-7,
        scheme=WENO(5, variant="z"),
        mask=Mask2D.from_mask(np.pad(cells, 1)),
    )


def away_from_the_edges(model: BaroclinicQG, side: float) -> xr.DataArray:
    """The nodes the errors are over: water, away from the open edges."""
    wet = np.asarray(model.coast.wet) > 0.5
    rim = round(UNSCORED / side)
    inside = np.zeros_like(wet)
    inside[rim : -rim - 1, rim : -rim - 1] = True
    return xr.DataArray(wet & inside, dims=("y", "x"))


def opened(
    closed: BaroclinicQG, data: xr.Dataset, scored: xr.DataArray, width: float
) -> tuple[OpenBaroclinicQG, float]:
    """The model around the flow of the start, and its sea level per unit of ψ (s/m).

    The top layer is 400 m deep, so its flow is weaker than that of the surface; the
    second number makes up for it.
    """
    model = OpenBaroclinicQG.around(
        closed,
        smoothed(data["psi"], scored, width / data.attrs["side"]),
        balanced=smoothed(data["mean_psi"], scored, width / data.attrs["side"]),
        edge_rate=1.0 / DAY,
        edge_cells=round(1.6e5 / data.attrs["side"]),
    )
    top = centred(data["psi"].isel(layer=0), scored).where(scored)
    surface = centred(data["zos"], scored).where(scored)
    return model, float((surface**2).sum() / (top * surface).sum())


def forecast(
    model: OpenBaroclinicQG,
    surface: float,
    vorticity: jax.Array,
    ssh: xr.DataArray,
    scored: xr.DataArray,
    dt: float,
) -> xr.Dataset:
    """The sea level (m) of each day of ``ssh`` from its first, and the states.

    ``vorticity`` is the PV of the start less that of the reference flow of ``model``.
    """
    steps = round(DAY / dt)
    states = rollout(
        model,
        BaroclinicQGState(potential_vorticity=vorticity),
        dt=dt,
        n_steps=steps * (ssh.sizes["day"] - 1),
        save_every=steps,
        include_initial=True,
    )
    psi = np.asarray(
        jax.lax.map(lambda state: model.diagnose(state).streamfunction, states)
    )
    change = xr.DataArray(surface * (psi[:, 0] - psi[0, 0]), dims=("day", "y", "x"))
    sea_level = centred(ssh.isel(day=0, drop=True), scored) + change
    return xr.Dataset(
        {
            "forecast": centred(sea_level, scored).transpose("day", "y", "x"),
            "psi": (("day", "layer", "y", "x"), psi),
            "potential_vorticity": (
                ("day", "layer", "y_cell", "x_cell"),
                np.asarray(states.potential_vorticity),
            ),
        }
    )


def finite(runs: xr.Dataset) -> None:
    """Refuse a forecast that blew up, which the means of the errors would skip."""
    if not np.isfinite(runs["forecast"].where(runs["scored"], 0.0)).all():
        raise FloatingPointError("a forecast is not finite; take a shorter --step")


def errors(runs: xr.Dataset, fade: float) -> xr.Dataset:
    """The RMS error over the scored water (m) of each forecast, per start and day."""
    first = runs["observed"].isel(day=0, drop=True)
    kept = np.exp(-xr.DataArray(np.arange(runs.sizes["day"]), dims="day") / fade)
    forecasts = {
        "persistence": first,
        "model": runs["forecast"],
        "fade": runs["mean"] + kept * (first - runs["mean"]),
        "model_fade": runs["mean"] + kept * (runs["forecast"] - runs["mean"]),
    }
    return xr.Dataset(
        {
            f"error_{name}": np.sqrt(
                ((field - runs["observed"]) ** 2).where(runs["scored"]).mean(("y", "x"))
            )
            for name, field in forecasts.items()
        }
    )


def report(runs: xr.Dataset) -> None:
    """The errors over every start, in cm, and the starts that beat the same rival."""
    names = ("persistence", "model", "fade", "model_fade")
    pooled = {
        name: 100 * np.sqrt((runs[f"error_{name}"] ** 2).mean("start"))
        for name in names
    }
    model_wins = (runs["error_model"] < runs["error_persistence"]).sum("start")
    fade_wins = (runs["error_model_fade"] < runs["error_fade"]).sum("start")
    print(
        "day  " + "  ".join(f"{name:>11}" for name in names) + "  wins (of each pair)"
    )
    for day in (1, 3, 5, 7, 10, 15, 20, 30, 45, 60, 90):
        if day < runs.sizes["day"]:
            row = "  ".join(f"{float(pooled[name][day]):11.1f}" for name in names)
            wins = f"{int(model_wins[day])}, {int(fade_wins[day])}"
            print(f"{day:3d}  {row}  {wins} of {runs.sizes['start']}")


def smoothed(psi: xr.DataArray, scored: xr.DataArray, cells: float) -> np.ndarray:
    """Every map of ``psi`` under a Gaussian whose FWHM is ``cells`` wide."""
    sigma = cells / np.sqrt(8 * np.log(2))
    maps = centred(psi, scored).transpose(..., "y", "x").values
    return gaussian_filter(maps, sigma, mode="nearest", axes=(-2, -1))


def centred(field: xr.DataArray, scored: xr.DataArray) -> xr.DataArray:
    """``field`` less its mean over the scored water: only its slopes drive a flow."""
    return field - field.where(scored).mean(("y", "x"))


if __name__ == "__main__":
    main()
