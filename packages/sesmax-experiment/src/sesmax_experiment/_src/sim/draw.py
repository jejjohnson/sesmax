"""Light pictures of a stored run: a PNG and an HTML page for each field."""

from __future__ import annotations

import base64
import html
import io as stdio
import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from sesmax_experiment._src.sim.runner import _attr, open_run


#: The share of the values that the colours span, so that a spike hides nothing.
_SPAN = 99.0
_SECONDS_PER_DAY = 86400.0

_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>@TITLE@</title>
<style>
:root { color-scheme: light dark; font: 16px/1.5 system-ui, sans-serif; }
body { max-width: 72rem; margin: 0 auto; padding: 1rem; }
h1 { font-size: 1.25rem; margin: 0; }
p { margin: .25rem 0; }
.maps { display: grid; gap: 1rem; margin-top: 1rem;
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 18rem), 1fr)); }
figure { margin: 0; max-width: 40rem; }
figure img { display: block; width: 100%; image-rendering: pixelated; }
figure img.bar { height: .75rem; margin-top: .5rem; image-rendering: auto; }
.ends { display: flex; justify-content: space-between; font-size: .875rem; }
.time { display: flex; gap: .75rem; align-items: center; margin-top: 1rem; }
.time input { flex: 1; min-width: 0; }
button { font: inherit; padding: .5rem 1rem; min-width: 5rem; }
output { min-width: 7rem; font-variant-numeric: tabular-nums; }
</style>
</head>
<body>
<h1>@TITLE@</h1>
<p>@CAPTION@</p>
<div class="time">
<button id="play" type="button">Play</button>
<input id="time" type="range" min="0" max="@LAST@" value="@LAST@" aria-label="Time">
<output id="now" for="time"></output>
</div>
<div class="maps">@MAPS@</div>
<script>
const frames = @FRAMES@, labels = @LABELS@;
const time = document.getElementById("time"), play = document.getElementById("play");
const maps = document.querySelectorAll("img.map");
let timer = null;
function show() {
  const i = Number(time.value);
  maps.forEach((map, k) => { map.src = "data:image/png;base64," + frames[k][i]; });
  document.getElementById("now").textContent = labels[i];
}
function stop() { clearInterval(timer); timer = null; play.textContent = "Play"; }
time.addEventListener("input", () => { stop(); show(); });
play.addEventListener("click", () => {
  if (timer) { stop(); return; }
  play.textContent = "Pause";
  timer = setInterval(() => {
    time.value = (Number(time.value) + 1) % labels.length;
    show();
  }, 400);
});
show();
</script>
</body>
</html>
"""


def draw_run(
    run: str | Path,
    out: str | Path | None = None,
    *,
    variables: list[str] | None = None,
    max_frames: int = 30,
    max_cells: int = 192,
) -> list[Path]:
    """Draw the maps of a stored run: ``<variable>.png`` and ``<variable>.html``.

    The PNG shows a few times side by side, one row per layer. The page is one file
    with a slider over the times, and loads nothing from elsewhere. Both are light
    rather than faithful: a long run is thinned in time, a large grid keeps every
    n-th cell on the page, and the colours span 99 % of the values of a layer over
    the whole run. Land is grey: a cell that is NaN, or exactly 0 at every time.

    The axes are in km, or in degrees on a band of the sphere, where the store has
    coordinates. In an older store, whose fields have their ring of ghost cells, the
    ring is left out where the spec gives ``nx`` and ``ny``; the spec of a real basin
    does not, and its ring is then drawn, grey as land is.

    Args:
        run: The directory of a run on a grid, with its ``snapshots.zarr``. A run
            that continues another is drawn with it, as `open_run` joins them.
        out: Where to write, the directory of the run by default.
        variables: The fields to draw, by default every one that is a map.
        max_frames: The most times on the page, the first and the last among them.
        max_cells: The most cells along a side of a map on the page.

    Returns:
        The files, the PNG of a field before its page.

    Raises:
        ImportError: Without the ``[figures]`` extra.
        ValueError: If the run is on a mesh, or a field is not a map.
    """
    try:
        import matplotlib  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "draw_run needs matplotlib. "
            "Install it with `pip install sesmax-experiment[figures]`."
        ) from exc
    if max_frames < 2 or max_cells < 1:
        raise ValueError(
            f"needs 2 frames and 1 cell at least, got {max_frames} and {max_cells}"
        )
    run = Path(run)
    spec = _resolved(run)
    grid = _grid(spec)
    if grid.get("kind") == "mesh":
        raise ValueError(f"{run} is on a mesh, and draw_run draws grids alone")
    ds = open_run(run)
    maps = [str(name) for name in ds.data_vars if ds[name].ndim in (3, 4)]
    chosen = maps if variables is None else variables
    unknown = sorted(set(chosen) - set(maps))
    if unknown or not chosen:
        raise ValueError(f"not maps of {run}: {unknown}; its maps: {maps}")
    out = run if out is None else Path(out)
    out.mkdir(parents=True, exist_ok=True)

    si = (_attr(ds.attrs, "coordinates") or "si") == "si"
    labels = [_label(t, si=si) for t in np.asarray(ds["time"].values)]
    written = []
    for name in chosen:
        extent, unit = _extent(ds[name], grid) if si else (None, "cell")
        values = np.asarray(ds[name].values, dtype=np.float32)
        if values.ndim == 3:
            values = values[:, None]
        values = _without_land(_without_ring(values, grid))
        title = f"{name.replace('_', ' ')}, {run.resolve().name}"
        colours = [_colours(values[:, layer]) for layer in range(values.shape[1])]
        png, page = out / f"{name}.png", out / f"{name}.html"
        _panels(values, colours, labels, title, extent, unit).savefig(png, dpi=80)
        page.write_text(
            _page(values, colours, labels, title, max_frames, max_cells), "utf-8"
        )
        written += [png, page]
    return written


def _resolved(run: Path) -> dict[str, Any]:
    """The spec of the run as plain mappings, empty if it was not kept.

    Not through `load_yaml`, which refuses what a later version no longer knows.
    """
    import yaml

    path = run / "resolved.yaml"
    return (yaml.safe_load(path.read_text("utf-8")) or {}) if path.is_file() else {}


def _grid(spec: dict[str, Any]) -> dict[str, Any]:
    """The cells and lengths of a spec, which older ones keep in the scenario alone."""
    scenario = spec.get("scenario") or {}
    return {**(scenario.get("grid") or {}), **(spec.get("discretization") or {})}


def _without_ring(values: np.ndarray, grid: dict[str, Any]) -> np.ndarray:
    """The field without its ring of ghosts, if the grid says that it has one."""
    if "nx" not in grid or "ny" not in grid:
        return values
    if values.shape[-2:] == (grid["ny"] + 2, grid["nx"] + 2):
        return values[..., 1:-1, 1:-1]
    return values


def _without_land(values: np.ndarray) -> np.ndarray:
    """NaN in each cell of a layer that is exactly 0 throughout, as land is stored."""
    land = (values == 0.0).all(axis=0)
    land[land.all(axis=(-2, -1))] = False  # a layer at rest is not all land
    return np.where(land, np.nan, values)


def _extent(
    field: Any, grid: dict[str, Any]
) -> tuple[tuple[float, float, float, float] | None, str]:
    """The box of a map and its unit: of the coordinates, or of the lengths of a spec.

    A pixel reaches half a spacing beyond its point.
    """
    box: list[float] = []
    units = set()
    for dim in field.dims[:-3:-1]:
        if dim not in field.coords:
            break
        points = np.asarray(field[dim].values, dtype=float)
        half = 0.5 * (points[1] - points[0]) if points.size > 1 else 0.5
        box += [points[0] - half, points[-1] + half]
        units.add(field[dim].attrs.get("units", ""))
    if len(box) == 4 and units == {"m"}:
        return (box[0] / 1e3, box[1] / 1e3, box[2] / 1e3, box[3] / 1e3), "km"
    if len(box) == 4 and units == {"degrees_east", "degrees_north"}:
        return (box[0], box[1], box[2], box[3]), "degrees"
    if "Lx" in grid and "Ly" in grid:
        return (0.0, grid["Lx"] / 1e3, 0.0, grid["Ly"] / 1e3), "km"
    return None, "cell"


def _label(time: float, *, si: bool) -> str:
    if not si:
        return f"t = {time:.4g}"
    days = f"{time / _SECONDS_PER_DAY:.2f}".rstrip("0").rstrip(".")
    return f"day {days}"


def _colours(values: np.ndarray) -> tuple[str, float, float]:
    """The colour map of a layer and its ends: about zero if the field changes sign."""
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return "viridis", 0.0, 1.0
    tail = (100.0 - _SPAN) / 2.0
    low, high = np.percentile(finite, [tail, 100.0 - tail])
    if low == high:  # a small patch on a constant field
        low, high = finite.min(), finite.max()
    if low < 0.0 < high:
        end = float(np.percentile(np.abs(finite), _SPAN)) or float(max(-low, high))
        return "RdBu_r", -end, end
    if low == high:
        pad = 0.5 * abs(low) or 0.5
        low, high = low - pad, high + pad
    return "viridis", float(low), float(high)


def _spread(count: int, most: int) -> np.ndarray:
    """Up to ``most`` indices of ``count``, evenly, the first and the last included."""
    return np.unique(np.linspace(0, count - 1, min(count, most)).round().astype(int))


def _panels(
    values: np.ndarray,
    colours: list[tuple[str, float, float]],
    labels: list[str],
    title: str,
    extent: tuple[float, float, float, float] | None,
    unit: str,
) -> Any:
    """A few times across, the layers down."""
    from matplotlib import colormaps
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    times = _spread(len(values), 4)
    rows = values.shape[1]
    # Without pyplot, so that no figure or backend of the caller changes.
    figure = Figure(figsize=(3.0 * len(times) + 1.0, 2.8 * rows + 0.6))
    FigureCanvasAgg(figure)
    figure.set_layout_engine("constrained")
    axes = figure.subplots(rows, len(times), squeeze=False, sharex=True, sharey=True)
    for row, (name, low, high) in enumerate(colours):
        cmap = colormaps[name].with_extremes(bad="0.6")
        for column, step in enumerate(times):
            ax = axes[row, column]
            image = ax.imshow(
                values[step, row],
                origin="lower",
                cmap=cmap,
                vmin=low,
                vmax=high,
                extent=extent,
            )
            layer = f"layer {row + 1}, " if rows > 1 else ""
            ax.set_title(f"{layer}{labels[step]}", fontsize=9)
            ax.tick_params(labelsize=8)
        axes[row, 0].set_ylabel(f"y ({unit})", fontsize=8)
        figure.colorbar(image, ax=axes[row], shrink=0.8, extend="both")
    for ax in axes[-1]:
        ax.set_xlabel(f"x ({unit})", fontsize=8)
    figure.suptitle(title, fontsize=11, parse_math=False)
    return figure


def _page(
    values: np.ndarray,
    colours: list[tuple[str, float, float]],
    labels: list[str],
    title: str,
    max_frames: int,
    max_cells: int,
) -> str:
    """The page, with its frames as small images of 256 colours."""
    times = _spread(len(values), max_frames)
    stride = max(1, -(-max(values.shape[-2:]) // max_cells))
    small = values[times][..., ::stride, ::stride]
    rows = values.shape[1]
    frames, maps = [], []
    for layer, (name, low, high) in enumerate(colours):
        frames.append([_png(frame, name, low, high) for frame in small[:, layer]])
        bar = _png(np.linspace(low, high, 255)[None], name, low, high)
        heading = f"Layer {layer + 1}" if rows > 1 else "Map"
        maps.append(
            f'<figure><figcaption>{heading}</figcaption><img class="map" '
            f'alt="{heading} at the time of the slider">'
            f'<img class="bar" alt="Colour scale" src="data:image/png;base64,{bar}">'
            f'<div class="ends"><span>{low:.3g}</span><span>{high:.3g}</span></div>'
            "</figure>"
        )
    caption = f"{len(times)} of {len(values)} snapshots"
    if stride > 1:
        caption += f", 1 cell in {stride} along each side"
    parts = {
        "TITLE": html.escape(title),
        "CAPTION": caption,
        "LAST": str(len(times) - 1),
        "MAPS": "".join(maps),
        "FRAMES": json.dumps(frames),
        "LABELS": json.dumps([labels[i] for i in times]),
    }
    # In one pass, so that a name which holds a key is left as it is.
    return re.sub("@([A-Z]+)@", lambda found: parts[found[1]], _PAGE)


def _png(field: np.ndarray, name: str, low: float, high: float) -> str:
    """A map as a base64 PNG with its own palette, north up; NaN is the grey one."""
    from matplotlib import colormaps
    from PIL import Image

    unit = np.clip((field - low) / (high - low), 0.0, 1.0)
    index = np.where(np.isfinite(field), np.nan_to_num(unit) * 254.0 + 0.5, 255.0)
    image = Image.fromarray(index[::-1].astype(np.uint8))
    palette = colormaps[name](np.linspace(0.0, 1.0, 255))[:, :3]
    palette = np.vstack([palette, [[0.6, 0.6, 0.6]]])
    image.putpalette((palette * 255.0).round().astype(np.uint8).tobytes())
    buffer = stdio.BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    return base64.b64encode(buffer.getvalue()).decode("ascii")
