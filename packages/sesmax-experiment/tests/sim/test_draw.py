"""The pictures of a stored run, from stores written by hand."""

from __future__ import annotations

import base64
import io
import json
import re
import sys
from pathlib import Path

import matplotlib.image
import numpy as np
import pytest
import xarray as xr
import yaml

from sesmax_experiment._src.sim.draw import _colours, _extent, _label, _panels
from sesmax_experiment.sim import app, draw_run


def _store(
    run: Path, *, times: int = 5, kind: str = "grid", **fields: np.ndarray
) -> Path:
    """A run of 4 by 6 cells with a ghost ring, one day between snapshots."""
    run.mkdir()
    dims = {1: ("time",), 3: ("time", "y", "x"), 4: ("time", "layer", "y", "x")}
    data = {name: (dims[np.ndim(v)], v) for name, v in fields.items()}
    ds = xr.Dataset(data, coords={"time": np.arange(times) * 86400.0})
    ds.to_zarr(run / "snapshots.zarr", consolidated=False)
    spec = {
        "scenario": {"grid": {"Lx": 6.0e5, "Ly": 4.0e5}},
        "discretization": {"kind": kind, "nx": 6, "ny": 4},
    }
    (run / "resolved.yaml").write_text(yaml.safe_dump(spec))
    return run


def _frames(page: Path) -> list[list[np.ndarray]]:
    """The images in a page, by layer and time, as RGB."""
    found = re.search(r"const frames = (\[\[.*?\]\])", page.read_text("utf-8"))
    assert found is not None
    return [
        [matplotlib.image.imread(io.BytesIO(base64.b64decode(f)))[..., :3] for f in row]
        for row in json.loads(found[1])
    ]


def test_each_map_gets_a_png_and_a_page(tmp_path: Path) -> None:
    layered = np.random.default_rng(0).normal(size=(5, 2, 6, 8))
    run = _store(tmp_path / "run", q=layered, h=layered[:, 0], energy=np.ones(5))
    app(["draw", str(run)], result_action="return_value")
    names = {p.name for p in run.iterdir() if p.is_file()}
    assert names == {"resolved.yaml", "q.png", "q.html", "h.png", "h.html"}
    assert matplotlib.image.imread(run / "q.png").ndim == 3
    frames = _frames(run / "q.html")
    assert [len(row) for row in frames] == [5, 5]
    assert frames[0][0].shape == (4, 6, 3)  # without the ghosts


def test_the_page_shows_north_up_red_for_high_and_grey_for_nan(tmp_path: Path) -> None:
    field = np.full((2, 6, 8), 1e-9)
    field[:, 4, 1] = 1.0  # the north-west cell inside the ghosts
    field[:, 1, 6] = -1.0  # the south-east one
    field[:, 1, 1] = np.nan
    run = _store(tmp_path / "run", times=2, q=field)
    _, page = draw_run(run)
    first = _frames(page)[0][0]
    red, blue, land = first[0, 0], first[-1, -1], first[-1, 0]
    assert red[0] > red[2] + 0.2
    assert blue[2] > blue[0] + 0.2
    np.testing.assert_allclose(land, 0.6, atol=1 / 255)
    assert "day 1" in page.read_text("utf-8")


def test_a_long_run_on_a_large_grid_is_thinned(tmp_path: Path) -> None:
    run = _store(tmp_path / "run", times=9, q=np.ones((9, 6, 8)))
    out = tmp_path / "figures"
    png, page = draw_run(run, out, max_frames=3, max_cells=3)
    assert png.parent == page.parent == out
    text = page.read_text("utf-8")
    assert "3 of 9 snapshots, 1 cell in 2" in text
    assert 'labels = ["day 0", "day 4", "day 8"]' in text
    assert _frames(page)[0][0].shape == (2, 3, 3)
    assert "http" not in text  # nothing is loaded from elsewhere


def test_what_is_not_a_map_is_refused(tmp_path: Path) -> None:
    run = _store(tmp_path / "run", q=np.ones((5, 6, 8)), energy=np.ones(5))
    with pytest.raises(ValueError, match="energy"):
        draw_run(run, variables=["energy"])
    mesh = _store(tmp_path / "mesh", kind="mesh", q=np.ones((5, 3, 8)))
    with pytest.raises(ValueError, match="mesh"):
        draw_run(mesh)


def test_the_extra_is_named(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "matplotlib", None)
    with pytest.raises(ImportError, match=r"sesmax-experiment\[figures\]"):
        draw_run(tmp_path)


def test_cells_that_stay_zero_are_land(tmp_path: Path) -> None:
    field = np.random.default_rng(0).normal(size=(5, 2, 6, 8))
    field[:, :, 1, 1] = 0.0
    field[0, :, 4, 6] = 0.0  # at rest at first, then not
    page = draw_run(_store(tmp_path / "run", q=field))[1]
    for layer in _frames(page):
        np.testing.assert_allclose(layer[0][-1, 0], 0.6, atol=1 / 255)
        assert not np.allclose(layer[0][0, -1], 0.6, atol=1 / 255)


def test_the_layers_of_the_page_are_their_own(tmp_path: Path) -> None:
    field = np.random.default_rng(0).normal(size=(5, 2, 6, 8))
    field[:, 1] = -field[:, 0]
    first, second = _frames(draw_run(_store(tmp_path / "run", q=field))[1])
    warm = np.stack([f[..., 0] - f[..., 2] for f in first])
    assert (warm * np.stack([f[..., 0] - f[..., 2] for f in second]) <= 0).all()


def test_the_panels_are_the_layers_at_their_times_with_north_up() -> None:
    values = np.random.default_rng(0).normal(size=(7, 2, 4, 6)).astype(np.float32)
    labels = [f"day {i}" for i in range(7)]
    figure = _panels(
        values,
        [("RdBu_r", -1.0, 1.0)] * 2,
        labels,
        "a$\\foo$b",
        (0.0, 600.0, 0.0, 400.0),
        "km",
    )
    panels = [ax for ax in figure.axes if ax.get_title()]
    assert len(panels) == 8
    for i, ax in enumerate(panels):
        layer, step = i // 4, [0, 2, 4, 6][i % 4]
        image = ax.get_images()[0]
        np.testing.assert_array_equal(image.get_array(), values[step, layer])
        assert image.origin == "lower"
        assert image.get_extent() == [0.0, 600.0, 0.0, 400.0]
        assert ax.get_title() == f"layer {layer + 1}, day {step}"


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        (np.linspace(0.0, 100.0, 1001), ("viridis", 0.5, 99.5)),
        (np.linspace(-100.0, 100.0, 2001), ("RdBu_r", -99.0, 99.0)),
        (np.full(10, 4.0), ("viridis", 2.0, 6.0)),
        (np.r_[np.zeros(9999), 1e-5], ("viridis", 0.0, 1e-5)),
        (np.r_[np.zeros(9998), -1e-5, 2e-5], ("RdBu_r", -2e-5, 2e-5)),
        (np.full(3, np.nan), ("viridis", 0.0, 1.0)),
    ],
)
def test_the_colours_follow_the_values(
    values: np.ndarray, expected: tuple[str, float, float]
) -> None:
    name, low, high = _colours(values)
    assert name == expected[0]
    assert (low, high) == pytest.approx(expected[1:], abs=1e-9)


def test_the_times_are_days_or_plain_numbers() -> None:
    assert _label(10951 * 86400.0, si=True) == "day 10951"
    assert _label(21600.0, si=True) == "day 0.25"
    assert _label(0.0, si=True) == "day 0"
    assert _label(2.5, si=False) == "t = 2.5"


def test_the_axes_are_those_of_the_coordinates() -> None:
    metres = {"units": "m"}
    field = xr.DataArray(
        np.zeros((1, 2, 3)),
        dims=("time", "y", "x"),
        coords={
            "x": ("x", [1000.0, 3000.0, 5000.0], metres),
            "y": ("y", [1000.0, 3000.0], metres),
        },
    )
    assert _extent(field, {}) == ((0.0, 6.0, 0.0, 4.0), "km")
    assert _extent(field.drop_vars(["x", "y"]), {}) == (None, "cell")
