"""The mesh of a basin: it follows the coastline, and says when it cannot."""

from __future__ import annotations

import sys
from typing import Any

import meshax as mx
import numpy as np
import pytest

from sesmax_ocean._src.meshes import ellipse
from sesmax_ocean.errors import ConfigurationError, GeometryError
from sesmax_ocean.meshes import basin_mesh, coastlines


SIDE = 1.0e6
SQUARE = SIDE * np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
# an L, with a corner that points into the sea
BAY = SIDE * np.array([[0, 0], [1, 0], [1, 0.5], [0.5, 0.5], [0.5, 1], [0, 1]])


@pytest.mark.parametrize(
    "line", [SQUARE, SQUARE[::-1], BAY], ids=["box", "back", "bay"]
)
def test_a_straight_coast_is_followed_exactly(line: np.ndarray) -> None:
    mesh = basin_mesh(line, coast=1.0e5)
    x, y = line.T
    area = 0.5 * abs(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    assert mx.plane_geometry(mesh).cell_area.sum() == pytest.approx(area, rel=1e-12)
    assert mesh.tag_names == ("coast",)
    # every corner is a vertex
    for corner in line:
        assert np.linalg.norm(mesh.vertices - corner, axis=1).min() < 1e-6


def test_a_curved_coast_has_no_steps() -> None:
    mesh = basin_mesh(ellipse(SIDE, 0.6 * SIDE), coast=5.0e4)
    shore = mesh.vertices[~mesh.interior] / [SIDE, 0.6 * SIDE] - 0.5
    # on the ellipse, |s| = ½, to the sagitta of its 720 corners
    np.testing.assert_allclose(np.linalg.norm(shore, axis=1), 0.5, rtol=1e-5)
    length = mx.plane_geometry(mesh).edge_length[mesh.boundary_edges]
    np.testing.assert_allclose(length, 5.0e4, rtol=0.03)


def test_the_triangles_are_fit_for_finite_volumes() -> None:
    mesh = basin_mesh(SQUARE, coast=5.0e4, offshore=1.0e5, band=2.0e5)
    report = mx.quality(mx.plane_geometry(mesh))
    assert report.n_boundary_loops == 1
    assert report.smallest_angle > 20.0
    assert report.n_negative_interior == 0


def test_offshore_is_coarser() -> None:
    mesh = basin_mesh(SQUARE, coast=5.0e4, offshore=1.0e5, band=2.0e5)
    geometry = mx.plane_geometry(mesh)
    middle = (np.abs(geometry.edge_centre - SIDE / 2) < 1.5e5).all(axis=1)
    near = (geometry.edge_centre < 1.0e5).any(axis=1)
    assert np.median(geometry.edge_length[middle]) == pytest.approx(1.0e5, rel=0.1)
    assert np.median(geometry.edge_length[near]) == pytest.approx(5.0e4, rel=0.1)


@pytest.mark.parametrize(
    ("spacing", "message"),
    [
        ({"coast": 0.0}, "must be positive"),
        ({"coast": float("nan")}, "must be positive"),
        ({"coast": 1e5, "offshore": 5e4}, "times 1, 2, 4"),
        ({"coast": 1e5, "offshore": 3e5, "band": 1e5}, "times 1, 2, 4"),
        ({"coast": 1e5, "offshore": 2e5}, "needs a band"),
        ({"coast": 1e5, "band": 2e5}, "no effect"),
    ],
)
def test_a_wrong_spacing_is_refused(spacing: dict[str, Any], message: str) -> None:
    with pytest.raises(ConfigurationError, match=message):
        basin_mesh(SQUARE, **spacing)


@pytest.mark.parametrize(
    ("line", "message"),
    [
        (SQUARE[:2], "three corners"),
        # a figure of eight
        (SQUARE[[0, 2, 1, 3]], "does not cross itself"),
        # a barrier of 15 km from the southern coast, which triangles reach over
        (
            SIDE
            * np.array(
                [
                    [0, 0],
                    [0.4925, 0],
                    [0.4925, 0.7],
                    [0.5075, 0.73],
                    [0.5075, 0],
                    [1, 0],
                    [1, 1],
                    [0, 1],
                ]
            ),
            "finer coast",
        ),
        (0.1 * SQUARE, "no vertex off the coast"),
    ],
    ids=["line", "eight", "barrier", "small"],
)
def test_a_coastline_that_is_not_followed_is_refused(
    line: np.ndarray, message: str
) -> None:
    with pytest.raises(GeometryError, match=message):
        basin_mesh(line, coast=1.0e5)


def _sea(*land: tuple[slice, slice]) -> np.ndarray:
    """A box of 1000 km in cells of 25 km, 100 m deeper than its coast."""
    height = np.full((40, 40), 100.0)
    for block in land:
        height[block] = -100.0
    return height


def test_the_coast_of_a_depth_lies_between_the_cells() -> None:
    # the depth falls to that of the coast at x = 300 km, inside a cell
    x = (np.arange(40) + 0.5) * 2.5e4
    height = np.tile((x - 3.0e5) / 1.0e3, (40, 1))
    line, islands = coastlines(height, Lx=SIDE, Ly=SIDE, coast=5.0e4)
    west = line[np.abs(line[:, 1] - SIDE / 2) < 3.0e5]
    west = west[west[:, 0] < SIDE / 2]
    # to a pixel, a quarter of an edge
    np.testing.assert_allclose(west[:, 0], 3.0e5, atol=1.25e4)
    assert islands == ()


def test_what_the_edges_cannot_follow_is_taken_out() -> None:
    island = (slice(10, 18), slice(10, 18))
    wall = (slice(None), slice(28, 30))
    # a wall of 50 km with a strait of 25 km in it, and a rock of one cell
    height = _sea(island, wall, (slice(30, 31), slice(8, 9)))
    height[20, 28:30] = 100.0
    line, islands = coastlines(height, Lx=SIDE, Ly=SIDE, coast=3.0e4)
    assert len(islands) == 1
    np.testing.assert_allclose(islands[0].mean(axis=0), [3.5e5, 3.5e5], atol=1e4)
    # the strait is closed, and the wider sea stays
    assert line[:, 0].max() == pytest.approx(7.0e5, abs=1.5e4)
    mesh = basin_mesh(line, coast=3.0e4, islands=islands)
    assert mesh.euler_characteristic == 0


def test_an_islet_in_a_closed_lagoon_is_no_island() -> None:
    height = _sea((slice(8, 32), slice(8, 32)))
    # a lagoon with an islet, open to the sea by a strait of one cell
    height[13:27, 13:27] = height[20, 8:13] = 100.0
    height[18:22, 18:22] = -100.0
    line, islands = coastlines(height, Lx=SIDE, Ly=SIDE, coast=2.5e4)
    assert len(islands) == 1
    assert basin_mesh(line, coast=2.5e4, islands=islands).euler_characteristic == 0


def test_a_sea_too_narrow_is_refused() -> None:
    height = -_sea()
    height[20] = 100.0
    with pytest.raises(GeometryError, match="no water is wider"):
        coastlines(height, Lx=SIDE, Ly=SIDE, coast=5.0e4)


def test_the_extra_is_named_when_it_is_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "meshax", None)
    with pytest.raises(ImportError, match=r"sesmax-ocean\[mesh\]"):
        basin_mesh(SQUARE, coast=1.0e5)
    monkeypatch.setitem(sys.modules, "contourpy", None)
    with pytest.raises(ImportError, match=r"sesmax-ocean\[mesh\]"):
        coastlines(_sea(), Lx=SIDE, Ly=SIDE, coast=1.0e5)
