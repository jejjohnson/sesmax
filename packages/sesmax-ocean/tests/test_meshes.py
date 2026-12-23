"""The mesh of a basin: it follows the coastline, and says when it cannot."""

from __future__ import annotations

import sys
from typing import Any

import meshax as mx
import numpy as np
import pytest

from sesmax_ocean._src.meshes import ellipse
from sesmax_ocean.errors import ConfigurationError, GeometryError
from sesmax_ocean.meshes import basin_mesh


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


def test_the_extra_is_named_when_it_is_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "meshax", None)
    with pytest.raises(ImportError, match=r"sesmax-ocean\[mesh\]"):
        basin_mesh(SQUARE, coast=1.0e5)
