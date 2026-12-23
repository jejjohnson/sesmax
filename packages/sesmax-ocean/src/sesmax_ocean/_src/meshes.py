"""Triangle meshes of a basin whose coast is a line."""

from __future__ import annotations

import math
from itertools import pairwise
from typing import TYPE_CHECKING

import einx
import numpy as np
from jaxtyping import Bool, Complex, Float

from sesmax_ocean._src.errors import ConfigurationError, GeometryError


if TYPE_CHECKING:
    from meshax import TriMesh


#: The name of the boundary edges of a mesh made here.
COAST = "coast"
#: The coastline is cut into edges between the corners that turn more than this.
_CORNER = math.radians(20.0)
#: A vertex offshore keeps this far from the coast, in edges of the coast. Over one
#: half, no vertex is in the circle around a coastal edge, so that edge stays.
_CLEARANCE = 0.6


def basin_mesh(
    coastline: Float[np.ndarray, "corner 2"],
    *,
    coast: float,
    offshore: float | None = None,
    band: float | None = None,
) -> TriMesh:
    """A triangle mesh of the sea inside a coastline.

    The edges of the coast lie on the coastline, so a slanted or a curved coast has
    no steps. The spacing may be finer near the coast, where the boundary currents
    are, than offshore. There are no islands: the streamfunction on an island is a
    constant that the circulation around it decides, which no model here solves for.

    Algorithm:
        1. Cut the coastline into edges of about the length ``coast``, and keep its
           corners.
        2. Lay equilateral lattices inside it, with the spacing ``coast`` within
           ``band`` of the coast and ``offshore`` beyond.
        3. Triangulate the points (Delaunay), drop the triangles on land, and even
           out the rest.

    Args:
        coastline: The corners of the coast in order, either way around, in metres.
            The last one is joined to the first.
        coast: The length of an edge near the coast (m).
        offshore: The length of an edge away from it (m): ``coast`` times a power of
            two, or ``None`` for one spacing everywhere.
        band: How far from the coast the finer spacing reaches (m); needed if
            ``offshore`` is larger than ``coast``.

    Returns:
        The mesh, whose boundary edges have the tag ``"coast"``.

    Raises:
        ImportError: If meshax is not installed (the ``mesh`` extra).
        ConfigurationError: If a spacing or the band is out of range.
        GeometryError: If the coastline is no polygon, or the spacing is too coarse
            to follow it.

    Examples:
        A square basin of 1000 km, and the same with fewer triangles offshore:

        >>> import numpy as np
        >>> from sesmax_ocean.meshes import basin_mesh
        >>> square = 1.0e6 * np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
        >>> even = basin_mesh(square, coast=5.0e4)
        >>> graded = basin_mesh(square, coast=5.0e4, offshore=1.0e5, band=2.0e5)
        >>> even.n_vertices > graded.n_vertices, even.tag_names
        (True, ('coast',))
    """
    try:
        import meshax as mx
        from meshax import build
    except ImportError as error:
        raise ImportError(missing_meshax("a triangle mesh")) from error

    offshore = coast if offshore is None else offshore
    _check_spacing(coast, offshore, band)
    line = np.asarray(coastline, dtype=float)
    if line.ndim != 2 or line.shape[0] < 3 or line.shape[1] != 2:
        raise GeometryError(
            f"a coastline needs three corners (x, y) or more, got shape {line.shape}"
        )
    shore = _cut(_as_complex(line), coast)

    # --- the points ---
    spacing = coast
    if band is not None and offshore > coast:
        spacing = build.Graded(
            coast,
            offshore,
            band=band,
            distance=lambda s: _distance(shore, _as_complex(s)),
        )
    south_west = einx.min("[corner] dim", line)
    north_east = einx.max("[corner] dim", line)
    points = _as_complex(build.lattice((*south_west, *north_east), spacing))
    at_sea = _is_inside(shore, points)
    clear = _distance(shore, points) > _CLEARANCE * coast
    points = np.concatenate([shore, points[at_sea & clear]])

    # --- the triangles ---
    covering = build.triangulate(np.column_stack([points.real, points.imag]))
    centroids = _as_complex(np.asarray(mx.cell_centroids(covering)))
    sea = _is_inside(shore, centroids)
    if not sea.any():
        raise GeometryError(f"no triangle of {coast:g} m fits inside the coastline")
    mesh = mx.clean(mx.select_cells(covering, sea, boundary_tag=COAST))
    mesh = build.smooth(mesh)
    if not _keeps(mesh, shore):
        raise GeometryError(
            f"edges of {coast:g} m do not follow the coastline. Use a finer coast, or "
            "a coastline that does not cross itself"
        )
    if not mesh.interior.any():
        raise GeometryError(
            f"edges of {coast:g} m leave no vertex off the coast; use a finer coast"
        )
    return mesh


def missing_meshax(what: str) -> str:
    """What to say when the ``mesh`` extra is not installed.

    Examples:
        >>> from sesmax_ocean._src.meshes import missing_meshax
        >>> missing_meshax("a mesh")
        "a mesh needs meshax: install 'sesmax-ocean[mesh]'"
    """
    return f"{what} needs meshax: install 'sesmax-ocean[mesh]'"


def ellipse(length_x: float, length_y: float) -> Float[np.ndarray, "corner 2"]:
    """The ellipse that fills the box [0, L_x] × [0, L_y], as a line.

    Examples:
        >>> from sesmax_ocean._src.meshes import ellipse
        >>> ellipse(2.0, 1.0)[0].tolist()
        [2.0, 0.5]
    """
    angle = 2.0 * np.pi * np.arange(720) / 720
    unit = np.column_stack([np.cos(angle), np.sin(angle)])
    return 0.5 * np.array([length_x, length_y]) * (1.0 + unit)


def _check_spacing(coast: float, offshore: float, band: float | None) -> None:
    """The spacings are positive and nested, and a graded mesh has a band.

    Raises:
        ConfigurationError: If not.
    """
    if not (math.isfinite(coast) and math.isfinite(offshore) and coast > 0.0):
        raise ConfigurationError(
            f"the spacings of a mesh must be positive, got coast={coast} and "
            f"offshore={offshore}"
        )
    levels = math.log2(offshore / coast) if offshore > 0.0 else -1.0
    if levels < 0.0 or abs(levels - round(levels)) > 1e-6:
        raise ConfigurationError(
            f"offshore must be coast times 1, 2, 4, …, got offshore={offshore:g} and "
            f"coast={coast:g}"
        )
    if offshore > coast and (band is None or not band > 0.0):
        raise ConfigurationError(
            "a mesh that is coarser offshore needs a band > 0, how far from the coast "
            f"the finer spacing reaches; got band={band}"
        )
    if offshore == coast and band is not None:
        raise ConfigurationError(
            "a band has no effect on a mesh of one spacing; give offshore too"
        )


def _as_complex(points: Float[np.ndarray, "point 2"]) -> Complex[np.ndarray, " point"]:
    """x + iy, in which a turn is a quotient and a length a modulus."""
    return points[:, 0] + 1j * points[:, 1]


def _cut(
    line: Complex[np.ndarray, " corner"], length: float
) -> Complex[np.ndarray, " vertex"]:
    """The coastline as edges of about one length, with its corners kept."""
    line = line[np.abs(np.roll(line, -1) - line) > 0.0]
    onward = np.roll(line, -1) - line
    turn = np.abs(np.angle(onward / np.roll(onward, 1)))
    corners = np.flatnonzero(turn > _CORNER)
    if corners.size == 0:
        corners = np.array([0])
    line = np.roll(line, -corners[0])
    closed = np.append(line, line[0])
    # one arc per corner, to the next one, and the last back to the first
    stops = np.append(corners - corners[0], len(line))
    pieces = []
    for start, stop in pairwise(stops):
        arc = closed[start : stop + 1]
        along = np.append(0.0, np.cumsum(np.abs(np.diff(arc))))
        n_edges = max(3 if corners.size == 1 else 1, round(along[-1] / length))
        pieces.append(np.interp(along[-1] * np.arange(n_edges) / n_edges, along, arc))
    return np.concatenate(pieces)


def _keeps(mesh: TriMesh, shore: Complex[np.ndarray, " corner"]) -> bool:
    """Whether the boundary of a mesh is the closed line of ``shore``, edge by edge.

    Where a strip of land is thin beside the edges, triangles reach over it.
    """
    index = {corner: k for k, corner in enumerate(shore.tolist())}
    edges = np.asarray(mesh.edge_vertices)[mesh.boundary_edges]
    ends = _as_complex(np.asarray(mesh.vertices))[edges].tolist()
    found = {frozenset(index.get(end, -1) for end in edge) for edge in ends}
    return found == {frozenset((k, (k + 1) % len(shore))) for k in range(len(shore))}


def _is_inside(
    line: Complex[np.ndarray, " corner"], points: Complex[np.ndarray, " point"]
) -> Bool[np.ndarray, " point"]:
    """Whether a ray east of each point crosses the line an odd number of times."""
    inside = np.zeros(len(points), dtype=bool)
    for start, stop in zip(line, np.roll(line, -1), strict=True):
        if start.imag == stop.imag:
            continue
        crosses = (start.imag > points.imag) != (stop.imag > points.imag)
        # where the side is at the height of the point
        part = (points.imag - start.imag) / (stop.imag - start.imag)
        inside ^= crosses & (points.real < start.real + part * (stop - start).real)
    return inside


def _distance(
    line: Complex[np.ndarray, " corner"], points: Complex[np.ndarray, " point"]
) -> Float[np.ndarray, " point"]:
    """The distance from each point to the nearest place on the line."""
    nearest = np.full(len(points), np.inf)
    for start, stop in zip(line, np.roll(line, -1), strict=True):
        side = stop - start
        # the point in the frame of the side, which runs from 0 to 1
        framed = (points - start) / side
        away = np.abs(framed - np.clip(framed.real, 0.0, 1.0)) * abs(side)
        nearest = np.minimum(nearest, away)
    return nearest
