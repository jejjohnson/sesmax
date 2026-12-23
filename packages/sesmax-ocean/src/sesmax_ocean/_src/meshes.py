"""Triangle meshes of a basin whose coast is a line, and that line from a depth."""

from __future__ import annotations

import math
from collections.abc import Sequence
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
#: The sides of the coast that a distance to it is measured to.
_NEAR = 8
#: Water and land narrower than this many edges of the coast are closed or flooded.
_NARROWEST = 1.5
#: The pixels along an edge of the coast on which a depth is read.
_PIXELS = 4
#: The least edges around an island.
_MIN_EDGES = 5


def basin_mesh(
    coastline: Float[np.ndarray, "corner 2"],
    *,
    coast: float,
    offshore: float | None = None,
    band: float | None = None,
    islands: Sequence[Float[np.ndarray, "_ 2"]] = (),
) -> TriMesh:
    """A triangle mesh of the sea inside a coastline.

    The edges of the coast lie on the coastline, so a slanted or a curved coast has
    no steps. The spacing may be finer near the coast, where the boundary currents
    are, than offshore.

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
        islands: The corners of the coast of each island, like ``coastline``.

    Returns:
        The mesh, whose boundary edges have the tag ``"coast"``, those of the islands
        too.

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

        An island in the middle:

        >>> island = basin_mesh(square, coast=5.0e4, islands=[0.4e6 + 0.2 * square])
        >>> even.euler_characteristic, island.euler_characteristic
        (1, 0)
    """
    try:
        import meshax as mx
        from meshax import build
    except ImportError as error:
        raise ImportError(missing_meshax("a triangle mesh")) from error

    offshore = coast if offshore is None else offshore
    _check_spacing(coast, offshore, band)
    lines = [np.asarray(line, dtype=float) for line in (coastline, *islands)]
    for line in lines:
        if line.ndim != 2 or line.shape[0] < 3 or line.shape[1] != 2:
            raise GeometryError(
                "a coastline needs three corners (x, y) or more, got shape "
                f"{line.shape}"
            )
    shore = [_cut(_as_complex(line), coast) for line in lines]

    # --- the points ---
    spacing = coast
    if band is not None and offshore > coast:
        spacing = build.Graded(
            coast,
            offshore,
            band=band,
            distance=lambda s: _distance(shore, _as_complex(s)),
        )
    south_west = einx.min("[corner] dim", lines[0])
    north_east = einx.max("[corner] dim", lines[0])
    points = _as_complex(build.lattice((*south_west, *north_east), spacing))
    at_sea = _is_inside(shore, points)
    clear = _distance(shore, points) > _CLEARANCE * coast
    points = np.concatenate([*shore, points[at_sea & clear]])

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


def coastlines(
    height: Float[np.ndarray, "y x"], *, Lx: float, Ly: float, coast: float
) -> tuple[Float[np.ndarray, "corner 2"], tuple[Float[np.ndarray, "_ 2"], ...]]:
    """The coast and the islands of a basin, from a depth on the cells of a grid.

    The coast is the line where the depth crosses that of the coast, not the sides of
    the cells. What a mesh with edges of ``coast`` cannot follow is taken out: straits
    and headlands narrower than one and a half edges, and the smallest islands. The
    box is closed: its sides are coast wherever the water reaches them.

    Algorithm:
        1. Read the depth between the cells, on pixels of a quarter of an edge.
        2. Flood the land and then close the water that is narrower than an edge and
           a half, by moving the coast one way and back.
        3. Draw the line of zero distance to that coast, and keep the largest body of
           water and the islands in it.

    Args:
        height: How much deeper than the coast each cell is (m), positive in the sea
            and negative on land.
        Lx: The length of the box in x (m).
        Ly: Its length in y (m).
        coast: The length of an edge of the mesh near the coast (m).

    Returns:
        The coastline and those of the islands, for :func:`basin_mesh`.

    Raises:
        ImportError: If SciPy or contourpy is not installed (the ``mesh`` extra).
        GeometryError: If no water is wide enough.

    Examples:
        A sea with one island:

        >>> import numpy as np
        >>> from sesmax_ocean.meshes import basin_mesh, coastlines
        >>> height = np.full((20, 20), 1000.0)
        >>> height[8:12, 8:12] = -1000.0
        >>> coastline, islands = coastlines(height, Lx=1.0e6, Ly=1.0e6, coast=4.0e4)
        >>> len(islands)
        1
        >>> mesh = basin_mesh(coastline, coast=4.0e4, islands=islands)
        >>> mesh.euler_characteristic
        0
    """
    try:
        from contourpy import contour_generator
        from scipy.ndimage import distance_transform_edt, map_coordinates
    except ImportError as error:
        raise ImportError(missing_meshax("a coastline from a depth")) from error

    # --- the sea on pixels, in a frame of land ---
    ny, nx = height.shape
    n_columns, n_rows = (math.ceil(_PIXELS * side / coast) for side in (Lx, Ly))
    dx, dy = Lx / n_columns, Ly / n_rows
    row, column = np.meshgrid(
        (np.arange(n_rows) + 0.5) * ny / n_rows - 0.5,
        (np.arange(n_columns) + 0.5) * nx / n_columns - 0.5,
        indexing="ij",
    )
    frame = math.ceil(2.0 * _NARROWEST * _PIXELS)
    between = map_coordinates(height, [row, column], order=1, mode="nearest")
    sea = np.pad(between > 0.0, frame)

    def offshore(
        sea: Bool[np.ndarray, "row column"],
    ) -> Float[np.ndarray, "row column"]:
        """The distance to the coast, negative on land."""
        # to the edge of the first pixel across, and not to its middle
        to_land, to_sea = (
            distance_transform_edt(side, sampling=(dy, dx)) - 0.5 * min(dx, dy)
            for side in (sea, ~sea)
        )
        return np.where(sea, to_land, -to_sea)

    # --- no land and then no water narrower than two radii ---
    radius = 0.5 * _NARROWEST * coast
    flooded = offshore(sea) > -radius
    distance = offshore(offshore(flooded) > 2.0 * radius) + radius

    # --- the lines ---
    eastward = (np.arange(n_columns + 2 * frame) - frame + 0.5) * dx
    northward = (np.arange(n_rows + 2 * frame) - frame + 0.5) * dy
    drawn = contour_generator(eastward, northward, distance).lines(0.0)
    lines = [_evenly(_as_complex(np.asarray(line)), coast) for line in drawn]
    lines = [line for line in lines if len(line) >= _MIN_EDGES]
    if not lines:
        raise GeometryError(
            f"no water is wider than {2.0 * radius:g} m, which edges of {coast:g} m "
            "need; use a finer coast"
        )
    areas = np.array([_area(line) for line in lines])
    largest = int(np.argmax(np.abs(areas)))
    # contourpy goes round land the other way than round water
    lands = [
        line
        for line, area in zip(lines, areas, strict=True)
        if area * areas[largest] < 0.0 and _is_inside([lines[largest]], line[:1]).all()
    ]
    # not the land in a lagoon that was closed off, which is inside another island
    islands = [
        line
        for line in lands
        if not any(
            _is_inside([other], line[:1]).all() for other in lands if other is not line
        )
    ]
    outer, *inner = (
        np.column_stack([line.real, line.imag]) for line in (lines[largest], *islands)
    )
    return outer, tuple(inner)


def _area(line: Complex[np.ndarray, " corner"]) -> float:
    """The area inside a closed line, positive if it goes round anticlockwise."""
    # ½ ∑ x_i y_{i+1} − x_{i+1} y_i
    return 0.5 * float(np.sum((np.conj(line) * np.roll(line, -1)).imag))


def _evenly(
    line: Complex[np.ndarray, " corner"], length: float, *, least: int = 3
) -> Complex[np.ndarray, " vertex"]:
    """Points about ``length`` apart along a line, all but its last one."""
    along = np.append(0.0, np.cumsum(np.abs(np.diff(line))))
    n_edges = max(least, round(along[-1] / length))
    return np.interp(along[-1] * np.arange(n_edges) / n_edges, along, line)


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
        pieces.append(_evenly(arc, length, least=3 if corners.size == 1 else 1))
    return np.concatenate(pieces)


def _keeps(mesh: TriMesh, shore: Sequence[Complex[np.ndarray, " _"]]) -> bool:
    """Whether the boundary of a mesh is the lines of ``shore``, edge by edge.

    Where a strip of land is thin beside the edges, triangles reach over it.
    """
    edges = np.asarray(mesh.edge_vertices)[mesh.boundary_edges]
    ends = _as_complex(np.asarray(mesh.vertices))[edges].tolist()
    wanted = np.column_stack(_sides(shore)).tolist()
    return set(map(frozenset, ends)) == set(map(frozenset, wanted))


def _sides(
    shore: Sequence[Complex[np.ndarray, " _"]],
) -> tuple[Complex[np.ndarray, " side"], Complex[np.ndarray, " side"]]:
    """The two ends of every side of closed lines."""
    return np.concatenate(shore), np.concatenate([np.roll(line, -1) for line in shore])


def _is_inside(
    shore: Sequence[Complex[np.ndarray, " _"]], points: Complex[np.ndarray, " point"]
) -> Bool[np.ndarray, " point"]:
    """Whether a ray east of each point crosses the lines an odd number of times.

    Inside the first line and outside the others, if those are islands in it.
    """
    inside = np.zeros(len(points), dtype=bool)
    # by height, so that a side meets only the points it can cross
    order = np.argsort(points.imag)
    sorted_points = points[order]
    for start, stop in zip(*_sides(shore), strict=True):
        low, high = np.searchsorted(
            sorted_points.imag, sorted((start.imag, stop.imag)), side="left"
        )
        if low == high:
            continue
        level = sorted_points[low:high]
        # where the side is at the height of the point
        part = (level.imag - start.imag) / (stop.imag - start.imag)
        inside[low:high] ^= level.real < start.real + part * (stop - start).real
    result = np.empty_like(inside)
    result[order] = inside
    return result


def _distance(
    shore: Sequence[Complex[np.ndarray, " _"]], points: Complex[np.ndarray, " point"]
) -> Float[np.ndarray, " point"]:
    """The distance from each point to the nearest place on the lines.

    The sides are about as long as each other, so the nearest one has one of the
    nearest middles.
    """
    from scipy.spatial import cKDTree

    start, stop = _sides(shore)
    middle = 0.5 * (start + stop)
    tree = cKDTree(np.column_stack([middle.real, middle.imag]))
    _, near = tree.query(
        np.column_stack([points.real, points.imag]), k=min(_NEAR, len(middle))
    )
    nearest = np.full(len(points), np.inf)
    for side in einx.id("point near -> near point", near):
        along = stop[side] - start[side]
        # the point in the frame of the side, which runs from 0 to 1
        framed = (points - start[side]) / along
        away = np.abs(framed - np.clip(framed.real, 0.0, 1.0)) * np.abs(along)
        nearest = np.minimum(nearest, away)
    return nearest
