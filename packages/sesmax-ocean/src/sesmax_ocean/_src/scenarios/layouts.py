"""Where the state of an ocean model is, for the files of a run."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

import numpy as np
import paramax
from gridax import CartesianCGrid2D, SphericalCGrid2D
from jaxtyping import Float

from sesmax_core import Model, State
from sesmax_core.component import Labelled, Layout
from sesmax_core.fields import values
from sesmax_ocean._src.scenarios.types import Geometry
from sesmax_ocean._src.swm._shared import POINTS


#: What each field of a state is, in SI units.
_FIELDS = {
    "potential_vorticity": {"long_name": "potential vorticity", "units": "s-1"},
    "thickness": {"long_name": "layer thickness", "units": "m"},
    "zonal_velocity": {"long_name": "zonal velocity", "units": "m s-1"},
    "meridional_velocity": {"long_name": "meridional velocity", "units": "m s-1"},
}
_METRES = {
    "x": {"long_name": "distance east of the corner", "units": "m"},
    "y": {"long_name": "distance north of the corner", "units": "m"},
}
_LON = {
    "long_name": "longitude",
    "standard_name": "longitude",
    "units": "degrees_east",
}
_LAT = {
    "long_name": "latitude",
    "standard_name": "latitude",
    "units": "degrees_north",
}
_LAYER = {"long_name": "layer, counted from the surface", "units": "1"}
#: The attribute ``stagger`` of the fields on each point of the C-grid.
_STAGGER = {"T": "t", "U": "u", "V": "v", "X": "q"}

Degrees = Callable[[Float[np.ndarray, " point"]], Float[np.ndarray, " point"]]


def ocean_layout(
    model: Model,
    state: State,
    geometry: Geometry,
    coordinates: Literal["si", "nondimensional"],
) -> Layout:
    """The dimensions, the coordinates and the units of the state of a model.

    On a grid each field keeps its own points, and none is interpolated: the faces of
    the velocities have dimensions of their own, ``x_u`` and ``y_v``, and the attribute
    ``stagger`` says which points a field is on (``t``, ``u``, ``v``, or ``q`` for the
    corners of the cells, where the quasi-geostrophic models on a plane are). A real
    basin has ``lon`` and ``lat`` beside the metres, and a band of the sphere has them
    as its dimensions.

    On a mesh the fields are on the vertices, and the triangles follow the UGRID
    conventions.

    Args:
        model: The model.
        state: A state of it.
        geometry: The domain.
        coordinates: Whether the model has SI units or those of its scales.

    Returns:
        The layout, for ``BuiltRun.layout``.

    Examples:
        >>> from sesmax_ocean.scenarios import build_ocean_run
        >>> run = build_ocean_run(
        ...     {
        ...         "scenario": {
        ...             "name": "double_gyre",
        ...             "grid": {"Lx": 8e5, "Ly": 4e5},
        ...         },
        ...         "model": {"name": "nonlinear_swm", "params": {"bc": "wall"}},
        ...         "discretization": {"kind": "grid", "nx": 8, "ny": 4},
        ...     }
        ... )
        >>> layout = run.layout  # what this function gave
        >>> layout.fields["zonal_velocity"].dims
        ('y', 'x_u')
        >>> layout.coords["x_u"].values[:3].tolist(), layout.ghosts["x_u"]
        ([0.0, 100000.0, 200000.0], (0, 1))
    """
    model = paramax.unwrap(model)
    si = coordinates == "si"
    if hasattr(model, "mesh"):
        fields, coords, ghosts = _on_a_mesh(model, geometry)
    else:
        fields, coords, ghosts = _on_a_grid(model, state, geometry)
    layers = getattr(model, "strat", None)
    if layers is not None:
        numbers = np.arange(1, layers.nl + 1)
        coords["layer"] = Labelled(("layer",), _LAYER, numbers)
    labelled = {}
    for name, (dims, attrs) in fields.items():
        rank = np.ndim(values(getattr(state, name)))
        labelled[name] = Labelled(
            ("layer", *dims) if rank > len(dims) else dims,
            _FIELDS[name] | attrs | ({} if si else {"units": "-"}),
        )
    if not si:
        coords = {
            name: Labelled(c.dims, {**c.attrs, "units": "-"}, c.values)
            if c.attrs.get("units") == "m"
            else c
            for name, c in coords.items()
        }
    return Layout(labelled, coords, ghosts, time_units="s" if si else "-")


_Parts = tuple[
    dict[str, tuple[tuple[str, ...], dict[str, Any]]],
    dict[str, Labelled],
    dict[str, tuple[int, int]],
]


def _on_a_grid(model: Any, state: State, geometry: Geometry) -> _Parts:
    """The fields, the coordinates and the ghosts of a model on a C-grid."""
    grid, on_sphere = model.grid, isinstance(model.grid, SphericalCGrid2D)
    if hasattr(state, "potential_vorticity"):
        # the models on a plane have it on the corners, where their walls are nodes
        points = {"potential_vorticity": "T" if on_sphere else "X"}
    else:
        points = dict(POINTS)
    swm = getattr(model, "swm", model)
    if on_sphere:
        wraps = "x"
    else:
        wraps = "xy" if getattr(swm, "bc_type", "wall") == "periodic" else ""
    fields, coords, ghosts = {}, {}, {}
    for name, point in points.items():
        dims = []
        for axis, faces in (("y", "VX"), ("x", "UX")):
            on_faces = point in faces
            dim = {"x": "lon", "y": "lat"}[axis] if on_sphere else axis
            if on_faces and len(points) > 1:
                dim = f"{dim}_{'u' if axis == 'x' else 'v'}"
            # the first face is a wall, unless the axis wraps
            ghosts[dim] = (0, 1) if on_faces and axis not in wraps else (1, 1)
            size = grid.Nx if axis == "x" else grid.Ny
            # point i is the face i, or the centre of the cell before it
            index = np.arange(size) - (0.0 if on_faces else 0.5)
            coords |= _axis(axis, dim, index, grid, geometry)
            dims.append(dim)
        fields[name] = (tuple(dims), {"stagger": _STAGGER[point]})
        mask = getattr(model, "mask", None)
        if mask is not None and point in "TX":
            # a corner is wet if all four cells around it are
            wet = mask.wet(at="X", kind="strict") if point == "X" else mask.wet(at="T")
            coords["wet"] = Labelled(
                tuple(dims),
                {"long_name": "one on water, zero on land and coasts", "units": "1"},
                (np.asarray(wet) > 0.5).astype(np.int8),
            )
    return fields, coords, ghosts


def _axis(
    axis: str,
    dim: str,
    index: Float[np.ndarray, " point"],
    grid: CartesianCGrid2D | SphericalCGrid2D,
    geometry: Geometry,
) -> dict[str, Labelled]:
    """The coordinates of the points of an axis, ``index`` cells from the corner."""
    degrees = _degrees(axis, geometry)
    if isinstance(grid, SphericalCGrid2D):
        cells = (grid.Nx if axis == "x" else grid.Ny) - 2
        bounds = geometry.lon_bounds if axis == "x" else geometry.lat_bounds
        assert bounds is not None
        # the cells of the bundle, half a cell east of the longitudes of the grid,
        # which nothing in the models depends on
        west, east = bounds
        attrs = (_LON if axis == "x" else _LAT) | {"axis": axis.upper()}
        return {dim: Labelled((dim,), attrs, west + (east - west) * index / cells)}
    metres = index * float(grid.spacing(axis))
    attrs = _METRES[axis] | {"axis": axis.upper()}
    out = {dim: Labelled((dim,), attrs, metres)}
    if degrees is not None:
        name = dim.replace("x", "lon").replace("y", "lat")
        attrs = _LON if axis == "x" else _LAT
        out[name] = Labelled((dim,), attrs, degrees(metres))
    return out


def _degrees(axis: str, geometry: Geometry) -> Degrees | None:
    """The longitude or the latitude of a distance from the corner of a real basin.

    The plane is a Mercator map, as `placeholder_bundle` makes: x is linear in λ, and
    y in ψ = asinh(tan φ).
    """
    length = geometry.Lx if axis == "x" else geometry.Ly
    bounds = geometry.lon_bounds if axis == "x" else geometry.lat_bounds
    if geometry.kind != "real_basin" or bounds is None or length is None:
        return None
    if axis == "x":
        west, east = bounds
        return lambda x: west + (east - west) * x / length
    # ψ = asinh(tan φ)
    south, north = np.arcsinh(np.tan(np.deg2rad(bounds)))
    # φ = atan(sinh ψ)
    return lambda y: np.rad2deg(
        np.arctan(np.sinh(south + (north - south) * y / length))
    )


def _on_a_mesh(model: Any, geometry: Geometry) -> _Parts:
    """The fields and the coordinates of a model on the vertices of a mesh."""
    vertices = np.asarray(model.mesh.vertices, dtype=float)
    coords = {}
    for column, axis in enumerate("xy"):
        metres = vertices[:, column]
        coords[axis] = Labelled(("vertex",), _METRES[axis], metres)
        if (degrees := _degrees(axis, geometry)) is not None:
            name, attrs = ("lon", _LON) if axis == "x" else ("lat", _LAT)
            coords[name] = Labelled(("vertex",), attrs, degrees(metres))
    coords["triangles"] = Labelled(
        ("triangle", "corner"),
        {
            "long_name": "the three vertices of each triangle",
            "cf_role": "face_node_connectivity",
            "start_index": 0,
        },
        np.asarray(model.mesh.cell_vertices),
    )
    coords["mesh"] = Labelled(
        (),
        {
            "cf_role": "mesh_topology",
            "topology_dimension": 2,
            "node_coordinates": "x y",
            "face_node_connectivity": "triangles",
        },
        np.asarray(0),
    )
    coords["wet"] = Labelled(
        ("vertex",),
        {"long_name": "one offshore, zero on the coast", "units": "1"},
        (np.asarray(model.interior) > 0.5).astype(np.int8),
    )
    fields = {
        "potential_vorticity": (("vertex",), {"mesh": "mesh", "location": "node"})
    }
    return fields, coords, {}
