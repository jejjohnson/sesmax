"""Wide shapes on the sphere whose random sums have a Gaussian covariance.

`broad_shapes` spreads bumps evenly over the ocean and over a period. With independent
amplitudes of variance one their sum is a field with a stated size, length and lifetime,
and a bump goes round land, not over it.
"""

from __future__ import annotations

from typing import NamedTuple

import einx
import equinox as eqx
import jax.numpy as jnp
import kernellib as kl
import numpy as np
from functax.basis.features import gaussian_window_features
from functax.basis.local import rbf_basis
from functax.geometry import (
    Axis,
    Points,
    RectilinearGrid,
    fibonacci_sphere,
    lonlat_to_unit,
    unit_to_lonlat,
)
from functax.interp import Linear, Policies
from jaxtyping import Array, ArrayLike, Bool, Float, Int
from scipy.sparse import csr_array
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import KDTree


__all__ = ["BroadShapes", "broad_shapes"]

#: A bump is cut to zero this many of its widths from its centre, at 3e-7 of its top.
CUT = 5.5
#: Below this share of its value in the open sea, ∑ φ² no longer sets the size.
FADED = 1e-2


class _Passage(eqx.Module):
    """How freely each bump reaches the cells of a map of the sea.

    Attributes:
        lat: The latitudes of the cells, evenly spaced, in degrees.
        lon: Their longitudes, once round the globe.
        share: (d_free/d_sea)², one where the way by sea is as short as without land and
            zero where there is none, or on land.
        wet: Which cells are sea, one or zero.
        nearest: The number of the cell of the sea nearest to each cell.
    """

    lat: Float[Array, " lat"]
    lon: Float[Array, " lon"]
    share: Float[Array, "shape cell"]
    wet: Float[Array, " cell"]
    nearest: Int[Array, " cell"]

    def __call__(self, places: Float[Array, "place 3"]) -> Float[Array, "place shape"]:
        """The shares at places, on lines between the cells of the sea.

        Where two cells of land touch at a corner, the sea on either side of them is
        not joined, so a place there takes the share of the nearer side alone.
        """
        lonlat = unit_to_lonlat(places, unit="degrees")
        latlon = einx.id("place axis -> place axis", lonlat[:, ::-1])
        plan = Linear().plan(
            RectilinearGrid(
                (Axis(self.lat), Axis(self.lon, period=360.0, closed=True))
            ),
            Points(latlon),
            policies=Policies(outside="clamp"),
        )
        # the mean of the corners that are sea
        sea = plan(self.wet)
        read = plan(self.share) / jnp.where(sea > 0.0, sea, 1.0)
        # with land on all sides, as in a harbour, that of the nearest cell of the sea
        row = jnp.argmin(jnp.abs(latlon[:, :1] - self.lat), axis=1)
        turn = jnp.abs(latlon[:, 1:] - self.lon) % 360.0
        column = jnp.argmin(jnp.minimum(turn, 360.0 - turn), axis=1)
        beside = self.share[:, self.nearest[row * len(self.lon) + column]]
        read = jnp.where(sea > 0.0, read, beside)
        closed, side = self._across_a_diagonal(latlon)
        read = jnp.where(closed, self.share[:, side], read)
        return einx.id("shape place -> place shape", read)

    def _across_a_diagonal(
        self, latlon: Float[Array, "place 2"]
    ) -> tuple[Bool[Array, " place"], Int[Array, " place"]]:
        """Whether land closes the square around a place along its diagonal, and the
        number of the cell of the sea on the side of the place."""
        rows, columns = len(self.lat), len(self.lon)
        if rows < 2:
            nothing = jnp.zeros(len(latlon), dtype=int)
            return nothing > 0, nothing
        up = (latlon[:, 0] - self.lat[0]) / (self.lat[1] - self.lat[0])
        east = (latlon[:, 1] - self.lon[0]) % 360.0 * columns / 360.0
        low = jnp.clip(jnp.floor(up), 0, rows - 2).astype(int)
        left = jnp.clip(jnp.floor(east), 0, columns - 1).astype(int)
        up, east = up - low, east - left
        right = (left + 1) % columns
        near = low * columns + left, (low + 1) * columns + right
        far = low * columns + right, (low + 1) * columns + left
        wet = self.wet > 0.0
        rising = wet[near[0]] & wet[near[1]] & ~wet[far[0]] & ~wet[far[1]]
        falling = wet[far[0]] & wet[far[1]] & ~wet[near[0]] & ~wet[near[1]]
        # the land lies on the other diagonal, which parts the square
        side = jnp.where(
            rising,
            jnp.where(up + east < 1.0, *near),
            jnp.where(east > up, *far),
        )
        return rising | falling, side


class BroadShapes(eqx.Module):
    """Bumps in space times bumps in time, Φ = std · Φ_t ⊗ Φ_s.

    A bump in space is φ_d(s) = exp(−2 r²/L²), with r the straight line through the
    Earth from its centre to s, stretched by as much as land makes the way longer. In
    time it is χ_k(t) = exp(−2 (t − t_k)²/T²). Both are divided by the root of their sum
    of squares at the place or the time, so that the variance of the field is std².

    Attributes:
        centres: The centres in space, (x, y, z) from the centre of the Earth.
        knots: Those in time.
        std: The standard deviation of the field.
        length: L, where the covariance has fallen to 1/e.
        lifetime: T, the same in time.
        spacing: The root of the area of the sphere that one centre has.
        span: The first and the last time that the bumps cover.
        passage: What land lets through, or ``None`` for a globe without it.
    """

    centres: Float[Array, "shape 3"]
    knots: Float[Array, " knot"]
    std: float
    length: float
    lifetime: float
    spacing: float
    span: tuple[float, float] = eqx.field(static=True)
    passage: _Passage | None = None

    @property
    def size(self) -> int:
        """The number of amplitudes, knots times centres."""
        return len(self.knots) * len(self.centres)

    @property
    def reach(self) -> float:
        """How far from its centre a bump in space ends."""
        return CUT * self.length / 2.0

    def in_space(
        self, places: Float[ArrayLike, "place 3"]
    ) -> Float[Array, "place shape"]:
        """Φ_s, the bumps at places (x, y, z)."""
        at = jnp.asarray(places, self.centres.dtype)
        # φ = exp(−½ (r/ℓ)²), whose width ℓ = L/2 makes the covariance exp(−(r/L)²)
        width = self.length / 2.0
        widths = jnp.full(len(self.centres), width, self.centres.dtype)
        bumps = rbf_basis(at, self.centres, widths)
        if self.passage is not None:
            share = self.passage(at)
            # exp(−½ (r/ℓ)² (d_sea/d_free)²)
            way = jnp.where(share > 0.0, share, 1.0)
            bumps = jnp.where(share > 0.0, bumps ** (1.0 / way), 0.0)
        # ∑ φ² over an even lattice is π (ℓ/h)²
        return _evened(bumps, jnp.pi * (width / self.spacing) ** 2)

    def some(
        self, index: Int[Array, " some"], held: Bool[Array, " some"]
    ) -> BroadShapes:
        """The shapes at some of the centres, for places that no other one reaches.

        Where ``held`` is False a centre is moved out of reach, so that it only pads.
        """
        far = 1e3 * self.centres[0]
        centres = einx.where(
            "some, some axis, axis -> some axis", held, self.centres[index], far
        )
        few = eqx.tree_at(lambda shapes: shapes.centres, self, centres)
        if self.passage is None:
            return few
        share = self.passage.share[index]
        return eqx.tree_at(lambda shapes: shapes.passage.share, few, share)

    def in_time(self, times: Float[ArrayLike, " time"]) -> Float[Array, "time knot"]:
        """Φ_t, the bumps at times."""
        at = jnp.asarray(times, self.knots.dtype)
        width = self.lifetime / 2.0
        bumps = gaussian_window_features(
            at, self.knots, jnp.full(len(self.knots), width, self.knots.dtype)
        )
        step = self.knots[1] - self.knots[0]
        # ∑ χ² over even knots is √π ℓ/h
        return _evened(bumps, jnp.sqrt(jnp.pi) * width / step)


def _evened(
    bumps: Float[Array, "point bump"], open_sum: Float[ArrayLike, ""]
) -> Float[Array, "point bump"]:
    """The bumps over the root of their sum of squares, which gives the variance one."""
    kept = jnp.where(bumps > np.exp(-0.5 * CUT**2), bumps, 0.0)
    total = einx.sum("point [bump]", kept**2)
    # where next to nothing reaches, the field fades instead
    return einx.divide(
        "point bump, point -> point bump",
        kept,
        jnp.sqrt(jnp.maximum(total, FADED * open_sum)),
    )


def broad_shapes(
    *,
    std: float,
    length: float,
    lifetime: float,
    span: tuple[float, float],
    sea: tuple[
        Float[ArrayLike, " lat"], Float[ArrayLike, " lon"], Bool[ArrayLike, "lat lon"]
    ]
    | None = None,
    spacing: float | None = None,
    radius: float = kl.EARTH_RADIUS_KM,
) -> BroadShapes:
    """Shapes for a field of the covariance std² exp(−(r/L)²) exp(−(t/T)²).

    r is the straight line between two places, so the covariance is one on the sphere
    and the date line is a place like any other. A Gaussian is the overlap of two bumps
    of half its variance, so evenly spread bumps with independent amplitudes have it:

        ∑_d φ_d(s) φ_d(s′) ≈ exp(−(r/L)²),   φ_d(s) = exp(−2 r_d²/L²) / √(∑ φ²).

    With the default spacing, half of L, the two differ by less than 0.005 in the open
    sea and by up to 0.03 poleward of 75°. At a coast the bumps on the side of the land
    are missing, which changes a correlation by up to 0.1. The variance is std² at all
    of these places.

    **Land.** With ``sea``, r is multiplied by d_sea/d_free, the shortest way by sea
    over the same way if there were no land, both along the cells of the map. A bump of
    the Pacific then reaches the Atlantic round Cape Horn or not at all. Centres on land
    are left out. A sea that no centre reaches, such as the Black Sea on a coarse map,
    has no broad part.

    Args:
        std: The standard deviation of the field.
        length: L, in the unit of ``radius``.
        lifetime: T, in the unit of the times.
        span: The first and the last time of the points and the maps. The knots are
            at most 0.6 T apart and go on for ¾ T on either side.
        sea: The latitudes and longitudes (degrees) of the cells of a map, evenly
            spaced and once round the globe, and which are sea. Land that parts two seas
            has to be closed on it: count a narrow isthmus as land. 1° is fine enough.
        spacing: The root of the area that each centre has; ``None`` is L/2.
        radius: That of the Earth. It sets the unit of every length and place, km here.

    Returns:
        The shapes, for `broad_map`.

    Raises:
        ValueError: If a scale is not positive, the span has no length, or the map of
            the sea has the wrong shape, does not go round the globe or is all land.

    Examples:
        The covariance of two places 1,370 km apart is 1/e of the variance:

        >>> import jax.numpy as jnp
        >>> import numpy as np
        >>> shapes = broad_shapes(
        ...     std=0.1, length=1370.0, lifetime=100.0, span=(0.0, 40.0)
        ... )
        >>> angle = 2 * np.arcsin(1370.0 / 2 / 6371.0)
        >>> places = 6371.0 * jnp.array(
        ...     [[1.0, 0.0, 0.0], [np.cos(angle), np.sin(angle), 0.0]]
        ... )
        >>> at = shapes.in_space(places)
        >>> print((at @ at.T).round(2))
        [[1.   0.37]
         [0.37 1.  ]]
    """
    if min(std, length, lifetime) <= 0.0:
        raise ValueError("broad_shapes: std, length and lifetime must be positive")
    if not span[0] < span[1]:
        raise ValueError(f"broad_shapes: the span {span} has no length")
    spacing = 0.5 * length if spacing is None else spacing
    count = max(1, round(4.0 * np.pi * (radius / spacing) ** 2))
    centres = radius * np.asarray(fibonacci_sphere(count)[0], dtype=float)
    passage = None
    if sea is not None:
        cells = _cells(*sea)
        near = KDTree(cells.places).query(centres / radius)[1]
        centres = centres[cells.wet[near]]
        if len(centres) == 0:
            raise ValueError("broad_shapes: no centre lies in the sea of the map")
        limit = CUT * length / 2.0 / radius
        passage = _passage(cells, centres / radius, limit)
    begin, end = span[0] - 0.75 * lifetime, span[1] + 0.75 * lifetime
    knots = np.linspace(begin, end, 1 + int(np.ceil((end - begin) / (0.6 * lifetime))))
    return BroadShapes(
        centres=jnp.asarray(centres),
        knots=jnp.asarray(knots),
        std=std,
        length=length,
        lifetime=lifetime,
        spacing=spacing,
        span=(float(span[0]), float(span[1])),
        passage=passage,
    )


class _Cells(NamedTuple):
    """The cells of a map of the sea, row by row, on a sphere of radius one."""

    lat: Float[np.ndarray, " lat"]
    lon: Float[np.ndarray, " lon"]
    places: Float[np.ndarray, "cell 3"]
    wet: Bool[np.ndarray, " cell"]


def _cells(lat: ArrayLike, lon: ArrayLike, wet: ArrayLike) -> _Cells:
    rows, columns, sea = np.asarray(lat, float), np.asarray(lon, float), np.asarray(wet)
    if sea.shape != (len(rows), len(columns)) or sea.dtype != bool:
        raise ValueError("broad_shapes: the sea has to be booleans on (lat, lon)")
    steps = np.diff(columns)
    if not np.allclose(steps, 360.0 / len(columns), rtol=1e-3):
        raise ValueError(
            "broad_shapes: the longitudes have to go once round the globe, evenly "
            "spaced and increasing"
        )
    if not sea.any():
        raise ValueError("broad_shapes: the map has no sea")
    grid = np.stack(np.meshgrid(columns, rows), axis=-1).reshape(-1, 2)
    places = np.asarray(lonlat_to_unit(jnp.asarray(grid), unit="degrees"), float)
    return _Cells(rows, columns, places, sea.ravel())


def _passage(
    cells: _Cells, centres: Float[np.ndarray, "shape 3"], limit: float
) -> _Passage:
    """(d_free/d_sea)² from each centre, by the shortest ways along the cells."""
    wet = np.flatnonzero(cells.wet)
    tree = KDTree(cells.places[wet])
    sources = wet[tree.query(centres)[1]]
    by_sea = _ways(cells, cells.wet)
    free = _ways(cells, np.ones_like(cells.wet))
    share = np.zeros((len(centres), len(cells.wet)), dtype=np.float32)
    # a few centres at a time, because each needs a row over the whole map
    for start in range(0, len(centres), 64):
        rows = slice(start, start + 64)
        around = dijkstra(free, indices=sources[rows], limit=limit)
        along = dijkstra(by_sea, indices=sources[rows], limit=limit)
        reached = np.isfinite(along) & (along > 0.0)
        ratio = np.divide(around, along, out=np.zeros_like(along), where=reached)
        ratio[along == 0.0] = 1.0
        share[rows] = ratio**2
    return _Passage(
        lat=jnp.asarray(cells.lat),
        lon=jnp.asarray(cells.lon),
        share=jnp.asarray(share),
        wet=jnp.asarray(cells.wet, share.dtype),
        nearest=jnp.asarray(wet[tree.query(cells.places)[1]]),
    )


def _ways(cells: _Cells, wet: Bool[np.ndarray, " cell"]) -> csr_array:
    """The lengths of the steps between neighbouring cells of the sea.

    A cell has eight neighbours. A step across a corner needs one of the two cells
    beside it to be sea, or it would slip through a coast that runs along the diagonal.
    """
    shape = (len(cells.lat), len(cells.lon))
    sea = wet.reshape(shape)
    number = np.arange(sea.size).reshape(shape)

    def east(field: np.ndarray, by: int) -> np.ndarray:
        return np.roll(field, -by, axis=1)

    along = sea & east(sea, 1)
    up = sea[:-1] & sea[1:]
    # to the north-east and the north-west
    right = sea[:-1] & east(sea, 1)[1:] & (east(sea, 1)[:-1] | sea[1:])
    left = sea[:-1] & east(sea, -1)[1:] & (east(sea, -1)[:-1] | sea[1:])
    pairs = [
        (number[along], east(number, 1)[along]),
        (number[:-1][up], number[1:][up]),
        (number[:-1][right], east(number, 1)[1:][right]),
        (number[:-1][left], east(number, -1)[1:][left]),
    ]
    first, second = (np.concatenate(ends) for ends in zip(*pairs, strict=True))
    length = np.linalg.norm(cells.places[first] - cells.places[second], axis=1)
    # both ways, so that the search needs no second look at the matrix
    return csr_array(
        (np.tile(length, 2), (np.r_[first, second], np.r_[second, first])),
        shape=(sea.size, sea.size),
    )
