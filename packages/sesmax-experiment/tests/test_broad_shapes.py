"""The shapes of `broad_shapes` against the covariance they stand for, and land.

Lengths are in km and times in days.
"""

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import kernellib as kl
import numpy as np
import pytest

from sesmax_experiment.mapping import BroadShapes, broad_shapes


RADIUS = kl.EARTH_RADIUS_KM
#: The broad part of the sea level of the Gulf Stream.
STD, LENGTH, LIFETIME = 0.099, 1370.0, 103.0
SCALES: dict[str, Any] = {"std": STD, "length": LENGTH, "lifetime": LIFETIME}


@pytest.fixture(autouse=True)
def _float64() -> Any:
    with jax.enable_x64(True):
        yield


def _places(lon: Any, lat: Any) -> np.ndarray:
    lon, lat = np.radians(lon), np.radians(lat)
    lon, lat = np.broadcast_arrays(lon, lat)
    return RADIUS * np.stack(
        [np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1
    )


@eqx.filter_jit
def _read(shapes: BroadShapes, places: Any) -> jax.Array:
    """The shapes at places, compiled as one, which is five times faster to compile."""
    return shapes.in_space(places)


def _covariance(shapes: BroadShapes, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.asarray(_read(shapes, a) @ _read(shapes, b).T)


def _sea(dry: Any, step: float = 4.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A map whose land is where ``dry(lon, lat)`` holds."""
    lat = np.arange(-90 + step / 2, 90, step)
    lon = np.arange(-180 + step / 2, 180, step)
    return lat, lon, ~dry(lon[None], lat[:, None])


def test_the_shapes_have_the_covariance_in_the_open_sea() -> None:
    shapes = broad_shapes(**SCALES, span=(0.0, 42.0))
    draw = np.random.default_rng(0)
    lon = draw.uniform(-180.0, 180.0, 300)
    lat = np.degrees(np.arcsin(draw.uniform(-0.96, 0.96, 300)))  # to 74° N and S
    first = _places(lon, lat)
    # pairs at every distance up to twice the length, not only the far ones
    second = first + draw.normal(size=(300, 3)) * 900.0
    second *= RADIUS / np.linalg.norm(second, axis=1)[:, None]
    lag = np.linalg.norm(first - second, axis=1)
    found = np.asarray(jnp.sum(_read(shapes, first) * _read(shapes, second), axis=1))
    # 0.003 is what an even lattice of this spacing leaves of a Gaussian
    np.testing.assert_allclose(found, np.exp(-((lag / LENGTH) ** 2)), atol=5e-3)
    # near a pole the lattice is less even
    pole = _places(draw.uniform(-180, 180, 50), draw.uniform(76, 90, 50))
    lag = np.linalg.norm(pole[:, None] - pole[None], axis=-1)
    np.testing.assert_allclose(
        _covariance(shapes, pole, pole), np.exp(-((lag / LENGTH) ** 2)), atol=0.03
    )
    times = np.linspace(0.0, 42.0, 22)
    in_time = np.asarray(shapes.in_time(times))
    lag = (times[:, None] - times) / LIFETIME
    np.testing.assert_allclose(in_time @ in_time.T, np.exp(-(lag**2)), atol=2e-3)


def test_there_are_about_740_shapes_per_time_over_the_ocean() -> None:
    # land on 29 % of the sphere
    sea = _sea(lambda lon, lat: np.abs(lon + 0.0 * lat) < 0.29 * 180.0)
    shapes = broad_shapes(**SCALES, span=(0.0, 42.0), sea=sea, spacing=700.0)
    assert len(shapes.centres) == pytest.approx(740, rel=0.03)
    assert shapes.size == len(shapes.centres) * len(shapes.knots)


def test_nothing_crosses_an_isthmus() -> None:
    """A strip of land one cell wide from 80° S to 60° N, as the Americas are."""
    sea = _sea(lambda lon, lat: (np.abs(lon + 78.0) < 2.0) & (lat > -80) & (lat < 60))
    shapes = broad_shapes(**SCALES, span=(0.0, 42.0), sea=sea)
    open_sea = broad_shapes(**SCALES, span=(0.0, 42.0))
    lat = np.linspace(-20.0, 20.0, 9)
    west, east = _places(-81.0, lat), _places(-75.0, lat)
    # 670 km apart, which without the land is a correlation of 0.79
    assert np.diag(_covariance(open_sea, west, east)).min() > 0.75
    # the ways round are thousands of km long
    assert np.abs(_covariance(shapes, west, east)).max() < 1e-6
    # and each side keeps its variance, though the bumps on land are gone
    for side in (west, east):
        np.testing.assert_allclose(np.diag(_covariance(shapes, side, side)), 1.0)
    # bumps are missing on the side of the land, which costs the correlation some of
    # its shape: at most 0.08 here
    lag = np.linalg.norm(west[:, None] - west[None], axis=-1)
    along = _covariance(shapes, west, west)
    np.testing.assert_allclose(along, np.exp(-((lag / LENGTH) ** 2)), atol=0.1)


def test_the_way_round_a_cape_counts() -> None:
    """Behind a cape the correlation is that of the way by sea, not over land."""
    sea = _sea(lambda lon, lat: (np.abs(lon) < 4.0) & (lat > -30.0))
    shapes = broad_shapes(**SCALES, span=(0.0, 42.0), sea=sea)
    west, east = _places(-6.0, [-28.0, -20.0, -10.0]), _places(6.0, [-28, -20, -10])
    across = np.diag(_covariance(shapes, west, east))
    assert np.all(np.diff(across) < 0.0)
    assert across[0] > 0.2
    assert across[-1] < 0.05


def test_a_coast_along_the_diagonal_of_the_map_is_closed() -> None:
    """One cell of land per row, each touching the next only at a corner."""
    lat, lon, wet = _sea(lambda lon, lat: 0.0 * lon * lat > 1.0, step=4.0)
    rows = np.arange(len(lat))
    wet[rows, 30 + rows] = False
    # and the far side of the globe, or the way round it would be open
    wet[:, 0] = False
    shapes = broad_shapes(**SCALES, span=(0.0, 42.0), sea=(lat, lon, wet))
    middle = len(lat) // 2
    beside = [_places(lon[30 + middle + by], lat[middle]) for by in (-2, 2)]
    across = _covariance(shapes, beside[0][None], beside[1][None])
    assert abs(float(across[0, 0])) < 1e-6
    # inside the square of two cells of land and two of sea, on both sides of the land
    west, south = lon[30 + middle], lat[middle]
    for off in (0.1, 0.8, 1.5, 1.9):
        north_west = _places(west + off, south + 4.0 - off)
        south_east = _places(west + 4.0 - off, south + off)
        across = _covariance(shapes, north_west[None], south_east[None])
        assert abs(float(across[0, 0])) < 1e-6
        own = _covariance(shapes, south_east[None], south_east[None])
        assert float(own[0, 0]) == pytest.approx(1.0, abs=1e-6)


def test_the_shapes_do_not_jump_in_the_sea_or_at_the_date_line() -> None:
    sea = _sea(lambda lon, lat: (np.abs(lon - 160.0) < 6.0) & (lat > -20) & (lat < 30))
    shapes = broad_shapes(**SCALES, span=(0.0, 42.0), sea=sea)
    # past the date line, in the lee of an island, in steps of 10 km, and then two
    # places 1 m apart on either side of it
    lon = np.append(np.arange(170.0, 192.0, 0.09), [179.999995, 180.000005])
    places = _places(lon, 5.0)
    read = np.asarray(_read(shapes, places))
    steps = np.linalg.norm(np.diff(read, axis=0), axis=1)
    # a unit vector that turns by √2 · 10 km / 1370 km = 0.01 in the open sea
    assert steps[:-2].max() < 0.03
    assert steps[-1] < 1e-5
    # a map from 0° to 360° is the same map
    lat, lon_of, wet = sea
    turned = (lat, lon_of + 180.0, np.roll(wet, len(lon_of) // 2, axis=1))
    again = broad_shapes(**SCALES, span=(0.0, 42.0), sea=turned)
    np.testing.assert_allclose(_read(again, places), read, atol=1e-6)


def test_a_place_on_land_reads_the_nearest_sea_and_a_closed_sea_nothing() -> None:
    # a pond in an island, at a place on the equator that no centre is near
    everywhere = np.asarray(broad_shapes(**SCALES, span=(0.0, 42.0)).centres)
    lons = np.arange(-120.0, 120.0, 4.0) + 2.0
    away = np.linalg.norm(everywhere[:, None] - _places(lons, 0.0), axis=-1).min(axis=0)
    middle = lons[away.argmax()]

    def dry(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
        way = np.maximum(np.abs(lon - middle), np.abs(lat))
        return (way < 20.0) & (way > 1.0)

    shapes = broad_shapes(**SCALES, span=(0.0, 42.0), sea=_sea(dry))
    np.testing.assert_array_equal(_read(shapes, _places([middle], 0.0)), 0.0)
    # 5 cells of land on that side of the coast, and the first cell of the sea
    inland, coast = np.asarray(_read(shapes, _places([middle + 17, middle + 21], 0)))
    assert inland @ coast > 0.9


@pytest.mark.parametrize(
    ("changed", "says"),
    [
        ({"length": 0.0}, "must be positive"),
        ({"span": (3.0, 3.0)}, "has no length"),
        ({"sea": (np.zeros(2), np.zeros(3), np.ones((3, 2), bool))}, "on \\(lat, lon"),
        ({"sea": (np.zeros(2), np.arange(3.0), np.ones((2, 3), bool))}, "once round"),
        ({"sea": _sea(lambda lon, lat: lon + lat < 1e3)}, "no sea"),
    ],
)
def test_wrong_arguments_are_refused(changed: dict[str, Any], says: str) -> None:
    with pytest.raises(ValueError, match=says):
        broad_shapes(**{**SCALES, "span": (0.0, 42.0), **changed})
