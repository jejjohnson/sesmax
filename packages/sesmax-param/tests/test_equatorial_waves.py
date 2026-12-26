"""The waves along the equator, against the theory by hand."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import kernellib as kl
import numpy as np
import pytest

from sesmax_param import equatorial_wave_covariance


#: c = 2.6 m/s in km/day, and L_eq = √(2.6 / 2.28e-11) m in km.
SPEED, WIDTH = 224.64, 337.69


@pytest.fixture(autouse=True)
def _float64() -> Any:
    with jax.enable_x64(True):
        yield


def _one(number: int, **changes: Any) -> kl.AbstractKernel:
    settings = {"wave_speed": SPEED, "equator": 0.0, "waves": (number,)}
    sizes = {"std": (1.0,), "length": (400.0,), "lifetime": (30.0,)}
    return equatorial_wave_covariance(**{**settings, **sizes, **changes})


def _two(equator: Any = 0.0, speed: Any = SPEED) -> kl.AbstractKernel:
    return equatorial_wave_covariance(
        wave_speed=speed,
        equator=equator,
        std=(0.03, 0.04),
        length=(1000.0, 500.0),
        lifetime=(20.0, 60.0),
    )


def _points(count: int = 80) -> np.ndarray:
    draw = np.random.default_rng(0)
    return draw.uniform([0.0, -900.0, 0.0], [30.0, 900.0, 6000.0], (count, 3))


def _shape(number: int, y: np.ndarray) -> np.ndarray:
    """φ_m(y / L_eq), read from the covariance with a point where it is not zero."""
    kernel = _one(number)
    points = np.column_stack([0 * y, y, 0 * y])
    probe = np.array([[0.0, 0.7 * WIDTH, 0.0]])
    root = np.sqrt(float(kernel.diag(jnp.asarray(probe))[0]))
    return np.asarray(kernel(jnp.asarray(points), jnp.asarray(probe)))[:, 0] / root


@pytest.mark.parametrize(
    ("number", "east"), [(0, 2246.4), (1, -748.8), (2, -449.28), (3, -320.9)]
)
def test_each_wave_moves_at_its_speed(number: int, east: float) -> None:
    """In ten days: 225 km a day to the east, and a third, a fifth … to the west."""
    places = np.arange(-1200.0, 2600.0, 1.0)
    later = np.column_stack([0 * places + 10.0, 0 * places + 200.0, places])
    here = jnp.array([[0.0, 200.0, 0.0]])
    along = np.asarray(_one(number)(here, jnp.asarray(later)))[0]
    assert abs(places[np.argmax(np.abs(along))] - east) <= 1.0


def test_the_first_rossby_wave_has_two_peaks() -> None:
    """At ξ = ±√(3/2), 414 km from the equator, 4 exp(−3/4) times what it is there."""
    y = np.arange(-1500.0, 1501.0, 1.0)
    shape = np.sqrt(_one(1).diag(jnp.asarray(np.column_stack([0 * y, y, 0 * y]))))
    south, north = y[y < 0][np.argmax(shape[y < 0])], y[y > 0][np.argmax(shape[y > 0])]
    assert abs(north - 413.6) <= 1.0
    assert abs(south + 413.6) <= 1.0
    assert shape[y == 0][0] == pytest.approx(1.0)
    assert shape.max() == pytest.approx(4.0 * np.exp(-0.75), rel=1e-4)


def test_two_waves_are_the_formula() -> None:
    points = _points()
    xi = points[:, 1] / np.sqrt(SPEED / (2.28e-11 * 8.64e7))
    lag, apart = (np.subtract.outer(points[:, i], points[:, i]) for i in (0, 2))
    kelvin = 0.03 * np.exp(-0.5 * xi**2)
    rossby = 0.04 * (1.0 + 2.0 * xi**2) * np.exp(-0.5 * xi**2)
    expected = np.outer(kelvin, kelvin) * np.exp(
        -((apart - SPEED * lag) ** 2) / (2 * 1000.0**2) - lag**2 / (2 * 20.0**2)
    ) + np.outer(rossby, rossby) * np.exp(
        -((apart + SPEED / 3 * lag) ** 2) / (2 * 500.0**2) - lag**2 / (2 * 60.0**2)
    )
    found = _two()(jnp.asarray(points), jnp.asarray(points))
    np.testing.assert_allclose(found, expected, atol=1e-15)


@pytest.mark.parametrize("number", [1, 2, 3, 4])
def test_the_shape_solves_the_long_wave_equations(number: int) -> None:
    """A wave p(x − c_m t, ξ) keeps its volume, in units of c and L_eq.

    Its currents are ξ u = −p′ and ξ v = ∂ₓ(p − c_m u), so p_t + u_x + v_ξ = 0 is
    −c_m p + u + ((p − c_m u)/ξ)′ = 0.
    """
    xi = np.linspace(0.2, 3.0, 2801)
    speed, step = -1.0 / (2 * number + 1), xi[1] - xi[0]
    p = _shape(number, xi * np.sqrt(SPEED / (2.28e-11 * 8.64e7)))
    u = -np.gradient(p, step) / xi
    v = (p - speed * u) / xi
    left = (-speed * p + u + np.gradient(v, step))[3:-3]
    # second-order differences of 1e-3, twice
    assert np.abs(left).max() < 1e-3 * np.abs(u).max()


@pytest.mark.parametrize("number", [1, 2, 3, 4])
def test_the_rossby_waves_have_one_mean_square(number: int) -> None:
    xi = np.linspace(-9.0, 9.0, 3601)
    shape = _shape(number, xi * WIDTH)
    square = np.sum(shape**2) * (xi[1] - xi[0])
    # ∫ (1 + 2ξ²)² exp(−ξ²) dξ = 6 √π
    np.testing.assert_allclose(square, 6.0 * np.sqrt(np.pi), rtol=1e-4)


def test_it_is_positive_semidefinite() -> None:
    points = jnp.asarray(_points())
    kernel = equatorial_wave_covariance(
        wave_speed=SPEED,
        equator=100.0,
        std=(1.0, 1.0, 1.0),
        length=(1000.0, 500.0, 400.0),
        lifetime=(20.0, 60.0, 60.0),
    )
    values = np.linalg.eigvalsh(np.asarray(kernel(points, points)))
    assert values.min() > -1e-12 * values.max()
    assert kernel.is_psd


def test_the_equator_is_where_it_is_said_to_be() -> None:
    points, shift = _points(), np.array([0.0, 700.0, 0.0])
    here = _two()(jnp.asarray(points), jnp.asarray(points))
    moved = jnp.asarray(points + shift)
    np.testing.assert_allclose(_two(700.0)(moved, moved), here, atol=1e-15)
    with pytest.raises(TypeError, match="equator"):
        equatorial_wave_covariance(  # ty: ignore[missing-argument]
            wave_speed=SPEED, std=(1.0,), length=(1.0,), lifetime=(1.0,)
        )


def test_the_speed_can_be_fitted() -> None:
    points = jnp.asarray(_points(10))

    def total(log_speed: Any) -> Any:
        return jnp.sum(_two(speed=SPEED * jnp.exp(log_speed))(points, points))

    slope, step = jax.grad(total)(0.0), 1e-5
    by_hand = (total(step) - total(-step)) / (2 * step)
    # central differences: truncation and round-off meet near 1e-9
    np.testing.assert_allclose(slope, by_hand, rtol=1e-6)
    assert abs(float(slope)) > 1e-4


def test_settings_that_do_not_match_are_refused() -> None:
    with pytest.raises(ValueError, match="at least one wave"):
        _one(0, waves=(), std=())
    with pytest.raises(ValueError, match="0, 1"):
        _one(-1)
    with pytest.raises(ValueError, match="2 length"):
        _one(0, length=(1.0, 2.0))
