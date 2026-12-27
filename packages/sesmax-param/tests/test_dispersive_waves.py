"""The covariances of Rossby waves and of internal tides, against the theory by hand."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import kernellib as kl
import numpy as np
import pytest

from sesmax_param import inertia_gravity_covariance, rossby_wave_covariance


#: β at 15° of latitude in 1/(km day), and L_d in km: long waves move at β L_d².
BETA, RADIUS = 1.9e-3, 60.0
#: c in km/day, f₀ in 1/day and the period of the lunar tide in days.
SPEED, CORIOLIS, PERIOD = 2.7 * 86.4, 9.4e-5 * 86400.0, 12.42 / 24.0


@pytest.fixture(autouse=True)
def _float64() -> Any:
    with jax.enable_x64(True):
        yield


def _rossby(**changes: Any) -> kl.AbstractKernel:
    settings = {
        "in_space": kl.RBF(lengthscale=80.0, variance=0.01),
        "in_time": kl.RBF(lengthscale=60.0),
        "deformation_radius": RADIUS,
        "coriolis_gradient": BETA,
        "box": 1500.0,
        "shortest": 125.0,
    }
    return rossby_wave_covariance(**{**settings, **changes})


def _tide(**changes: Any) -> kl.AbstractKernel:
    settings = {
        "wave_speed": SPEED,
        "coriolis_parameter": CORIOLIS,
        "period": PERIOD,
        "std": 0.03,
        "spread": 0.08,
        "lifetime": 15.0,
        "box": 1536.0,
    }
    return inertia_gravity_covariance(**{**settings, **changes})


def _points(count: int, days: float = 30.0, seed: int = 0) -> np.ndarray:
    draw = np.random.default_rng(seed)
    return draw.uniform([0.0, 0.0, 0.0], [days, 600.0, 600.0], (count, 3))


def _lags(points: np.ndarray, others: np.ndarray) -> tuple[np.ndarray, ...]:
    return tuple(
        np.subtract.outer(a, b)
        for a, b in zip(points.transpose(), others.transpose(), strict=True)
    )


def test_rossby_waves_are_the_sum_over_the_plane() -> None:
    points, others = _points(9), _points(7, seed=1)
    time, north, east = _lags(points, others)
    expected, total = 0.0, 0.0
    velocity = (2.0, -3.0)
    for m in range(-12, 13):
        for n in range(-12, 13):
            if m * m + n * n > 144:
                continue
            k_y, k_x = 2 * np.pi * m / 1500.0, 2 * np.pi * n / 1500.0
            size = k_y**2 + k_x**2
            omega = 2.0 * k_y - 3.0 * k_x - BETA * k_x / (size + RADIUS**-2)
            share = np.exp(-0.5 * size * 80.0**2)
            total += share
            phase = k_y * north + k_x * east - omega * time
            expected = expected + share * np.cos(phase)
    expected = 0.01 * expected / total * np.exp(-0.5 * (time / 60.0) ** 2)
    found = _rossby(velocity=velocity)(jnp.asarray(points), jnp.asarray(others))
    np.testing.assert_allclose(found, expected, atol=1e-14)


def test_without_a_gradient_rossby_waves_stand_still() -> None:
    points = jnp.asarray(_points(40))
    # a wide box and short waves, so that the sum is close to the integral
    waves = _rossby(coriolis_gradient=0.0, box=1800.0, shortest=100.0)
    still = kl.RBF(lengthscale=jnp.array([60.0, 80.0, 80.0]), variance=0.01)
    np.testing.assert_allclose(waves(points, points), still(points, points), atol=1e-6)


def test_long_rossby_waves_move_at_the_long_wave_speed() -> None:
    """β L_d² = 6.8 km per day to the west, and a current on top."""
    wide = {
        "in_space": kl.RBF(lengthscale=2000.0),
        "in_time": kl.RBF(lengthscale=1e6),
        "box": 30_000.0,
        "shortest": 4000.0,
    }
    here = jnp.zeros((1, 3))
    west = BETA * RADIUS**2
    moved = jnp.array([[100.0, 0.0, -100 * west], [100.0, 300.0, 100 * (5 - west)]])
    assert _rossby(**wide)(here, moved)[0, 0] > 0.99
    assert _rossby(**wide, velocity=(3.0, 5.0))(here, moved)[0, 1] > 0.99


def test_a_tide_is_the_sum_over_both_signs() -> None:
    points, others = _points(9, days=3.0), _points(7, days=3.0, seed=1)
    time, north, east = _lags(points, others)
    ring = np.sqrt((2 * np.pi / PERIOD) ** 2 - CORIOLIS**2) / SPEED
    assert 2 * np.pi / ring == pytest.approx(162.0, abs=0.5)
    expected, total = 0.0, 0.0
    for m in range(-12, 13):
        for n in range(-12, 13):
            size = 2 * np.pi / 1536.0 * np.hypot(m, n)
            if size > ring * 1.32 or size == 0.0:
                continue
            omega = np.sqrt(CORIOLIS**2 + (SPEED * size) ** 2)
            share = np.exp(-0.5 * ((size / ring - 1.0) / 0.08) ** 2)
            total += share
            phase = 2 * np.pi / 1536.0 * (m * north + n * east)
            expected = expected + share * np.cos(phase) * np.cos(omega * time)
    expected = 0.03**2 * expected / total * np.exp(-np.abs(time) / 15.0)
    found = _tide()(jnp.asarray(points), jnp.asarray(others))
    np.testing.assert_allclose(found, expected, atol=1e-15)


def test_a_narrow_ring_turns_with_the_period_of_the_tide() -> None:
    """Its crests repeat after 12.42 hours, and turn over in half of that."""
    # a wave of the box is on the ring
    ring = np.sqrt((2 * np.pi / PERIOD) ** 2 - CORIOLIS**2) / SPEED
    kernel = _tide(box=2 * np.pi / ring * 10, spread=1e-3, lifetime=1e6, std=1.0)
    times = jnp.array([[0.0, 0, 0], [PERIOD / 2, 0, 0], [PERIOD * 20, 0, 0]])
    found = kernel(jnp.zeros((1, 3)), times)[0]
    np.testing.assert_allclose(found, [1.0, -1.0, 1.0], atol=1e-3)


@pytest.mark.parametrize("make", [_rossby, _tide])
def test_they_are_covariances_with_the_variance_asked_for(make: Any) -> None:
    points = jnp.asarray(_points(150))
    gram = make().gram(points)
    variance = 0.01 if make is _rossby else 0.03**2
    np.testing.assert_allclose(jnp.diagonal(gram), variance, rtol=1e-12)
    assert jnp.linalg.eigvalsh(gram).min() > -1e-14
    assert make().is_stationary


def test_the_numbers_can_be_fitted() -> None:
    points = jnp.asarray(_points(12))

    @jax.jit
    @jax.grad
    def of_rossby(numbers: Any) -> Any:
        kernel = _rossby(deformation_radius=numbers[0], coriolis_gradient=numbers[1])
        return jnp.sum(kernel.gram(points) ** 2)

    @jax.jit
    @jax.grad
    def of_tide(numbers: Any) -> Any:
        speed, spread, lifetime = numbers
        kernel = _tide(
            wave_speed=speed, spread=spread, lifetime=lifetime, shortest=122.0
        )
        return jnp.sum(kernel.gram(points) ** 2)

    for slope in (
        of_rossby(jnp.array([RADIUS, BETA])),
        of_tide(jnp.array([SPEED, 0.08, 15.0])),
    ):
        assert jnp.all(jnp.isfinite(slope)) and jnp.all(slope != 0.0)


def test_a_tide_has_a_slope_where_nothing_turns() -> None:
    """With f₀ = 0, where ω = c ‖κ‖ has no slope at κ = 0."""
    points = jnp.asarray(_points(8, days=2.0))

    def total(speed: Any) -> Any:
        kernel = _tide(wave_speed=speed, coriolis_parameter=0.0, shortest=90.0)
        return jnp.sum(kernel.gram(points) ** 2)

    step = 1e-3
    by_hand = (total(SPEED + step) - total(SPEED - step)) / (2 * step)
    assert by_hand != 0.0
    np.testing.assert_allclose(jax.grad(total)(SPEED), by_hand, rtol=1e-5)


def test_settings_that_make_no_waves_are_refused() -> None:
    with pytest.raises(ValueError, match="fit the box"):
        _rossby(shortest=2000.0)
    with pytest.raises(ValueError, match="fit the box"):
        _tide(shortest=0.0)
    with pytest.raises(ValueError, match="under a transform"):
        jax.jit(lambda speed: _tide(wave_speed=speed).diag(jnp.zeros((1, 3))))(SPEED)
    # north of 74.5° the lunar tide is slower than a pendulum
    with pytest.raises(Exception, match="is no wave"):
        _tide(coriolis_parameter=1.42e-4 * 86400.0)


def _error_of_maps(
    truth: kl.AbstractKernel,
    noise: kl.AbstractKernel | None,
    guess: kl.AbstractKernel,
    target: kl.AbstractKernel,
    std: float,
) -> float:
    """The expected RMS error of a map of ``truth`` with the weights of a guess.

    The data hold the truth, ``noise`` and errors of 1 cm. ``guess`` is the covariance
    of the data and ``target`` that of the map.
    """
    seen, places = jnp.asarray(_points(200)), jnp.asarray(_points(60, seed=3))
    errors = jnp.eye(len(seen))
    wanted = guess.gram(seen) + std**2 * errors
    weights = jnp.linalg.solve(wanted, target(seen, places)).transpose()
    data = truth.gram(seen) + 0.01**2 * errors
    if noise is not None:
        data = data + noise.gram(seen)
    cross = truth(places, seen)
    # E (x − W y)² = k(s, s) − 2 W k(S, s) + W Σ_y Wᵀ
    error = (
        truth.diag(places)
        - 2.0 * jnp.sum(weights * cross, axis=1)
        + jnp.sum((weights @ data) * weights, axis=1)
    )
    return float(jnp.sqrt(jnp.mean(error)))


def test_rossby_waves_beat_a_still_and_a_drifting_covariance() -> None:
    waves = _rossby()
    still = _rossby(coriolis_gradient=0.0)
    # the better of two drifts to the west
    drifts = [
        _rossby(coriolis_gradient=0.0, velocity=(0.0, -speed)) for speed in (3.0, 4.5)
    ]
    best = _error_of_maps(waves, None, waves, waves, 0.01)
    drifting = min(_error_of_maps(waves, None, k, k, 0.01) for k in drifts)
    standing = _error_of_maps(waves, None, still, still, 0.01)
    assert best < 0.97 * drifting < drifting < 0.95 * standing


def test_a_tide_in_the_covariance_stays_out_of_the_eddies() -> None:
    eddies = kl.RBF(lengthscale=jnp.array([15.0, 80.0, 80.0]), variance=0.06**2)
    tide = _tide(spread=0.03, box=3000.0)
    known = _error_of_maps(eddies, tide, eddies + tide, eddies, 0.01)
    # 3 cm of tide and 1 cm of error, as errors without a pattern
    as_noise = _error_of_maps(eddies, tide, eddies, eddies, np.hypot(0.03, 0.01))
    ignored = _error_of_maps(eddies, tide, eddies, eddies, 0.01)
    assert known < 0.95 * as_noise < as_noise < ignored
