"""Covariances that change by region, or drift, against their formulas by hand."""

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import kernellib as kl
import numpy as np
import pytest

from sesmax_core.domain import Domain
from sesmax_param import (
    blended_covariance,
    drifting_covariance,
    wave_packet_covariance,
)


#: The width of the border (km), whose middle is at x = 0.
BORDER = 500.0


@pytest.fixture(autouse=True)
def _float64() -> Any:
    with jax.enable_x64(True):
        yield


def _weights(point: Any) -> Any:
    """cos² and sin² across the border: the first class west of it."""
    angle = 0.5 * jnp.pi * jnp.clip(point[2] / BORDER + 0.5, 0.0, 1.0)
    return jnp.stack([jnp.cos(angle) ** 2, jnp.sin(angle) ** 2])


def _ramp(point: Any) -> Any:
    share = jnp.clip(point[2] / BORDER + 0.5, 0.0, 1.0)
    return jnp.stack([1.0 - share, share])


def _eddies(std: float, lifetime: float, east: float) -> kl.AbstractKernel:
    """Eddies of 80 km that drift east (km/day), on points (t, y, x)."""
    lengths = jnp.array([lifetime, 80.0, 80.0])
    return drifting_covariance(kl.RBF(lengthscale=lengths, variance=std**2), (0, east))


def _points(count: int = 120) -> jnp.ndarray:
    draw = np.random.default_rng(0)
    low, high = [-10.0, -300.0, -400.0], [10.0, 300.0, 400.0]
    return jnp.asarray(draw.uniform(low, high, (count, 3)))


def _jet() -> kl.AbstractKernel:
    return _eddies(0.2, 10.0, 6.0)


def _gyre() -> kl.AbstractKernel:
    return _eddies(0.05, 30.0, -6.0)


def test_one_class_is_that_class() -> None:
    points = _points()
    blend = blended_covariance({"jet": _jet()}, lambda point: jnp.ones(1))
    np.testing.assert_array_equal(blend(points, points), _jet()(points, points))


def test_inside_a_class_the_blend_is_that_class() -> None:
    points = _points() + jnp.array([0.0, 0.0, -700.0])
    blend = blended_covariance({"jet": _jet(), "gyre": _gyre()}, _weights)
    np.testing.assert_array_equal(blend(points, points), _jet()(points, points))


def test_it_is_positive_semidefinite_across_a_border_with_opposite_drifts() -> None:
    points = 0.4 * _points()
    blend = blended_covariance({"jet": _jet(), "gyre": _gyre()}, _weights)
    assert float(jnp.linalg.eigvalsh(blend(points, points)).min()) > -1e-12
    # what this would catch: one Gaussian whose drift and lifetime are read midway
    west = jax.vmap(jax.vmap(_weights))(0.5 * (points[:, None] + points[None]))[..., 0]
    lag = points[:, None] - points[None]
    behind = lag[..., 2] - (6.0 * west - 6.0 * (1.0 - west)) * lag[..., 0]
    apart = (behind**2 + lag[..., 1] ** 2) / 80.0**2
    lifetime = 10.0 * west + 30.0 * (1.0 - west)
    naive = jnp.exp(-0.5 * (apart + (lag[..., 0] / lifetime) ** 2))
    assert float(jnp.linalg.eigvalsh(naive).min()) < -1e-4


def test_the_variance_at_a_border_is_the_weighted_mean() -> None:
    blend = blended_covariance({"jet": _jet(), "gyre": _gyre()}, _weights)
    points = jnp.array([[0.0, 0.0, 0.0], [3.0, 50.0, -BORDER / 6.0]])
    # half and half in the middle; cos²(π/6) = 3/4 a third of the way in
    expected = [
        0.5 * 0.2**2 + 0.5 * 0.05**2,
        0.75 * 0.2**2 + 0.25 * 0.05**2,
    ]
    np.testing.assert_allclose(blend.diag(points), expected, rtol=1e-12)
    np.testing.assert_allclose(jnp.diag(blend(points, points)), expected, rtol=1e-12)


@pytest.mark.parametrize(
    ("weights", "start", "expected"),
    [
        # cos(π d / 2W) for d = 100 km, wherever the two points are
        pytest.param(_weights, -50.0, np.cos(0.1 * np.pi), id="middle"),
        pytest.param(_weights, -250.0, np.cos(0.1 * np.pi), id="end"),
        # √(1 × 0.8) + √(0 × 0.2)
        pytest.param(_ramp, -250.0, np.sqrt(0.8), id="ramp"),
    ],
)
def test_two_points_in_a_border_lose_correlation(
    weights: Any, start: float, expected: float
) -> None:
    # one covariance for both classes, so only the border acts
    blend = blended_covariance({"one": _jet(), "other": _jet()}, weights)
    pair = jnp.array([[0.0, 0.0, start], [0.0, 0.0, start + 100.0]])
    ratio = blend(pair, pair)[0, 1] / _jet()(pair, pair)[0, 1]
    np.testing.assert_allclose(ratio, expected, rtol=1e-12)


def test_a_class_without_weight_in_a_patch_is_left_out() -> None:
    classes = {"jet": _jet(), "gyre": _gyre()}
    west = _points() - jnp.array([0.0, 0.0, 700.0])
    patch = blended_covariance(classes, _weights, points=west)
    assert len(patch.kernels) == 1
    with pytest.raises(eqx.EquinoxRuntimeError, match="left in"):
        patch(west, _points())
    whole = blended_covariance(classes, _weights)
    np.testing.assert_array_equal(patch(west, west), whole(west, west))
    assert len(blended_covariance(classes, _weights, points=_points()).kernels) == 2


def test_the_blend_has_a_gradient_where_a_class_has_no_weight() -> None:
    point = jnp.array([[0.0, 0.0, -400.0], [0.0, 30.0, -200.0]])

    def value(west: Any) -> Any:
        shares = lambda s: _weights(s + jnp.array([0.0, 0.0, west]))
        blend = blended_covariance({"jet": _jet(), "gyre": _gyre()}, shares)
        return jnp.sum(blend(point, point))

    slope = jax.grad(value)(0.0)
    step = 1e-4
    by_hand = (value(step) - value(-step)) / (2 * step)
    # central differences: truncation and round-off meet near 1e-8
    np.testing.assert_allclose(slope, by_hand, rtol=1e-5)
    assert abs(float(slope)) > 1e-6


def test_weights_that_do_not_add_up_are_refused() -> None:
    points = _points(2)
    classes = {"jet": _jet(), "gyre": _gyre()}
    with pytest.raises(ValueError, match="at least one class"):
        blended_covariance({}, _weights)
    with pytest.raises(ValueError, match="must not be empty"):
        blended_covariance(classes, _weights, points=jnp.zeros((0, 3)))
    with pytest.raises(ValueError, match="2 classes"):
        blended_covariance(classes, lambda s: jnp.ones(3) / 3)(points, points)
    for wrong in ([0.7, 0.7], [1.5, -0.5], [jnp.nan, 1.0]):
        blend = blended_covariance(classes, lambda s, w=wrong: jnp.array(w))
        with pytest.raises(eqx.EquinoxRuntimeError, match="add up to one"):
            blend(points, points)


def test_a_drift_is_the_formula_and_the_advected_kernel() -> None:
    points, north, east = _points(), 2.0, -4.0
    scales = np.array([12.0, 80.0, 60.0])
    kernel = drifting_covariance(
        kl.RBF(lengthscale=jnp.asarray(scales), variance=0.04), (north, east)
    )
    lag = np.asarray(points)[:, None] - np.asarray(points)[None]
    lag[..., 1] -= north * lag[..., 0]
    lag[..., 2] -= east * lag[..., 0]
    expected = 0.04 * np.exp(-0.5 * np.sum((lag / scales) ** 2, axis=-1))
    np.testing.assert_allclose(kernel(points, points), expected, atol=1e-14)
    carried = kl.Advected(kl.RBF(lengthscale=jnp.asarray(scales[1:])), (north, east))
    fading = kl.RBF(lengthscale=scales[0], variance=0.04).select((0,))
    other = carried.select((1, 2, 0)) * fading
    np.testing.assert_allclose(
        kernel(points, points), other(points, points), atol=1e-14
    )


def _packets() -> kl.AbstractKernel:
    box = Domain(
        xmin=(0.0, 0.0),
        xmax=(600.0, 600.0),
        dx=(50.0, 50.0),
        Nx=(13, 13),
        Lx=(600.0, 600.0),
    )
    return wave_packet_covariance(
        box,
        wavelengths=(250.0,),
        lifetime=lambda wavelength, centers: 8.0,
        std=lambda wavelength, centers: 0.05,
        duration=20.0,
        directions=4,
    )


def test_packets_drift_with_their_centres() -> None:
    """At the reference time they are where they were, and 5 days later 20 km west."""
    still, day, moved = _packets(), 10.0, 5.0
    kernel = drifting_covariance(still, (0.0, -4.0), reference=day)
    places = 300.0 + jnp.array([[0.0, 0.0], [30.0, 40.0], [-70.0, 90.0]])

    def at(time: float, east: float) -> Any:
        when = jnp.full((3, 1), time)
        return jnp.concatenate([when, places + jnp.array([0.0, east])], axis=1)

    now, later = at(day, 0.0), at(day + moved, -4.0 * moved)
    np.testing.assert_allclose(kernel(now, now), still(now, now), rtol=1e-12)
    expected = still(now, at(day + moved, 0.0))
    np.testing.assert_allclose(kernel(now, later), expected, rtol=1e-12)
    assert float(jnp.linalg.eigvalsh(kernel(later, later)).min()) > 0.0


def test_a_drift_is_one_number_per_axis() -> None:
    with pytest.raises(ValueError, match="one value per axis"):
        drifting_covariance(kl.RBF(), 3.0)
    kernel = drifting_covariance(kl.RBF(), (-4.0,))
    with pytest.raises(ValueError, match="one value per axis"):
        kernel(jnp.zeros((1, 3)), jnp.ones((1, 3)))
