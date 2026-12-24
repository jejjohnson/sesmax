"""Tests for the wave-packet forcing (sesmax_param._src.wave_packets)."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import paramax
import pytest

from sesmax_core.domain import Domain
from sesmax_core.forcing import ConstantForcing, InterpolatedForcing
from sesmax_param import (
    BasisForcing,
    CosineWindowsInTime,
    SumForcing,
    flux_series,
    packet_centers,
    priors,
    spatial_from_wave_packets,
    wave_packet_covariance,
    wave_packet_forcing,
    wave_packet_statistics,
)


def _box(points: int = 9, length: float = 400.0) -> Domain:
    spacing = length / (points - 1)
    return Domain(
        xmin=(0.0, 0.0),
        xmax=(length, length),
        dx=(spacing, spacing),
        Nx=(points, points),
        Lx=(length, length),
    )


def _hann(r):
    return np.where(np.abs(r) < 1.0, np.cos(0.5 * np.pi * r) ** 2, 0.0)


def _flux(**changes) -> SumForcing:
    settings = {
        "wavelengths": (150.0, 300.0),
        "lifetime": lambda wavelength, centers: wavelength / 100.0,
        "std": lambda wavelength, centers: wavelength / 1000.0,
        "duration": 6.0,
        "directions": 3,
    }
    return wave_packet_forcing(_box(), **{**settings, **changes})


def test_windows_half_a_lifetime_apart_add_up_to_a_constant():
    lifetime = 3.0
    gate = CosineWindowsInTime(jnp.arange(-1.5, 13.5, 1.5), lifetime)
    # cos² windows τ/2 apart sum to 2, and each is divided by τ
    for t in (0.0, 0.7, 4.0, 9.9):
        np.testing.assert_allclose(gate.weights(t).sum(), 2.0 / lifetime, rtol=1e-5)


def test_packets_match_the_formula_along_x_and_y():
    box, wavelength, center = _box(), 150.0, np.array([150.0, 220.0])
    packets = spatial_from_wave_packets(
        box, center[None], wavelength=wavelength, directions=2
    )
    y, x = np.meshgrid(*(np.linspace(0.0, 400.0, 9),) * 2, indexing="ij")
    dy, dx = y - center[0], x - center[1]
    half = 1.75 * wavelength
    taper = np.sqrt(2.0) * _hann(dy / half) * _hann(dx / half)
    k = 2.0 * np.pi / wavelength
    # the first direction is along x, the second along y
    waves = [np.cos(k * dx), np.sin(k * dx), np.cos(k * dy), np.sin(k * dy)]
    expected = np.stack([(taper * wave).ravel() for wave in waves], axis=-1)
    np.testing.assert_allclose(packets.Phi, expected, atol=2e-5)


def test_forcing_is_the_sum_over_wavelengths_windows_and_packets():
    flux = paramax.unwrap(_flux())
    rng = np.random.default_rng(0)
    drawn, expected, t = [], 0.0, 2.3
    for scale, lifetime in zip(flux.forcings, (1.5, 3.0), strict=True):
        w = rng.normal(size=scale.coeffs.shape)
        gate = _hann((t - np.asarray(scale.temporal.centers)) / lifetime) / lifetime
        expected = expected + np.asarray(scale.spatial.Phi) @ (gate @ w)
        drawn.append(jnp.asarray(w))
    flux = _with_coefficients(flux, drawn)
    np.testing.assert_allclose(flux(t), expected.reshape(9, 9), atol=1e-4)


def test_one_lifetime_per_place_with_equal_values_changes_nothing():
    rng = np.random.default_rng(1)
    one = paramax.unwrap(_flux())
    each = paramax.unwrap(
        _flux(lifetime=lambda lam, centers: jnp.full(len(centers), lam / 100.0))
    )
    assert each.forcings[0].temporal.weights(0.0).ndim == 2
    drawn = [jnp.asarray(rng.normal(size=f.coeffs.shape)) for f in one.forcings]
    np.testing.assert_allclose(
        _with_coefficients(each, drawn)(2.3),
        _with_coefficients(one, drawn)(2.3),
        atol=1e-5,
    )


def test_a_packet_with_a_short_life_is_gone_while_its_neighbour_lasts():
    box = _box()
    places = jnp.array([[0.0, 0.0], [400.0, 400.0]])
    flux = paramax.unwrap(
        _flux(
            wavelengths=(100.0,),
            lifetime=lambda lam, centers: jnp.array([1.0, 4.0]),
            std=lambda lam, centers: jnp.array([0.1, 0.2]),
            centers=lambda spacing: places,
        )
    )
    scale = flux.forcings[0]
    np.testing.assert_allclose(scale.spatial.std, np.repeat([0.1, 0.2], 6))
    first = jnp.zeros_like(scale.coeffs).at[0].set(1.0)  # the window at t = −0.5
    field = _with_coefficients(flux, [first])(2.0)
    assert field.shape == tuple(box.Nx)
    assert float(field[0, 0]) == 0.0
    assert float(field[-1, -1]) > 0.1


def test_priors_hold_a_standard_deviation_per_wavelength():
    found = priors(_flux())
    assert list(found) == ["forcings.0.coeffs", "forcings.1.coeffs"]
    np.testing.assert_allclose(found["forcings.0.coeffs"].std, 0.15)
    np.testing.assert_allclose(found["forcings.1.coeffs"].std, 0.3)
    white = found["forcings.1.coeffs"].init_control()
    assert white.shape == found["forcings.1.coeffs"].mean.shape


def test_layout_of_the_2020a_example_has_154926_coefficients():
    """The count in the log of Le Guillou's example (MASSH, config_2020a_4DVARQG).

    1 October to 15 December 2012 on 295 to 305°E and 33 to 43°N, with eight
    wavelengths from 80 km, each 1 + 1.5/3.5 times the last, 110 km to a degree, and
    longitudes spaced by the cosine of the latitude of their row. The last longitude of
    that grid is one 10 km cell past 305°E.
    """
    degree = 110.0

    def lattice(spacing: float) -> np.ndarray:
        rows = np.arange(33.0, 43.0 + spacing / degree, spacing / degree)
        places = []
        for lat in rows:
            step = spacing / degree / np.cos(np.radians(lat))
            places += [(lat, lon) for lon in np.arange(295.0, 305.1 + step, step)]
        return np.array(places)

    # two points a side, because only the count is read
    flux = wave_packet_forcing(
        _box(points=2),
        wavelengths=80.0 * (1.0 + 1.5 / 3.5) ** np.arange(8),
        lifetime=lambda lam, centers: min(20.0, 5.0 * (lam / 300.0) ** 0.5),
        std=lambda lam, centers: 0.03 / 2**0.5 * min(1.0, (lam / 300.0) ** 2),
        duration=75.0,
        centers=lattice,
    )
    assert sum(p.mean.size for p in priors(flux).values()) == 154_926


@pytest.mark.parametrize("spacing", [70.0, 133.0, 400.0])
def test_every_point_lies_between_two_centres(spacing):
    y = np.unique(packet_centers(_box(), spacing)[:, 0])
    assert y[0] == 0.0
    assert 400.0 <= y[-1] < 400.0 + spacing
    np.testing.assert_allclose(np.diff(y), spacing)


def test_rejects_what_has_no_meaning():
    with pytest.raises(ValueError, match="spacing"):
        packet_centers(_box(), 0.0)
    with pytest.raises(ValueError, match="wavelength"):
        spatial_from_wave_packets(_box(), np.zeros((1, 2)), wavelength=-1.0)
    with pytest.raises(ValueError, match="lifetime"):
        _flux(lifetime=lambda lam, centers: 0.0)
    each = _flux(lifetime=lambda lam, centers: jnp.full(len(centers), 1.0))
    scale = paramax.unwrap(each).forcings[0]
    with pytest.raises(ValueError, match="the same"):
        eqx.tree_at(lambda f: f.coeffs, scale, scale.coeffs[:1])(0.0)
    with pytest.raises(ValueError, match="at least one"):
        SumForcing(())


def _with_coefficients(flux: SumForcing, values: list) -> SumForcing:
    return eqx.tree_at(lambda f: [scale.coeffs for scale in f.forcings], flux, values)


def _by_atom(scale: BasisForcing, times: np.ndarray) -> np.ndarray:
    """σ w φ of every window and packet, on the grid at each time, one column each."""
    gate = scale.temporal
    # the gate without its 1/τ, one per packet
    weights = np.stack([np.asarray(gate.weights(t) * gate.lifetimes) for t in times])
    weights = np.broadcast_to(
        weights.reshape(*weights.shape[:2], -1),
        (*weights.shape[:2], scale.spatial.std.size),
    )
    scaled = np.asarray(scale.spatial.Phi * scale.spatial.std)
    columns = np.einsum("tkm,xm->txkm", weights, scaled)
    return columns.reshape(len(times) * len(scaled), -1)


@pytest.mark.parametrize("per_centre", [False, True])
def test_the_covariance_is_that_of_the_packets(per_centre: bool):
    """K = G Gᵀ, with G the packets at the points, one column per amplitude."""

    def lifetime(wavelength, centers):
        shared = wavelength / 100.0
        return shared * (1.0 + centers[:, 0] / 900.0) if per_centre else shared

    def std(wavelength, centers):
        shared = wavelength / 1000.0
        return shared * (1.0 + centers[:, 1] / 500.0) if per_centre else shared

    settings = {
        "wavelengths": (150.0, 300.0),
        "lifetime": lifetime,
        "std": std,
        "duration": 6.0,
        "directions": 3,
    }
    box, times = _box(5), np.array([0.5, 4.0])
    packets = np.concatenate(
        [
            _by_atom(scale, times)
            for scale in wave_packet_forcing(box, **settings).forcings
        ],
        axis=1,
    )
    places = np.asarray(box.coords)
    points = np.concatenate([np.insert(places, 0, time, axis=1) for time in times])
    covariance = wave_packet_covariance(box, **settings)
    found = covariance(jnp.asarray(points), jnp.asarray(points[:30]))
    expected = packets @ packets[:30].T
    np.testing.assert_allclose(found, expected, atol=1e-5 * np.abs(expected).max())


def test_a_covariance_needs_positive_scales():
    settings = {"std": lambda *_: 1.0, "duration": 6.0}
    with pytest.raises(ValueError, match="wavelength must be positive"):
        wave_packet_covariance(
            _box(), wavelengths=(0.0,), lifetime=lambda *_: 1.0, **settings
        )
    with pytest.raises(ValueError, match="must not be empty"):
        wave_packet_covariance(
            _box(), wavelengths=(), lifetime=lambda *_: 1.0, **settings
        )
    with pytest.raises(ValueError, match="lifetime at the wavelength"):
        wave_packet_covariance(
            _box(), wavelengths=(150.0,), lifetime=lambda *_: 0.0, **settings
        )


def _covariance_of(std, lifetime, shortest=None, start=0.0, duration=6.0):
    return wave_packet_covariance(
        _box(),
        wavelengths=(150.0,),
        lifetime=lambda *_: lifetime,
        std=lambda *_: std,
        start=start,
        duration=duration,
        directions=3,
        shortest=shortest,
    )


def test_sizes_and_lifetimes_of_a_covariance_have_gradients():
    points = jnp.array([[1.0, 100.0, 150.0], [2.5, 120.0, 130.0], [4.0, 90.0, 200.0]])

    @jax.jit
    def total(scales):
        std, lifetime = scales
        covariance = _covariance_of(std, lifetime, shortest=lambda wavelength: 2.0)
        return jnp.sum(covariance(points, points))

    at = jnp.array([0.7, 3.0])
    found = jax.grad(total)(at)
    step = 1e-2
    expected = [
        (total(at + step * each) - total(at - step * each)) / (2.0 * step)
        for each in jnp.eye(2)
    ]
    np.testing.assert_allclose(found, jnp.stack(expected), rtol=1e-2)
    assert abs(float(found[1])) > 0.0
    # a plain lifetime needs no `shortest`
    size = jax.jit(lambda std: jnp.sum(_covariance_of(std, 3.0)(points, points)))
    np.testing.assert_allclose(
        size(0.7), jnp.sum(_covariance_of(0.7, 3.0)(points, points)), rtol=1e-5
    )


def test_shortest_sets_the_windows_and_bounds_the_lifetimes():
    points = jnp.array([[1.0, 100.0, 150.0], [2.5, 120.0, 130.0]])
    given = _covariance_of(1.0, 2.0, shortest=lambda wavelength: 2.0)
    np.testing.assert_array_equal(
        given(points, points), _covariance_of(1.0, 2.0)(points, points)
    )
    with pytest.raises(eqx.EquinoxRuntimeError, match="below `shortest`"):
        _covariance_of(1.0, 1.5, shortest=lambda wavelength: 2.0)
    with pytest.raises(ValueError, match="must be positive"):
        _covariance_of(1.0, 1.5, shortest=lambda wavelength: 0.0)


def test_windows_that_start_a_lifetime_early_give_an_even_variance():
    """Σ_k cos⁴ over windows a half of ``shortest`` apart is 3 τ / (2 ``shortest``)."""
    points = jnp.array([[time, 100.0, 150.0] for time in (0.0, 3.1, 6.0)])

    def variances(lifetime):
        covariance = _covariance_of(
            1.0, lifetime, lambda wavelength: 2.0, -lifetime, 6.0 + 2.0 * lifetime
        )
        return jnp.diagonal(covariance(points, points))

    np.testing.assert_allclose(variances(8.0), 4.0 * variances(2.0)[1], rtol=1e-5)


def test_the_statistics_of_drawn_maps_are_those_they_were_drawn_from():
    box, wavelengths = _box(25, 1200.0), (150.0, 300.0)
    std, lifetimes = np.array([0.01, 0.08]), np.array([3.0, 6.0])
    flux = wave_packet_forcing(
        box,
        wavelengths=wavelengths,
        lifetime=lambda wavelength, centers: np.interp(
            wavelength, wavelengths, lifetimes
        ),
        # the gates are divided by τ
        std=lambda wavelength, centers: np.interp(
            wavelength, wavelengths, std * lifetimes
        ),
        duration=300.0,
        directions=3,
    )
    rng = np.random.default_rng(0)
    drawn = eqx.tree_at(
        lambda f: [scale.coeffs for scale in f.forcings],
        flux,
        [
            jnp.asarray(rng.normal(size=scale.coeffs.stored.shape)) * scale.spatial.std
            for scale in flux.forcings
        ],
        is_leaf=lambda leaf: isinstance(leaf, paramax.AbstractUnwrappable),
    )
    maps = np.stack([drawn(day, None) for day in np.arange(300.0)])
    found = wave_packet_statistics(
        box, maps, 1.0, wavelengths=wavelengths, directions=3
    )
    # the sampling error of 300 days, over a few seeds
    np.testing.assert_allclose(found.std, std, rtol=0.2)
    np.testing.assert_allclose(found.lifetimes, lifetimes, rtol=0.2)


def test_statistics_refuse_a_series_that_is_too_short():
    box = _box()
    still = np.broadcast_to(np.cos(box.coords[:, 0] / 50.0).reshape(9, 9), (6, 9, 9))
    with pytest.raises(ValueError, match="longer series"):
        wave_packet_statistics(box, still, 1.0, wavelengths=(300.0,))
    with pytest.raises(ValueError, match="shape"):
        wave_packet_statistics(box, still[0], 1.0, wavelengths=(300.0,))
    with pytest.raises(ValueError, match="zero"):
        wave_packet_statistics(box, 0.0 * still, 1.0, wavelengths=(300.0,))


@pytest.mark.parametrize("per_center", [False, True])
def test_a_series_of_the_flux_is_the_flux_at_each_time(per_center):
    """One lifetime for a wavelength, or one per centre, to rounding."""

    def lifetime(wavelength, centers):
        each = jnp.linspace(1.0, 1.5, len(centers)) if per_center else 1.0
        return each * wavelength / 100.0

    with jax.enable_x64(True):
        flux = _flux(lifetime=lifetime)
        rng = np.random.default_rng(0)
        drawn = [
            jnp.asarray(rng.normal(size=scale.coeffs.stored.shape))
            for scale in flux.forcings
        ]
        times = jnp.array([0.0, 0.7, 2.0, 5.5])
        weight = jnp.asarray(rng.normal(size=(4, 9, 9)))

        def placed(coeffs):
            return eqx.tree_at(
                lambda s: [scale.coeffs.stored for scale in s.forcings], flux, coeffs
            )

        def one_by_one(coeffs):
            forcing = paramax.unwrap(placed(coeffs))
            return jnp.stack([forcing(t) for t in times])

        together = flux_series(placed(drawn), times)
        np.testing.assert_allclose(together, one_by_one(drawn), rtol=1e-11, atol=1e-13)
        slopes = [
            jax.grad(lambda coeffs, fields=fields: jnp.sum(weight * fields(coeffs)))(
                drawn
            )
            for fields in (lambda c: flux_series(placed(c), times), one_by_one)
        ]
        for one, other in zip(*slopes, strict=True):
            np.testing.assert_allclose(one, other, rtol=1e-11, atol=1e-13)


def test_a_series_of_any_other_forcing_calls_it_at_each_time():
    ramp = InterpolatedForcing.from_data(
        jnp.array([0.0, 2.0]), jnp.array([[0.0], [4.0]])
    )
    both = SumForcing((ramp, ConstantForcing(jnp.ones(1))))
    np.testing.assert_allclose(flux_series(both, [0.0, 0.5]), [[1.0], [2.0]])
