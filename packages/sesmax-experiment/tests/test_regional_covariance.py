"""Maps of a made-up sea whose west is loud and drifts east, and whose east is quiet.

The covariances are those of `sesmax_param.covariance`, and the maps those of
`optimal_interpolation`. Lengths are in km and times in days.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import kernellib as kl
import numpy as np
import pytest

from sesmax_core.domain import Domain
from sesmax_experiment.mapping import optimal_interpolation
from sesmax_experiment.problem import PointObservations
from sesmax_param import (
    blended_covariance,
    drifting_covariance,
    wave_packet_covariance,
)


#: std (m), lifetime (days) and drift to the east (km/day) of the two halves.
LOUD, QUIET = (0.2, 10.0, 6.0), (0.04, 30.0, -5.0)
SIZE, NOISE, DAY = 60.0, 0.02, 10.0
NORTH, EAST = 500.0, 1000.0


@pytest.fixture(autouse=True)
def _float64() -> Any:
    with jax.enable_x64(True):
        yield


def _weights(width: float) -> Any:
    def weights(point: Any) -> Any:
        share = jnp.clip((point[2] - 0.5 * EAST) / width + 0.5, 0.0, 1.0)
        return jnp.stack(
            [jnp.cos(0.5 * jnp.pi * share) ** 2, jnp.sin(0.5 * jnp.pi * share) ** 2]
        )

    return weights


def _waves(points: np.ndarray, setting: tuple[float, float, float], seed: int) -> Any:
    """A field of 400 waves whose covariance is a Gaussian of the setting."""
    std, lifetime, drift = setting
    draw = np.random.default_rng(seed)
    along = draw.normal(size=(400, 2)) / SIZE
    # frequencies of the drift and of the lifetime
    omega = draw.normal(size=400) / lifetime - drift * along[:, 1]
    phase = (
        points[:, 1:] @ along.T
        + np.outer(points[:, 0], omega)
        + draw.uniform(0.0, 2.0 * np.pi, 400)
    )
    return std * np.sqrt(2.0 / 400) * np.cos(phase).sum(axis=1)


def _sea(points: np.ndarray) -> np.ndarray:
    """The two halves, whose border is sharper than that of the covariance."""
    share = np.asarray(jax.vmap(_weights(200.0))(jnp.asarray(points)))
    fields = [_waves(points, one, seed) for seed, one in enumerate((LOUD, QUIET))]
    return np.sqrt(share[:, 0]) * fields[0] + np.sqrt(share[:, 1]) * fields[1]


def _seen() -> PointObservations:
    draw = np.random.default_rng(5)
    points = draw.uniform([0.0, 0.0, 0.0], [2 * DAY, NORTH, EAST], (500, 3))
    return PointObservations(
        values=jnp.asarray(_sea(points) + NOISE * draw.normal(size=500)),
        std=NOISE,
        coords=jnp.asarray(points[:, 1:]),
        times=jnp.asarray(points[:, 0]),
        valid=jnp.ones(500, dtype=bool),
        observable="ssh",
    )


def _gaussian(setting: tuple[float, float, float]) -> kl.AbstractKernel:
    std, lifetime, drift = setting
    lengths = jnp.array([lifetime, SIZE, SIZE])
    still = kl.RBF(lengthscale=lengths, variance=std**2)
    return drifting_covariance(still, (0.0, drift), reference=DAY)


def _packets(setting: tuple[float, float, float]) -> kl.AbstractKernel:
    """The same as wave packets of two wavelengths, with the variance of the setting."""
    std, lifetime, drift = setting
    margin = 100.0
    box = Domain(
        xmin=(-margin, -margin),
        xmax=(NORTH + margin, EAST + margin),
        dx=(100.0, 100.0),
        Nx=(8, 13),
        Lx=(NORTH + 2 * margin, EAST + 2 * margin),
    )
    packets = wave_packet_covariance(
        box,
        wavelengths=(250.0, 450.0),
        lifetime=lambda wavelength, centers: 1.5 * lifetime,
        std=lambda wavelength, centers: 1.0,
        duration=2 * DAY,
        directions=6,
    )
    middle = jnp.array([[DAY, 0.5 * NORTH, 0.5 * EAST]])
    scaled = (std**2 / packets.diag(middle)[0]) * packets
    return drifting_covariance(scaled, (0.0, drift), reference=DAY)


def _map(kernel: kl.AbstractKernel, places: np.ndarray) -> np.ndarray:
    return optimal_interpolation(_seen(), kernel, places, [DAY], reach=11.0)[0]


@pytest.mark.parametrize("of_class", [_gaussian, _packets])
def test_a_blend_maps_a_loud_and_a_quiet_half_better_than_either(of_class: Any) -> None:
    y, x = np.meshgrid(np.linspace(50, 450, 9), np.linspace(50, 950, 19), indexing="ij")
    places = np.column_stack([y.ravel(), x.ravel()])
    truth = _sea(np.column_stack([np.full(len(places), DAY), places]))
    loud, quiet = of_class(LOUD), of_class(QUIET)
    blend = blended_covariance({"loud": loud, "quiet": quiet}, _weights(400.0))
    west = places[:, 1] < 0.5 * EAST

    def errors(kernel: kl.AbstractKernel) -> tuple[float, float]:
        """The RMS error of each half."""
        square = (_map(kernel, places) - truth) ** 2
        return np.sqrt(square[west].mean()), np.sqrt(square[~west].mean())

    joined, as_loud, as_quiet = errors(blend), errors(loud), errors(quiet)
    # the loud class takes the noise of the quiet half for eddies
    assert joined[1] < 0.8 * as_loud[1]
    assert joined[0] < 0.8 * as_quiet[0]
    assert np.hypot(*joined) < min(np.hypot(*as_loud), np.hypot(*as_quiet))


@pytest.mark.parametrize("of_class", [_gaussian, _packets])
def test_the_map_has_no_step_at_the_border(of_class: Any) -> None:
    """The two sides of a border 1 m apart, against a map for each side."""
    y = np.linspace(50.0, 450.0, 41)
    west, east = (
        np.column_stack([y, np.full(41, 0.5 * EAST + side)]) for side in (-5e-4, 5e-4)
    )
    loud, quiet = of_class(LOUD), of_class(QUIET)
    blend = blended_covariance({"loud": loud, "quiet": quiet}, _weights(400.0))
    joined = np.abs(_map(blend, west) - _map(blend, east)).max()
    apart = np.abs(_map(loud, west) - _map(quiet, east)).max()
    # a slope of 1 m in 60 km would give 2e-5 m
    assert joined < 2e-5
    assert apart > 0.01
