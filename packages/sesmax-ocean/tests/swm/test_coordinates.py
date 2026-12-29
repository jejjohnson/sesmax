"""The Coriolis parameter and the wind sit at the centres of the cells.

Index 0 of an array is the ghost cell, whose centre is half a cell outside the wall,
so the j-th centre is at y = (j − ½) Δy.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest
from reference import float64

from sesmax_ocean.swm import MultilayerShallowWater2D, NonlinearShallowWater2D
from sesmax_testing import LinearShallowWater2D


INTERIOR = (slice(1, -1), slice(1, -1))
LY, NY = 8.0e5, 8


@pytest.mark.parametrize("model", [NonlinearShallowWater2D, MultilayerShallowWater2D])
def test_coriolis_and_wind_at_the_centres(model) -> None:
    with float64():
        built = model.create(
            nx=6,
            ny=NY,
            Lx=6.0e5,
            Ly=LY,
            coriolis_parameter=1.0e-4,
            coriolis_gradient=2.0e-11,
            wind_profile="double",
        )
        centres = (np.arange(NY) + 0.5) * LY / NY
        f = built.f_field[INTERIOR][:, 0]
        np.testing.assert_allclose(f, 1.0e-4 + 2.0e-11 * (centres - LY / 2), rtol=1e-12)
        # so the mean over the basin is f₀, and the double gyre is symmetric
        np.testing.assert_allclose(f.mean(), 1.0e-4, rtol=1e-12)
        wind = built.wind_stress_x[INTERIOR][:, 0]
        np.testing.assert_allclose(wind, -np.cos(2 * np.pi * centres / LY), atol=1e-14)
        np.testing.assert_allclose(wind, wind[::-1], atol=1e-14)


def test_coriolis_of_the_linear_toy() -> None:
    with float64():
        built = LinearShallowWater2D.create(nx=6, ny=NY, Lx=6.0e5, Ly=LY)
        middle = built.y_offset[INTERIOR]
        assert float(jnp.abs(middle.mean())) < 1e-6
