"""The adjoint and the gradient of the nonlinear upwind shallow-water model (#105).

16 x 16 cells in a periodic box, twelve steps of 600 s from a random state,
in float64, as in the prototype of the testing design. The upwind flux
switches on the sign of the velocity, so the Taylor slope of a direction that
crosses a switch falls below 2: 1.945 at the smallest with seed 0 (measured),
against the gradient check's 1.9.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import sesmax_testing as sxt
from sesmax_ocean.swm import NonlinearShallowWater2D, NonlinearSW2DState


pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def case() -> sxt.Case:
    rng = np.random.default_rng(0)
    with jax.enable_x64(True):
        model = NonlinearShallowWater2D.create(nx=16, ny=16, Lx=1e6, Ly=1e6)
        h, u, v = rng.normal(size=(3, 18, 18))
        state = NonlinearSW2DState(
            thickness=500.0 + jnp.asarray(h),
            zonal_velocity=0.1 * jnp.asarray(u),
            meridional_velocity=0.1 * jnp.asarray(v),
        )
    return sxt.Case(name="nonlinear-upwind", model=model, state=state, dt=600.0)


def test_forward_and_reverse_mode_agree(case: sxt.Case) -> None:
    sxt.adjoint(case).raise_if_failed()


def test_the_gradient_passes_the_taylor_test(case: sxt.Case) -> None:
    sxt.gradient(case).raise_if_failed()
