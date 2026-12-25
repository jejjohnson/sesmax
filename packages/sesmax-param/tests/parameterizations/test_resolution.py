"""The resolution functions of the eddy closures (sesmax#445)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from sesmax_param.parameterizations import (
    SmoothResolution,
    StepResolution,
    deformation_wavenumber,
)


def test_half_at_pi_and_the_two_limits():
    # eq. (5) of Jansen et al. (2019), R = 1 / (1 + π / Δk)
    coarseness = jnp.array([1e-9, 1.0, np.pi, 10.0, 1e9])
    factor = SmoothResolution()(1.0, coarseness)
    np.testing.assert_allclose(factor, 1.0 / (1.0 + np.pi / coarseness), rtol=1e-14)
    np.testing.assert_allclose(factor[jnp.array([0, 2, 4])], [0, 0.5, 1], atol=1e-8)


def test_the_step_is_the_smooth_form_far_from_the_threshold():
    far = jnp.array([np.pi / 20, 20 * np.pi])
    step = StepResolution()(1.0, far)
    assert step.tolist() == [0.0, 1.0]
    assert float(jnp.abs(step - SmoothResolution()(1.0, far)).max()) < 0.05


def test_the_wavenumber_is_the_inverse_radius_on_an_f_plane():
    k_d = deformation_wavenumber(2.0, jnp.array([1e-4, -1e-4]))
    np.testing.assert_allclose(k_d, 0.5e-4, rtol=1e-14)


def test_it_fades_towards_the_equator():
    """On one grid of 100 km the radius grows from 30 km to 240 km, and R falls."""
    y = jnp.linspace(0.0, 5e6, 60)
    beta = 2.3e-11
    k_d = deformation_wavenumber(3.0, beta * y, beta=beta)
    factor = SmoothResolution()(100e3, k_d)
    assert (jnp.diff(factor) > 0).all()
    step = StepResolution()(100e3, k_d)
    assert step[0] == 0.0
    assert step[-1] == 1.0


@pytest.mark.parametrize("beta", [0.0, 2e-11])
def test_finite_with_finite_gradients_at_the_equator(beta):
    def total(scale, speed, f):
        k_d = deformation_wavenumber(speed, f, beta=beta)
        return SmoothResolution(scale)(1e5, k_d).sum()

    args = (jnp.asarray(np.pi), jnp.asarray(3.0), jnp.array([0.0, 1e-4]))
    assert np.isfinite(total(*args))
    for slope in jax.grad(total, (0, 1, 2))(*args):
        assert np.isfinite(slope).all()
    # the scale is trainable: a larger one leaves less of the closure
    assert jax.grad(total)(*args) < 0
