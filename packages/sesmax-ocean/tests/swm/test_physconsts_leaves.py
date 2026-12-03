"""The physical constants of the monolithic models are leaves that ``jax.grad`` reaches.

Gravity and ``f0`` of the nonlinear shallow-water model, and ``beta`` of the
barotropic QG model, each move a scalar of the tendency; the gradient that
``jax.grad`` returns must agree with a central finite difference in float64, and
a jitted tendency must not retrace when only a constant's value changes.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest

from sesmax_ocean.qg import BarotropicQG, BarotropicQGState
from sesmax_ocean.swm import NonlinearShallowWater2D, NonlinearSW2DState


def _swm_and_state() -> tuple[NonlinearShallowWater2D, NonlinearSW2DState]:
    model = NonlinearShallowWater2D.create(
        nx=8,
        ny=8,
        Lx=8.0e5,
        Ly=8.0e5,
        coriolis_parameter=1.0e-4,
        coriolis_gradient=1.0e-11,
        bc="wall",
    )
    shape = (model.grid.Ny, model.grid.Nx)
    kh, ku, kv = jax.random.split(jax.random.key(0), 3)
    state = model.apply_boundary_conditions(
        NonlinearSW2DState(
            thickness=100.0 + jax.random.normal(kh, shape),
            zonal_velocity=0.1 * jax.random.normal(ku, shape),
            meridional_velocity=0.1 * jax.random.normal(kv, shape),
        )
    )
    return model, state


def _check_gradient(loss, model, where, scale: float) -> None:
    """``jax.grad`` of ``loss`` at the leaf ``where`` against a central difference."""
    value = where(model)

    def at(x):
        return loss(eqx.tree_at(where, model, x))

    grad = jax.grad(at)(value)
    step = 1.0e-6 * scale
    fd = (at(value + step) - at(value - step)) / (2.0 * step)
    assert float(grad) != 0.0
    # A central difference has an O(step**2) truncation error, and the
    # cancellation error is about eps * |loss| / step; both are far below 1e-6.
    assert float(grad) == pytest.approx(float(fd), rel=1.0e-6)


@pytest.mark.slow
@pytest.mark.parametrize("name", ["gravity", "coriolis_parameter"])
def test_swm_gradient_matches_finite_difference(name: str) -> None:
    with jax.enable_x64(True):
        model, state = _swm_and_state()

        def loss(m: NonlinearShallowWater2D) -> jax.Array:
            tendency = m.vector_field(0.0, state)
            return jnp.sum(tendency.zonal_velocity**2 + tendency.meridional_velocity**2)

        scale = float(getattr(model.consts, name))
        _check_gradient(loss, model, lambda m: getattr(m.consts, name), scale)


def test_qg_beta_gradient_matches_finite_difference() -> None:
    with jax.enable_x64(True):
        model = BarotropicQG.create(nx=8, ny=8, Lx=8.0e5, Ly=8.0e5)
        q = 1.0e-5 * jax.random.normal(
            jax.random.key(1), (model.grid.Ny, model.grid.Nx)
        )
        state = model.apply_boundary_conditions(
            BarotropicQGState(potential_vorticity=q)
        )

        def loss(m: BarotropicQG) -> jax.Array:
            return jnp.sum(m.vector_field(0.0, state).potential_vorticity ** 2)

        scale = float(model.consts.coriolis_gradient)
        _check_gradient(loss, model, lambda m: m.consts.coriolis_gradient, scale)


def test_a_new_constant_value_does_not_retrace() -> None:
    model, state = _swm_and_state()
    traces = []

    @eqx.filter_jit
    def tendency(m: NonlinearShallowWater2D) -> NonlinearSW2DState:
        traces.append(None)
        return m.vector_field(0.0, state)

    tendency(model)
    tendency(eqx.tree_at(lambda m: m.consts.gravity, model, jnp.asarray(3.0)))
    assert len(traces) == 1


@pytest.mark.parametrize("cls", ["SphericalQG", "SphericalSWM"])
def test_the_sphere_radius_is_static(cls: str) -> None:
    # The grid's metric terms are built from the radius and no step reads it
    # from the constants, so it is not a leaf: as one, its gradient would be
    # silently zero.
    import sesmax_ocean.spherical as spherical

    model = getattr(spherical, cls).create(nx=8, ny=6)
    leaves = jax.tree_util.tree_leaves(model.consts)
    assert isinstance(model.consts.planet_radius, float)
    assert all(leaf is not model.consts.planet_radius for leaf in leaves)
    assert len(leaves) == len(type(model.consts).__dataclass_fields__) - 1
