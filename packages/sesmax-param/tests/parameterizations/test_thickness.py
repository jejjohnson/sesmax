"""Thickness diffusion of a layered model, and the energy it releases (sesmax#446)."""

from __future__ import annotations

import equinox as eqx
import gridax
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jaxtyping import Array

from sesmax_param.parameterizations import SmoothResolution, ThicknessDiffusion


GRAVITY = jnp.array([9.81, 0.03, 0.02])
DEPTHS = np.array([400.0, 1100.0, 2500.0])
GRID = gridax.CartesianCGrid2D.from_interior(12, 10, 1.2e6, 1.5e6)


class Layers(eqx.Module):
    thickness: Array


def _mask() -> gridax.Mask2D:
    wet = np.zeros(GRID.shape, dtype=bool)
    wet[1:-1, 1:-1] = np.random.default_rng(0).random((10, 12)) > 0.2
    return gridax.Mask2D.from_grid(GRID, wet)


def _state(seed: int = 1) -> Layers:
    noise = np.random.default_rng(seed).uniform(-0.5, 0.5, (3, *GRID.shape))
    return Layers(jnp.asarray(DEPTHS[:, None, None] * (1.0 + noise)))


#: A box of each kind: its walls, its coasts and its seabed.
BOXES = {
    "closed": {},
    "periodic": {"wall": "periodic"},
    "coasts": {"mask": _mask()},
    "seabed": {"seabed": 300.0 * np.random.default_rng(2).random(GRID.shape)},
}


def _closure(kappa=800.0, **kwargs) -> ThicknessDiffusion:
    return ThicknessDiffusion(
        kappa, reduced_gravity=GRAVITY, grid=kwargs.pop("grid", GRID), **kwargs
    )


def _power(state: Layers, tendency: Array, box: dict) -> float:
    """∑ g′_k η_k ∂ₜη_k ΔxΔy, the rate of change of the potential energy."""
    h = state.thickness
    heights = jnp.cumsum(h[::-1], axis=0)[::-1] + box.get("seabed", 0.0)
    rates = jnp.cumsum(tendency[::-1], axis=0)[::-1]
    power = jnp.tensordot(GRAVITY, heights * rates, axes=1)
    return float(gridax.area_sum(power, GRID))


@pytest.mark.parametrize("dt", [None, 6e6], ids=["free", "limited"])
@pytest.mark.parametrize("name", BOXES)
def test_the_energy_falls_by_what_is_released_and_no_column_changes(name, dt):
    box, state = BOXES[name], _state()
    closure = _closure(**box, dt=dt)
    tendency = closure(0.0, state).thickness
    inner = gridax.interior(tendency, GRID)
    scale = float(jnp.abs(inner).max())
    assert scale > 0
    assert float(jnp.abs(inner.sum(axis=0)).max()) < 1e-12 * scale

    released = closure.energy_release(state)
    assert float(released.min()) >= 0.0
    # ∑ H ė ΔxΔy, with H the depth of the column
    column = state.thickness.sum(axis=0)
    total = float(gridax.area_sum(released * column, GRID))
    np.testing.assert_allclose(_power(state, tendency, box), -total, rtol=1e-11)


def test_flat_interfaces_do_nothing_over_a_seabed():
    seabed = BOXES["seabed"]["seabed"]
    h = jnp.asarray(DEPTHS[:, None, None] * np.ones((3, *GRID.shape)))
    flat = Layers(h.at[-1].add(-seabed))
    tendency = _closure(seabed=seabed)(0.0, flat).thickness
    assert float(jnp.abs(tendency).max()) < 1e-18


def test_a_tilt_has_a_uniform_flux():
    x = np.broadcast_to(GRID.coords("x"), GRID.shape)
    h = jnp.asarray(DEPTHS[:, None, None] + 1e-4 * np.stack([0 * x, -x, x]))
    flux_x, flux_y = _closure(kappa=500.0).interface_flux(Layers(h))
    # the interface over the bottom layer rises to the east; the others are flat
    np.testing.assert_allclose(flux_x[2, 1:-1, 1:-2], -0.05, rtol=1e-9)
    np.testing.assert_allclose(flux_x[:2], 0.0, atol=1e-12)
    np.testing.assert_allclose(flux_y, 0.0, atol=1e-12)


def test_a_bump_decays_at_the_analytic_rate():
    grid = gridax.CartesianCGrid2D.from_interior(64, 4, 2 * np.pi, 1.0)
    bump = np.sin(np.broadcast_to(grid.coords("x"), grid.shape))
    state = Layers(jnp.asarray(np.stack([5.0 - bump, 5.0 + bump])))
    closure = ThicknessDiffusion(
        0.3, reduced_gravity=jnp.array([9.81, 0.02]), grid=grid, wall="periodic"
    )
    tendency = closure(0.0, state).thickness
    # ∂ₜη = -κ k² η with k = 1, to the second order of the grid: (Δx)²/12
    inner = gridax.interior(tendency[1], grid)
    np.testing.assert_allclose(
        inner,
        -0.3 * gridax.interior(bump, grid),
        atol=0.3 * 1.1 * (np.pi / 32) ** 2 / 12,
    )


@pytest.mark.parametrize(("fraction", "grows"), [(0.99, False), (1.02, True)])
def test_the_stable_step(fraction, grows):
    """Δt = Δ² / (4 κ) for a checkerboard, however many interfaces share a layer."""
    grid = gridax.CartesianCGrid2D.from_interior(8, 8, 8.0, 8.0)
    j, i = np.indices(grid.shape)
    board = (-1.0) ** (i + j)
    h = jnp.asarray(10.0 + 1e-3 * np.stack([-board, 2 * board, -board]))
    closure = _closure(kappa=1.0, grid=grid, wall="periodic")

    def step(h, _):
        return h + 0.25 * fraction * closure(0.0, Layers(h)).thickness, None

    after, _ = jax.lax.scan(step, h, length=60)
    size = float(jnp.abs(gridax.interior(after, grid) - 10.0).max())
    assert (size > 2e-3) == grows


@pytest.mark.parametrize("name", BOXES)
def test_no_layer_goes_negative_within_its_step(name):
    """Layers of zero and a kilometre side by side, far beyond the stable step."""
    box, dt = BOXES[name], 3e7
    h = 1000.0 * np.random.default_rng(3).integers(0, 2, (3, *GRID.shape))
    state = Layers(jnp.asarray(h))

    def lowest(closure):
        after = h + dt * closure(0.0, state).thickness
        return float(gridax.interior(after, GRID).min())

    assert lowest(_closure(**box)) < -100.0
    assert lowest(_closure(**box, dt=dt)) > -1e-9


def test_the_resolution_scales_the_diffusivity():
    k_d = jnp.linspace(1e-6, 1e-4, GRID.shape[1]) * jnp.ones(GRID.shape)
    resolution = SmoothResolution()
    faded = _closure(resolution=resolution, wavenumber=k_d)
    spacing = np.sqrt(GRID.spacing("x") * GRID.spacing("y"))
    by_hand = _closure(kappa=800.0 * resolution(spacing, k_d))
    state = _state()
    np.testing.assert_allclose(
        faded(0.0, state).thickness, by_hand(0.0, state).thickness, rtol=1e-12
    )
    with pytest.raises(ValueError, match="resolution and wavenumber together"):
        _closure(resolution=resolution)


def test_land_may_hold_anything():
    mask, state = BOXES["coasts"]["mask"], _state()
    wild = Layers(jnp.where(mask.wet(), state.thickness, jnp.nan))
    closure = _closure(mask=mask, dt=6e6)
    np.testing.assert_array_equal(
        closure(0.0, wild).thickness, closure(0.0, state).thickness
    )
    assert np.isfinite(closure.energy_release(wild)).all()


def test_gradient_of_the_diffusivity():
    """The Taylor test: the remainder falls as the square of the step."""
    state = _state()

    def loss(kappa):
        closure = _closure(kappa=kappa)
        after = state.thickness + 1e5 * closure(0.0, state).thickness
        return (after**2).sum() + 1e9 * closure.energy_release(state).sum()

    kappa, slope = 800.0, jax.grad(loss)(800.0)
    remainders = [
        abs(loss(kappa + e) - loss(kappa) - e * slope) for e in (400.0, 200.0)
    ]
    np.testing.assert_allclose(remainders[0] / remainders[1], 4.0, rtol=1e-3)


def test_a_mismatched_stratification_raises():
    with pytest.raises(ValueError, match="one per layer"):
        _closure()(0.0, Layers(jnp.ones((2, *GRID.shape))))
