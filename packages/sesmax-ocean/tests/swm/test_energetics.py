"""The pressure, the waves and the energy of the shallow-water models agree.

The layered pressure is held to the matrix of Thiry et al. (2024), eq. 2.3, and
the waves it carries to the deformation radii of the model's own vertical modes
(sesmax#442). The energies are held to the budgets they have to close
(sesmax#442, sesmax#443).
"""

from __future__ import annotations

from typing import Any

import einx
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from gridax import area_sum, kinetic_energy
from gridax.schemes import Centred
from reference import float64

from sesmax_core.vertical import build_coupling_matrix
from sesmax_ocean.swm import (
    MultilayerShallowWater2D,
    MultilayerSW2DState,
    NonlinearShallowWater2D,
    NonlinearSW2DState,
)


INTERIOR = (slice(None), slice(1, -1), slice(1, -1))


def _layers_at_rest(model: MultilayerShallowWater2D) -> MultilayerSW2DState:
    grid = model.grid
    rest = einx.id("layer -> layer y x", model.strat.H, y=grid.Ny, x=grid.Nx)
    still = jnp.zeros_like(rest)
    return MultilayerSW2DState(
        thickness=rest, zonal_velocity=still, meridional_velocity=still
    )


def _smooth(shape: tuple[int, ...], seed: int, waves: int = 3) -> np.ndarray:
    """A sum of a few periodic waves of order one, the same on every grid."""
    rng = np.random.default_rng(seed)
    *layers, ny, nx = shape
    y, x = np.mgrid[0 : ny - 2, 0 : nx - 2]
    y, x = 2 * np.pi * (y + 0.5) / (ny - 2), 2 * np.pi * (x + 0.5) / (nx - 2)
    field = np.zeros((*layers, ny - 2, nx - 2))
    for index in np.ndindex(*layers):
        for _ in range(waves):
            m, n = rng.integers(1, 3, size=2)
            a, b = rng.uniform(0, 2 * np.pi, size=2)
            field[index] += np.cos(m * x + a) * np.cos(n * y + b) / waves
    pad = [(0, 0)] * len(layers) + [(1, 1), (1, 1)]
    return np.pad(field, pad, mode="wrap")


def test_pressure_reads_the_interface_heights() -> None:
    """∂pₖ/∂hⱼ = Σᵢ≤min(k, j) g′ᵢ, so a layer feels the ones below it as well."""
    with float64():
        model = MultilayerShallowWater2D.create(nx=8, ny=8)
        rest = _layers_at_rest(model)

        @eqx.filter_jit
        def acceleration(layer: jax.Array) -> jax.Array:
            """∂ₜuₖ on the face west of a 1 m bump in one layer."""
            bumped = MultilayerSW2DState(
                thickness=rest.thickness.at[layer, 5, 5].add(1.0),
                zonal_velocity=rest.zonal_velocity,
                meridional_velocity=rest.meridional_velocity,
            )
            state = model.apply_boundary_conditions(bumped)
            return model.vector_field(0.0, state).zonal_velocity[:, 5, 4]

        # ∂pₖ/∂hⱼ = −Δx ∂ₜuₖ, one column per bump
        columns = [np.asarray(acceleration(jnp.asarray(j))) for j in range(3)]
        got = -float(model.grid.spacing("x")) * np.stack(columns, axis=1)
        g_prime = np.asarray(model.strat.g_prime)
        # B C: B is lower triangular with g′ⱼ in column j, C upper with ones
        lower, upper = np.tril(np.tile(g_prime, (3, 1))), np.triu(np.ones((3, 3)))
        # (diag(H) A)⁻¹, from the coupling matrix of the vertical modes
        coupling = np.asarray(build_coupling_matrix(model.strat.H, model.strat.g_prime))
        inverse = np.linalg.inv(np.asarray(model.strat.H)[:, None] * coupling)
    # a difference of pressures near 1e1 over the depths of 1e3 m: rounding, 1e-13
    np.testing.assert_allclose(got, lower @ upper, rtol=1e-9)
    np.testing.assert_allclose(got, inverse, rtol=1e-9)


@pytest.mark.parametrize("mode", [0, 1, 2])
def test_each_vertical_mode_travels_at_its_own_speed(mode: int) -> None:
    """A standing wave of mode m oscillates at cₘ k, with cₘ = f₀ Rₘ."""
    with float64():
        # f₀ is far below the frequency of every wave, so it bends none of them
        model = MultilayerShallowWater2D.create(
            nx=16, ny=4, Lx=1e5, Ly=2.5e4, coriolis_parameter=1e-9, coriolis_gradient=0
        )
        rest, grid = _layers_at_rest(model), model.grid
        # the thickness of the mode, H A p, for a pressure p along the mode
        shape = np.asarray(model.strat.H * model.modal.eigenvalues[mode])
        shape = shape * np.asarray(model.modal.Cm2l[:, mode])
        shape = 1e-3 * shape / np.abs(shape).max()
        dx = float(grid.spacing("x"))
        wavenumber = 2 * np.pi / grid.Lx
        wave = np.cos(wavenumber * dx * np.arange(grid.Nx))
        given = shape[:, None, None] * wave * np.ones((grid.Ny, 1))
        state = MultilayerSW2DState(
            thickness=rest.thickness + given,
            zonal_velocity=rest.zonal_velocity,
            meridional_velocity=rest.meridional_velocity,
        )
        speed = 1e-9 * float(model.modal.rossby_radii[mode])
        # the wavenumber of the C-grid differences
        k_eff = 2 * np.sin(wavenumber * dx / 2) / dx
        # an eighth of a period, in steps that the external wave allows
        end = np.pi / 4 / (speed * k_eff)
        dt = end / np.ceil(end / 10.0)
        final = model.integrate(state, t0=0.0, t1=end, dt=dt).ys.thickness[-1]
        left = np.asarray(final - rest.thickness)[INTERIOR]
        given = given[INTERIOR]
        # h′(t) = h′(0) cos(cₘ k t)
        phase = np.arccos(np.vdot(left, given) / np.vdot(given, given))
    # the wave is 1 mm high, so what is not linear in it is 1e-5 of it or less
    np.testing.assert_allclose(phase / (k_eff * end), speed, rtol=1e-4)


def test_potential_energy_balances_the_work_of_the_pressure() -> None:
    """d/dt ∫ Σₖ ½ g′ₖ ηₖ² = ∫ Σₖ hₖ uₖ · ∇pₖ, to rounding with a centred flux."""
    with float64():
        model = MultilayerShallowWater2D.create(
            nx=16, ny=12, Lx=1e6, Ly=8e5, scheme=Centred(2)
        )
        rest = _layers_at_rest(model)
        full = (3, model.grid.Ny, model.grid.Nx)
        thickness = rest.thickness + 5.0 * _smooth(full, seed=0)
        moving = MultilayerSW2DState(
            thickness=thickness,
            zonal_velocity=jnp.asarray(0.1 * _smooth(full, seed=1)),
            meridional_velocity=jnp.asarray(0.1 * _smooth(full, seed=2)),
        )
        moving = model.apply_boundary_conditions(moving)
        # without a flow the energy is the potential one, and ∂ₜu = −∇p
        still = MultilayerSW2DState(
            thickness=moving.thickness,
            zonal_velocity=rest.zonal_velocity,
            meridional_velocity=rest.meridional_velocity,
        )
        tendency = eqx.filter_jit(lambda state: model.vector_field(0.0, state))
        change = tendency(moving).thickness
        _, rate = jax.jvp(
            lambda h: (
                model.diagnose(
                    MultilayerSW2DState(
                        thickness=h,
                        zonal_velocity=still.zonal_velocity,
                        meridional_velocity=still.meridional_velocity,
                    )
                ).total_energy
            ),
            (still.thickness,),
            (change,),
        )
        push = tendency(still)
        flux_x = model.ops.interpolate(moving.thickness, src="T", dst="U")
        flux_y = model.ops.interpolate(moving.thickness, src="T", dst="V")
        # hₖ uₖ · ∇pₖ, on the faces
        along_x = -flux_x * moving.zonal_velocity * push.zonal_velocity
        along_y = -flux_y * moving.meridional_velocity * push.meridional_velocity
        cell = model.grid.spacing("x") * model.grid.spacing("y")
        work = cell * float(jnp.sum((along_x + along_y)[INTERIOR]))
    # an exact identity of the discrete operators: only the rounding of the two sums
    np.testing.assert_allclose(float(rate), work, rtol=1e-8)


def _energy_growth(name: str, cells: int) -> float:
    """dE/dt over the kinetic energy of a smooth unforced flow (1/s)."""
    model_class: Any
    if name == "nonlinear":
        model_class, state_class, layers = (
            NonlinearShallowWater2D,
            NonlinearSW2DState,
            (),
        )
        kwargs: dict[str, Any] = {"mean_depth": 1000.0}
        depth = np.asarray(1000.0)
    else:
        model_class, state_class, layers = (
            MultilayerShallowWater2D,
            MultilayerSW2DState,
            (3,),
        )
        kwargs = {}
        depth = np.array([400.0, 1100.0, 2600.0])[:, None, None]
    model = model_class.create(nx=cells, ny=cells, coriolis_gradient=0.0, **kwargs)
    shape = (*layers, cells + 2, cells + 2)
    state = model.apply_boundary_conditions(
        state_class(
            thickness=jnp.asarray(depth + _smooth(shape, seed=0)),
            zonal_velocity=jnp.asarray(0.1 * _smooth(shape, seed=1)),
            meridional_velocity=jnp.asarray(0.1 * _smooth(shape, seed=2)),
        )
    )

    def energy(state: Any) -> Any:
        filled = model.apply_boundary_conditions(state)
        return model.diagnose(filled).invariants()["total_energy"]

    @jax.jit
    def growth(state: Any) -> Any:
        return jax.jvp(energy, (state,), (model.vector_field(0.0, state),))[1]

    rate = growth(state)
    kinetic = kinetic_energy(
        state.zonal_velocity, state.meridional_velocity, model.grid
    )
    return float(rate / jnp.sum(area_sum(state.thickness * kinetic, model.grid)))


@pytest.mark.parametrize("name", ["nonlinear", "multilayer"])
def test_energy_is_conserved_at_first_order(name: str) -> None:
    """What the upwind flux dissipates halves with the cells, and so does dE/dt."""
    with float64():
        coarse, fine = _energy_growth(name, 32), _energy_growth(name, 64)
    assert coarse < 0.0
    # one half, up to the second-order part of the error at 32 cells
    assert 0.4 < fine / coarse < 0.6, (coarse, fine)
