"""The layered QG model keeps the volume of each layer."""

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from gridax import Mask2D

from sesmax_ocean.errors import ConfigurationError
from sesmax_ocean.qg import BaroclinicQG, BaroclinicQGState, spectral_energy_budget


N = 12
SIDE = 5.0e4  # the side of a cell (m)
SIZE = {"nx": N, "ny": N, "Lx": N * SIDE, "Ly": N * SIDE}


@pytest.fixture(autouse=True)
def _float64() -> Any:
    with jax.enable_x64(True):
        yield


def _mask() -> Mask2D:
    """A box with land in a corner and an island."""
    wet = np.ones((N, N), dtype=bool)
    wet[:4, :3] = wet[6:9, 7:10] = False
    return Mask2D.from_mask(jnp.pad(jnp.asarray(wet), 1))


def _random(model: BaroclinicQG) -> BaroclinicQGState:
    q = 1e-5 * jax.random.normal(jax.random.key(0), (3, *model.grid.shape))
    return model.apply_boundary_conditions(BaroclinicQGState(potential_vorticity=q))


def _areas(model: BaroclinicQG) -> np.ndarray:
    """Water cells around each node over four, from the cells one by one."""
    cells = np.ones((N, N)) if model.mask is None else np.asarray(model.mask.wet())
    cells = cells if model.mask is None else cells[1:-1, 1:-1]
    areas = np.zeros((N + 1, N + 1))
    for row, column in np.argwhere(cells):
        areas[row : row + 2, column : column + 2] += 0.25
    return areas


def _stretching(model: BaroclinicQG) -> np.ndarray:
    """f₀² A, written out for three layers."""
    (h1, h2, h3), (g1, g2, g3) = np.asarray(model.strat.H), model.strat.g_prime
    a = [
        [(1 / g1 + 1 / g2) / h1, -1 / (g2 * h1), 0.0],
        [-1 / (g2 * h2), (1 / g2 + 1 / g3) / h2, -1 / (g3 * h2)],
        [0.0, -1 / (g3 * h3), 1 / (g3 * h3)],
    ]
    return float(model.consts.coriolis_parameter) ** 2 * np.asarray(a, dtype=float)


BASINS = pytest.mark.parametrize("coasts", [False, True], ids=["box", "coasts"])


@BASINS
def test_the_inversion_keeps_the_volumes(coasts: bool) -> None:
    """∫ ψₖ dA = 0, ψₖ is one number on the coasts, and q is still the PV of ψ."""
    model = BaroclinicQG.create(**SIZE, mask=_mask() if coasts else None)
    q = np.asarray(_random(model).potential_vorticity)
    psi = np.asarray(model._invert_pv(jnp.asarray(q)))
    areas = _areas(model)
    nodes = psi[:, :-1, :-1]
    assert np.abs((nodes * areas).sum((1, 2))).max() < 1e-12 * np.abs(nodes).sum()
    walls = nodes[:, areas < 1.0]
    np.testing.assert_allclose(walls, np.broadcast_to(walls[:, :1], walls.shape))
    assert np.abs(walls).min() > 0.0
    laplacian = np.zeros_like(psi)
    laplacian[:, 1:-1, 1:-1] = (
        psi[:, 2:, 1:-1] + psi[:, :-2, 1:-1] + psi[:, 1:-1, 2:] + psi[:, 1:-1, :-2]
    ) / SIDE**2 - 4 * psi[:, 1:-1, 1:-1] / SIDE**2
    stretching = np.einsum("lm,myx->lyx", _stretching(model), psi)
    free = np.pad(areas == 1.0, (0, 1))
    np.testing.assert_allclose((laplacian - stretching)[:, free], q[:, free], rtol=1e-8)
    # on the walls ζ = 0, which is what the tendency reads
    held = np.pad(areas < 1.0, (0, 1))
    held[-1], held[:, -1] = False, False
    walls = np.asarray(model._with_walls(jnp.asarray(q), jnp.asarray(psi)))[:, held]
    np.testing.assert_allclose(walls, -stretching[:, held], rtol=1e-8)


@BASINS
def test_the_dynamics_do_no_work(coasts: bool) -> None:
    """The Jacobian keeps ½ Σ H (|∇ψ|² + ψ f₀² A ψ), with β, where ψ is not 0 on a wall.

    The rate of that energy, by a central difference along the tendency, against the
    size of the rate of its kinetic part.
    """
    model = BaroclinicQG.create(**SIZE, mask=_mask() if coasts else None, scheme=None)
    state = _random(model)
    rate = model.dynamics(0.0, state).potential_vorticity
    depths = np.asarray(model.strat.H)
    areas = _areas(model)

    def energies(q: Any) -> tuple[float, float]:
        psi = np.asarray(model._invert_pv(q))[:, :-1, :-1]
        slopes = (np.diff(psi, axis=1) ** 2).sum((1, 2)) + (
            np.diff(psi, axis=2) ** 2
        ).sum((1, 2))
        stretched = np.einsum("lm,myx->lyx", _stretching(model), psi)
        kinetic = 0.5 * float(depths @ slopes) / SIDE**2
        return kinetic, 0.5 * float(depths @ (psi * stretched * areas).sum((1, 2)))

    step = 10.0
    q = state.potential_vorticity
    after, before = energies(q + step * rate), energies(q - step * rate)
    change = np.subtract(after, before)
    assert abs(change.sum()) < 1e-6 * abs(change[0])


def test_a_wind_of_one_sign_does_not_fill_the_top_layer() -> None:
    """Without the constraint the interface under the top layer moves as a whole."""
    drift = {}
    for keep_volume in (True, False):
        model = BaroclinicQG.create(
            nx=16,
            ny=16,
            wind_amplitude=1.3e-10,
            wind_profile="single",
            lateral_viscosity=500.0,
            scheme=None,
            keep_volume=keep_volume,
        )
        state = BaroclinicQGState(potential_vorticity=jnp.zeros((3, *model.grid.shape)))
        rate = eqx.filter_jit(model.vector_field)
        # 30 days of Euler steps, which compile faster than the stepper
        for _ in range(360):
            state = jax.tree.map(lambda q, dq: q + 7200.0 * dq, state, rate(0.0, state))
        psi = np.asarray(model._invert_pv(state.potential_vorticity))
        height = 9.375e-5 * (psi[0] - psi[1]) / 0.025
        drift[keep_volume] = abs(
            (height * model.waters.area).sum() / model.waters.area.sum()
        )
    assert drift[True] < 1e-9
    assert drift[False] > 0.1


def test_the_energy_budget_closes_with_the_walls() -> None:
    """The energy over the rings is kinetic plus potential, from ψ and its slopes."""
    model = BaroclinicQG.create(**SIZE, wind_amplitude=1e-9, bottom_drag=1e-7)
    state = _random(model)
    budget = spectral_energy_budget(model, state)
    psi = np.asarray(model._invert_pv(state.potential_vorticity))[:, :-1, :-1]
    depths = np.asarray(model.strat.H)
    slopes = sum((np.diff(psi, axis=axis) ** 2).sum((1, 2)) for axis in (1, 2))
    stretched = np.einsum("lm,myx->lyx", _stretching(model), psi)
    potential = (psi * stretched * _areas(model)).sum((1, 2)) * SIDE**2
    energy = 0.5 * float(depths @ (slopes + potential)) / depths.sum()
    assert float(budget.energy.sum()) == pytest.approx(energy, rel=1e-9)
    largest = max(float(jnp.abs(term).max()) for term in budget.terms.values())
    assert float(jnp.abs(budget.residual).max()) < 1e-10 * largest


def test_another_coriolis_parameter_solves_the_walls_again() -> None:
    """A model changed after ``create`` inverts as one created with the new f₀."""
    model = BaroclinicQG.create(**SIZE)
    q = _random(model).potential_vorticity

    def psi(f0: Any) -> Any:
        changed = eqx.tree_at(lambda m: m.consts.coriolis_parameter, model, f0)
        return changed._invert_pv(q)

    f0, step = 1.0e-4, 1e-9
    created = BaroclinicQG.create(**SIZE, coriolis_parameter=f0)._invert_pv(q)
    np.testing.assert_allclose(psi(jnp.asarray(f0)), created, rtol=1e-9)
    for at in (9.375e-5, f0):  # the f₀ of the model, and another
        slope = jax.jvp(psi, (jnp.asarray(at),), (jnp.asarray(1.0),))[1]
        expected = (psi(jnp.asarray(at + step)) - psi(jnp.asarray(at - step))) / (
            2 * step
        )
        gap = float(jnp.abs(slope - expected).max())
        assert gap < 1e-5 * float(jnp.abs(expected).max())


def test_two_waters_that_land_cuts_apart_do_not_feel_each_other() -> None:
    """Each is as if alone: PV in the west moves nothing in the east."""
    wet = np.ones((N, N), dtype=bool)
    wet[:, 5:7] = False
    mask = Mask2D.from_mask(jnp.pad(jnp.asarray(wet), 1))
    model = BaroclinicQG.create(**SIZE, mask=mask)
    q = jnp.zeros((3, *model.grid.shape)).at[0, 1:N, 1:5].set(1e-5)
    psi = np.asarray(model._invert_pv(q))[:, :-1, :-1]
    west, east = psi[..., :6], psi[..., 7:]
    areas = _areas(model)
    assert np.abs(east).max() < 1e-12 * np.abs(west).max()
    volumes = (west * areas[:, :6]).sum((1, 2))
    assert np.abs(volumes).max() < 1e-12 * np.abs(west).sum()


def test_the_terms_are_the_vector_field() -> None:
    """Each term reads the PV of the walls by itself."""
    model = BaroclinicQG.create(
        **SIZE, mask=_mask(), lateral_viscosity=500.0, bottom_drag=1e-7
    )
    state = _random(model)
    whole = model.vector_field(0.0, state).potential_vorticity
    summed = model.terms(0.0, state).potential_vorticity
    np.testing.assert_allclose(summed, whole, rtol=1e-9, atol=1e-22)


def test_the_constraint_needs_walls() -> None:
    with pytest.raises(ConfigurationError, match="keep_volume"):
        BaroclinicQG.create(**SIZE, poisson_bc="fft")
