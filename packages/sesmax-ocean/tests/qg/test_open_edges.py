"""The layered QG model around a flow that crosses the edges of its box."""

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from gauss_flows_maps.reparam import Reparametrised
from gridax import Mask2D
from gridax.schemes import WENO

from sesmax_ocean.errors import ConfigurationError
from sesmax_ocean.qg import (
    BaroclinicQG,
    BaroclinicQGState,
    OpenBaroclinicQG,
    spectral_energy_budget,
)


NX, NY = 24, 20
SIDE = 2.0e4  # the side of a cell (m)
SIZE = {"nx": NX, "ny": NY, "Lx": NX * SIDE, "Ly": NY * SIDE}


@pytest.fixture(autouse=True)
def _float64() -> Any:
    with jax.enable_x64(True):
        yield


def _coast() -> Mask2D:
    wet = np.ones((NY, NX), dtype=bool)
    wet[14:, :6] = False
    return Mask2D.from_mask(np.pad(wet, 1))


def _nodes(model: BaroclinicQG) -> tuple[np.ndarray, np.ndarray]:
    ny, nx = model.grid.shape
    y, x = np.mgrid[:ny, :nx] * SIDE
    return x, y


def _flow(model: BaroclinicQG) -> np.ndarray:
    """A current that crosses the box, weaker with depth, and an eddy."""
    x, y = _nodes(model)
    jet = -4e4 * np.tanh((y - 2e5) / 6e4)
    eddy = 1e4 * np.exp(-((x - 2.4e5) ** 2 + (y - 1.5e5) ** 2) / 5e4**2)
    return np.stack([jet + eddy, 0.4 * jet, 0.2 * jet])


def _zeros(model: BaroclinicQG) -> BaroclinicQGState:
    return BaroclinicQGState(potential_vorticity=jnp.zeros((3, *model.grid.shape)))


@pytest.mark.parametrize("scheme", [None, WENO(5, variant="z")])
def test_a_wave_leaves_through_the_edges(scheme: Any) -> None:
    """−U ∂ₓq of a wave on a uniform current, up to the edges, from the calculus."""
    speed, wave = 0.2, 2 * np.pi / (12 * SIDE)
    closed = BaroclinicQG.create(**SIZE, coriolis_gradient=0.0, scheme=scheme)
    x, y = _nodes(closed)
    amplitude = 1.0
    psi = np.stack([-speed * y + amplitude * np.sin(wave * x)] * 3)
    model = OpenBaroclinicQG.around(closed, psi)
    # the layers move together but for the free surface, whose stretching is small
    symbol = (2 * np.cos(wave * SIDE) - 2) / SIDE**2
    tendency = model.vector_field(0.0, _zeros(model)).potential_vorticity
    expected = -speed * symbol * amplitude * wave * np.cos(wave * x)
    # two cells from the edges, whose q is that of the nearest node inside
    window = (slice(None), slice(4, -5), slice(4, -5))
    error = np.abs(np.asarray(tendency)[window] - expected[window[1:]]).max()
    assert error < 0.06 * np.abs(expected).max()


def test_the_flow_starts_as_the_reference_and_keeps_it_on_the_edges() -> None:
    closed = BaroclinicQG.create(**SIZE, mask=_coast(), scheme=WENO(5, variant="z"))
    psi = _flow(closed)
    model = OpenBaroclinicQG.around(closed, psi)
    start = _zeros(model)
    diagnose = eqx.filter_jit(model.diagnose)
    np.testing.assert_allclose(diagnose(start).streamfunction, psi, rtol=1e-12)

    rate, state = eqx.filter_jit(model.vector_field), start
    # a day of Euler steps, which compile faster than the stepper
    for _ in range(48):
        state = jax.tree.map(lambda q, dq: q + 1800.0 * dq, state, rate(0.0, state))
    after = np.asarray(diagnose(state).streamfunction)
    held = np.asarray(model.coast.wet) < 0.5
    np.testing.assert_allclose(after[:, held], psi[:, held], rtol=1e-12)
    assert np.abs(after - psi).max() > 1e2


@pytest.mark.parametrize("coast", [False, True])
def test_the_state_of_a_flow_has_that_flow(coast: bool) -> None:
    """The inversion of ``state_of`` gives ψ back, and ψᵣ on the edges and the land."""
    closed = BaroclinicQG.create(**SIZE, mask=_coast() if coast else None)
    model = OpenBaroclinicQG.around(closed, _flow(closed))
    wanted = 1.3 * _flow(closed) + 500.0
    psi = np.asarray(model.diagnose(model.state_of(wanted)).streamfunction)
    ny, nx = NY + 1, NX + 1
    held = np.zeros(closed.grid.shape, dtype=bool)
    held[0], held[ny - 1], held[:, 0], held[:, nx - 1] = True, True, True, True
    if coast:
        held |= np.asarray(closed.coast.wet) < 0.5
    expected = np.where(held, _flow(closed), wanted)
    # round-off, against a streamfunction of 4e4 m²/s
    np.testing.assert_allclose(psi[:, :ny, :nx], expected[:, :ny, :nx], atol=1e-6)


def test_a_closed_flow_evolves_as_in_the_closed_box() -> None:
    """With ψᵣ = 0 on the walls, q′ + qᵣ is the PV of `BaroclinicQG`."""
    # Arakawa's stencil reads one node to each side, so few nodes see the wall
    closed = BaroclinicQG.create(
        **SIZE, bottom_drag=1e-7, scheme=None, keep_volume=False
    )
    x, y = _nodes(closed)
    wall = np.sin(np.pi * x / SIZE["Lx"]) * np.sin(np.pi * y / SIZE["Ly"])
    psi = np.stack([3e4 * wall, 1e4 * wall**2, 5e3 * wall])
    model = OpenBaroclinicQG.around(closed, psi)
    q = closed.apply_boundary_conditions(
        BaroclinicQGState(potential_vorticity=model.reference_vorticity)
    )
    np.testing.assert_allclose(
        closed._invert_pv(q.potential_vorticity)[:, 1:-1, 1:-1],
        psi[:, 1:-1, 1:-1],
        atol=1e-6,
    )
    ours = model.vector_field(0.0, _zeros(model)).potential_vorticity
    theirs = closed.vector_field(0.0, q).potential_vorticity
    # the nodes beside a wall read the q on it, which the two set differently
    window = (slice(None), slice(2, -3), slice(2, -3))
    np.testing.assert_allclose(ours[window], theirs[window], rtol=1e-9, atol=1e-22)


def test_the_balanced_flow_is_steady() -> None:
    closed = BaroclinicQG.create(**SIZE, mask=_coast(), bottom_drag=1e-7, scheme=None)
    psi = _flow(closed)
    free = OpenBaroclinicQG.around(closed, psi)
    held = OpenBaroclinicQG.around(closed, psi, balanced=psi)
    moving = np.abs(free.vector_field(0.0, _zeros(free)).potential_vorticity).max()
    still = np.abs(held.vector_field(0.0, _zeros(held)).potential_vorticity).max()
    assert moving > 1e-13
    assert still < 1e-12 * moving


def test_the_rim_damps_the_departure() -> None:
    closed = BaroclinicQG.create(**SIZE)
    model = OpenBaroclinicQG.around(
        closed, np.zeros((3, *closed.grid.shape)), edge_rate=2e-5, edge_cells=4
    )
    rate = np.asarray(model.edge_damping)
    # (1 − d/4)² at d = 0, 1, … cells from the western and the northern edge
    np.testing.assert_allclose(
        rate[10, :6], 2e-5 * np.array([16, 9, 4, 1, 0, 0]) / 16, rtol=1e-12
    )
    np.testing.assert_allclose(rate[-6:-1, 10], rate[10, 4::-1], rtol=1e-12)


def test_a_gradient_reaches_the_start() -> None:
    closed = BaroclinicQG.create(**SIZE, mask=_coast(), scheme=None)
    model = OpenBaroclinicQG.around(closed, _flow(closed))

    @jax.jit
    def loss(amplitude: Any) -> Any:
        x, y = _nodes(model)
        q = 1e-6 * jnp.exp(-((x - 2.4e5) ** 2 + (y - 1.5e5) ** 2) / 5e4**2)
        state = BaroclinicQGState(potential_vorticity=jnp.stack([amplitude * q] * 3))
        # one Euler step; the tests of the core differentiate the steppers
        tendency = model.vector_field(0.0, state).potential_vorticity
        after = state.potential_vorticity + 1800.0 * tendency
        return 1e10 * jnp.sum(after**2)

    slope = jax.jit(jax.grad(loss))(1.0)
    step = 1e-4
    expected = (loss(1.0 + step) - loss(1.0 - step)) / (2 * step)
    np.testing.assert_allclose(slope, expected, rtol=1e-5)


def test_the_gradient_in_f0_is_that_of_a_model_built_anew() -> None:
    """qᵣ follows f₀ and ψᵣ, so a leaf of the built model has its whole derivative."""
    # Arakawa's Jacobian compiles much faster than the default scheme
    closed = BaroclinicQG.create(**SIZE, scheme=None)
    psi = _flow(closed)

    @eqx.filter_jit
    def loss(model: OpenBaroclinicQG) -> Any:
        return 1e24 * jnp.sum(
            model.vector_field(0.0, _zeros(closed)).potential_vorticity ** 2
        )

    model = OpenBaroclinicQG.around(closed, psi)
    slope = eqx.filter_jit(eqx.filter_grad(loss))(model).consts.coriolis_parameter

    def anew(f0: float) -> Any:
        other = BaroclinicQG.create(**SIZE, coriolis_parameter=f0, scheme=None)
        return loss(OpenBaroclinicQG.around(other, psi))

    f0 = 9.375e-5
    expected = (anew(f0 * (1 + 1e-5)) - anew(f0 * (1 - 1e-5))) / (2e-5 * f0)
    np.testing.assert_allclose(slope, expected, rtol=1e-4)


def test_a_constrained_drag_builds_and_balances() -> None:
    closed = BaroclinicQG.create(**SIZE, bottom_drag=1e-7, scheme=None)
    psi = _flow(closed)
    drag = Reparametrised("softplus").parameter(jnp.asarray(1e-7))
    constrained = eqx.tree_at(lambda m: m.params.bottom_drag, closed, drag)
    model = OpenBaroclinicQG.around(constrained, psi, balanced=psi)
    expected = OpenBaroclinicQG.around(closed, psi, balanced=psi)
    np.testing.assert_allclose(
        model.steady_forcing, expected.steady_forcing, rtol=1e-6, atol=1e-22
    )


def test_refuses_a_flow_of_another_shape() -> None:
    closed = BaroclinicQG.create(**SIZE)
    with pytest.raises(ConfigurationError, match="streamfunction has the shape"):
        OpenBaroclinicQG.around(closed, np.zeros((2, *closed.grid.shape)))
    with pytest.raises(ConfigurationError, match="edge_cells"):
        OpenBaroclinicQG.around(closed, _flow(closed), edge_cells=0)


def test_the_energy_budget_of_a_closed_basin_refuses_it() -> None:
    closed = BaroclinicQG.create(**SIZE)
    model = OpenBaroclinicQG.around(closed, _flow(closed))
    with pytest.raises(ConfigurationError, match="closed basin"):
        spectral_energy_budget(model, _zeros(model))
