"""The layered QG model in a basin with coasts and islands."""

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from gridax import Mask2D
from gridax.schemes import WENO

from sesmax_ocean.qg import BaroclinicQG, BaroclinicQGState


NX, NY = 14, 12
SIDE = 2.0e4  # the side of a cell (m)
SIZE = {"nx": NX, "ny": NY, "Lx": NX * SIDE, "Ly": NY * SIDE}


@pytest.fixture(autouse=True)
def _float64() -> Any:
    with jax.enable_x64(True):
        yield


def _mask(*land: tuple[slice, slice]) -> Mask2D:
    """The cells of a box, all water but for ``land``, with the ring around it."""
    wet = np.ones((NY, NX), dtype=bool)
    for block in land:
        wet[block] = False
    return Mask2D.from_mask(jnp.pad(jnp.asarray(wet), 1))


def _island() -> Mask2D:
    # a corner of the box and an island
    return _mask((slice(0, 4), slice(0, 3)), (slice(6, 9), slice(7, 10)))


def _random(model: BaroclinicQG) -> BaroclinicQGState:
    q = 1e-5 * jax.random.normal(jax.random.key(0), (3, *model.grid.shape))
    return model.apply_boundary_conditions(BaroclinicQGState(potential_vorticity=q))


def test_the_inversion_is_that_of_the_matrix_of_the_water() -> None:
    """(∇² − f₀² A) ψ = q node by node, by a dense solve that knows no modes.

    With ψ = 0 on the coasts; `test_layer_volume` has the constant that is not 0.
    """
    model = BaroclinicQG.create(**SIZE, mask=_island(), keep_volume=False)
    q = np.asarray(_random(model).potential_vorticity)
    wet = np.asarray(model.mask.wet(at="X", kind="strict")) > 0.5
    nodes = np.argwhere(wet)
    number = {tuple(node): i for i, node in enumerate(nodes)}
    laplacian = -4.0 * np.eye(len(nodes))
    for i, (row, column) in enumerate(nodes):
        for step in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            beside = number.get((row + step[0], column + step[1]))
            if beside is not None:
                laplacian[i, beside] = 1.0
    layers = np.asarray(model.strat.H).size
    stretching = float(model.consts.coriolis_parameter) ** 2 * np.asarray(
        model.modal.Cm2l @ jnp.diag(model.modal.eigenvalues) @ model.modal.Cl2m
    )
    matrix = np.kron(np.eye(layers), laplacian / SIDE**2)
    matrix -= np.kron(stretching, np.eye(len(nodes)))
    expected = np.linalg.solve(matrix, q[:, wet].ravel()).reshape(layers, -1)
    psi = np.asarray(model._invert_pv(jnp.asarray(q)))
    np.testing.assert_allclose(psi[:, wet], expected, rtol=1e-8)
    assert not psi[:, ~wet].any()


def test_a_box_behind_a_wall_of_land_is_a_smaller_box() -> None:
    """The coast is the same wall as the edge of the grid, term by term.

    With the Jacobian: `test_weno_beside_a_coast` has how close a scheme comes.
    """
    physics = {"lateral_viscosity": 100.0, "bottom_drag": 1e-7, "scheme": None}
    small = BaroclinicQG.create(
        **SIZE | {"nx": 9, "Lx": 9 * SIDE}, **physics, wind_amplitude=1e-9
    )
    wide = BaroclinicQG.create(
        **SIZE, **physics, wind_amplitude=1e-9, mask=_mask((slice(None), slice(9, NX)))
    )
    start = _random(small)
    q = jnp.zeros((3, *wide.grid.shape))
    q = q.at[..., :11].set(start.potential_vorticity)

    def run(model: BaroclinicQG, state: BaroclinicQGState) -> Any:
        rate = eqx.filter_jit(model.vector_field)
        # Euler steps, which compile faster than the stepper
        for _ in range(10):
            state = jax.tree.map(lambda q, dq: q + 600.0 * dq, state, rate(0.0, state))
            state = model.apply_boundary_conditions(state)
        return state.potential_vorticity

    end = run(small, start)
    wide_end = run(wide, BaroclinicQGState(potential_vorticity=q))
    inside = (slice(None), slice(1, NY), slice(1, 9))
    assert not np.allclose(end[inside], start.potential_vorticity[inside], rtol=1e-3)
    np.testing.assert_allclose(wide_end[inside], end[inside], rtol=1e-8)
    assert not np.asarray(wide_end)[:, :, 9:-1].any()


def test_weno_beside_a_coast() -> None:
    """The flux form of the smaller box, but for the stencils that reach land."""
    scheme = {"scheme": WENO(5, variant="z")}
    small = BaroclinicQG.create(**SIZE | {"nx": 9, "Lx": 9 * SIDE}, **scheme)
    wide = BaroclinicQG.create(
        **SIZE, **scheme, mask=_mask((slice(None), slice(9, NX)))
    )
    start = _random(small).potential_vorticity
    q = jnp.zeros((3, *wide.grid.shape)).at[..., :11].set(start)
    rate, wide_rate = (
        np.asarray(
            eqx.filter_jit(model.dynamics)(
                0.0, BaroclinicQGState(potential_vorticity=pv)
            ).potential_vorticity
        )
        for model, pv in ((small, start), (wide, q.at[..., 9:].set(0.0)))
    )
    # a face reads three nodes to each side, and the coast is the node 9
    clear = (slice(None), slice(1, NY), slice(1, 7))
    np.testing.assert_allclose(wide_rate[clear], rate[clear], rtol=1e-7)
    inside = (slice(None), slice(1, NY), slice(1, 9))
    gap = np.abs(wide_rate - np.pad(rate, ((0, 0), (0, 0), (0, NX - 9))))[inside]
    assert gap.max() < 0.5 * np.abs(rate[inside]).max()
    assert not wide_rate[:, 1:NY, 10:-1].any()


def test_the_dynamics_do_no_work_beside_a_coast() -> None:
    """d/dt of −½ Σ H ψ q is zero under the Jacobian without β, wind and friction."""
    model = BaroclinicQG.create(
        **SIZE, mask=_island(), coriolis_gradient=0.0, scheme=None, keep_volume=False
    )
    state = _random(model)
    rate = model.dynamics(0.0, state).potential_vorticity
    psi = model._invert_pv(state.potential_vorticity)
    work = np.asarray(model.strat.H[:, None, None] * psi * rate)[:, 1:-1, 1:-1]
    assert abs(work.sum()) < 1e-12 * np.abs(work).sum()


def test_grad_in_the_coriolis_parameter() -> None:
    """Against a central difference of models built for f₀ ± δ."""
    q = _random(BaroclinicQG.create(**SIZE, mask=_island())).potential_vorticity

    def create(f0: float) -> BaroclinicQG:
        return BaroclinicQG.create(**SIZE, mask=_island(), coriolis_parameter=f0)

    def loss(model: BaroclinicQG) -> Any:
        return jnp.sum((1e-4 * model._invert_pv(q)) ** 2)

    f0, step = 9.0e-5, 1.0e-9
    by_hand = (loss(create(f0 + step)) - loss(create(f0 - step))) / (2.0 * step)
    grad = eqx.filter_grad(loss)(create(f0)).consts.coriolis_parameter
    np.testing.assert_allclose(grad, by_hand, rtol=1e-5)
    assert float(grad) != 0.0


def test_grad_through_a_run() -> None:
    """A window of assimilation: in the initial PV and in f₀."""
    f0 = 9.0e-5
    q = _random(BaroclinicQG.create(**SIZE, mask=_island())).potential_vorticity

    def loss(q: Any, model: BaroclinicQG) -> Any:
        state = BaroclinicQGState(potential_vorticity=q)
        end = model.integrate(state, 0.0, 6000.0, 600.0).ys.potential_vorticity
        return jnp.sum((1e5 * end) ** 2)

    def create(f0: float) -> BaroclinicQG:
        return BaroclinicQG.create(**SIZE, mask=_island(), coriolis_parameter=f0)

    model = create(f0)
    along = _random(model).potential_vorticity[:, ::-1]
    by_hand = (loss(q + 1e-4 * along, model) - loss(q - 1e-4 * along, model)) / 2e-4
    grad = jax.jit(jax.grad(loss))(q, model)
    np.testing.assert_allclose(jnp.sum(grad * along), by_hand, rtol=1e-5)
    step = 1.0e-9
    by_hand = (loss(q, create(f0 + step)) - loss(q, create(f0 - step))) / (2.0 * step)
    grad_f0 = eqx.filter_grad(lambda model: loss(q, model))(model)
    np.testing.assert_allclose(grad_f0.consts.coriolis_parameter, by_hand, rtol=1e-4)


def test_the_ghost_ring_of_the_mask_does_not_open_the_walls() -> None:
    dry = _island()
    wet = np.array(dry.wet(at="T")) > 0.5
    wet[[0, -1], :] = wet[:, [0, -1]] = True
    model = BaroclinicQG.create(**SIZE, mask=dry)
    q = _random(model).potential_vorticity
    opened = BaroclinicQG.create(**SIZE, mask=Mask2D.from_mask(jnp.asarray(wet)))
    np.testing.assert_array_equal(opened._invert_pv(q), model._invert_pv(q))


def test_another_coriolis_parameter_is_refused() -> None:
    """Rather than a flow with the old deformation radii."""
    model = BaroclinicQG.create(**SIZE, mask=_island())
    turned = eqx.tree_at(
        lambda m: m.consts.coriolis_parameter, model, jnp.asarray(5.0e-5)
    )
    with pytest.raises(RuntimeError, match="create it again"):
        turned._invert_pv(_random(model).potential_vorticity)


def test_a_mask_with_no_land_changes_nothing() -> None:
    plain = BaroclinicQG.create(**SIZE)
    masked = BaroclinicQG.create(**SIZE, mask=_mask())
    assert masked.coast is None
    state = _random(plain)
    np.testing.assert_array_equal(
        masked.vector_field(0.0, state).potential_vorticity,
        plain.vector_field(0.0, state).potential_vorticity,
    )


def test_land_needs_the_dirichlet_solver() -> None:
    with pytest.raises(ValueError, match="poisson_bc='dst'"):
        BaroclinicQG.create(**SIZE, mask=_island(), poisson_bc="fft")
