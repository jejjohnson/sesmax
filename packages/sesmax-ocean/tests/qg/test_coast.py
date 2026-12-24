"""The QG models in a basin with coasts and islands."""

from __future__ import annotations

from typing import Any, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from gridax import Mask2D
from gridax.schemes import WENO

from sesmax_ocean._src.qg.coast import through_the_coasts
from sesmax_ocean.checks import check_pv_inversion
from sesmax_ocean.qg import (
    BaroclinicQG,
    BaroclinicQGState,
    BarotropicQG,
    BarotropicQGState,
    ReparameterizedQG,
)
from sesmax_ocean.swm import MultilayerSW2DState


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


@pytest.mark.slow
@pytest.mark.parametrize("across", ["x", "y"])
@pytest.mark.parametrize("order", [5, 9])
def test_weno_beside_a_coast(order: int, across: str) -> None:
    """The flux form beside a straight coast is that of a box with a wall there."""
    physics = {"scheme": WENO(order, variant="z"), "coriolis_gradient": 1.8e-11}
    if across == "x":
        cells, land = {"nx": 9, "Lx": 9 * SIDE}, (slice(None), slice(9, NX))
    else:
        cells, land = {"ny": 9, "Ly": 9 * SIDE}, (slice(9, NY), slice(None))
    small = BaroclinicQG.create(**SIZE | cells, **physics)
    wide = BaroclinicQG.create(**SIZE, **physics, mask=_mask(land))
    # β is measured from the middle of each box
    wide = eqx.tree_at(
        lambda model: model.y_offset,
        wide,
        wide.y_offset + small.y_offset[1, 1] - wide.y_offset[1, 1],
    )
    start = _random(small).potential_vorticity
    north, east = (size - 1 for size in start.shape[-2:])
    q = jnp.zeros((3, *wide.grid.shape)).at[:, :north, :east].set(start[:, :-1, :-1])
    rate, wide_rate = (
        np.asarray(
            eqx.filter_jit(model.dynamics)(
                0.0, BaroclinicQGState(potential_vorticity=pv)
            ).potential_vorticity
        )
        for model, pv in ((small, start), (wide, q))
    )
    inside = (slice(None), slice(1, north - 1), slice(1, east - 1))
    # the two boxes invert the PV with different solvers
    np.testing.assert_allclose(
        wide_rate[inside], rate[inside], rtol=1e-7, atol=1e-9 * np.abs(rate).max()
    )


@pytest.mark.parametrize("axis", ["x", "y"])
def test_the_continuation_through_the_coasts(axis: Literal["x", "y"]) -> None:
    """NumPy's odd reflection of each stretch about its coast nodes."""
    rng = np.random.default_rng(0)
    field, wet = rng.normal(size=(2, 1, 24)), np.zeros((1, 24), dtype=bool)
    # the coast nodes of a strait, of thin land and of a wide basin
    stretches = [(3, 5), (6, 11), (15, 19)]
    for low, high in stretches:
        wet[0, low + 1 : high] = True

    def turn(values: Any) -> Any:
        return values if axis == "x" else np.swapaxes(np.asarray(values), -1, -2)

    fields, is_odd = through_the_coasts(
        jnp.asarray(turn(field)), jnp.asarray(turn(wet)), axis=axis
    )
    for number, (low, high) in enumerate(stretches, start=1):
        continued = turn(fields[number % 2])[:, 0]
        # as far as a node is not nearer to the next stretch of the same field
        below, above = min(low, 3), min(23 - high, 3)
        expected = np.pad(
            field[:, 0, low : high + 1],
            ((0, 0), (below, above)),
            mode="reflect",
            reflect_type="odd",
        )
        np.testing.assert_allclose(
            continued[:, low - below : high + above + 1], expected, rtol=1e-12
        )
        assert (turn(is_odd)[0, low:high] == (number % 2 == 1)).all()


@pytest.mark.slow
@pytest.mark.parametrize("land", [1, 2, 4, 6])
def test_the_water_behind_land_has_no_effect(land: int) -> None:
    """Two basins with land between them, and what is on land is not read either."""
    scheme = WENO(9, variant="z")
    wide = {"nx": 24, "ny": 6, "Lx": 24 * SIDE, "Ly": 6 * SIDE}
    cells = np.ones((6, 24), dtype=bool)
    cells[:, 9 : 9 + land] = False
    mask = Mask2D.from_mask(np.pad(cells, 1))
    model = BaroclinicQG.create(**wide, scheme=scheme, mask=mask)
    alone = BaroclinicQG.create(
        **wide | {"nx": 9, "Lx": 9 * SIDE}, scheme=scheme, coriolis_gradient=0.0
    )
    q = _random(model).potential_vorticity
    psi = model._invert_pv(q)
    changed = q.at[..., 10:].multiply(-3.0).at[..., 10 : 9 + land].set(1.0)
    flux_form = eqx.filter_jit(model._flux_form)
    west = (slice(None), slice(1, 6), slice(1, 9))
    rate = np.asarray(flux_form(psi, q, scheme))[west]
    walled = alone._flux_form(psi[..., :11], q[..., :11], scheme)
    # round-off: the arrays differ in size, not in what the faces read
    atol = 1e-12 * np.abs(rate).max()
    np.testing.assert_allclose(flux_form(psi, changed, scheme)[west], rate, atol=atol)
    np.testing.assert_allclose(walled[west], rate, rtol=1e-9, atol=atol)


@pytest.mark.slow
def test_grad_of_the_flux_form_beside_a_coast() -> None:
    """Against a central difference, batched over layers and through the mirror."""
    model = BaroclinicQG.create(**SIZE, mask=_island())
    q = _random(model).potential_vorticity
    towards = _random(model).potential_vorticity[:, ::-1, ::-1]
    towards = model.apply_boundary_conditions(
        BaroclinicQGState(potential_vorticity=towards)
    ).potential_vorticity

    @eqx.filter_jit
    def loss(q: Any) -> Any:
        rate = model.dynamics(0.0, BaroclinicQGState(potential_vorticity=q))
        return jnp.sum((1e10 * rate.potential_vorticity) ** 2)

    step = 1e-5
    by_hand = (loss(q + step * towards) - loss(q - step * towards)) / (2.0 * step)
    grad = jax.grad(loss)(q)
    # gridax holds the scale of the WENO weights fixed in the gradient, which leaves
    # 3e-5 here, whatever the step
    assert float(jnp.sum(grad * towards)) == pytest.approx(float(by_hand), rel=1e-4)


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
    plain = BaroclinicQG.create(**SIZE, scheme=None)
    masked = BaroclinicQG.create(**SIZE, scheme=None, mask=_mask())
    assert masked.coast is None
    state = _random(plain)
    np.testing.assert_array_equal(
        eqx.filter_jit(masked.vector_field)(0.0, state).potential_vorticity,
        eqx.filter_jit(plain.vector_field)(0.0, state).potential_vorticity,
    )


def test_land_needs_the_dirichlet_solver() -> None:
    with pytest.raises(ValueError, match="poisson_bc='dst'"):
        BaroclinicQG.create(**SIZE, mask=_island(), poisson_bc="fft")


def test_one_layer_is_inverted_by_the_matrix_of_the_water() -> None:
    """∇²ψ = q node by node, with ψ = 0 on the coasts and the walls."""
    model = BarotropicQG.create(**SIZE, mask=_island())
    q = 1e-5 * jax.random.normal(jax.random.key(0), model.grid.shape)
    q = np.asarray(
        model.apply_boundary_conditions(BarotropicQGState(q)).potential_vorticity
    )
    wet = np.asarray(model.mask.wet(at="X", kind="strict")) > 0.5
    psi = np.asarray(model._invert_pv(jnp.asarray(q)))
    assert not psi[~wet].any() and not q[1:-2, 1:-2][~wet[1:-2, 1:-2]].any()
    across = psi[1:-1, 2:] + psi[1:-1, :-2] + psi[2:, 1:-1] + psi[:-2, 1:-1]
    laplacian = (across - 4.0 * psi[1:-1, 1:-1]) / SIDE**2
    inside = wet[1:-1, 1:-1]
    np.testing.assert_allclose(laplacian[inside], q[1:-1, 1:-1][inside], rtol=1e-8)
    check_pv_inversion(None, model)


def test_one_layer_is_a_layer_of_the_layered_model() -> None:
    """Without a surface that moves, one layer beside a coast has the same tendency."""
    options = {**SIZE, "mask": _island(), "lateral_viscosity": 100.0}
    one = BarotropicQG.create(**options, bottom_drag=1e-7)
    layered = BaroclinicQG.create(
        **options,
        bottom_drag=1e-7,
        num_layers=1,
        H=(4000.0,),
        g_prime=(1e12,),
        scheme=None,
        keep_volume=False,
        coriolis_parameter=1e-4,
        coriolis_gradient=1.6e-11,
    )
    q = 1e-5 * jax.random.normal(jax.random.key(1), one.grid.shape)
    alone = one.apply_boundary_conditions(BarotropicQGState(q))
    among = layered.apply_boundary_conditions(BaroclinicQGState(q[None]))
    np.testing.assert_allclose(
        one.vector_field(0.0, alone).potential_vorticity,
        layered.vector_field(0.0, among).potential_vorticity[0],
        rtol=1e-6,
        atol=1e-18,
    )


def test_a_projected_flow_does_not_cross_the_coast() -> None:
    """Neither do its wind-driven steps: every face of a dry cell is still."""
    model = ReparameterizedQG.create(**SIZE, mask=_island(), wind_amplitude=1e-4)
    keys = jax.random.split(jax.random.key(2), 2)
    rest = model.swm.at_rest()
    u, v = (0.1 * jax.random.normal(key, rest.zonal_velocity.shape) for key in keys)
    state = MultilayerSW2DState(rest.thickness, u, v)
    state = model.step(model.apply_boundary_conditions(state), 20.0)
    u, v = np.asarray(state.zonal_velocity), np.asarray(state.meridional_velocity)
    dry = np.asarray(model.mask.wet(at="T")) < 0.5
    assert np.abs(u).max() > 1e-3
    assert not u[:, dry].any() and not u[:, :, :-1][:, dry[:, 1:]].any()
    assert not v[:, dry].any() and not v[:, :-1][:, dry[1:]].any()


def test_grad_through_a_run_of_one_layer() -> None:
    model = BarotropicQG.create(**SIZE, mask=_island())
    q = 1e-5 * jax.random.normal(jax.random.key(0), model.grid.shape)

    def loss(q: Any) -> Any:
        end = model.integrate(BarotropicQGState(q), 0.0, 6000.0, 600.0).ys
        return jnp.sum((1e5 * end.potential_vorticity) ** 2)

    along = q[::-1]
    by_hand = (loss(q + 1e-4 * along) - loss(q - 1e-4 * along)) / 2e-4
    np.testing.assert_allclose(
        jnp.sum(jax.jit(jax.grad(loss))(q) * along), by_hand, rtol=1e-5
    )
