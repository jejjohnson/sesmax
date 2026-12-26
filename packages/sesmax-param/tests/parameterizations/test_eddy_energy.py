"""The budget of eddy energy, and what it does to the resolved flow (sesmax#447)."""

from __future__ import annotations

import dataclasses

import equinox as eqx
import gridax
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jaxtyping import Array

from sesmax_param.parameterizations import EddyEnergy, SmoothResolution


GRAVITY = jnp.array([9.81, 0.03, 0.02])
DEPTHS = np.array([400.0, 1100.0, 2500.0])
GRID = gridax.CartesianCGrid2D.from_interior(12, 10, 1.2e6, 1.0e6)


class Ocean(eqx.Module):
    thickness: Array
    u: Array
    v: Array
    eddy_energy: Array


def _seabed() -> np.ndarray:
    # the same height in the ghost ring of a wall as in the box beside it
    inner = 800.0 * np.random.default_rng(4).random((10, 12))
    return np.pad(inner, 1, mode="edge")


def _mask() -> gridax.Mask2D:
    wet = np.zeros(GRID.shape, dtype=bool)
    wet[1:-1, 1:-1] = np.random.default_rng(0).random((10, 12)) > 0.2
    return gridax.Mask2D.from_grid(GRID, wet)


BOXES = {
    "closed": {},
    "periodic": {"wall": "periodic"},
    "coasts": {"mask": _mask()},
    "seabed": {"seabed": _seabed(), "depth": 4000.0 - _seabed()},
}


def _ocean(box: dict, energy: float = 0.01, seed: int = 1) -> Ocean:
    """A rough ocean, with the walls of its box held shut."""
    draw = np.random.default_rng(seed)
    h = DEPTHS[:, None, None] * (1.0 + draw.uniform(-0.1, 0.1, (3, *GRID.shape)))
    flow = {name: draw.uniform(-0.5, 0.5, h.shape) for name in ("u", "v")}
    e = energy * draw.random(GRID.shape)
    if box.get("wall") == "periodic":

        def wrapped(field, point):
            bc = gridax.BC.periodic()
            return gridax.fill_ghosts(field, GRID, bc, stagger=point)

        h, e = wrapped(h, "T"), wrapped(e, "T")
        flow = {"u": wrapped(flow["u"], "U"), "v": wrapped(flow["v"], "V")}
    return Ocean(jnp.asarray(h), *map(jnp.asarray, flow.values()), jnp.asarray(e))


def _eddies(**kwargs) -> EddyEnergy:
    kwargs = {"depth": 4000.0, "biharmonic_viscosity": 1e12, "beta": 2e-11} | kwargs
    return EddyEnergy(reduced_gravity=GRAVITY, grid=GRID, **kwargs)


def _resolved_power(state: Ocean, rate: Ocean, box: dict) -> float:
    """The power [m⁵/s³] of the closure on the interfaces and on the velocities."""
    h = state.thickness
    heights = jnp.cumsum(h[::-1], axis=0)[::-1] + box.get("seabed", 0.0)
    rising = jnp.cumsum(rate.thickness[::-1], axis=0)[::-1]
    power = float(
        gridax.area_sum(jnp.tensordot(GRAVITY, heights * rising, axes=1), GRID)
    )
    cell = float(GRID.spacing("x") * GRID.spacing("y"))
    mask = box.get("mask")
    for name, point in (("u", "U"), ("v", "V")):
        water = gridax.interpolate(h, GRID, src="T", dst=point, mask=mask)
        work = water * getattr(state, name) * getattr(rate, name)
        power += cell * float(work[:, 1:-1, 1:-1].sum())
    return power


@pytest.mark.parametrize("dt", [None, 3600.0, 3e8], ids=["rate", "step", "long"])
@pytest.mark.parametrize("name", BOXES)
def test_the_books_balance(name, dt):
    """The resolved and the eddy energy together fall by the dissipation alone."""
    box = BOXES[name]
    state = _ocean(box)
    eddies = _eddies(**box, dt=dt)
    rate, budget = eddies(0.0, state), eddies.budget(state)
    depth = jnp.broadcast_to(jnp.asarray(eddies.depth), GRID.shape)

    def total(field):
        return float(gridax.area_sum(depth * field, GRID))

    resolved = _resolved_power(state, rate, box)
    assert resolved < 0.0
    gains = total(budget["release"]) + total(budget["viscous"])
    np.testing.assert_allclose(resolved, -gains, rtol=1e-11)
    lost = total(budget["dissipation"])
    np.testing.assert_allclose(
        resolved + total(rate.eddy_energy), lost, atol=1e-11 * gains
    )
    assert abs(total(budget["transport"])) < 1e-11 * gains
    for part in ("release", "viscous"):
        assert float(budget[part].min()) >= 0.0
    assert float(budget["dissipation"].max()) <= 0.0
    # and no column gains water
    column = gridax.interior(rate.thickness.sum(axis=0), GRID)
    assert float(jnp.abs(column).max()) < 1e-11 * float(jnp.abs(rate.thickness).max())


def test_the_viscosity_makes_no_momentum():
    state, eddies = _ocean(BOXES["periodic"]), _eddies(wall="periodic")
    rate = eddies(0.0, state)
    for name, point in (("u", "U"), ("v", "V")):
        water = gridax.interpolate(state.thickness, GRID, src="T", dst=point)
        force = (water * getattr(rate, name))[:, 1:-1, 1:-1]
        assert float(jnp.abs(force.sum((1, 2))).max()) < 1e-11 * float(
            jnp.abs(force).sum()
        )


def test_the_diffusivity_by_hand():
    energy = jnp.full(GRID.shape, 0.02)
    spacing = 1e5
    # U_e = 0.2 m/s, and √(U_e / β) = 100 km at β = 2e-11: the cell and the eddy tie
    np.testing.assert_allclose(_eddies(beta=0.0).diffusivity(energy), 12000.0, 1e-6)
    np.testing.assert_allclose(_eddies(beta=8e-11).diffusivity(energy), 6000.0, 1e-6)
    np.testing.assert_allclose(_eddies(beta=5e-12).diffusivity(energy), 12000.0, 1e-6)
    half = _eddies(beta=0.0, resolution=SmoothResolution(), wavenumber=np.pi / spacing)
    np.testing.assert_allclose(half.diffusivity(energy), 6000.0, 1e-6)


def test_the_decay_with_no_source():
    """``c_d U_bg / H`` is a decay over 15 days in 4000 m of water."""
    still = jnp.zeros((3, *GRID.shape))
    state = Ocean(
        still + DEPTHS[:, None, None], still, still, jnp.full(GRID.shape, 1e-6)
    )
    budget = _eddies(wall="periodic").budget(state)
    # every other part of the budget is zero to rounding
    for part in ("release", "viscous", "transport"):
        assert float(jnp.abs(budget[part]).max()) < 1e-20
    rate = -budget["dissipation"][1:-1, 1:-1] / 1e-6
    np.testing.assert_allclose(1.0 / rate, 4000.0 / (0.03 * 0.1), rtol=1e-4)


def _two_cells(slope: float) -> tuple[gridax.CartesianCGrid2D, Ocean]:
    """Two cells side by side, at rest, with one interface that slopes between them."""
    grid = gridax.CartesianCGrid2D.from_interior(2, 1, 2e5, 1e5)
    rise = np.zeros(grid.shape)
    rise[1, 1:3] = 0.5 * slope * 1e5 * np.array([-1.0, 1.0])
    h = np.stack([1000.0 - rise, 3000.0 + rise])
    still = jnp.zeros(h.shape)
    return grid, Ocean(jnp.asarray(h), still, still, jnp.zeros(grid.shape))


def test_it_reaches_the_balance_of_source_and_loss():
    """The two cells are alike, so nothing moves between them."""
    slope = 1e-3
    grid, state = _two_cells(slope)
    eddies = EddyEnergy(
        reduced_gravity=jnp.array([9.81, 0.02]), depth=4000.0, grid=grid, dt=8.64e5
    )

    def step(energy, _):
        now = dataclasses.replace(state, eddy_energy=energy)
        return energy + eddies.dt * eddies(0.0, now).eddy_energy, None

    energy, _ = jax.lax.scan(step, state.eddy_energy, length=400)
    # c √(2e) Δ G = c_d √(e + U²) e, with G = ½ g′ s², half of the one face:
    # e² + U² e - (√2 c Δ G / c_d)² = 0
    source = np.sqrt(2.0) * 0.6 * 1e5 * 0.5 * 0.02 * slope**2 / 0.03
    root = -0.5 * 0.1**2 + np.sqrt(0.25 * 0.1**4 + source**2)
    np.testing.assert_allclose(energy[1, 1:3], root, rtol=1e-5)


@pytest.mark.parametrize("name", BOXES)
def test_the_energy_stays_non_negative_at_a_step_of_a_decade(name):
    box = BOXES[name]
    state = _ocean(box, energy=10.0)
    patchy = np.random.default_rng(5).integers(0, 2, GRID.shape)
    state = dataclasses.replace(state, eddy_energy=state.eddy_energy * patchy)

    def lowest(dt, step):
        rate = _eddies(**box, dt=dt)(0.0, state).eddy_energy
        after = state.eddy_energy + step * rate
        return float(gridax.interior(after, GRID).min())

    assert lowest(None, 3e8) < -1.0
    assert lowest(3e8, 3e8) > -1e-9


@pytest.mark.parametrize("name", ["closed", "coasts"])
def test_the_ring_of_the_caller_is_not_read(name):
    state, eddies = _ocean(BOXES[name]), _eddies(**BOXES[name])
    ring = np.ones(GRID.shape, dtype=bool)
    ring[1:-1, 1:-1] = False
    wild = jax.tree.map(lambda x: jnp.where(ring, jnp.nan, x), state)
    for one, other in zip(
        jax.tree.leaves(eddies(0.0, state)),
        jax.tree.leaves(eddies(0.0, wild)),
        strict=True,
    ):
        np.testing.assert_array_equal(
            gridax.interior(one, GRID), gridax.interior(other, GRID)
        )


@pytest.mark.parametrize(("fraction", "grows"), [(0.99, False), (1.05, True)])
def test_the_stable_step_of_the_viscosity(fraction, grows):
    """``Δt = Δ⁴ / (32 ν₄)`` for the shortest wave of even layers."""
    grid = gridax.CartesianCGrid2D.from_interior(8, 8, 8.0, 8.0)
    j, i = np.indices(grid.shape)
    h = jnp.ones((2, *grid.shape))
    board = jnp.asarray(h * (-1.0) ** (i + j))
    # a wave whose two velocities strain alike has the largest rate
    state = Ocean(h, board, -board, jnp.zeros(grid.shape))
    eddies = EddyEnergy(
        reduced_gravity=jnp.array([1.0, 1.0]),
        depth=2.0,
        grid=grid,
        wall="periodic",
        biharmonic_viscosity=1.0,
        efficiency=0.0,
    )

    def step(now, _):
        u = now.u + fraction / 32.0 * eddies(0.0, now).u
        v = now.v + fraction / 32.0 * eddies(0.0, now).v
        return dataclasses.replace(now, u=u, v=v), None

    last, _ = jax.lax.scan(step, state, length=60)
    assert (float(jnp.abs(last.u).max()) > 1.0) == grows


def test_the_gradients_are_finite_from_no_energy():
    state = _ocean(BOXES["closed"], energy=0.0)

    def loss(parameters):
        efficiency, drag = parameters
        eddies = _eddies(efficiency=efficiency, drag=drag, dt=3600.0)

        rate = eddies(0.0, state)
        return (state.eddy_energy + 3600.0 * rate.eddy_energy).sum()

    slopes = jax.jit(jax.grad(loss))((jnp.asarray(0.6), jnp.asarray(0.03)))
    assert all(np.isfinite(slope) for slope in slopes)
    # a higher efficiency feeds the eddies, a higher drag drains them
    assert slopes[0] > 0.0 > slopes[1]


class _Resolved(SmoothResolution):
    """A grid that carries every eddy: ``R = 0``."""

    def __call__(self, spacing, wavenumber):
        return jnp.zeros(())


def test_it_leaves_a_resolved_flow_alone():
    state = _ocean(BOXES["closed"])
    eddies = _eddies(resolution=_Resolved(), wavenumber=1e-5, biharmonic_viscosity=None)
    rate = eddies(0.0, state)
    for part in (rate.thickness, rate.u, rate.v):
        assert float(jnp.abs(part).max()) == 0.0
    assert "viscous" not in eddies.budget(state)


def test_a_blob_moves_with_the_flow():
    """All layers at 0.1 m/s east: the energy arrives where the water does."""
    still = jnp.zeros((3, *GRID.shape))
    x = np.broadcast_to(GRID.coords("x"), GRID.shape)
    blob = 1e-2 * jnp.exp(-(((x - 3e5) / 1.5e5) ** 2))
    state = Ocean(still + DEPTHS[:, None, None], still + 0.1, still, blob)
    eddies = _eddies(wall="periodic", drag=0.0, efficiency=0.0, dt=1e5)

    def step(energy, _):
        now = dataclasses.replace(state, eddy_energy=energy)
        return energy + eddies.dt * eddies(0.0, now).eddy_energy, None

    after, _ = jax.lax.scan(step, blob, length=30)
    # 0.1 m/s for 3e6 s is 300 km
    row = gridax.interior(after, GRID)[4]
    where = gridax.interior(x, GRID)[4]
    centre = float((row * where).sum() / row.sum())
    assert centre == pytest.approx(6e5, rel=0.03)
    np.testing.assert_allclose(row.sum(), gridax.interior(blob, GRID)[4].sum(), 1e-12)


def test_it_rejects_what_it_cannot_use():
    with pytest.raises(ValueError, match="floor must be > 0"):
        _eddies(floor=0.0)
    with pytest.raises(ValueError, match="resolution and wavenumber together"):
        _eddies(wavenumber=1e-5)
    with pytest.raises(ValueError, match="takes no mask"):
        _eddies(wall="periodic", mask=_mask())
