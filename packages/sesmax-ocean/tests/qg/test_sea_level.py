"""The one-layer QG of the sea level, stepped in blocks between moving maps."""

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from gridax import Mask2D
from gridax.schemes import Upwind

from sesmax_core.forcing import ConstantForcing, InterpolatedForcing
from sesmax_core.train import rollout
from sesmax_ocean.errors import ConfigurationError
from sesmax_ocean.observables import ocean_observables
from sesmax_ocean.qg import (
    BaroclinicQG,
    BaroclinicQGState,
    OpenBaroclinicQG,
    SeaLevelQG,
    SeaLevelQGState,
    following_flux,
)
from sesmax_param import wave_packet_forcing


BLOCK = 21600.0
SIDE = 2.0e4  # the side of a cell (m)
BOX = {"nx": 24, "ny": 20, "Lx": 24 * SIDE, "Ly": 20 * SIDE}
SHAPE = (22, 26)
F0, SPEED, GRAVITY = 9e-5, 2.7, 9.80665


@pytest.fixture(autouse=True)
def _float64() -> Any:
    with jax.enable_x64(True):
        yield


def _nodes() -> tuple[np.ndarray, np.ndarray]:
    y, x = np.mgrid[: SHAPE[0], : SHAPE[1]] * SIDE
    return x, y


def _jet() -> np.ndarray:
    """A current along x that crosses the box, as a sea level (m)."""
    _, y = _nodes()
    return -0.4 * np.tanh((y - 2e5) / 6e4)


def _eddy(east: float = 2.4e5, north: float = 1.6e5) -> np.ndarray:
    x, y = _nodes()
    return 0.1 * np.exp(-((x - east) ** 2 + (y - north) ** 2) / 5e4**2)


def _model(edges: np.ndarray, **changes: Any) -> SeaLevelQG:
    settings = {"background": ConstantForcing(jnp.asarray(edges)), "substeps": 6}
    return SeaLevelQG.create(**BOX, **{**settings, **changes})


def _step(model: SeaLevelQG, sea_level: np.ndarray, t0: float = 0.0) -> np.ndarray:
    state = SeaLevelQGState(sea_level=jnp.asarray(sea_level))
    return np.asarray(model.step(state, BLOCK, t0=t0).sea_level)


INSIDE = (slice(3, -4), slice(3, -4))


def test_a_steady_current_through_the_edges_stays() -> None:
    jet = _jet()
    np.testing.assert_allclose(_step(_model(jet), jet)[INSIDE], jet[INSIDE], atol=1e-10)


def _island() -> Mask2D:
    wet = np.ones((20, 24), dtype=bool)
    wet[10:14, 9:13] = False
    return Mask2D.from_mask(np.pad(wet, 1))


@pytest.mark.parametrize(
    "mask",
    [
        pytest.param(None, id="open"),
        # about 10 s, nearly all of it compiling the two solves
        pytest.param(_island(), id="island", marks=pytest.mark.slow),
    ],
)
def test_a_block_is_the_open_model_around_the_map(mask: Mask2D | None) -> None:
    """The same block with `OpenBaroclinicQG` and a fine diffrax solve.

    The PV of the eddy is zero on the rim, so holding it there changes nothing.
    """
    background = _jet() if mask is None else np.zeros(SHAPE)
    eddy = _eddy()
    model = _model(background, substeps=24, mask=mask)
    to_flow = GRAVITY / F0
    flow = OpenBaroclinicQG.around(model.box, to_flow * background[None])
    psi = to_flow * eddy
    if mask is not None:
        psi = psi * np.asarray(model.box.coast.wet)
    # q′ = ∇²ψ′ − ψ′ / L_d², with L_d = c / f₀, by hand
    q = np.zeros(SHAPE)
    q[1:-1, 1:-1] = (
        psi[2:, 1:-1]
        + psi[:-2, 1:-1]
        + psi[1:-1, 2:]
        + psi[1:-1, :-2]
        - 4.0 * psi[1:-1, 1:-1]
    ) / SIDE**2 - (F0 / SPEED) ** 2 * psi[1:-1, 1:-1]
    q[[0, 1, -3, -2, -1]] = 0.0
    q[:, [0, 1, -3, -2, -1]] = 0.0
    if mask is not None:
        q = q * np.asarray(model.box.coast.wet)
    later = flow.step(
        BaroclinicQGState(potential_vorticity=jnp.asarray(q[None])), BLOCK
    )
    expected = np.asarray(flow.diagnose(later).streamfunction[0]) / to_flow
    moved = _step(model, background + eddy)
    change = np.abs(expected - background - psi / to_flow)[INSIDE].max()
    assert change > 1e-3
    assert np.abs(moved - expected)[INSIDE].max() < 0.02 * change


def test_the_flux_is_added_after_the_flow() -> None:
    x, _ = _nodes()
    flux = 1e-7 * np.cos(x / 1e5)
    jet, eddy = _jet(), _eddy()
    still = _step(_model(jet), jet + eddy)
    forced = _step(_model(jet, flux=ConstantForcing(jnp.asarray(flux))), jet + eddy)
    np.testing.assert_allclose(forced - still, BLOCK * flux, atol=1e-12)


def test_without_the_dynamics_only_the_flux_acts() -> None:
    flux = ConstantForcing(jnp.full(SHAPE, 1e-7))
    model = _model(_jet(), flux=flux, dynamics=False)
    np.testing.assert_allclose(_step(model, _eddy()), _eddy() + 1e-7 * BLOCK)


def test_the_edges_follow_the_map_of_the_start_of_each_block() -> None:
    maps = jnp.asarray(np.stack([_jet(), _jet() + 0.05]))
    background = InterpolatedForcing.from_data(jnp.array([0.0, 4 * BLOCK]), maps)
    model = _model(_jet(), background=background)
    start = SeaLevelQGState(sea_level=jnp.asarray(_jet()))
    path = np.asarray(rollout(model, start, dt=BLOCK, n_steps=4).sea_level)
    for block, sea_level in enumerate(path):
        # the step to block + 1 had the map of its start
        edge = _jet()[:, 0] + 0.05 * block / 4
        np.testing.assert_allclose(sea_level[:, 0], edge, atol=1e-12)


def test_the_rollout_reads_the_state_as_ssh() -> None:
    model = _model(_jet())
    shown = ocean_observables(model)
    assert list(shown) == ["ssh", "u", "v"]
    field = shown["ssh"].read(SeaLevelQGState(sea_level=jnp.asarray(_eddy())))
    assert field.loc == "T"
    np.testing.assert_array_equal(field.data, _eddy())


def test_the_domain_holds_the_nodes_of_the_grid() -> None:
    model = _model(_jet())
    x, y = _nodes()
    np.testing.assert_allclose(
        model.domain.coords, np.stack([y.ravel(), x.ravel()], axis=-1)
    )


def test_grad_of_two_blocks_matches_finite_differences_in_both_modes() -> None:
    x, y = _nodes()
    flux = jnp.asarray(1e-7 * np.cos(x / 1e5) * np.sin(y / 9e4))
    base = _model(_jet(), flux=ConstantForcing(flux))
    start = SeaLevelQGState(sea_level=jnp.asarray(_jet() + _eddy()))

    def cost(scale: jax.Array) -> jax.Array:
        model = eqx.tree_at(lambda m: m.flux.field, base, scale[0] * flux)
        moved = SeaLevelQGState(sea_level=start.sea_level + scale[1] * _eddy(1.8e5))
        path = rollout(model, moved, dt=BLOCK, n_steps=2).sea_level
        return jnp.sum((path[:, 4:-5, 4:-5] - _jet()[4:-5, 4:-5]) ** 2)

    at = jnp.array([1.0, 0.3])
    step = 1e-5
    expected = [
        (cost(at + step * unit) - cost(at - step * unit)) / (2 * step)
        for unit in jnp.eye(2)
    ]
    # central differences: truncation and round-off meet near 1e-7
    np.testing.assert_allclose(jax.grad(cost)(at), expected, rtol=1e-5)
    np.testing.assert_allclose(jax.jacfwd(cost)(at), expected, rtol=1e-5)


def test_rejects_a_box_of_several_layers_and_no_steps() -> None:
    rest = ConstantForcing(jnp.zeros(SHAPE))
    with pytest.raises(ConfigurationError, match="one layer"):
        SeaLevelQG(BaroclinicQG.create(**BOX), rest)
    with pytest.raises(ConfigurationError, match="substeps"):
        _model(_jet(), substeps=0)


def _there_and_back(model: SeaLevelQG, start: np.ndarray) -> tuple[float, float]:
    """How far four days move the sea level, and what is left after four days back."""

    def forth(state: Any, block: Any) -> tuple[Any, None]:
        return model.step(state, BLOCK, t0=block * BLOCK), None

    def back(state: Any, block: Any) -> tuple[Any, None]:
        return model.step_back(state, BLOCK, t0=(block + 1.0) * BLOCK), None

    blocks, first = jnp.arange(16.0), SeaLevelQGState(sea_level=jnp.asarray(start))
    later, _ = jax.lax.scan(forth, first, blocks)
    again, _ = jax.lax.scan(back, later, blocks, reverse=True)
    moved, left = (
        float(jnp.abs(state.sea_level - first.sea_level).max())
        for state in (later, again)
    )
    return moved, left


@pytest.mark.parametrize(
    ("beta", "current"), [(0.0, None), (2e-11, None), (2e-11, (0.05, -0.03))]
)
def test_back_and_forth_returns_to_the_start(beta: float, current: Any) -> None:
    """Arakawa's Jacobian damps nothing, so what is left is the time scheme's error."""
    jet = _jet()
    model = _model(jet, coriolis_gradient=beta, scheme=None, deep_current=current)
    moved, left = _there_and_back(model, jet + _eddy())
    assert moved > 0.03
    assert left < 0.01 * moved


def test_an_upwind_scheme_damps_in_both_directions() -> None:
    """A negative time step would amplify the small scales, and blow up."""
    jet = _jet()
    moved, left = _there_and_back(_model(jet), jet + _eddy())
    assert left < moved


def test_a_step_back_undoes_the_flux_and_reads_the_map_of_its_start() -> None:
    maps = InterpolatedForcing.from_data(
        jnp.array([0.0, BLOCK]),
        jnp.stack([jnp.asarray(_jet()), jnp.zeros(SHAPE)]),
    )
    flux = ConstantForcing(jnp.asarray(1e-7 * _eddy()))
    model = _model(_jet(), background=maps, flux=flux, scheme=None)
    start = SeaLevelQGState(sea_level=jnp.asarray(_jet() + _eddy()))
    later = model.step(start, BLOCK, t0=0.0)
    back = model.step_back(later, BLOCK, t0=BLOCK)
    moved = np.abs(np.asarray(later.sea_level - start.sea_level)).max()
    left = np.abs(np.asarray(back.sea_level - start.sea_level)).max()
    assert left < 0.02 * moved


@pytest.mark.parametrize("keep_volume", [False, True])
def test_a_pull_is_a_source_of_vorticity(keep_volume: bool) -> None:
    """(∇² − 1/L_d²) δη = −n/L_d² at every node that is free, and δη = 0 on the edge."""
    box = BaroclinicQG.create(
        **BOX,
        coriolis_parameter=F0,
        coriolis_gradient=0.0,
        num_layers=1,
        H=(SPEED**2 / GRAVITY,),
        g_prime=(GRAVITY,),
        keep_volume=keep_volume,
    )
    model = SeaLevelQG(box, ConstantForcing(jnp.zeros(SHAPE)))
    sea_level, weight = _eddy(), np.zeros(SHAPE)
    weight[4:16, 12] = 0.5
    target = weight * 0.3
    state = SeaLevelQGState(sea_level=jnp.asarray(sea_level))
    after = model.nudged(state, jnp.asarray(weight), jnp.asarray(target))
    change = np.asarray(after.sea_level) - sea_level
    laplacian = (
        change[2:, 1:-1]
        + change[:-2, 1:-1]
        + change[1:-1, 2:]
        + change[1:-1, :-2]
        - 4.0 * change[1:-1, 1:-1]
    ) / SIDE**2
    screening = (F0 / SPEED) ** 2
    source = laplacian - screening * change[1:-1, 1:-1]
    pull = (target - weight * sea_level)[1:-1, 1:-1]
    inside = (slice(1, -2), slice(1, -2))
    np.testing.assert_allclose(
        source[inside], -screening * pull[inside], atol=1e-10 * screening
    )
    np.testing.assert_allclose(change[0], 0.0, atol=1e-15)


def test_a_flux_computed_ahead_gives_the_same_run() -> None:
    model = _model(_jet())
    flux = wave_packet_forcing(
        model.domain,
        wavelengths=(2.0e5,),
        lifetime=lambda wavelength, centers: 4 * BLOCK,
        std=lambda wavelength, centers: 0.05,
        duration=5 * BLOCK,
        directions=2,
    )
    drawn = np.random.default_rng(0).normal(
        0.0, 0.05, flux.forcings[0].coeffs.stored.shape
    )
    flux = eqx.tree_at(lambda f: f.forcings[0].coeffs.stored, flux, jnp.asarray(drawn))
    model = _model(_jet(), flux=flux)
    ahead = model.sampled_at(BLOCK * jnp.arange(5.0))
    start = SeaLevelQGState(sea_level=jnp.asarray(_jet() + _eddy()))
    paths = [
        rollout(each, start, dt=BLOCK, n_steps=5).sea_level for each in (model, ahead)
    ]
    np.testing.assert_allclose(paths[1], paths[0], rtol=1e-12, atol=1e-13)
    assert float(jnp.abs(paths[0][-1] - start.sea_level).max()) > 0.01
    # nothing to compute ahead
    still = _model(_jet())
    assert still.sampled_at(BLOCK * jnp.arange(5.0)) is still
    assert model.sampled_at(jnp.zeros(1)) is model


def _moving_maps(count: int) -> tuple[InterpolatedForcing, np.ndarray]:
    """An eddy that drifts east in a jet, as one map per block."""
    maps = np.stack([_jet() + _eddy(east=2.0e5 + 8e3 * k) for k in range(count)])
    times = BLOCK * jnp.arange(count, dtype=float)
    return InterpolatedForcing.from_data(times, jnp.asarray(maps)), maps


def _held_run(share: float, count: int = 4) -> tuple[np.ndarray, np.ndarray]:
    background, maps = _moving_maps(count + 1)
    # a flux of the model itself is not part of QG
    model = _model(maps[0], background=background, flux=ConstantForcing(1e-7))
    flux = following_flux(model, n_blocks=count, dt=BLOCK, share=share)
    held = eqx.tree_at(lambda m: m.flux, model, flux)
    start = SeaLevelQGState(sea_level=jnp.asarray(maps[0]))
    path = rollout(held, start, dt=BLOCK, n_steps=count)
    return np.asarray(path.sea_level), maps


def test_a_model_held_all_the_way_returns_the_maps() -> None:
    path, maps = _held_run(1.0)
    np.testing.assert_allclose(path, maps[1:], atol=1e-12)


def test_a_model_held_none_of_the_way_is_free() -> None:
    path, maps = _held_run(0.0)
    background, _ = _moving_maps(5)
    free = _model(maps[0], background=background)
    start = SeaLevelQGState(sea_level=jnp.asarray(maps[0]))
    expected = rollout(free, start, dt=BLOCK, n_steps=4).sea_level
    np.testing.assert_allclose(path, expected, atol=1e-14)
    assert np.abs(path - maps[1:]).max() > 1e-3


def test_grad_of_a_held_run_with_respect_to_the_share() -> None:
    background, maps = _moving_maps(4)
    model = _model(maps[0], background=background)
    start = SeaLevelQGState(sea_level=jnp.asarray(_jet()))

    def end(share: Any) -> Any:
        flux = following_flux(model, n_blocks=3, dt=BLOCK, share=share)
        held = eqx.tree_at(
            lambda m: m.flux, model, flux, is_leaf=lambda leaf: leaf is None
        )
        path = rollout(held, start, dt=BLOCK, n_steps=3).sea_level
        return jnp.sum((path[-1] - maps[-1]) ** 2)

    step = 1e-5
    by_hand = (end(0.5 + step) - end(0.5 - step)) / (2 * step)
    slope = jax.grad(end)(0.5)
    assert float(slope) < 0.0
    # central differences: O(step²) and round-off over the step
    np.testing.assert_allclose(slope, by_hand, rtol=1e-6)


def test_holding_takes_two_blocks_or_more() -> None:
    with pytest.raises(ConfigurationError, match="two blocks"):
        following_flux(_model(_jet()), n_blocks=1, dt=BLOCK, share=0.5)


# --- a deep current ---

#: The Southern Ocean: L_d = 17 km, and a wave with 1/κ = 49 km.
SOUTH = {"coriolis_parameter": -1.117e-4, "wave_speed": 1.117e-4 * 17e3}
DAY = 86400.0


@pytest.mark.parametrize("scheme", [Upwind(3), None])
def test_no_current_is_the_run_without_one_to_the_bit(scheme: Any) -> None:
    settings = {"coriolis_gradient": 2e-11, "scheme": scheme}
    without = _model(_jet(), **settings)
    still = _model(_jet(), **settings, deep_current=(0.0, 0.0))
    start = _jet() + _eddy()
    assert without.deep_current is None
    np.testing.assert_array_equal(_step(still, start), _step(without, start))
    state = SeaLevelQGState(sea_level=jnp.asarray(start))
    back = [each.step_back(state, BLOCK, t0=BLOCK) for each in (still, without)]
    np.testing.assert_array_equal(back[0].sea_level, back[1].sea_level)


def _southern(nx: int, ny: int, cell: float, slope: float = 0.0, **changes: Any) -> Any:
    """A box, its x and y from the middle, and a map with the current ``slope``."""
    y, x = np.mgrid[: ny + 2, : nx + 2] * cell
    x, y = x - 0.5 * nx * cell, y - 0.5 * ny * cell
    # u = −(g/f₀) ∂η/∂y
    tilted = -slope * SOUTH["coriolis_parameter"] / GRAVITY * y
    model = SeaLevelQG.create(
        nx=nx,
        ny=ny,
        Lx=nx * cell,
        Ly=ny * cell,
        background=ConstantForcing(jnp.asarray(tilted)),
        substeps=6,
        **SOUTH,
        **changes,
    )
    return model, x, y, tilted


def test_a_weak_eddy_moves_with_the_deep_current() -> None:
    """At the full speed, though L_d is 17 km: 43 km east and 26 km south in 10 days."""
    current = (0.05, -0.03)
    model, x, y, _ = _southern(60, 60, 10e3, deep_current=current)

    def eddy(days: float) -> np.ndarray:
        east, north = (speed * days * DAY for speed in current)
        return 1e-4 * np.exp(-((x - east) ** 2 + (y - north) ** 2) / (2 * 60e3**2))

    start = SeaLevelQGState(sea_level=jnp.asarray(eddy(0.0)))
    end = np.asarray(rollout(model, start, dt=BLOCK, n_steps=40).sea_level[-1])
    moved = np.abs(eddy(10.0) - eddy(0.0)).max()
    # the third-order scheme on six cells per 60 km
    assert np.abs(end - eddy(10.0)).max() < 0.05 * moved
    centre = [float((end * axis).sum() / end.sum()) for axis in (x, y)]
    np.testing.assert_allclose(centre, [43.2e3, -25.92e3], rtol=0.01)


def _drifted(start: np.ndarray, cell: float, time: float, speed: Any) -> np.ndarray:
    """A sea level whose every wave has moved east at the speed of theory, by FFT."""
    ky, kx = (2.0 * np.pi * np.fft.fftfreq(size, cell) for size in start.shape)
    ky = ky[:, None]
    phase = np.exp(-1j * kx * speed(kx**2 + ky**2) * time)
    return np.fft.ifft2(np.fft.fft2(start) * phase).real


@pytest.mark.parametrize("current", [None, (0.025, 0.0)])
def test_a_wave_on_a_sloping_sea_level_moves_at_the_speed_of_theory(
    current: Any,
) -> None:
    """(U κ² − β) / (κ² + 1/L_d²), and U_b more, for a packet of waves of 300 km."""
    beta, slope = 1.47e-11, 0.3
    deep = 0.0 if current is None else current[0]

    def speed(squared: Any) -> Any:
        return (slope * squared - beta) / (squared + 1.0 / 17e3**2) + deep

    # 2.5 km/day for 1/κ = 49 km, where the current itself moves 26 km/day
    np.testing.assert_allclose(speed(49e3**-2) - deep, 0.02844, rtol=1e-3)
    model, x, y, tilted = _southern(
        160, 108, 7.5e3, slope, coriolis_gradient=beta, deep_current=current
    )
    packet = 1e-5 * np.exp(-(x**2 + y**2) / (2 * 130e3**2)) * np.cos(x / 49e3)
    start = SeaLevelQGState(sea_level=jnp.asarray(tilted + packet))
    days = 10
    end = rollout(model, start, dt=BLOCK, n_steps=4 * days).sea_level[-1] - tilted
    expected = _drifted(packet, 7.5e3, days * DAY, speed)
    change = np.abs(expected - packet).max()
    assert change > 0.4 * packet.max()
    # the differences of second order leave 4 % here, and 2 % on cells of 5 km
    assert np.abs(end - expected).max() < 0.05 * change


def test_a_current_to_the_north_makes_no_vorticity_at_rest() -> None:
    """What balances its β V is left out with it, so a flat sea stays flat."""
    model, *_, flat = _southern(
        20, 20, 10e3, coriolis_gradient=2e-11, deep_current=(0.02, 0.04)
    )
    end = model.step(SeaLevelQGState(sea_level=jnp.asarray(flat)), BLOCK).sea_level
    # a β V left in would raise about V β L_d² f₀/g Δt = 6e-5 m
    assert float(jnp.abs(end).max()) < 1e-15


def test_the_gradient_in_the_deep_current_matches_finite_differences() -> None:
    base = _model(_jet(), coriolis_gradient=2e-11, deep_current=(0.02, 0.01))
    start = SeaLevelQGState(sea_level=jnp.asarray(_jet() + _eddy()))

    @jax.jit
    def cost(current: jax.Array) -> jax.Array:
        model = eqx.tree_at(lambda m: m.deep_current, base, current)
        path = rollout(model, start, dt=BLOCK, n_steps=2).sea_level
        return jnp.sum((path[-1] - _jet() - _eddy(2.6e5, 1.8e5)) ** 2)

    at, step = jnp.array([0.02, 0.01]), 1e-5
    expected = [
        (cost(at + step * unit) - cost(at - step * unit)) / (2 * step)
        for unit in jnp.eye(2)
    ]
    assert np.abs(expected).min() > 1e-3
    # central differences: truncation and round-off meet near 1e-7
    np.testing.assert_allclose(jax.grad(cost)(at), expected, rtol=1e-5)


def test_the_flux_that_holds_the_maps_sees_the_current() -> None:
    background, maps = _moving_maps(4)
    model = _model(maps[0], background=background, deep_current=(0.1, 0.05))
    flux = following_flux(model, n_blocks=3, dt=BLOCK, share=1.0)
    held = eqx.tree_at(lambda m: m.flux, model, flux, is_leaf=lambda leaf: leaf is None)
    start = SeaLevelQGState(sea_level=jnp.asarray(maps[0]))
    path = rollout(held, start, dt=BLOCK, n_steps=3).sea_level
    np.testing.assert_allclose(path, maps[1:], atol=1e-12)
    still = _model(maps[0], background=background)
    other = following_flux(still, n_blocks=3, dt=BLOCK, share=1.0)
    apart = jnp.abs(flux(0.0, model.grid) - other(0.0, model.grid)).max()
    assert float(apart) * BLOCK > 1e-3


def test_rejects_a_current_across_land_or_with_one_component() -> None:
    state = SeaLevelQGState(sea_level=jnp.zeros(SHAPE))
    with pytest.raises(ConfigurationError, match="cross the land"):
        _model(np.zeros(SHAPE), mask=_island(), deep_current=(0.02, 0.0)).step(
            state, BLOCK
        )
    with pytest.raises(ConfigurationError, match="east, north"):
        _model(np.zeros(SHAPE), deep_current=0.02).step(state, BLOCK)


@pytest.mark.slow
def test_matrices_of_sines_and_stored_steps_change_no_result() -> None:
    """The step and its adjoint, against the FFT and the rerun blocks."""
    start = jnp.asarray(_jet() + _eddy())
    push = jnp.asarray(_eddy(3.0e5, 2.2e5))

    def run(**changes: Any) -> list[np.ndarray]:
        # with an upwind scheme, a current that is zero to rounding picks the side,
        # and with it the gradient
        model = _model(_jet(), coriolis_gradient=2e-11, scheme=None, **changes)
        assert (model.box.sines is not None) == ("sine_matrices" in changes)

        def later(sea_level: jax.Array) -> jax.Array:
            state = SeaLevelQGState(sea_level=sea_level)
            return model.step(state, BLOCK).sea_level

        @jax.jit
        def both(sea_level: jax.Array, push: jax.Array) -> tuple[jax.Array, jax.Array]:
            moved, pull = jax.vjp(later, sea_level)
            return moved, pull(push)[0]

        return [np.asarray(each) for each in both(start, push)]

    # rounding, which was 1e-14 when this was written
    for one, other in zip(run(recompute=False, sine_matrices=True), run(), strict=True):
        np.testing.assert_allclose(one, other, atol=1e-11 * np.abs(other).max())


def test_matrices_of_sines_need_walls() -> None:
    with pytest.raises(ConfigurationError, match="sine_matrices"):
        BaroclinicQG.create(
            nx=8, ny=8, poisson_bc="fft", keep_volume=False, sine_matrices=True
        )
