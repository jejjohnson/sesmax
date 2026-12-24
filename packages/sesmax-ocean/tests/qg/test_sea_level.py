"""The one-layer QG of the sea level, stepped in blocks between moving maps."""

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from gridax import Mask2D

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
)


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


@pytest.mark.parametrize("mask", [None, _island()], ids=["open", "island"])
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
    assert list(shown) == ["ssh"]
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
