"""The seabed under the shallow-water models (sesmax#465).

The three models, in a box and on the sphere, over a seamount or a step.
"""

from __future__ import annotations

from typing import Any

import einx
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from gridax import CartesianCGrid2D, Mask2D
from gridax.schemes import Centred
from reference import float64

from sesmax_core.train import rollout
from sesmax_ocean.eval import geostrophic_imbalance
from sesmax_ocean.initial_conditions import gaussian_mountain
from sesmax_ocean.observables import ocean_observables
from sesmax_ocean.spherical import SphericalSWM, SphericalSWMState
from sesmax_ocean.swm import (
    MultilayerShallowWater2D,
    MultilayerSW2DState,
    NonlinearShallowWater2D,
    NonlinearSW2DState,
)


DEPTH = 4000.0
LAYERS = (400.0, 1100.0, 2500.0)
INTERIOR = (..., slice(1, -1), slice(1, -1))
MODELS = ["nonlinear", "multilayer", "spherical"]
CASES = [
    ("nonlinear", {"bc": "periodic"}),
    ("nonlinear", {"bc": "wall"}),
    ("multilayer", {"bc": "periodic"}),
    ("multilayer", {"bc": "wall"}),
    ("spherical", {}),
]


def _seamount(nx: int = 16, ny: int = 12, height: float = 1000.0) -> jax.Array:
    """A seamount off the middle, with its ghost ring left at zero."""
    grid = CartesianCGrid2D.from_interior(nx, ny, 1.0e6, 1.0e6)
    b = gaussian_mountain(grid, height=height, center=(3.0e5, 6.0e5), width=2.0e5)
    return jnp.zeros_like(b).at[INTERIOR].set(b[INTERIOR])


def _build(name: str, seabed: Any, **kwargs: Any) -> Any:
    kwargs = {"nx": 16, "ny": 12, "seabed": seabed} | kwargs
    if name == "nonlinear":
        return NonlinearShallowWater2D.create(mean_depth=DEPTH, **kwargs)
    if name == "multilayer":
        return MultilayerShallowWater2D.create(H=LAYERS, **kwargs)
    return SphericalSWM.create(mean_depth=DEPTH, **kwargs)


def _at_rest(model: Any, surface: Any = 0.0) -> Any:
    """No flow, under a surface at the height ``surface`` above its rest (m)."""
    b = 0.0 if model.seabed is None else model.seabed
    if isinstance(model, MultilayerShallowWater2D):
        h = einx.id(
            "layer -> layer y x", model.strat.H, y=model.grid.Ny, x=model.grid.Nx
        )
        h = h.at[-1].add(-b).at[0].add(surface)
        kind: Any = MultilayerSW2DState
    else:
        h = jnp.full(model.grid.shape, DEPTH) - b + surface
        spherical = isinstance(model, SphericalSWM)
        kind = SphericalSWMState if spherical else NonlinearSW2DState
    still = jnp.zeros_like(h)
    state = kind(thickness=h, zonal_velocity=still, meridional_velocity=still)
    return model.apply_boundary_conditions(state)


def _wave(model: Any) -> jax.Array:
    """A surface that slopes everywhere (m)."""
    rows, columns = jnp.arange(model.grid.Ny), jnp.arange(model.grid.Nx)
    return jnp.sin(0.7 * rows)[:, None] * jnp.cos(0.4 * columns)[None, :]


@pytest.mark.parametrize(("name", "kwargs"), CASES)
def test_a_sea_at_rest_stays_at_rest(name: str, kwargs: dict[str, Any]) -> None:
    """The seabed is given with an unfilled ring, which the model has to fill."""
    with float64():
        model = _build(name, _seamount(), **kwargs)
        tendency = model.vector_field(0.0, _at_rest(model))
        # g (h + b) is 4e4 m² s⁻², so its rounding over 6e4 m is 1e-16 m s⁻²
        for leaf in jax.tree.leaves(tendency):
            assert float(jnp.abs(leaf).max()) < 1e-14


@pytest.mark.parametrize("name", MODELS)
def test_a_sea_at_rest_with_a_coast_stays_at_rest(name: str) -> None:
    with float64():
        wet = jnp.ones((14, 18), dtype=bool).at[4:8, 9:13].set(False)
        walls = {} if name == "spherical" else {"bc": "wall"}
        seabed = jnp.where(wet, _seamount(), 0.0)
        model = _build(name, seabed, mask=Mask2D.from_mask(wet), **walls)
        tendency = model.vector_field(0.0, _at_rest(model))
        for leaf in jax.tree.leaves(tendency):
            assert float(jnp.abs(leaf).max()) < 1e-14


@pytest.mark.parametrize("name", MODELS)
def test_a_seabed_of_zero_pushes_as_a_flat_bottom_does(name: str) -> None:
    """Bit for bit, from rest. A flow turns by another scheme over a seabed."""
    flat = _build(name, None)
    zero = _build(name, jnp.zeros((14, 18)))
    state = _at_rest(flat, surface=_wave(flat))
    pushed = [model.vector_field(0.0, state) for model in (flat, zero)]
    shown = [model.diagnose(state) for model in (flat, zero)]
    for left, right in (pushed, shown):
        for a, b in zip(jax.tree.leaves(left), jax.tree.leaves(right), strict=True):
            np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("name", ["nonlinear", "multilayer"])
def test_turning_does_no_work_over_a_rough_seabed(name: str) -> None:
    """Σ h̄u · q(h̄v)‾ − h̄v · q(h̄u)‾ = 0, however q jumps from cell to cell.

    With the averages taken first, as over a flat bottom, it is not, and a wave
    over a real basin grew fourteen times in 60 days.
    """
    with float64():
        height = 2400.0 if name == "multilayer" else 3900.0
        seabed = height * jax.random.uniform(jax.random.key(0), (14, 18))
        model = _build(name, seabed, bc="periodic")
        rest = _at_rest(model)
        speeds = jax.random.normal(jax.random.key(1), (2, *rest.thickness.shape))
        state = model.apply_boundary_conditions(
            eqx.tree_at(
                lambda s: (s.zonal_velocity, s.meridional_velocity),
                rest,
                tuple(speeds),
            )
        )

        def work(model: Any) -> tuple[float, float]:
            """The work of the rotation, and the sum of its absolute parts."""
            fast = eqx.tree_at(
                lambda m: m.consts.coriolis_parameter, model, jnp.asarray(1.0)
            )
            # the part of the tendency that f makes, which is linear in f
            ends = [m.vector_field(0.0, state) for m in (fast, model)]
            turn = jax.tree.map(lambda a, b: a - b, *ends)
            parts = [
                model.ops.interpolate(state.thickness, src="T", dst=point)
                * getattr(state, key)
                * getattr(turn, key)
                for point, key in (
                    ("U", "zonal_velocity"),
                    ("V", "meridional_velocity"),
                )
            ]
            inside = jnp.stack(parts)[..., 1:-1, 1:-1]
            return float(inside.sum()), float(jnp.abs(inside).sum())

        net, total = work(model)
    assert total > 0.0
    assert abs(net) < 1e-12 * total


@pytest.mark.parametrize("name", MODELS)
def test_the_pressure_is_the_slope_of_the_energy(name: str) -> None:
    """∂ₜuₖ = −∂ₓ(δE/δhₖ) from rest, which is what keeps E."""
    with float64():
        model = _build(name, _seamount())
        state = _at_rest(model, surface=_wave(model))

        def energy(thickness: jax.Array) -> jax.Array:
            changed = eqx.tree_at(lambda s: s.thickness, state, thickness)
            return model.diagnose(changed).invariants()["total_energy"]

        # δE/δhₖ, from the energy the model reports
        area = model.grid.area(at="T")
        pressure = jax.grad(energy)(state.thickness) / area
        pushed = model.vector_field(0.0, state)
        for axis, point, field in (
            ("x", "U", pushed.zonal_velocity),
            ("y", "V", pushed.meridional_velocity),
        ):
            slope = model.ops.difference(pressure, axis=axis, src="T", dst=point)
            # off the edges, whose ghosts the energy does not have
            away = (..., slice(2, -2), slice(2, -2))
            np.testing.assert_allclose(field[away], -slope[away], atol=1e-13)
            assert float(jnp.abs(field[away]).max()) > 1e-6


@pytest.mark.parametrize("name", MODELS)
def test_a_rough_seabed_feeds_no_flow(name: str) -> None:
    """An upwind flux of h, in place of h + b, grows a wave without end.

    It smears the seabed, so the flux of mass is not the h̄ u that the pressure
    works on. The real Mediterranean blew up of it in 60 hours.
    """
    height = 2400.0 if name == "multilayer" else 3900.0
    shape = {} if name == "spherical" else {"Lx": 8.0e5, "Ly": 6.0e5}
    with float64():
        seabed = height * jax.random.uniform(jax.random.key(0), (14, 18))
        model = _build(name, seabed, **shape)
        state = _at_rest(model, surface=0.01 * _wave(model))
        ends = eqx.filter_jit(rollout)(
            model, state, dt=100.0, n_steps=4320, save_every=4320
        )
        fastest = float(jnp.abs(ends.zonal_velocity).max())
    # after 5 days, u = η √(g / h) of a wave of 1 cm in the shallowest water, 100 m
    assert 0.0 < fastest < 0.01 * np.sqrt(9.81 / 100.0)


def _channel(depths: np.ndarray, length: float) -> NonlinearShallowWater2D:
    """A closed channel along x, without rotation, over the depths of its cells."""
    seabed = jnp.pad(jnp.asarray(depths[0] - depths), 1)
    return NonlinearShallowWater2D.create(
        nx=depths.size,
        ny=4,
        Lx=length,
        Ly=length,
        mean_depth=float(depths[0]),
        coriolis_parameter=0.0,
        bc="wall",
        scheme=Centred(2),
        seabed=jnp.broadcast_to(seabed, (6, depths.size + 2)),
    )


def _pulse(
    model: NonlinearShallowWater2D, middle: float, width: float, crest: float = 0.01
) -> Any:
    """A wave ``crest`` high (m) that travels east in water ``mean_depth`` deep."""
    grid, depth = model.grid, float(model.consts.mean_depth)
    x = np.arange(grid.Nx) - 0.5
    speed = np.sqrt(float(model.consts.gravity) * depth)

    def shape(x: np.ndarray) -> np.ndarray:
        return crest * np.exp(-(((x - middle) / width) ** 2) / 2)

    surface = np.broadcast_to(shape(x), grid.shape)
    # u = c η / H, half a cell east of the thickness
    flow = np.broadcast_to(speed / depth * shape(x + 0.5), grid.shape)
    return model.apply_boundary_conditions(
        NonlinearSW2DState(
            thickness=depth - model.seabed + surface,
            zonal_velocity=jnp.asarray(flow),
            meridional_velocity=jnp.zeros(grid.shape),
        )
    )


def test_a_wave_grows_over_a_step_in_depth() -> None:
    """The wave that passes is 2 c₁ / (c₁ + c₂) high, the one that turns back
    (c₁ − c₂) / (c₁ + c₂), with c = √(g H) on each side (Lamb 1932, § 176)."""
    with float64():
        cells, step = 400, 200
        depths = np.where(np.arange(cells) < step, 4000.0, 1000.0)
        model = _channel(depths, length=4.0e6)
        state = _pulse(model, middle=120.0, width=12.0)
        c1, c2 = np.sqrt(9.81 * 4000.0), np.sqrt(9.81 * 1000.0)
        # the crest is 80 cells short of the step, and is left to run 80 cells on
        end = 80 * 1.0e4 / c1 + 80 * 1.0e4 / c2
        steps = int(np.ceil(end / 20.0))
        final = model.integrate(
            state, t0=0.0, t1=end, dt=end / steps, max_steps=None
        ).ys.thickness[-1]
        surface = np.asarray(final + model.seabed - 4000.0)[2, 1:-1]
    shallow, deep = surface[step + 5 :], surface[: step - 5]
    # the pulse is 12 cells wide, 6 on the shelf: the grid holds its height to 1 %
    assert shallow.max() / 0.01 == pytest.approx(2 * c1 / (c1 + c2), rel=0.01)
    assert deep.max() / 0.01 == pytest.approx((c1 - c2) / (c1 + c2), rel=0.01)
    assert abs(int(shallow.argmax()) + 5 - 80) <= 1


def test_the_energy_is_kept_over_a_slope_to_the_order_of_the_step() -> None:
    """In a channel nothing turns, so only the time step loses energy."""
    with float64():
        cells = 32
        depths = 4000.0 - 2500.0 * np.sin(np.pi * np.arange(cells) / cells) ** 2
        model = _channel(depths, length=3.2e5)
        state = _pulse(model, middle=8.0, width=3.0, crest=10.0)

        def energy(state: Any) -> float:
            return float(model.diagnose(state).energy)

        still = eqx.tree_at(
            lambda s: s.zonal_velocity, state, replace_fn=jnp.zeros_like
        )
        kinetic = energy(state) - energy(still)
        drift = []
        for steps in (40, 80):
            end = model.integrate(state, t0=0.0, t1=2000.0, dt=2000.0 / steps).ys
            last = jax.tree.map(lambda leaf: leaf[-1], end)
            drift.append(abs(energy(last) - energy(state)) / kinetic)
    # the solver is of fifth order; the sums round at 1e-9 of the kinetic energy
    assert drift[0] < 1e-3, drift
    assert drift[1] < drift[0] / 16, drift


def test_gradient_of_the_surface_with_respect_to_the_seabed() -> None:
    """∂η/∂b, through a run, against a central difference."""
    with float64():
        # upwind faces switch with the flow, and have no derivative at rest
        model = _build("nonlinear", _seamount(), bc="wall", scheme=Centred(2))
        state = _at_rest(model, surface=_wave(model))

        @jax.jit
        def height(lift: jax.Array) -> jax.Array:
            """η at one point after 10 minutes, with one cell of seabed lifted."""
            seabed = model.seabed.at[6, 6].add(lift)
            changed = eqx.tree_at(lambda m: m.seabed, model, seabed)
            end = rollout(changed, state, dt=120.0, n_steps=5, save_every=5)
            end = jax.tree.map(lambda leaf: leaf[-1], end)
            return end.thickness[6, 9] + seabed[6, 9]

        slope = float(jax.grad(height)(jnp.asarray(0.0)))
        difference = float(height(jnp.asarray(1.0)) - height(jnp.asarray(-1.0))) / 2.0
    assert slope != 0.0
    # the run is close to linear in a lift of 1 m, of 4000
    assert slope == pytest.approx(difference, rel=1e-5)


@pytest.mark.parametrize("name", MODELS)
def test_the_sea_surface_is_flat_over_a_seamount(name: str) -> None:
    """The height an altimeter sees is h + b − H, not the thickness."""
    with float64():
        model = _build(name, _seamount())
        ssh = ocean_observables(model)["ssh"].read(_at_rest(model, surface=0.5))
        np.testing.assert_allclose(ssh.data, 0.5, atol=1e-10)


def test_a_sea_at_rest_over_a_seamount_is_in_balance() -> None:
    model = _build("nonlinear", _seamount())
    assert float(geostrophic_imbalance(model, _at_rest(model))) == 0.0


@pytest.mark.parametrize("name", MODELS)
def test_a_seabed_of_another_shape_is_refused(name: str) -> None:
    with pytest.raises(ValueError, match=r"seabed has shape \(12, 16\)"):
        _build(name, jnp.zeros((12, 16)))


def test_a_layer_over_a_deep_one_has_no_seabed() -> None:
    with pytest.raises(ValueError, match="feels no seabed"):
        NonlinearShallowWater2D.from_reduced_gravity(
            g_prime=0.025, H=400.0, nx=16, ny=12, seabed=_seamount()
        )
