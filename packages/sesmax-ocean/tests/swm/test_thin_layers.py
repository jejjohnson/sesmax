"""Layers that thin to almost nothing, over a shelf or at the surface (sesmax#448)."""

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import paramax
import pytest
from gridax import Mask2D
from gridax.schemes import Centred
from reference import float64

from sesmax_core.train import rollout
from sesmax_ocean._src.swm.thin_layers import resting_thickness
from sesmax_ocean.priors import ocean_priors
from sesmax_ocean.swm import (
    MultilayerShallowWater2D,
    MultilayerSW2DState,
    ThinLayers,
)


LAYERS = (400.0, 1100.0, 2500.0)
G_PRIME = (9.81, 0.025, 0.0125)
NX, NY = 16, 12
INSIDE = (..., slice(1, -1), slice(1, -1))


def _shelf(shallowest: float = 20.0) -> jax.Array:
    """A slope from 4000 m in the west to a shelf in the east, rough along it."""
    x = jnp.linspace(0.0, 1.0, NX + 2)
    rise = 0.5 * (1.0 + jnp.tanh((x - 0.55) / 0.12))
    rough = 1.0 - 0.1 * jax.random.uniform(jax.random.key(0), (NY + 2, NX + 2))
    return (4000.0 - shallowest) * jnp.clip(rise * rough * 1.05, 0.0, 1.0)


def _build(seabed: Any = None, **kwargs: Any) -> MultilayerShallowWater2D:
    given = {
        "nx": NX,
        "ny": NY,
        "Lx": 3.2e5,
        "Ly": 2.4e5,
        "H": LAYERS,
        "g_prime": G_PRIME,
        "bc": "wall",
        "seabed": seabed,
        "thin_layers": ThinLayers(),
    }
    return MultilayerShallowWater2D.create(**(given | kwargs))


def _stirred(model: MultilayerShallowWater2D, speed: float = 0.2) -> Any:
    """The layers at rest, with a random flow in each."""
    rest = eqx.filter_jit(model.at_rest)()
    flow = speed * jax.random.normal(jax.random.key(1), (2, *rest.thickness.shape))
    return model.apply_boundary_conditions(
        eqx.tree_at(
            lambda s: (s.zonal_velocity, s.meridional_velocity), rest, tuple(flow)
        )
    )


def _run(model: Any, state: Any, dt: float, n_steps: int) -> Any:
    """The state every tenth of a run."""
    return eqx.filter_jit(rollout)(
        model, state, dt=dt, n_steps=n_steps, save_every=n_steps // 10
    )


@pytest.mark.parametrize("bc", ["periodic", "wall"])
@pytest.mark.parametrize("thickness", [2.0, 10.0])
def test_layers_at_rest_over_a_shelf_stay_at_rest(bc: str, thickness: float) -> None:
    with float64():
        thin = ThinLayers(thickness=thickness)
        model = _build(_shelf(), bc=bc, thin_layers=thin)
        rest = eqx.filter_jit(model.at_rest)()
        vector_field = eqx.filter_jit(model.vector_field)
        tendency = vector_field(0.0, model.apply_boundary_conditions(rest))
        for leaf in jax.tree.leaves(tendency):
            assert float(jnp.abs(leaf).max()) < 1e-13
        # both lower layers have lost all but a part of h₀, and none is empty
        lower = rest.thickness[1:, 1:-1, -2]
        assert float(lower.min()) > 0.0 and float(lower.max()) < 0.6 * thickness
        # the surface of the 20 m of water has moved by millimetres
        surface = rest.thickness.sum(axis=0) + model.seabed - sum(LAYERS)
        assert float(jnp.abs(surface).max()) < 5e-3


def test_layers_at_rest_with_a_coast_stay_at_rest() -> None:
    with float64():
        wet = jnp.ones((NY + 2, NX + 2), dtype=bool).at[4:8, 11:14].set(False)
        seabed = jnp.where(wet, _shelf(), 0.0)
        model = _build(seabed, mask=Mask2D.from_mask(wet))
        rest = model.apply_boundary_conditions(eqx.filter_jit(model.at_rest)())
        for leaf in jax.tree.leaves(eqx.filter_jit(model.vector_field)(0.0, rest)):
            assert float(jnp.abs(leaf).max()) < 1e-13


@pytest.mark.parametrize("thin_layers", [None, ThinLayers()])
def test_layers_rest_over_a_frozen_seabed(thin_layers: ThinLayers | None) -> None:
    """The layers at rest are those of the plain model when paramax wraps a leaf."""
    model = _build(0.25 * _shelf(), thin_layers=thin_layers)
    frozen = eqx.tree_at(lambda m: m.seabed, model, replace_fn=paramax.non_trainable)
    np.testing.assert_array_equal(frozen.at_rest().thickness, model.at_rest().thickness)


def test_layers_with_room_rest_where_they_did() -> None:
    """Over a low seabed the thin layers change next to nothing."""
    with float64():
        seabed = 0.25 * _shelf()
        with_thin, without = _build(seabed), _build(seabed, thin_layers=None)
        np.testing.assert_allclose(
            with_thin.at_rest().thickness, without.at_rest().thickness, rtol=1e-6
        )
        # the flux of mass has the scheme on the same signal
        state = _stirred(without)
        fluxes = [
            model.vector_field(0.0, state).thickness for model in (with_thin, without)
        ]
        np.testing.assert_allclose(*fluxes, atol=1e-12)


def test_the_pressure_is_the_slope_of_the_energy() -> None:
    """∂ₜuₖ = −∂ₓ(δE/δhₖ) from rest, with the energy of the thin layers in E."""
    with float64():
        model = _build(_shelf(), bc="periodic")
        rest = model.at_rest()
        wave = 1.0 + 0.2 * jax.random.uniform(jax.random.key(2), rest.thickness.shape)
        state = eqx.tree_at(lambda s: s.thickness, rest, rest.thickness * wave)
        state = model.apply_boundary_conditions(state)

        def energy(thickness: jax.Array) -> jax.Array:
            changed = eqx.tree_at(lambda s: s.thickness, state, thickness)
            return model.diagnose(changed).total_energy

        # δE/δhₖ, from the energy the model reports
        pressure = jax.grad(energy)(state.thickness) / model.grid.area(at="T")
        slope = model.ops.difference(pressure, axis="x", src="T", dst="U")
        pushed = model.vector_field(0.0, state).zonal_velocity
        # off the edges, whose ghosts the energy does not have
        away = (..., slice(2, -2), slice(2, -2))
        np.testing.assert_allclose(pushed[away], -slope[away], rtol=1e-9, atol=1e-12)


def test_the_dynamics_do_no_work_on_a_flow_over_a_shelf() -> None:
    """dE/dt = Σ ∂E/∂x ∂ₜx = 0 without friction, at the held faces too."""
    with float64():
        thin = ThinLayers(friction=0.0)
        model = _build(_shelf(), bc="periodic", scheme=Centred(2), thin_layers=thin)
        state = _stirred(model, speed=1.0)
        faces = model._faces(state.thickness)
        assert float(faces["zonal_velocity"].opening[INSIDE].min()) < 0.1

        def energy(state: Any) -> jax.Array:
            filled = model.apply_boundary_conditions(state)
            return model.diagnose(filled).total_energy

        slopes = jax.grad(energy)(state)
        tendency = model.vector_field(0.0, state)
        work = jnp.stack(
            [
                (a * b)[INSIDE].sum(axis=0).ravel()
                for a, b in zip(
                    jax.tree.leaves(slopes), jax.tree.leaves(tendency), strict=True
                )
            ]
        )
        assert abs(float(work.sum())) < 1e-10 * float(jnp.abs(work).sum())


def test_a_flow_over_a_shelf_keeps_its_water_and_feeds_nothing() -> None:
    """A day without a wind: the energy falls, and no layer runs dry."""
    with float64():
        model = _build(_shelf())
        states = _run(model, _stirred(model), dt=30.0, n_steps=2880)
        assert float(states.thickness[INSIDE].min()) > 0.0
        diagnose = eqx.filter_jit(model.diagnose)
        report = eqx.filter_jit(eqx.filter_vmap(model.diagnose))(states)
        mass = np.asarray(report.mass)
        np.testing.assert_allclose(mass, np.broadcast_to(mass[0], mass.shape), 1e-12)
        still = float(diagnose(eqx.filter_jit(model.at_rest)()).total_energy)
        moving = np.asarray(report.total_energy) - still
    assert (moving > 0.0).all()
    assert (np.diff(moving) < 1e-3 * moving[0]).all(), moving


@pytest.mark.parametrize("seabed", [None, jnp.zeros((NY + 2, NX + 2))])
def test_a_lens_spreads_over_a_flat_bottom(seabed: Any) -> None:
    """The top layer starts as a lens 300 m thick with next to nothing around it."""
    with float64():
        model = _build(seabed, H=(400.0, 1100.0), g_prime=(9.81, 0.025), num_layers=2)
        x, y = jnp.meshgrid(jnp.arange(NX + 2), jnp.arange(NY + 2))
        lens = 300.0 * jnp.exp(-((x - 8.5) ** 2 + (y - 6.5) ** 2) / 4.0) + 3.0
        still = jnp.zeros((2, NY + 2, NX + 2))
        state = model.apply_boundary_conditions(
            MultilayerSW2DState(
                thickness=jnp.stack([lens, 1500.0 - lens]),
                zonal_velocity=still,
                meridional_velocity=still,
            )
        )
        states = _run(model, state, dt=60.0, n_steps=2880)
        top = states.thickness[:, 0, 1:-1, 1:-1]
        assert float(top.min()) > 0.0
        assert float(top[-1].max()) < 0.9 * float(lens.max())
        volume = np.asarray(top.sum(axis=(1, 2)))
        np.testing.assert_allclose(volume, volume[0], rtol=1e-12)


def test_the_wind_gives_the_water_its_stress() -> None:
    """Σₖ φₖ h̄ₖ ∂ₜuₖ = τ₀ τ, on the water that goes through, whatever the layers do."""
    with float64():
        model = _build(_shelf(), wind_amplitude=1e-4)
        state = _stirred(model)
        push = model.wind(0.0, state).zonal_velocity
        moving = model._faces(state.thickness)["zonal_velocity"].moving
        given = (moving * push).sum(axis=0)[1:-1, 1:-2]
        np.testing.assert_allclose(
            given, 1e-4 * model.wind_stress_x[1:-1, 1:-2], rtol=1e-12
        )
        # layers at their rest depths are pushed as without thin layers
        flat, plain = (
            _build(wind_amplitude=1e-4, thin_layers=thin)
            for thin in (ThinLayers(), None)
        )
        rest = plain.apply_boundary_conditions(plain.at_rest())
        np.testing.assert_allclose(
            flat.wind(0.0, rest).zonal_velocity[INSIDE],
            plain.wind(0.0, rest).zonal_velocity[INSIDE],
            rtol=1e-12,
        )


@pytest.mark.parametrize("x64", [True, False])
@pytest.mark.parametrize("thickness", [2.0, 10.0])
def test_the_layers_at_rest_are_found_at_any_depth(x64: bool, thickness: float) -> None:
    """From a pond to a trench, and under land above the sea."""
    with jax.enable_x64(x64):
        depths, g_prime = jnp.array(LAYERS), jnp.array(G_PRIME)
        water = jnp.concatenate([jnp.geomspace(5.0, 6000.0, 500), jnp.array([-500.0])])
        seabed = jnp.broadcast_to(sum(LAYERS) - water, (1, water.size))
        rest = resting_thickness(
            ThinLayers(thickness=thickness), seabed, depths, g_prime
        )
        assert float(rest.min()) > 0.0
        deep = np.asarray(rest)[:, 0, np.asarray(water) > 1600.0]
        np.testing.assert_allclose(deep[0], LAYERS[0], atol=0.1)
        np.testing.assert_allclose(deep[1], LAYERS[1], atol=0.1)


def test_a_film_rubs_and_thick_layers_do_not() -> None:
    """Σₖ hₖ Fₖ is what the seabed takes, and the friction only takes energy."""
    thin = ThinLayers(friction=1e-3)
    with float64():
        velocity = jax.random.normal(jax.random.key(3), (3, 50))
        thickness = 40.0 * jax.random.uniform(jax.random.key(4), (3, 50)) + 0.5
        force = thin.friction_force(velocity, thickness)
        bed = 1e-3 * jnp.clip(1.0 - thickness[-1] / 20.0, 0.0, 1.0) * velocity[-1]
        np.testing.assert_allclose(force.sum(axis=0), -bed, atol=1e-17)
        assert float((force * velocity).sum(axis=0).max()) <= 0.0
        assert not thin.friction_force(velocity, thickness + 20.0).any()


def test_no_face_carries_water_against_the_flow() -> None:
    """Over a slope where the interfaces have moved far from where they rest.

    An upwind flux of what is over the resting thickness turned round there, and
    emptied the film beside a deep cell in half a day.
    """
    with float64():
        model = _build(_shelf())
        rest = model.at_rest()
        moved = jax.random.uniform(
            jax.random.key(5), rest.thickness.shape, minval=0.02, maxval=5.0
        )
        state = model.apply_boundary_conditions(
            eqx.tree_at(
                lambda s: (s.thickness, s.zonal_velocity),
                rest,
                (rest.thickness * moved, jnp.ones_like(moved)),
            )
        )
        change = model.vector_field(0.0, state).thickness[INSIDE]
        # none comes through the western wall, so F = −Σ ∂ₜh Δx at each eastern face
        flux = -jnp.cumsum(change, axis=-1)[..., :-1] * model.grid.spacing("x")
        h = state.thickness[INSIDE]
        thinner = jnp.minimum(h[..., :-1], h[..., 1:])
        assert float(flux.min()) > -1e-9
        # no more than twice what a held face lets through, 10 times its thinner cell
        assert (flux <= 20.0 * thinner + 1e-9).all()


@pytest.mark.slow
def test_gradient_through_a_run_over_a_shelf() -> None:
    """∂(Σ u²)/∂τ₀, through layers that are 1 m thick, against a difference."""
    with float64():
        model = _build(_shelf(), wind_amplitude=1e-4)
        state = model.apply_boundary_conditions(model.at_rest())

        @jax.jit
        def spun(amplitude: jax.Array) -> jax.Array:
            blown = eqx.tree_at(lambda m: m.params.wind_amplitude, model, amplitude)
            ends = rollout(blown, state, dt=60.0, n_steps=60, save_every=60)
            return (ends.zonal_velocity**2).sum()

        slope = float(jax.grad(spun)(jnp.asarray(1e-4)))
        step = 1e-8
        rise = float(spun(jnp.asarray(1e-4 + step)) - spun(jnp.asarray(1e-4 - step)))
    assert slope > 0.0
    assert slope == pytest.approx(rise / (2.0 * step), rel=1e-4)


def test_the_shelf_is_no_spread_of_the_thickness() -> None:
    """The prior's scale is that of the interfaces, not of the layers cut off."""
    with float64():
        model = _build(_shelf())
        state = _stirred(model)
        spread = np.asarray(ocean_priors(model, state)["state"].std.thickness)
    # a cut layer is off its flat interface by h₀ at most
    assert (spread < model.thin_layers.thickness).all()
