"""The priors the ocean registers: one Gaussian on each model's initial state.

``ocean_priors`` centres the prior on the background and scales each field by
its own spread; the ocean's component registers it, so an experiment's
``Problem`` without ``unknowns`` estimates the state of an ocean model.
"""

from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import optimistix as optx
import pytest
from gridax import Mask2D

from sesmax_core.train import rollout
from sesmax_ocean._src.component import COMPONENT
from sesmax_ocean.priors import ocean_priors
from sesmax_ocean.qg import (
    BaroclinicQG,
    BaroclinicQGState,
    BarotropicQG,
    BarotropicQGState,
    ReparameterizedQG,
)
from sesmax_ocean.spherical import (
    SphericalQG,
    SphericalQGState,
    SphericalSWM,
    SphericalSWMState,
)
from sesmax_ocean.swm import (
    MultilayerShallowWater2D,
    MultilayerSW2DState,
    NonlinearShallowWater2D,
    NonlinearSW2DState,
)
from sesmax_param import Gaussian
from sesmax_testing import L96State, Lorenz96


_BOX = {"nx": 8, "ny": 8}
_SPHERE = {"nx": 8, "ny": 6}


def _random(state_class, model, layers: int | None, names: tuple[str, ...]):
    """A state of ``state_class`` whose every field has a spread."""
    shape = (model.grid.Ny, model.grid.Nx)
    if layers is not None:
        shape = (layers, *shape)
    keys = jax.random.split(jax.random.key(0), len(names))
    fields = {
        name: 1.0 + jax.random.normal(key, shape)
        for name, key in zip(names, keys, strict=True)
    }
    return state_class(**fields)


CASES = {
    "barotropic_qg": lambda: (
        BarotropicQG.create(**_BOX),
        BarotropicQGState,
        None,
        ("potential_vorticity",),
    ),
    "multilayer_qg": lambda: (
        BaroclinicQG.create(
            **_BOX, num_layers=2, H=(400.0, 600.0), g_prime=(9.81, 0.025)
        ),
        BaroclinicQGState,
        2,
        ("potential_vorticity",),
    ),
    "reparam_multilayer_qg": lambda: (
        ReparameterizedQG.create(
            **_BOX, num_layers=2, H=(400.0, 600.0), g_prime=(9.81, 0.025)
        ),
        MultilayerSW2DState,
        2,
        ("thickness", "zonal_velocity", "meridional_velocity"),
    ),
    "nonlinear_swm": lambda: (
        NonlinearShallowWater2D.create(**_BOX),
        NonlinearSW2DState,
        None,
        ("thickness", "zonal_velocity", "meridional_velocity"),
    ),
    "multilayer_nonlinear_swm": lambda: (
        MultilayerShallowWater2D.create(
            **_BOX, num_layers=2, H=(400.0, 600.0), g_prime=(9.81, 0.025)
        ),
        MultilayerSW2DState,
        2,
        ("thickness", "zonal_velocity", "meridional_velocity"),
    ),
    "spherical_swm": lambda: (
        SphericalSWM.create(**_SPHERE),
        SphericalSWMState,
        None,
        ("thickness", "zonal_velocity", "meridional_velocity"),
    ),
    "spherical_qg": lambda: (
        SphericalQG.create(**_SPHERE),
        SphericalQGState,
        None,
        ("potential_vorticity",),
    ),
}


#: The cases whose models take over a second to build (a vertical-mode
#: decomposition, a spherical grid).
_SLOW = {"multilayer_qg", "reparam_multilayer_qg", "spherical_swm"}


@pytest.mark.parametrize(
    "name",
    [
        pytest.param(name, marks=pytest.mark.slow) if name in _SLOW else name
        for name in CASES
    ],
)
def test_a_gaussian_centred_on_the_background_for_every_model(name: str) -> None:
    model, state_class, layers, names = CASES[name]()
    background = _random(state_class, model, layers, names)
    priors = ocean_priors(model, background)
    assert set(priors) == {"state"}
    prior = priors["state"]
    assert isinstance(prior, Gaussian)
    for field in names:
        mean = getattr(prior.mean, field)
        std = getattr(prior.std, field)
        np.testing.assert_array_equal(mean, getattr(background, field))
        # One scale per layer, the field's spread over its interior.
        assert std.shape == ((layers,) if layers else ()) + (1, 1)
        interior = np.asarray(getattr(background, field))[..., 1:-1, 1:-1]
        np.testing.assert_allclose(
            np.squeeze(std, (-2, -1)), interior.std(axis=(-2, -1)), rtol=1e-6
        )


def test_the_models_of_the_component_are_all_covered() -> None:
    assert set(CASES) == set(COMPONENT.models)
    assert COMPONENT.priors is ocean_priors


def _at_rest() -> tuple[NonlinearShallowWater2D, NonlinearSW2DState]:
    model = NonlinearShallowWater2D.create(**_BOX)
    rest = jnp.zeros((model.grid.Ny, model.grid.Nx))
    h = 100.0 + jax.random.normal(jax.random.key(0), rest.shape)
    return model, NonlinearSW2DState(
        thickness=h, zonal_velocity=rest, meridional_velocity=rest
    )


def test_a_field_at_rest_is_refused() -> None:
    model, background = _at_rest()
    with pytest.raises(ValueError, match=r"'zonal_velocity' has no spread.*scales="):
        ocean_priors(model, background)


def test_a_given_scale_replaces_the_derived_one() -> None:
    model, background = _at_rest()
    std = ocean_priors(
        model, background, scales={"zonal_velocity": 0.1, "meridional_velocity": 0.2}
    )["state"].std
    assert std.zonal_velocity.shape == std.thickness.shape == (1, 1)
    assert std.zonal_velocity.item() == pytest.approx(0.1)
    assert std.meridional_velocity.item() == pytest.approx(0.2)
    interior = np.asarray(background.thickness)[1:-1, 1:-1]
    assert std.thickness.item() == pytest.approx(interior.std(), rel=1e-6)


def test_a_scale_for_a_field_the_state_lacks_is_refused() -> None:
    model, background = _at_rest()
    with pytest.raises(ValueError, match="'w'"):
        ocean_priors(
            model,
            background,
            scales={"zonal_velocity": 0.1, "meridional_velocity": 0.1, "w": 1.0},
        )


def test_inside_a_trace_the_check_is_left_to_the_concrete_call() -> None:
    # A Problem may build its priors again inside a traced solve; the spread is
    # not known there, so the refusal is made where the values are concrete.
    model, background = _at_rest()
    std = jax.jit(lambda b: ocean_priors(model, b)["state"].std)(background)
    assert std.zonal_velocity.item() == 0.0


def test_with_a_mask_the_spread_is_over_the_wet_cells() -> None:
    wet = np.ones((10, 10), dtype=bool)
    wet[[0, -1], :] = wet[:, [0, -1]] = False
    wet[4:6, 3:7] = False
    mask = Mask2D.from_mask(wet)
    model = NonlinearShallowWater2D.create(**_BOX, mask=mask)
    noise = jax.random.normal(jax.random.key(0), wet.shape)
    # Land holds a value far from the ocean's, which would dominate the spread.
    h = jnp.where(wet, 100.0 + noise, 1.0e4)
    background = NonlinearSW2DState(
        thickness=h, zonal_velocity=noise, meridional_velocity=noise
    )
    std = ocean_priors(model, background)["state"].std
    interior = np.asarray(h)[1:-1, 1:-1][wet[1:-1, 1:-1]]
    assert std.thickness.item() == pytest.approx(interior.std(), rel=1e-6)
    np.testing.assert_array_less(std.thickness, 10.0)


@pytest.mark.parametrize("model_class", [NonlinearShallowWater2D, SphericalSWM])
def test_the_relief_of_the_seabed_is_no_spread_of_the_thickness(model_class) -> None:
    """The scale of h is that of the surface, over a mountain as over a plain."""
    state_class = (
        SphericalSWMState if model_class is SphericalSWM else NonlinearSW2DState
    )
    with jax.enable_x64(True):
        relief = 500.0 * jax.random.uniform(jax.random.key(0), (8, 10))
        wave = 0.1 * jax.random.normal(jax.random.key(1), (8, 10))
        scales = []
        for seabed in (None, relief):
            model = model_class.create(nx=8, ny=6, mean_depth=1000.0, seabed=seabed)
            b = 0.0 if model.seabed is None else model.seabed
            state = state_class(
                thickness=1000.0 + wave - b,
                zonal_velocity=wave,
                meridional_velocity=wave,
            )
            scales.append(ocean_priors(model, state)["state"].std.thickness)
        np.testing.assert_allclose(scales[1], scales[0], rtol=1e-9)


def test_the_seabed_is_under_the_lowest_layer_of_the_prior_only() -> None:
    with jax.enable_x64(True):
        relief = 500.0 * jax.random.uniform(jax.random.key(0), (10, 10))
        model = MultilayerShallowWater2D.create(**_BOX, seabed=relief)
        wave = 0.1 * jax.random.normal(jax.random.key(1), (3, 10, 10))
        rest = wave + model.strat.H[:, None, None]
        state = MultilayerSW2DState(
            thickness=rest.at[-1].add(-model.seabed),
            zonal_velocity=wave,
            meridional_velocity=wave,
        )
        std = ocean_priors(model, state)["state"].std
        np.testing.assert_allclose(std.thickness, std.zonal_velocity, rtol=1e-9)


def test_a_model_of_another_component_gets_none() -> None:
    model = Lorenz96.create(F=8.0)
    assert ocean_priors(model, L96State(x=jnp.ones(40))) == {}


@pytest.mark.slow
def test_the_prior_is_the_default_of_a_problem_and_a_fit_improves_on_it() -> None:
    problem = pytest.importorskip("sesmax_experiment.problem")
    with jax.enable_x64(True):
        model = BarotropicQG.create(**_BOX, lateral_viscosity=0.0, bottom_drag=0.0)
        truth = _random(BarotropicQGState, model, None, ("potential_vorticity",))
        truth = model.apply_boundary_conditions(
            dataclasses.replace(
                truth, potential_vorticity=1.0e-5 * (truth.potential_vorticity - 1.0)
            )
        )
        noise = 2.0e-6 * jax.random.normal(
            jax.random.key(1), truth.potential_vorticity.shape
        )
        background = model.apply_boundary_conditions(
            BarotropicQGState(potential_vorticity=truth.potential_vorticity + noise)
        )
        window = problem.TimeWindow(dt=3600.0, n_steps=4)

        def operator(state: BarotropicQGState) -> jax.Array:
            return state.potential_vorticity[1:-1, 1:-1].ravel()

        truths = rollout(model, truth, dt=window.dt, n_steps=window.n_steps)
        trajectory = jax.vmap(operator)(truths)
        observations = problem.Observations(
            values=trajectory, std=1.0e-6, operator=operator
        )
        built = problem.Problem(
            model=model, state=background, window=window, observations=observations
        )
        unknowns = built.resolved_unknowns()
        assert (
            unknowns["state"].mean.potential_vorticity is background.potential_vorticity
        )
        result = problem.estimate(
            built,
            method=problem.Minimise(optx.BFGS(rtol=1e-8, atol=1e-8), posterior=False),
        )
        analysis = result.estimate["state"].potential_vorticity
        assert float(jnp.linalg.norm(analysis - truth.potential_vorticity)) < float(
            jnp.linalg.norm(background.potential_vorticity - truth.potential_vorticity)
        )
