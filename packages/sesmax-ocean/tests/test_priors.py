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
        ("q",),
    ),
    "multilayer_qg": lambda: (
        BaroclinicQG.create(
            **_BOX, n_layers=2, H=(400.0, 600.0), g_prime=(9.81, 0.025)
        ),
        BaroclinicQGState,
        2,
        ("q",),
    ),
    "reparam_multilayer_qg": lambda: (
        ReparameterizedQG.create(
            **_BOX, n_layers=2, H=(400.0, 600.0), g_prime=(9.81, 0.025)
        ),
        MultilayerSW2DState,
        2,
        ("h", "u", "v"),
    ),
    "nonlinear_swm": lambda: (
        NonlinearShallowWater2D.create(**_BOX),
        NonlinearSW2DState,
        None,
        ("h", "u", "v"),
    ),
    "multilayer_nonlinear_swm": lambda: (
        MultilayerShallowWater2D.create(
            **_BOX, n_layers=2, H=(400.0, 600.0), g_prime=(9.81, 0.025)
        ),
        MultilayerSW2DState,
        2,
        ("h", "u", "v"),
    ),
    "spherical_swm": lambda: (
        SphericalSWM.create(**_SPHERE),
        SphericalSWMState,
        None,
        ("h", "u", "v"),
    ),
    "spherical_qg": lambda: (
        SphericalQG.create(**_SPHERE),
        SphericalQGState,
        None,
        ("q",),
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


def test_a_field_at_rest_is_held_at_the_background() -> None:
    model = NonlinearShallowWater2D.create(**_BOX)
    rest = jnp.zeros((model.grid.Ny, model.grid.Nx))
    background = NonlinearSW2DState(h=rest + 100.0, u=rest, v=rest)
    std = ocean_priors(model, background)["state"].std
    assert std.u.item() == float(jnp.finfo(rest.dtype).eps)


def test_a_model_of_another_component_gets_none() -> None:
    model = Lorenz96.create(F=8.0)
    assert ocean_priors(model, L96State(x=jnp.ones(40))) == {}


@pytest.mark.slow
def test_the_prior_is_the_default_of_a_problem_and_a_fit_improves_on_it() -> None:
    problem = pytest.importorskip("sesmax_experiment.problem")
    with jax.enable_x64(True):
        model = BarotropicQG.create(**_BOX, lateral_viscosity=0.0, bottom_drag=0.0)
        truth = _random(BarotropicQGState, model, None, ("q",))
        truth = model.apply_boundary_conditions(
            dataclasses.replace(truth, q=1.0e-5 * (truth.q - 1.0))
        )
        noise = 2.0e-6 * jax.random.normal(jax.random.key(1), truth.q.shape)
        background = model.apply_boundary_conditions(
            BarotropicQGState(q=truth.q + noise)
        )
        window = problem.Window(dt=3600.0, n_steps=4)

        def operator(state: BarotropicQGState) -> jax.Array:
            return state.q[1:-1, 1:-1].ravel()

        truths = rollout(model, truth, dt=window.dt, n_steps=window.n_steps)
        trajectory = jax.vmap(operator)(truths)
        observations = problem.Observations(
            values=trajectory, std=1.0e-6, operator=operator
        )
        built = problem.Problem(
            model=model, state=background, window=window, observations=observations
        )
        unknowns = built.resolved_unknowns()
        assert unknowns["state"].mean.q is background.q
        result = problem.estimate(
            built,
            method=problem.Minimise(optx.BFGS(rtol=1e-8, atol=1e-8), posterior=False),
        )
        analysis = result.estimate["state"].q
        assert float(jnp.linalg.norm(analysis - truth.q)) < float(
            jnp.linalg.norm(background.q - truth.q)
        )
