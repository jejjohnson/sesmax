"""Unknowns named by path in the observation operator and its covariates (sesmax#323).

Lorenz-96 with 12 variables, five steps of 0.05, every second variable seen
through an instrument ``h(x) = gain x[::2] + shift``, whose ``gain`` is a
covariate. The observations are drawn without noise from a truth with
``shift = 0.3`` and ``gain = 1.2``, so the estimates are checked against the
truth to the tolerance of the minimiser.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import optimistix as optx
import pytest
from jaxtyping import Array

from sesmax_core import Covariates
from sesmax_experiment.problem import (
    Gaussian,
    Minimise,
    Observations,
    Problem,
    TimeWindow,
    estimate,
)
from sesmax_testing import L96State, Lorenz96


#: each test runs the window and compiles its cost, over a second
pytestmark = pytest.mark.slow

WINDOW = TimeWindow(dt=0.05, n_steps=5)
BFGS = Minimise(optx.BFGS(rtol=1e-10, atol=1e-10))
SHIFT = "observations.operator.shift"
GAIN = "observations.operator.covariates.fields.gain"


class Instrument(eqx.Module):
    """``h(x) = gain x[::2] + shift``, with the gain a covariate."""

    shift: Array
    covariates: Covariates

    def __call__(self, state: L96State) -> Array:
        return self.covariates("gain", 0.0) * state.x[::2] + self.shift


def _instrument(shift: float, gain: float) -> Instrument:
    return Instrument(jnp.asarray(shift), Covariates({"gain": jnp.asarray(gain)}))


def _problem(unknowns, shift: float = 0.0, gain: float = 1.0) -> Problem:
    """A problem whose observations come from the true instrument, without noise."""
    model = Lorenz96.create(F=8.0)
    state = L96State(x=8.0 + jnp.sin(jnp.arange(12.0)))
    seen = jax.vmap(_instrument(0.3, 1.2))(WINDOW.run(model, state))
    observations = Observations(values=seen, std=0.1, operator=_instrument(shift, gain))
    return Problem(
        model=model,
        state=state,
        window=WINDOW,
        observations=observations,
        unknowns=unknowns,
    )


@pytest.fixture(autouse=True, scope="module")
def _float64():
    with jax.enable_x64(True):
        yield


def test_a_covariate_stays_known_unless_named():
    problem = _problem({SHIFT: Gaussian(0.0, 1.0)}, gain=1.2)
    assert problem.size == 1
    _, _, observations, _ = problem._placed(jnp.array([0.5]))
    assert float(observations.operator.shift) == pytest.approx(0.5)
    assert observations.operator.covariates.promoted == ()
    assert float(observations.operator.covariates.fields["gain"]) == 1.2


def test_a_named_covariate_is_promoted_and_reached_by_the_gradient():
    problem = _problem({GAIN: Gaussian(1.0, 0.5)})
    _, _, observations, _ = problem._placed(jnp.array([0.4]))
    assert observations.operator.covariates.promoted == ("gain",)
    assert float(observations.operator.covariates.fields["gain"]) == pytest.approx(1.2)
    assert float(jnp.abs(jax.grad(problem.cost)(jnp.array([0.0]))[0])) > 1.0


@pytest.mark.parametrize(
    "path",
    ["observations.operator.covariates", "observations.operator.covariates.fields"],
)
def test_a_path_to_all_the_covariates_is_refused(path):
    """It would promote nothing, so its control would get no gradient."""
    problem = _problem({path: Gaussian(1.0, 0.5)})
    with pytest.raises(ValueError, match="names a whole Covariates"):
        problem.cost(jnp.zeros(1))


def test_paths_into_the_operator_are_estimated_with_their_priors():
    """The shift and the gain come back from noise-free observations."""
    problem = _problem({SHIFT: Gaussian(0.0, 1.0), GAIN: Gaussian(1.0, 0.5)})
    result = estimate(problem, method=BFGS)
    assert bool(result.converged)
    assert float(result.estimate[SHIFT]) == pytest.approx(0.3, abs=1e-3)
    assert float(result.estimate[GAIN]) == pytest.approx(1.2, abs=1e-3)
    assert float(result.cost_end) < 1e-3 * float(result.cost_start)
