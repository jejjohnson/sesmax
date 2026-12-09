"""A masked Gaussian unknown that scatters its active cells onto the grid (sesmax#324).

Lorenz-96 with 12 variables whose forcing is a field, non-zero on five
cells only. The unknown holds one control per active cell, and the field is
exactly zero on the others.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import optimistix as optx
import pytest

from sesmax_experiment.problem import (
    Gaussian,
    MaskedGaussian,
    Minimise,
    Observations,
    Problem,
    TimeWindow,
    estimate,
)
from sesmax_param import priors, with_prior
from sesmax_testing import L96State, Lorenz96


ACTIVE = jnp.zeros(12, bool).at[jnp.array([0, 3, 4, 7, 10])].set(True)
TRUE_F = jnp.where(ACTIVE, 8.0 + 0.5 * jnp.arange(12.0) / 12, 0.0)
WINDOW = TimeWindow(dt=0.05, n_steps=5)
UNKNOWN = MaskedGaussian(mask=ACTIVE, prior=Gaussian(8.0, 1.0))

#: each test runs the window of the truth, over a second
pytestmark = pytest.mark.slow


@pytest.fixture(autouse=True, scope="module")
def _float64():
    with jax.enable_x64(True):
        yield


def _problem(model=None, unknowns=None) -> Problem:
    """Every variable seen at every step, without noise, from the true forcing."""
    truth = Lorenz96.create(F=TRUE_F)
    state = L96State(x=8.0 + jnp.sin(jnp.arange(12.0)))
    seen = WINDOW.run(truth, state).x
    return Problem(
        model=Lorenz96.create(F=jnp.zeros(12)) if model is None else model,
        state=state,
        window=WINDOW,
        observations=Observations(values=seen, std=0.01, operator=lambda s: s.x),
        unknowns={"params.F": UNKNOWN} if unknowns is None else unknowns,
    )


def test_one_control_per_active_cell_and_zero_elsewhere():
    problem = _problem()
    assert problem.size == 5
    field = problem.decode(jnp.arange(5.0))["params.F"]
    assert field.shape == (12,)
    assert jnp.all(field[~ACTIVE] == 0.0)
    assert jnp.allclose(field[ACTIVE], 8.0 + jnp.arange(5.0))


def test_the_gradient_has_the_length_of_the_active_cells():
    problem = _problem()
    gradient = jax.grad(problem.cost)(jnp.zeros(problem.size))
    assert gradient.shape == (5,)
    assert bool(jnp.all(jnp.isfinite(gradient)))


def test_the_mask_must_match_the_leaf():
    problem = _problem(
        unknowns={"params.F": MaskedGaussian(ACTIVE[:6], Gaussian(8.0, 1.0))}
    )
    with pytest.raises(ValueError, match=r"mask of the unknown 'params\.F'"):
        problem.decode(jnp.zeros(3))


def test_the_prior_on_the_leaf_is_the_default_unknown():
    model = eqx.tree_at(
        lambda m: m.params.F, Lorenz96.create(F=8.0), with_prior(jnp.zeros(12), UNKNOWN)
    )
    assert eqx.tree_equal(priors(model)["params.F"], UNKNOWN)
    problem = _problem(model=model, unknowns=None)
    assert problem.size == 5
    moved, _ = problem.apply(jnp.ones(5))
    assert jnp.all(moved.params.F.stored[~ACTIVE] == 0.0)
    assert jnp.allclose(moved.params.F.stored[ACTIVE], 9.0)


def test_the_forcing_on_the_active_cells_comes_back():
    """Noise-free with sigma_eps = 0.01, so the prior N(8, 1) pulls by under 1e-3."""
    result = estimate(_problem(), method=Minimise(optx.BFGS(rtol=1e-10, atol=1e-10)))
    field = result.estimate["params.F"]
    assert bool(result.converged)
    assert jnp.all(field[~ACTIVE] == 0.0)
    assert jnp.allclose(field[ACTIVE], TRUE_F[ACTIVE], atol=1e-3)
