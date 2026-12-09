"""Bilevel problems: a prior scale learned through the estimate (sesmax#275).

A small Lorenz-96 twin: 10 variables, 10 steps of 0.05, every variable
observed with noise 0.5, and half of the values (a checkerboard in time and
space) held out of the inner cost. nu is the logarithm of the prior standard
deviation of the state, and the outer loss is the held-out misfit. The
gradient through ``bilevel`` is argminax's implicit one, checked against a
central difference of the whole bilevel map nu ↦ L(z_hat(nu)), each side solved to
a tight tolerance.
"""

from __future__ import annotations

import dataclasses

import diffrax as dfx
import jax
import jax.numpy as jnp
import optax
import optimistix as optx
import pytest
from argminax import ValidationError
from diagnostix.skill import rmse

from sesmax_core.train import rollout
from sesmax_experiment.problem import (
    BilevelResult,
    Gaussian,
    MaskedGaussian,
    Minimise,
    Observations,
    Problem,
    TimeWindow,
    bilevel,
    estimate,
    misfit,
    with_prior_std,
)
from sesmax_testing import L96State, Lorenz96


N_X = 10
WINDOW = TimeWindow(dt=0.05, n_steps=10)
TIGHT = Minimise(optx.BFGS(rtol=1e-10, atol=1e-10), posterior=False)


@pytest.fixture(autouse=True, scope="module")
def _float64():
    """Every test of the module in float64, as an estimation should run."""
    with jax.enable_x64(True):
        yield


def _held_out() -> jax.Array:
    """A checkerboard over (time, variable): half of the values left out."""
    t, i = jnp.meshgrid(jnp.arange(10), jnp.arange(N_X), indexing="ij")
    return (t + i) % 2 == 0


def _problem(adjoint=None) -> Problem:
    """The twin's inner problem: the state unknown, the held-out values masked."""
    spun = rollout(
        Lorenz96.create(F=8.0),
        L96State(x=8.0 + jnp.sin(jnp.arange(float(N_X)))),
        dt=0.05,
        n_steps=200,
    )
    truth = L96State(x=spun.x[-1])
    k_background, k_noise = jax.random.split(jax.random.key(0))
    background = L96State(x=truth.x + jax.random.normal(k_background, (N_X,)))
    seen = rollout(Lorenz96.create(F=8.0), truth, dt=0.05, n_steps=10).x
    y = seen + 0.5 * jax.random.normal(k_noise, seen.shape)
    observations = Observations(
        values=y, std=0.5, operator=lambda s: s.x, mask=~_held_out()
    )
    return Problem(
        model=Lorenz96.create(F=8.0),
        state=background,
        window=WINDOW,
        observations=observations,
        unknowns={"state": Gaussian(background, 1.0)},
        adjoint=dfx.DirectAdjoint() if adjoint is None else adjoint,
    )


def _with_scale(problem: Problem, log_std: jax.Array) -> Problem:
    # sigma_x = e^nu
    return with_prior_std(problem, "state", jnp.exp(log_std[0]))


def _outer(problem: Problem, white: jax.Array) -> jax.Array:
    return misfit(problem, white, _held_out())


def _held_out_loss(problem: Problem, log_std: float) -> float:
    """L(z_hat(nu)): the whole bilevel map, by a converged inner solve."""
    inner = _with_scale(problem, jnp.asarray([log_std]))
    result = estimate(inner, method=TIGHT)
    assert bool(result.converged)
    return float(_outer(inner, result.white))


@pytest.mark.slow
def test_with_prior_std_changes_only_the_named_path():
    """sigma of "state" is replaced; its mean, the model and the rest stay."""
    problem = dataclasses.replace(
        _problem(),
        unknowns={
            "state": Gaussian(_problem().state, 1.0),
            "params.F": Gaussian(7.0, 1.0),
        },
    )
    wider = with_prior_std(problem, "state", jnp.asarray(2.0))
    assert float(wider.unknowns["state"].std) == 2.0
    assert jnp.array_equal(
        wider.unknowns["state"].mean.x, problem.unknowns["state"].mean.x
    )
    assert wider.unknowns["params.F"] is problem.unknowns["params.F"]
    assert wider.model is problem.model
    assert wider.observations is problem.observations


def test_with_prior_std_refuses_a_missing_path_and_a_masked_prior():
    problem = _problem()
    with pytest.raises(KeyError, match=r"params\.F"):
        with_prior_std(problem, "params.F", jnp.asarray(1.0))
    masked = dataclasses.replace(
        problem,
        unknowns={
            "state.x": MaskedGaussian(
                mask=jnp.arange(N_X) < 5, prior=Gaussian(0.0, 1.0)
            )
        },
    )
    with pytest.raises(TypeError, match="MaskedGaussian"):
        with_prior_std(masked, "state.x", jnp.asarray(1.0))


def test_with_prior_std_refuses_a_non_positive_sigma():
    problem = _problem()
    for bad in (0.0, -1.0):
        with pytest.raises(ValueError, match="positive"):
            with_prior_std(problem, "state", jnp.asarray(bad))


def test_misfit_reads_an_unknown_placed_in_the_observations():
    """A shift on the operator is applied, and the misfit has a gradient in it."""
    import equinox as eqx

    class Shifted(eqx.Module):
        shift: jax.Array

        def __call__(self, x):
            return jnp.concatenate([x, x]) + self.shift

    held = jnp.array([[False, False, True, True]])
    problem = Problem(
        model=None,
        state=jnp.zeros(2),
        window=TimeWindow.at(),
        observations=Observations(
            values=jnp.array([[2.0, 1.0, 2.5, 1.5]]),
            std=0.3,
            operator=Shifted(jnp.zeros(())),
            mask=~held,
        ),
        unknowns={
            "state": Gaussian(jnp.zeros(2), 0.5),
            "observations.operator.shift": Gaussian(jnp.zeros(()), 1.0),
        },
        adjoint=dfx.DirectAdjoint(),
    )
    white = jnp.array([0.4, -0.2, 0.7])
    _, _, placed = problem._placed(white)
    predicted = jax.vmap(placed.operator)(problem.run(white))
    expected = jnp.sum(
        jnp.where(held, (problem.observations.values - predicted) ** 2, 0.0)
    )
    assert jnp.allclose(misfit(problem, white, held), expected / 2, rtol=1e-12)
    grad = jax.grad(lambda w: misfit(problem, w, held))(white)
    assert float(jnp.abs(grad[2])) > 1e-3


@pytest.mark.slow
def test_misfit_ignores_a_nan_outside_the_mask_and_checks_the_mask():
    problem = _problem()
    white = 0.1 * jnp.ones(problem.size)
    held = _held_out()
    clean = jax.grad(lambda w: misfit(problem, w, held))(white)
    dirty_values = jnp.where(held, problem.observations.values, jnp.nan)
    dirty = dataclasses.replace(
        problem,
        observations=dataclasses.replace(problem.observations, values=dirty_values),
    )
    grad = jax.grad(lambda w: misfit(dirty, w, held))(white)
    assert jnp.all(jnp.isfinite(grad))
    assert jnp.allclose(grad, clean, rtol=1e-10)
    with pytest.raises(ValueError, match="shape"):
        misfit(problem, white, held[:, :3])
    with pytest.raises(ValueError, match="no value"):
        misfit(problem, white, jnp.zeros_like(held))


@pytest.mark.slow
def test_misfit_is_the_squared_rmse_over_the_mask():
    problem = _problem()
    white = 0.1 * jnp.ones(problem.size)
    predicted = problem.run(white).x
    expected = rmse(predicted, problem.observations.values, valid=_held_out()) ** 2
    assert jnp.allclose(misfit(problem, white, _held_out()), expected, rtol=1e-12)


def test_grad_bilevel_matches_a_central_difference_of_the_bilevel_map():
    """dL/dnu through bilevel agrees with (L(nu + h) - L(nu - h)) / 2h to 1 %."""
    problem = _problem()
    nu = 0.0
    tuned = bilevel(
        problem,
        outer=_outer,
        over=_with_scale,
        nu0=jnp.asarray([nu]),
        method=TIGHT,
        optimiser=optax.sgd(0.0),
        n_steps=1,
    )
    gradient = float(tuned.gradient[0, 0])
    for step in (1e-2, 1e-3):
        central = (
            _held_out_loss(problem, nu + step) - _held_out_loss(problem, nu - step)
        ) / (2 * step)
        assert abs(gradient - central) <= 0.01 * abs(central), (gradient, central)
    # the loss of the first step is the bilevel map at nu_0
    assert jnp.allclose(tuned.loss[0], _held_out_loss(problem, nu), rtol=1e-8)


def test_grad_bilevel_lowers_the_held_out_misfit():
    """A few Adam steps on log sigma lower the held-out misfit of the estimate."""
    problem = _problem()
    tuned = bilevel(
        problem,
        outer=_outer,
        over=_with_scale,
        nu0=jnp.asarray([-1.0]),
        method=TIGHT,
        optimiser=optax.adam(0.2),
        n_steps=8,
    )
    assert isinstance(tuned, BilevelResult)
    assert tuned.path.shape == (9, 1)
    assert tuned.loss.shape == (8,)
    assert tuned.gradient.shape == (8, 1)
    final = _held_out_loss(problem, float(tuned.nu[0]))
    assert final < float(tuned.loss[0])
    assert float(tuned.problem.unknowns["state"].std) == pytest.approx(
        float(jnp.exp(tuned.nu[0]))
    )


@pytest.mark.slow
def test_the_default_adjoint_is_refused_with_a_clear_error():
    """RecursiveCheckpointAdjoint is reverse-only: argminax refuses it by name."""
    problem = _problem(adjoint=dfx.RecursiveCheckpointAdjoint())
    with pytest.raises(ValidationError, match="RecursiveCheckpointAdjoint"):
        bilevel(
            problem,
            outer=_outer,
            over=_with_scale,
            nu0=jnp.zeros(1),
            method=TIGHT,
            optimiser=optax.sgd(0.1),
            n_steps=1,
        )


@pytest.mark.slow
def test_an_inner_solve_that_does_not_converge_raises():
    """No gradient is taken through a solve stopped before its minimum."""
    short = Minimise(optx.BFGS(rtol=1e-10, atol=1e-10), max_steps=2)
    with pytest.raises(RuntimeError):
        bilevel(
            _problem(),
            outer=_outer,
            over=_with_scale,
            nu0=jnp.zeros(1),
            method=short,
            optimiser=optax.sgd(0.1),
            n_steps=1,
        )


@pytest.mark.parametrize(
    ("method", "n_steps", "error"),
    [
        (TIGHT, 0, ValueError),
        (dataclasses.replace(TIGHT, record=object()), 1, ValueError),
        (object(), 1, TypeError),
    ],
)
def test_bilevel_refuses_bad_arguments(method, n_steps, error):
    with pytest.raises(error):
        bilevel(
            _problem(),
            outer=_outer,
            over=_with_scale,
            nu0=jnp.zeros(1),
            method=method,
            optimiser=optax.sgd(0.1),
            n_steps=n_steps,
        )
