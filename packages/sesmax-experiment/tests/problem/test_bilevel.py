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
import equinox as eqx
import gridax
import jax
import jax.numpy as jnp
import numpy as np
import optax
import optimistix as optx
import pytest
from argminax import ValidationError
from diagnostix.skill import rmse

from sesmax_core.component import Observable
from sesmax_core.train import rollout
from sesmax_experiment.problem import (
    BilevelResult,
    Gaussian,
    MaskedGaussian,
    Minimise,
    Observations,
    PointObservations,
    Problem,
    TimeWindow,
    bilevel,
    estimate,
    misfit,
    observation_operator,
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
    _, _, placed, _ = problem._placed(white)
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


GRID = gridax.CartesianCGrid2D.from_interior(10, 10, 10.0, 10.0)
#: The model error of the made-up ocean, one value per node and block.
TRUE_STD, NOISE = 0.8, 0.3


class _Pushed(eqx.Module):
    """A map that keeps still, with a correction after each step."""

    pushes: jax.Array

    def step(self, state, dt, *, t0=0.0, adjoint=None):
        del adjoint
        return state + self.pushes[jnp.asarray(jnp.round(t0 / dt), int)]


@eqx.filter_jit
def _read(points: PointObservations, path) -> jax.Array:
    window = TimeWindow(dt=1.0, n_steps=3)
    return observation_operator(points, None, window)(path)


def _pass(seed: int, field, n: int = 90) -> PointObservations:
    """Values of a path at ``n`` random places and saved times, with noise."""
    rng = np.random.default_rng(seed)
    points = PointObservations(
        values=jnp.zeros(n),
        std=NOISE,
        coords=jnp.asarray(rng.uniform(0.5, 10.5, (n, 2))),
        times=jnp.asarray(rng.integers(1, 4, n), dtype=float),
        valid=jnp.ones(n, bool),
        observable=Observable(
            read=lambda s: gridax.CField(s, dims=("y", "x"), loc="T"), grid=GRID
        ),
        in_time="nearest",
    )
    return dataclasses.replace(
        points, values=_read(points, field) + NOISE * rng.normal(size=n)
    )


def _pushed_twin(seed: int) -> tuple[Problem, PointObservations]:
    """Five satellites over a made-up ocean, and a sixth that the fit does not see."""
    shape = (3, *GRID.shape)
    pushes = TRUE_STD * np.random.default_rng(seed).normal(size=shape)
    truth = jnp.asarray(np.cumsum(pushes, axis=0))
    problem = Problem(
        model=_Pushed(jnp.zeros(shape)),
        state=jnp.zeros(GRID.shape),
        window=TimeWindow(dt=1.0, n_steps=3),
        observations=tuple(_pass(100 * seed + k, truth) for k in range(5)),
        unknowns={"pushes": Gaussian(jnp.zeros(shape), 1.0)},
        adjoint=dfx.DirectAdjoint(),
    )
    return problem, _pass(100 * seed + 9, truth, 600)


def test_misfit_reads_a_track_that_the_problem_does_not_have():
    problem, unseen = _pushed_twin(1)
    white = 0.1 * jnp.ones(problem.size)
    mean = eqx.filter_jit(lambda points: misfit(problem, white, held_out=points))
    found = mean(unseen)
    expected = rmse(_read(unseen, problem.run(white)), unseen.values) ** 2
    assert jnp.allclose(found, expected, rtol=1e-12)
    # an error bar does not weigh the points, and a row that is not valid is left out
    louder = dataclasses.replace(unseen, std=jnp.asarray(7.0))
    assert jnp.allclose(mean(louder), found, rtol=1e-12)
    broken = dataclasses.replace(
        unseen,
        values=unseen.values.at[0].set(jnp.nan),
        valid=unseen.valid.at[0].set(False),
    )
    assert jnp.isfinite(mean(broken))


def test_misfit_takes_a_mask_or_a_set_and_no_unknown_of_the_observations():
    problem = _problem()
    white, sets = jnp.zeros(problem.size), problem.observations
    for given in ({}, {"mask": _held_out(), "held_out": sets}):
        with pytest.raises(TypeError, match="not both"):
            misfit(problem, white, **given)
    with pytest.raises(ValueError, match="no set"):
        misfit(problem, white, held_out=())
    shifted = dataclasses.replace(
        problem, unknowns={"observations.std": Gaussian(jnp.asarray(0.5), 0.1)}
    )
    with pytest.raises(ValueError, match="held out"):
        misfit(shifted, jnp.zeros(1), held_out=sets)


def _with_louder_pushes(problem: Problem, log_std: jax.Array) -> Problem:
    return with_prior_std(problem, "pushes", jnp.exp(log_std[0]))


#: The cost is quadratic, which the conjugate gradients of Polak and Ribiere suit.
ITERATIVE = Minimise(optx.NonlinearCG(rtol=1e-9, atol=1e-9), posterior=False)


@pytest.mark.slow
def test_the_size_of_the_corrections_is_learned_from_a_left_out_track():
    """The learned size is within 20 % of the true one, from a start 2.7 times off."""
    problem, unseen = _pushed_twin(1)
    tuned = bilevel(
        problem,
        outer=lambda p, w: misfit(p, w, held_out=unseen),
        over=_with_louder_pushes,
        nu0=jnp.log(jnp.asarray([TRUE_STD / 2.7])),
        method=ITERATIVE,
        optimiser=optax.adam(0.2),
        n_steps=20,
    )
    assert float(jnp.exp(tuned.nu[0])) == pytest.approx(TRUE_STD, rel=0.2)


@pytest.mark.slow
def test_the_gradient_of_a_left_out_track_matches_a_central_difference():
    problem, unseen = _pushed_twin(2)

    def loss(log_std: float) -> float:
        inner = _with_louder_pushes(problem, jnp.asarray([log_std]))
        result = estimate(inner, method=ITERATIVE)
        assert bool(result.converged)
        return float(misfit(inner, result.white, held_out=unseen))

    tuned = bilevel(
        problem,
        outer=lambda p, w: misfit(p, w, held_out=unseen),
        over=_with_louder_pushes,
        nu0=jnp.zeros(1),
        method=ITERATIVE,
        optimiser=optax.sgd(0.0),
        n_steps=1,
    )
    central = (loss(1e-3) - loss(-1e-3)) / 2e-3
    assert float(tuned.gradient[0, 0]) == pytest.approx(central, rel=0.01)
