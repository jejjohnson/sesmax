"""A field beside the model: the observations see it and the model does not."""

from __future__ import annotations

from typing import Any

import diffrax as dfx
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optimistix as optx
import pytest

import sesmax_experiment.problem as sxe
from sesmax_param import BasisForcing, HatInTime, SpatialBasis, with_prior


N_X, N_T = 6, 5


@pytest.fixture(autouse=True)
def _float64() -> Any:
    with jax.enable_x64(True):
        yield


class _Still(eqx.Module):
    """A model that keeps its state, which has a sea level and a tracer."""

    def step(self, state: Any, dt: Any, *, t0: Any = 0.0, adjoint: Any = None) -> Any:
        del dt, t0, adjoint
        return state


def _rise(coeffs: Any = None) -> BasisForcing:
    """Two broad shapes, each with three hats in time."""
    x = np.linspace(0.0, 1.0, N_X)
    shapes = jnp.asarray(np.stack([np.ones(N_X), x], axis=1))
    return BasisForcing(
        coeffs=jnp.zeros((3, 2)) if coeffs is None else coeffs,
        spatial=SpatialBasis.from_array(shapes),
        temporal=HatInTime(knots=jnp.asarray([0.0, 2.5, 5.0])),
        grid_shape=(N_X,),
    )


STD = jnp.asarray([[0.5, 1.0], [2.0, 0.3], [1.0, 0.7]])


def _problem(**changes: Any) -> sxe.Problem:
    values = jnp.asarray(np.random.default_rng(0).normal(size=(N_T, N_X)))
    settings: dict[str, Any] = {
        "model": _Still(),
        "state": {"sea_level": jnp.zeros(N_X), "tracer": jnp.zeros(2)},
        "window": sxe.TimeWindow(dt=1.0, n_steps=N_T),
        "observations": sxe.Observations(
            values=values, std=0.4, operator=lambda state: state["sea_level"]
        ),
        "unknowns": {
            "rest.sea_level.coeffs": sxe.Gaussian(jnp.zeros((3, 2)), STD),
        },
        "adjoint": dfx.DirectAdjoint(),
        "rest": {"sea_level": _rise()},
    }
    return sxe.Problem(**{**settings, **changes})


def test_with_the_model_still_the_fit_is_an_optimal_interpolation() -> None:
    """The rest at the minimum is C (C + R)^-1 y, with C = Φ Σ Φᵀ in space and time."""
    problem = _problem()
    solver = optx.LevenbergMarquardt(rtol=1e-12, atol=1e-12)
    result = sxe.estimate(problem, method=sxe.LeastSquares(solver, posterior=False))

    hats = np.stack([_rise().temporal.weights(t) for t in problem.window.times])
    design = np.kron(hats, np.asarray(_rise().spatial.Phi)) * np.ravel(STD)
    covariance = design @ design.T
    y = np.ravel(problem.observations.values)
    weights = np.linalg.solve(covariance + 0.4**2 * np.eye(y.size), y)
    found = problem.rest_path(result.white)["sea_level"]
    np.testing.assert_allclose(np.ravel(found), covariance @ weights, atol=1e-8)


def test_the_path_of_the_model_does_not_hold_the_rest() -> None:
    problem = _problem()
    white = jnp.ones(problem.size)
    assert not jnp.any(problem.run(white)["sea_level"])
    seen = problem.observations.values - problem.rest_path(white)["sea_level"]
    np.testing.assert_allclose(problem.misfit(white), jnp.ravel(seen) / 0.4)


def test_a_rest_of_zero_changes_nothing() -> None:
    state = {"state.sea_level": sxe.Gaussian(jnp.zeros(N_X), 1.0)}
    with_it, without = _problem(unknowns=state), _problem(unknowns=state, rest=None)
    white = jnp.arange(6.0)
    assert (with_it.residual(white) == without.residual(white)).all()
    assert without.rest_path(white) == {}


def test_a_prior_on_the_leaf_is_found_and_read() -> None:
    coeffs = with_prior(jnp.zeros((3, 2)), sxe.Gaussian(jnp.zeros((3, 2)), STD))
    carried = _problem(unknowns=None, rest={"sea_level": _rise(coeffs)})
    assert list(carried.resolved_unknowns()) == ["rest.sea_level.coeffs"]
    white = jnp.arange(6.0)
    np.testing.assert_allclose(carried.misfit(white), _problem().misfit(white))
    retrieval = {"model": None, "window": sxe.TimeWindow.at(), "unknowns": None}
    image = _problem(**retrieval, rest=carried.rest)
    assert list(image.resolved_unknowns()) == ["rest.sea_level.coeffs"]


def test_a_rest_of_another_shape_or_name_is_refused() -> None:
    wrong = _problem(rest={"tracer": _rise()}, unknowns={})
    with pytest.raises(ValueError, match="has the shape"):
        wrong.misfit(jnp.zeros(0))
    unnamed = _problem(unknowns={"rest.ice.coeffs": sxe.Gaussian(jnp.zeros(1), 1.0)})
    with pytest.raises(ValueError, match="names no field of the rest"):
        unnamed.misfit(jnp.zeros(1))


def test_methods_that_step_the_model_themselves_refuse_a_rest() -> None:
    vardax = pytest.importorskip("vardax")
    filterax = pytest.importorskip("filterax")
    problem = _problem()
    for method in (
        sxe.VariationalMethod(vardax.StrongFourDVar),
        sxe.Ensemble(filterax.LatentETKF, n_members=4),
    ):
        with pytest.raises(ValueError, match="no rest"):
            sxe.estimate(problem, method=method)
    with pytest.raises(ValueError, match="rest"):
        sxe.twin(
            _Other(),
            problem,
            method=sxe.Minimise(optx.BFGS(rtol=1e-6, atol=1e-6)),
            key=jax.random.key(0),
        )


class _Other(_Still):
    """A truth that is not the model of the problem."""
