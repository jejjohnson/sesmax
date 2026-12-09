"""A retrieval: a problem with no model and one time (sesmax#321).

radtrax's var3d estimates a field from one image through its observation
operator alone, with the whitened cost of ``build_cost_xi``
(``radtrax/retrieval/var3d/cost.py``):

    J(ξ) = ½ ξᵀξ + ½ (y - h(x_b + U ξ))ᵀ R⁻¹ (y - h(x_b + U ξ)),

with a diagonal background ``U = diag(std_b)``. radtrax is not a test
dependency, so that cost is written here by hand, line for line, and a
``Problem(model=None, window=TimeWindow.at(...))`` is checked against it.
"""

from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import optimistix as optx
import pytest

from sesmax_experiment.problem import (
    Ensemble,
    Gaussian,
    LeastSquares,
    Minimise,
    Observations,
    PointObservations,
    Problem,
    TimeWindow,
    VariationalMethod,
    estimate,
    simulate,
    twin,
)
from sesmax_testing import Lorenz96


@pytest.fixture(autouse=True, scope="module")
def _float64():
    with jax.enable_x64(True):
        yield


BFGS = optx.BFGS(rtol=1e-10, atol=1e-10)
SHAPE = (4, 3)  # the field, (H, W)
N_BANDS = 2


def _image(linear: bool = False):
    """A field, its background, an operator to a cube of bands, and the cube seen.

    The operator is radtrax's in miniature: an absorption 1 - exp(-k x) per
    fine pixel (or k x when ``linear``), a footprint that averages the fine
    pixels, and a gain per band; the cube ``(h, w, B)`` is flattened.
    """
    k = 0.3
    footprint = jax.random.uniform(jax.random.key(0), (5, SHAPE[0] * SHAPE[1]))
    footprint = footprint / footprint.sum(axis=1, keepdims=True)
    gain = jnp.asarray([1.0, 0.6])

    def h(x):
        absorbed = k * x if linear else 1.0 - jnp.exp(-k * x)
        return jnp.ravel((footprint @ jnp.ravel(absorbed))[:, None] * gain)

    truth = 2.0 + jnp.sin(jnp.arange(12.0)).reshape(SHAPE)
    background = truth + 0.8 * jax.random.normal(jax.random.key(1), SHAPE)
    std_b = 0.5 + 0.1 * jnp.arange(12.0).reshape(SHAPE)
    std_y = jnp.asarray([0.02, 0.05])  # one per band
    seen = h(truth)
    noise = jnp.tile(std_y, 5) * jax.random.normal(jax.random.key(2), seen.shape)
    return h, truth, background, std_b, std_y, seen + noise


def _problem(linear: bool = False, **kw) -> Problem:
    h, _, background, std_b, std_y, y = _image(linear)
    return Problem(
        model=None,
        state=background,
        window=TimeWindow.at(t0=0.0),
        observations=Observations(values=y[None], std=jnp.tile(std_y, 5), operator=h),
        unknowns={"state": Gaussian(background, std_b)},
        **kw,
    )


def _cost_xi(linear: bool = False):
    """``build_cost_xi`` with a diagonal whitening, as radtrax writes it."""
    h, _, x_b, std_b, std_y, y = _image(linear)
    r_inv = 1.0 / jnp.tile(std_y, 5) ** 2

    def value(xi_flat):
        delta_x = jnp.reshape(std_b.ravel() * xi_flat, SHAPE)
        residual = y - h(x_b + delta_x)
        return 0.5 * jnp.dot(xi_flat, xi_flat) + 0.5 * jnp.sum(
            r_inv * residual * residual
        )

    return value


def _analysis_by_hand(linear: bool = False):
    _, _, x_b, std_b, _, _ = _image(linear)
    xi = optx.minimise(
        lambda w, _: _cost_xi(linear)(w), BFGS, jnp.zeros(12), max_steps=10_000
    ).value
    return x_b + std_b * xi.reshape(SHAPE)


class TestWindowAt:
    def test_one_time_and_no_step(self):
        window = TimeWindow.at(t0=3.0)
        assert window.single
        assert window.size == 1
        np.testing.assert_array_equal(window.times, [3.0])

    def test_the_state_is_saved_as_it_is(self):
        state = {"a": jnp.arange(3.0), "b": jnp.ones((2, 2))}
        saved = TimeWindow.at().run(None, state)
        np.testing.assert_array_equal(saved["a"], state["a"][None])
        assert saved["b"].shape == (1, 2, 2)

    def test_a_window_of_steps_is_not_single(self):
        assert not TimeWindow(dt=0.1, n_steps=3).single

    def test_negative_steps_are_refused(self):
        with pytest.raises(ValueError, match="0 or more"):
            TimeWindow(dt=0.1, n_steps=-1)


class TestBuild:
    def test_simulate_is_the_background(self):
        problem = _problem()
        np.testing.assert_array_equal(simulate(problem), problem.state[None])

    def test_the_cost_is_that_of_build_cost_xi(self):
        """The same cost at any control, so the same analysis."""
        problem, by_hand = _problem(), _cost_xi()
        for seed in range(3):
            w = jax.random.normal(jax.random.key(seed), (12,))
            np.testing.assert_allclose(problem.cost(w), by_hand(w), rtol=1e-13)

    def test_no_model_needs_a_window_of_one_time(self):
        with pytest.raises(ValueError, match=r"TimeWindow\.at"):
            dataclasses.replace(_problem(), window=TimeWindow(dt=0.1, n_steps=2))

    def test_no_model_needs_the_unknowns(self):
        with pytest.raises(ValueError, match="no default priors"):
            dataclasses.replace(_problem(), unknowns=None)

    def test_a_path_in_the_model_is_refused(self):
        problem = dataclasses.replace(
            _problem(), unknowns={"params.F": Gaussian(7.0, 1.0)}
        )
        with pytest.raises(ValueError, match="has no model"):
            _ = problem.size

    def test_point_observations_are_refused(self):
        point = PointObservations(
            values=jnp.zeros(2),
            std=1.0,
            coords=jnp.zeros((2, 2)),
            times=jnp.zeros(2),
            valid=jnp.ones(2, bool),
            observable="ssh",
        )
        with pytest.raises(ValueError, match="PointObservations"):
            dataclasses.replace(_problem(), observations=point)


class TestModelWithOneTime:
    def _with_model(self, **kw) -> Problem:
        return dataclasses.replace(_problem(), model=Lorenz96.create(F=8.0), **kw)

    def test_a_leaf_of_the_model_is_refused(self):
        with pytest.raises(ValueError, match="never runs the model"):
            self._with_model(
                unknowns={
                    "params.F": Gaussian(7.0, 1.0),
                    "state": _problem().unknowns["state"],
                }
            )

    def test_default_unknowns_are_refused(self, monkeypatch):
        # a model that declares a prior on a parameter brings it in by default
        monkeypatch.setattr(
            "sesmax_experiment._src.problem.problem.default_priors",
            lambda model, state: {"params.F": Gaussian(7.0, 1.0)},
        )
        with pytest.raises(ValueError, match="never runs the model"):
            self._with_model(unknowns=None)

    def test_the_state_alone_is_allowed(self):
        assert list(self._with_model().resolved_unknowns()) == ["state"]


class TestMethods:
    @pytest.mark.slow
    @pytest.mark.parametrize(
        "method",
        [Minimise(BFGS), LeastSquares(optx.LevenbergMarquardt(rtol=1e-10, atol=1e-10))],
        ids=["Minimise", "LeastSquares"],
    )
    def test_the_analysis_of_build_cost_xi(self, method):
        """On the nonlinear operator, the analysis of the hand-written cost."""
        result = estimate(_problem(), method=method)
        assert bool(result.converged)
        np.testing.assert_allclose(
            result.estimate["state"], _analysis_by_hand(), atol=1e-7
        )
        assert result.covariance is not None
        assert result.covariance.shape == (12, 12)

    @pytest.mark.slow
    def test_the_ensemble_mean_is_near_the_exact_minimum(self):
        """With a linear operator EKI at pseudo-time 1 is the posterior.

        The mean of N members drawn from the posterior P is off by about
        sqrt(tr P / N) (0.14 here); the bound is four of those. Measured over
        seeds 0 to 3: 0.27 to 0.40.
        """
        fx = pytest.importorskip("filterax")
        problem = _problem(linear=True)
        zero = jnp.zeros(problem.size)
        r0, jac = problem.misfit(zero), jax.jacrev(problem.misfit)(zero)
        hessian = jnp.eye(problem.size) + jac.T @ jac
        minimum = -jnp.linalg.solve(hessian, jac.T @ r0)
        n_members = 400
        standard_error = jnp.sqrt(jnp.trace(jnp.linalg.inv(hessian)) / n_members)
        result = estimate(problem, method=Ensemble(fx.EKI, n_members=n_members))
        assert bool(result.converged)
        error = jnp.linalg.norm(result.white - minimum)
        assert float(error) < 4.0 * float(standard_error)

    def test_variational_refuses_a_retrieval(self):
        vdx = pytest.importorskip("vardax")
        with pytest.raises(ValueError, match="Minimise or LeastSquares"):
            estimate(_problem(), method=VariationalMethod(vdx.StrongFourDVar))

    def test_variational_refuses_one_time_with_a_model(self):
        vdx = pytest.importorskip("vardax")
        problem = dataclasses.replace(_problem(), model=Lorenz96.create(F=8.0))
        with pytest.raises(ValueError, match="Minimise or LeastSquares"):
            estimate(problem, method=VariationalMethod(vdx.StrongFourDVar))


class TestTwin:
    def test_a_retrieval_twin_observes_the_true_state(self):
        _, truth, *_ = _image()
        report = twin(
            None, _problem(), method=Minimise(BFGS), key=jax.random.key(3), start=truth
        )
        np.testing.assert_array_equal(report.truth["state"], truth)
        assert float(report.rmse["state"]) < float(report.prior_rmse["state"])

    def test_the_state_needs_start(self):
        with pytest.raises(ValueError, match="start="):
            twin(None, _problem(), method=Minimise(BFGS), key=jax.random.key(3))

    def test_a_spinup_is_refused_with_a_model_and_one_time(self):
        _, truth, *_ = _image()
        problem = dataclasses.replace(_problem(), model=Lorenz96.create(F=8.0))
        with pytest.raises(ValueError, match="no spinup"):
            twin(
                Lorenz96.create(F=8.5),
                problem,
                method=Minimise(BFGS),
                key=jax.random.key(3),
                start=truth,
                spinup=5,
            )

    def test_a_truth_model_or_a_spinup_is_refused(self):
        _, truth, *_ = _image()
        with pytest.raises(ValueError, match="truth=None"):
            twin(
                Lorenz96.create(F=8.0),
                _problem(),
                method=Minimise(BFGS),
                key=jax.random.key(3),
                start=truth,
            )
        with pytest.raises(ValueError, match="truth=None"):
            twin(
                None,
                _problem(),
                method=Minimise(BFGS),
                key=jax.random.key(3),
                start=truth,
                spinup=5,
            )
