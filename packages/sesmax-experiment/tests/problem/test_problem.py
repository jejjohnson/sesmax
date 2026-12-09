"""A Problem, simulate and estimate with Minimise, on Lorenz-96 (sesmax#270).

The twin of the experiment design's prototype: Lorenz-96 with 40 variables,
20 steps of 0.05, every second variable observed with noise 0.5 (N_y = 400),
a prior of standard deviation 1 on the state and F ~ N(7, 1) where the truth
is 8, in float64. Only ``unknowns`` differ between the four rows. The page
does not record the prototype's truth, background or noise draws, so the
tests check what its table says (which problem is well posed, how F and the
state come back) against bounds from the sampling distributions, not its
digits.
"""

from __future__ import annotations

import dataclasses

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optimistix as optx
import paramax
import pytest
from gauss_flows_maps.reparam import Reparametrised

from sesmax_core.train import rollout
from sesmax_experiment.components import components
from sesmax_experiment.problem import (
    EstimateResult,
    Gaussian,
    Minimise,
    Observations,
    Problem,
    TimeWindow,
    default_priors,
    estimate,
    simulate,
)
from sesmax_param import WithPrior, with_prior
from sesmax_testing import L96State, Lorenz96


N_Y = 400


@pytest.fixture(autouse=True, scope="module")
def _float64():
    """Every test of the module in float64, as an estimation should run."""
    with jax.enable_x64(True):
        yield


WINDOW = TimeWindow(dt=0.05, n_steps=20)
BFGS = Minimise(optx.BFGS(rtol=1e-8, atol=1e-8))


def _twin():
    """The truth at the start, a background one prior draw away, and y."""
    spun = rollout(
        Lorenz96.create(F=8.0),
        L96State(x=8.0 + jnp.sin(jnp.arange(40.0))),
        dt=0.05,
        n_steps=400,
    )
    truth = L96State(x=spun.x[-1])
    k_background, k_noise = jax.random.split(jax.random.key(0))
    background = L96State(x=truth.x + jax.random.normal(k_background, (40,)))
    seen = rollout(Lorenz96.create(F=8.0), truth, dt=0.05, n_steps=20).x[:, ::2]
    y = seen + 0.5 * jax.random.normal(k_noise, seen.shape)
    observations = Observations(values=y, std=0.5, operator=lambda s: s.x[::2])
    return truth, background, observations


def _rms(a, b):
    return float(jnp.sqrt(jnp.mean((a - b) ** 2)))


@pytest.fixture(scope="module")
def table():
    """The four rows, each a problem and its result, with the truth."""
    with jax.enable_x64(True):
        truth, background, observations = _twin()
        state_prior = Gaussian(background, 1.0)
        rows = {
            "state, F = 7": (7.0, {"state": state_prior}),
            "state, F = 8": (8.0, {"state": state_prior}),
            "F": (7.0, {"params.F": Gaussian(7.0, 1.0)}),
            "state and F": (
                7.0,
                {"state": state_prior, "params.F": Gaussian(7.0, 1.0)},
            ),
        }
        out = {}
        for name, (forcing, unknowns) in rows.items():
            problem = Problem(
                model=Lorenz96.create(F=forcing),
                state=background,
                window=WINDOW,
                observations=observations,
                unknowns=unknowns,
            )
            out[name] = (problem, estimate(problem, method=BFGS))
    return truth, background, out


def _start_rms(result: EstimateResult, background, truth) -> float:
    return _rms(result.estimate.get("state", background).x, truth.x)


@pytest.mark.slow
class TestTheFourRows:
    def test_the_controls_and_the_start(self, table):
        _, _, rows = table
        sizes = {name: problem.size for name, (problem, _) in rows.items()}
        assert sizes == {
            "state, F = 7": 40,
            "state, F = 8": 40,
            "F": 1,
            "state and F": 41,
        }
        for _, result in rows.values():
            assert bool(result.converged)
            assert float(result.cost_end) < float(result.cost_start)
            np.testing.assert_allclose(result.expected_cost, 0.5 * N_Y)

    def test_the_cost_at_the_end_says_which_problem_is_well_posed(self, table):
        _, _, rows = table
        # J at the minimum is about chi-squared / 2 with about N_y degrees of
        # freedom: mean N_y / 2 = 200, standard deviation sqrt(N_y / 2) = 14.
        bound = 3 * np.sqrt(0.5 * N_Y)
        for name in ("state, F = 8", "state and F"):
            assert abs(float(rows[name][1].cost_end) - 0.5 * N_Y) < bound
        # F = 7 fixed is the joint problem held at its prior mean, so its
        # minimum cannot be lower; with these draws it is 218 against 200.
        wrong = float(rows["state, F = 7"][1].cost_end)
        assert wrong > float(rows["state and F"][1].cost_end)

    def test_f_alone_from_the_background_is_a_failed_fit(self, table):
        _, _, rows = table
        assert float(rows["F"][1].cost_end) > 3 * 0.5 * N_Y

    def test_the_joint_problem_recovers_f_and_the_state(self, table):
        truth, background, rows = table
        _, joint = rows["state and F"]
        f_hat = float(joint.estimate["params.F"])
        spread = float(jnp.sqrt(joint.covariance[-1, -1]))  # sigma_F = 1
        # The Gauss-Newton spread of F is 0.108. Over six seeds the error was
        # -3.3, -0.1, -1.3, 0.9, 0.1 and -0.8 spreads; this draw (seed 0) is
        # the first, so the bound is four spreads.
        assert abs(f_hat - 8.0) < 4 * spread
        known = _start_rms(rows["state, F = 8"][1], background, truth)
        recovered = _start_rms(joint, background, truth)
        assert recovered < 1.2 * known
        # The background is one prior draw away (0.93 RMS here).
        assert _rms(background.x, truth.x) > 2 * recovered

    def test_degrees_of_freedom_for_signal(self, table):
        _, _, rows = table
        problem, joint = rows["state and F"]
        covariance = joint.covariance
        np.testing.assert_allclose(
            joint.dof_signal, problem.size - jnp.trace(covariance), rtol=1e-8
        )
        # Most of the 41 controls are seen; F adds about one.
        assert 0.85 * problem.size < float(joint.dof_signal) < problem.size
        added = float(joint.dof_signal) - float(rows["state, F = 8"][1].dof_signal)
        assert 0.5 < added < 1.5

    def test_f_carried_in_units_a_thousand_times_smaller(self, table):
        """Whitening makes the units of a control irrelevant to BFGS."""
        _, _, rows = table
        problem, joint = rows["state and F"]
        with jax.enable_x64(True):
            milli = WithPrior(
                stored=jnp.asarray(7e-3),
                wrapped_prior=paramax.NonTrainable(Gaussian(7e-3, 1e-3)),
                transform=_thousand,
            )
            scaled = dataclasses.replace(
                problem,
                model=eqx.tree_at(lambda m: m.params.F, problem.model, milli),
                unknowns={**problem.unknowns, "params.F": Gaussian(7e-3, 1e-3)},
            )
            result = estimate(scaled, method=BFGS)
        np.testing.assert_allclose(result.cost_end, joint.cost_end, rtol=1e-6)
        np.testing.assert_allclose(
            1e3 * result.estimate["params.F"], joint.estimate["params.F"], rtol=1e-5
        )


def _thousand(stored):
    return 1e3 * stored


class TestProblem:
    def _small(self, **kw):
        model = Lorenz96.create(F=8.0)
        state = L96State(x=8.0 + jnp.sin(jnp.arange(8.0)))
        y = jnp.zeros((3, 4))
        obs = Observations(values=y, std=0.5, operator=lambda s: s.x[::2])
        return Problem(
            model=model,
            state=state,
            window=TimeWindow(dt=0.05, n_steps=3),
            observations=obs,
            **kw,
        )

    @pytest.mark.slow
    def test_simulate_runs_the_window_at_the_prior_mean(self):
        problem = self._small(unknowns={"params.F": Gaussian(7.0, 1.0)})
        trajectory = simulate(problem)
        assert trajectory.x.shape == (3, 8)
        expected = rollout(Lorenz96.create(F=7.0), problem.state, dt=0.05, n_steps=3)
        np.testing.assert_allclose(trajectory.x, expected.x, rtol=1e-6)

    @pytest.mark.slow
    def test_simulate_needs_no_observations(self):
        problem = dataclasses.replace(self._small(unknowns={}), observations=None)
        assert simulate(problem).x.shape == (3, 8)

    @pytest.mark.slow
    def test_the_cost_is_half_the_squared_residual(self):
        problem = self._small(unknowns={"params.F": Gaussian(7.0, 1.0)})
        white = jnp.array([0.3])
        residual = problem.residual(white)
        assert residual.shape == (1 + 12,)
        np.testing.assert_allclose(residual[0], 0.3)
        np.testing.assert_allclose(
            problem.cost(white), 0.5 * jnp.sum(residual**2), rtol=1e-6
        )

    def test_decode_unwhitens_by_path(self):
        problem = self._small(
            unknowns={"state": Gaussian(problem_state := L96State(x=jnp.ones(8)), 2.0)}
        )
        decoded = problem.decode(jnp.full(8, 0.5))
        assert isinstance(decoded["state"], L96State)
        np.testing.assert_allclose(decoded["state"].x, problem_state.x + 1.0)

    @pytest.mark.slow
    def test_a_masked_value_carries_no_weight(self):
        problem = self._small(unknowns={})
        mask = jnp.zeros((3, 4), dtype=bool).at[0, 0].set(True)
        masked = dataclasses.replace(
            problem, observations=dataclasses.replace(problem.observations, mask=mask)
        )
        misfit = masked.misfit(jnp.zeros(0))
        full = problem.misfit(jnp.zeros(0))
        # Every value differs from the zero observations, so a mask that
        # dropped every weight would zero the one kept value too.
        assert bool(jnp.all(full != 0.0))
        np.testing.assert_allclose(misfit[0], full[0])
        np.testing.assert_array_equal(misfit[1:], 0.0)
        assert masked.observations.count == 1

    @pytest.mark.parametrize("path", ["params.F", "params"])
    def test_an_unknown_over_a_constrained_leaf_is_rejected(self, path):
        model = eqx.tree_at(
            lambda m: m.params.F,
            Lorenz96.create(F=8.0),
            Reparametrised("softplus").parameter(8.0),
        )
        problem = dataclasses.replace(
            self._small(), model=model, unknowns={path: Gaussian(7.0, 1.0)}
        )
        with pytest.raises(ValueError, match=f"{path!r}.*with_prior"):
            problem.decode(jnp.zeros(1))

    def test_an_entry_replaces_the_default_and_the_rest_is_fixed(self):
        default = Gaussian(7.0, 1.0)
        model = eqx.tree_at(
            lambda m: m.params.F, Lorenz96.create(F=8.0), with_prior(7.0, default)
        )
        problem = dataclasses.replace(self._small(), model=model)
        assert list(problem.resolved_unknowns()) == ["params.F"]
        np.testing.assert_allclose(problem.resolved_unknowns()["params.F"].mean, 7.0)
        mine = Gaussian(9.0, 0.1)
        replaced = dataclasses.replace(problem, unknowns={"params.F": mine})
        assert replaced.resolved_unknowns()["params.F"] is mine
        # The decoded value goes into the stored leaf; the state is fixed.
        model_at, state_at = replaced.apply(jnp.array([1.0]))
        np.testing.assert_allclose(paramax.unwrap(model_at).params.F, 9.1, rtol=1e-6)
        assert state_at is replaced.state
        fixed = dataclasses.replace(problem, unknowns={})
        assert fixed.size == 0

    def test_a_component_without_priors_gives_only_the_terms_priors(self):
        """``Component.priors`` defaults to None: only the terms' priors come back.

        The testing component declares none; the ocean declares its own
        (``ocean_priors``, #295), which its own tests cover.
        """
        assert components()["testing"].priors is None
        model = Lorenz96.create(F=8.0)
        assert default_priors(model, L96State(x=jnp.ones(40))) == {}
