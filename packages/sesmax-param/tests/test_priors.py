"""Priors on leaves (SP-4, SP-8): attached, read back by path, kept by transforms."""

from __future__ import annotations

import equinox as eqx
import gaussx_linalg
import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsl
import lineax as lx
import numpy as np
import optimistix as optx
import paramax
import pytest

from sesmax_core import trainable_mask
from sesmax_core.train import rollout
from sesmax_param import (
    Gaussian,
    LinearDrag,
    MaskedGaussian,
    OperatorGaussian,
    WithPrior,
    lognormal,
    priors,
    with_prior,
)
from sesmax_testing import L96State, LinearSWM2DTermModel, Lorenz96


def _l96_with_prior(prior=None):
    model = Lorenz96.create(F=8.0)
    prior = Gaussian(7.0, 1.0) if prior is None else prior
    return eqx.tree_at(lambda m: m.params.F, model, with_prior(prior.mean, prior))


def _swm_with_lognormal_drag():
    base = LinearSWM2DTermModel.create(nx=8, ny=8, Lx=1e6, Ly=1e6)
    drag = LinearDrag(coefficient=lognormal(1e-6, 0.5), grid=base.grid)
    return LinearSWM2DTermModel(terms=base.terms + drag, grid=base.grid)


def _same(a: Gaussian, b: Gaussian) -> None:
    np.testing.assert_array_equal(a.mean, b.mean)
    np.testing.assert_array_equal(a.std, b.std)


class TestGaussian:
    def test_whiten_inverts_decode(self):
        g = Gaussian(jnp.array([1.0, -2.0]), jnp.array([0.5, 3.0]))
        white = jnp.array([0.3, -1.1])
        np.testing.assert_allclose(g.whiten(g.decode(white)), white, rtol=1e-6)

    def test_log_prob_is_the_normal_density(self):
        g = Gaussian(1.0, 2.0)
        # log N(2; 1, 4) = -1/8 - log 2 - log(2 pi) / 2
        expected = -0.125 - np.log(2.0) - 0.5 * np.log(2.0 * np.pi)
        np.testing.assert_allclose(g.log_prob(2.0), expected, rtol=1e-6)


class TestAttach:
    def test_a_model_computes_with_the_plain_value(self):
        plain = Lorenz96.create(F=7.0)
        wrapped = _l96_with_prior()
        state = L96State(x=jnp.sin(jnp.arange(40.0)))
        np.testing.assert_array_equal(
            wrapped.vector_field(0.0, state).x, plain.vector_field(0.0, state).x
        )

    def test_lognormal_is_stored_as_its_log(self):
        leaf = lognormal(2.0, 0.5)
        np.testing.assert_allclose(leaf.stored, np.log(2.0), rtol=1e-6)
        np.testing.assert_allclose(paramax.unwrap(leaf), 2.0, rtol=1e-6)
        _same(leaf.prior, Gaussian(jnp.log(2.0), 0.5))

    def test_lognormal_rejects_a_non_positive_median(self):
        with pytest.raises(ValueError, match="positive"):
            lognormal(0.0, 1.0)


class TestPriorsByPath:
    def test_the_prior_set_is_the_prior_read(self):
        prior = Gaussian(7.0, 1.0)
        found = priors(_l96_with_prior(prior))
        assert list(found) == ["params.F"]
        _same(found["params.F"], prior)

    def test_a_term_in_a_sum_is_found_by_index(self):
        model = _swm_with_lognormal_drag()
        last = len(model.terms.terms) - 1
        found = priors(model)
        assert list(found) == [f"terms.terms.{last}.coefficient"]
        _same(found[f"terms.terms.{last}.coefficient"], Gaussian(jnp.log(1e-6), 0.5))

    def test_a_leaf_without_a_prior_is_absent(self):
        assert priors(Lorenz96.create(F=8.0)) == {}

    def test_survives_jit(self):
        model = _l96_with_prior()
        out = eqx.filter_jit(lambda m: m)(model)
        assert isinstance(out.params.F, WithPrior)
        _same(priors(out)["params.F"], priors(model)["params.F"])

        @eqx.filter_jit
        def tendency(m):
            return m.vector_field(0.0, L96State(x=jnp.ones(40))).x

        plain = Lorenz96.create(F=7.0)
        np.testing.assert_array_equal(tendency(model), tendency(plain))

    def test_survives_tree_at_on_the_leaf(self):
        model = _l96_with_prior()
        moved = eqx.tree_at(lambda m: m.params.F.stored, model, jnp.asarray(9.0))
        _same(priors(moved)["params.F"], priors(model)["params.F"])
        np.testing.assert_allclose(paramax.unwrap(moved).params.F, 9.0)

    def test_survives_an_optimisers_partition(self):
        model = _l96_with_prior()
        trainable, fixed = eqx.partition(model, trainable_mask(model))
        # The stored value is trained, the prior is not.
        assert trainable.params.F.stored is not None
        assert jax.tree.leaves(trainable.params.F.wrapped_prior) == []
        rebuilt = eqx.combine(trainable, fixed)
        _same(priors(rebuilt)["params.F"], priors(model)["params.F"])


@pytest.mark.slow
def test_priors_round_trip_through_a_fit_on_lorenz96():
    """The fit reads the prior back from the model and recovers F.

    Lorenz-96 with 40 variables, truth F = 8, a prior F ~ N(7, 1) on the
    model's leaf, and 10 steps of 0.05 observed everywhere with noise 0.5.
    The cost is built from ``priors(model)`` alone.
    """
    with jax.enable_x64(True):
        model = _l96_with_prior(Gaussian(7.0, 1.0))
        state = L96State(x=8.0 + jnp.sin(jnp.arange(40.0)))
        truth = rollout(Lorenz96.create(F=8.0), state, dt=0.05, n_steps=10)
        noise = 0.5 * jax.random.normal(jax.random.key(0), truth.x.shape)
        observed = truth.x + noise

        prior = priors(model)["params.F"]

        def cost(white, args):
            stored = prior.decode(white)
            fitted = eqx.tree_at(lambda m: m.params.F.stored, model, stored)
            misfit = (rollout(fitted, state, dt=0.05, n_steps=10).x - observed) / 0.5
            return 0.5 * white**2 + 0.5 * jnp.sum(misfit**2)

        solution = optx.minimise(
            cost, optx.BFGS(rtol=1e-8, atol=1e-8), jnp.asarray(0.0)
        )
        estimate = prior.decode(solution.value)
    # The Gauss-Newton posterior standard deviation of F here is 0.037 (the
    # estimate with this seed is 7.946); allow three of them about the truth.
    assert abs(float(estimate) - 8.0) < 3 * 0.037


class TestMaskedGaussian:
    """A prior on the active cells of a field, zero elsewhere (sesmax#324)."""

    MASK = jnp.array([[True, False, True], [False, False, True]])

    def test_scatter_and_gather_round_trip(self):
        masked = MaskedGaussian(self.MASK, Gaussian(jnp.arange(6.0).reshape(2, 3), 2.0))
        assert masked.size == 3
        white = jnp.array([1.0, -1.0, 0.5])
        field = masked.decode(white)
        assert field.shape == (2, 3)
        assert jnp.all(field[~self.MASK] == 0.0)
        np.testing.assert_allclose(field[self.MASK], jnp.array([2.0, 0.0, 6.0]))
        np.testing.assert_allclose(masked.whiten(field), white)

    def test_log_prob_is_the_gaussian_of_the_active_cells(self):
        masked = MaskedGaussian(self.MASK, Gaussian(1.0, 0.5))
        field = jnp.full((2, 3), 1.5)
        expected = Gaussian(1.0, 0.5).log_prob(jnp.full(3, 1.5))
        np.testing.assert_allclose(masked.log_prob(field), expected, rtol=1e-6)


def _lower(n: int, seed: int) -> jnp.ndarray:
    """A well-conditioned lower-triangular factor with a positive diagonal."""
    a = jax.random.normal(jax.random.key(seed), (n, n))
    return jnp.tril(0.3 * a, -1) + jnp.diag(1.0 + jnp.abs(jnp.diag(a)))


class TestOperatorGaussian:
    """A scale operator L (sesmax#320): against a dense Cholesky and the diagonal."""

    @pytest.fixture(autouse=True)
    def _float64(self):
        with jax.enable_x64(True):
            yield

    def _kronecker(self) -> tuple[OperatorGaussian, jnp.ndarray, jnp.ndarray]:
        L_t, L_s = _lower(3, 0), _lower(4, 1)
        mean = jax.random.normal(jax.random.key(2), (3, 4))
        scale = gaussx_linalg.Kronecker(
            lx.MatrixLinearOperator(L_t, lx.lower_triangular_tag),
            lx.MatrixLinearOperator(L_s, lx.lower_triangular_tag),
        )
        return OperatorGaussian(scale, mean=mean), mean, jnp.kron(L_t, L_s)

    @pytest.mark.slow
    def test_a_kronecker_scale_is_the_dense_cholesky_of_its_covariance(self):
        prior, mean, dense = self._kronecker()
        # Σ = L Lᵀ, and its Cholesky factor is L: both factors are lower
        cholesky = jnp.linalg.cholesky(dense @ dense.T)
        np.testing.assert_allclose(cholesky, dense, rtol=1e-12, atol=1e-12)
        white = jax.random.normal(jax.random.key(3), (12,))
        value = mean.reshape(-1) + cholesky @ white
        np.testing.assert_allclose(prior.decode(white), value.reshape(3, 4), rtol=1e-12)
        np.testing.assert_allclose(
            prior.whiten(value.reshape(3, 4)),
            jsl.solve_triangular(cholesky, value - mean.reshape(-1), lower=True),
            rtol=1e-10,
        )
        np.testing.assert_allclose(
            prior.log_prob(value),
            jax.scipy.stats.multivariate_normal.logpdf(
                value, mean.reshape(-1), dense @ dense.T
            ),
            rtol=1e-12,
        )

    def test_it_is_a_control_map_whitened_by_its_scale(self):
        prior, mean, _ = self._kronecker()
        assert prior.size == 12
        assert prior.decode(prior.init_control()).shape == (3, 4)
        np.testing.assert_array_equal(prior.decode(prior.init_control()), mean)
        assert float(prior.penalty(jnp.full(12, 2.0))) == 24.0

    def test_a_diagonal_scale_is_the_gaussian_exactly(self):
        mean, std = jnp.array([7.0, -1.0, 0.5]), jnp.array([2.0, 0.1, 3.0])
        diagonal = OperatorGaussian(lx.DiagonalLinearOperator(std), mean=mean)
        gaussian = Gaussian(mean, std)
        white, value = jnp.array([1.5, -2.0, 0.25]), jnp.array([8.0, 0.0, 2.0])
        np.testing.assert_array_equal(diagonal.decode(white), gaussian.decode(white))
        np.testing.assert_array_equal(diagonal.whiten(value), gaussian.whiten(value))
        np.testing.assert_array_equal(diagonal.penalty(white), gaussian.penalty(white))
        np.testing.assert_allclose(
            diagonal.log_prob(value), gaussian.log_prob(value), rtol=1e-12
        )

    def test_the_mean_must_have_one_value_per_column(self):
        with pytest.raises(ValueError, match="one element per column"):
            OperatorGaussian(lx.DiagonalLinearOperator(jnp.ones(3)), mean=jnp.zeros(4))

    def test_a_leaf_carries_it_and_priors_reads_it_back(self):
        prior = OperatorGaussian(
            lx.DiagonalLinearOperator(jnp.ones(3)), mean=jnp.zeros(3)
        )
        model = eqx.tree_at(
            lambda m: m.params.F,
            Lorenz96.create(F=8.0),
            with_prior(jnp.zeros(3), prior),
        )
        assert eqx.tree_equal(priors(model)["params.F"], prior)
