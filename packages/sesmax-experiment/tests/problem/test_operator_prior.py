"""A Gaussian unknown whose scale is a gaussx operator (sesmax#320).

Lorenz-96 with 12 variables whose forcing is a field. Its prior has the
Kronecker scale ``L_t ⊗ L_s`` of a separable 3 x 4 prior. The cost of the
problem is that of the same problem with the dense factor, and a diagonal
scale gives the problem of today's diagonal ``Gaussian`` exactly.
"""

from __future__ import annotations

import dataclasses

import diffrax as dfx
import gaussx_linalg
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest
from argminax.solve import GaussNewtonCG

from sesmax_experiment.problem import (
    Gaussian,
    LeastSquares,
    Observations,
    OperatorGaussian,
    Problem,
    TimeWindow,
    estimate,
)
from sesmax_param import with_prior
from sesmax_param.basis import BasisForcing, HatInTime, SpatialBasis
from sesmax_testing import L96Params, L96State, Lorenz96


WINDOW = TimeWindow(dt=0.05, n_steps=5)

#: each test runs the window, over a second
pytestmark = pytest.mark.slow


@pytest.fixture(autouse=True, scope="module")
def _float64():
    with jax.enable_x64(True):
        yield


def _lower(n: int, seed: int) -> jnp.ndarray:
    a = jax.random.normal(jax.random.key(seed), (n, n))
    return 0.2 * (jnp.tril(0.3 * a, -1) + jnp.diag(1.0 + jnp.abs(jnp.diag(a))))


def _problem(prior) -> Problem:
    """Every variable seen at every step, from a forcing near 8."""
    truth = Lorenz96.create(F=8.0 + 0.5 * jnp.sin(jnp.arange(12.0)))
    state = L96State(x=8.0 + jnp.sin(jnp.arange(12.0)))
    seen = WINDOW.run(truth, state).x
    return Problem(
        model=Lorenz96.create(F=jnp.zeros(12)),
        state=state,
        window=WINDOW,
        observations=Observations(values=seen, std=0.1, operator=lambda s: s.x),
        unknowns={"params.F": prior},
    )


def _factors() -> tuple[jnp.ndarray, jnp.ndarray]:
    return _lower(3, 0), _lower(4, 1)


def test_a_kronecker_scale_gives_the_cost_of_the_dense_factor():
    L_t, L_s = _factors()
    mean = jnp.full(12, 8.0)
    kronecker = OperatorGaussian(
        gaussx_linalg.Kronecker(
            lx.MatrixLinearOperator(L_t, lx.lower_triangular_tag),
            lx.MatrixLinearOperator(L_s, lx.lower_triangular_tag),
        ),
        mean=mean,
    )
    dense = OperatorGaussian(
        lx.MatrixLinearOperator(jnp.kron(L_t, L_s), lx.lower_triangular_tag),
        mean=mean,
    )
    structured, reference = _problem(kronecker), _problem(dense)
    assert structured.size == reference.size == 12
    white = jax.random.normal(jax.random.key(3), (12,))
    np.testing.assert_allclose(
        structured.cost(white), reference.cost(white), rtol=1e-12
    )
    np.testing.assert_allclose(
        jax.grad(structured.cost)(white), jax.grad(reference.cost)(white), rtol=1e-10
    )
    # the control is ω of the prior: z = μ + (L_t ⊗ L_s) ω
    np.testing.assert_allclose(
        structured.decode(white)["params.F"], mean + jnp.kron(L_t, L_s) @ white
    )


def test_a_diagonal_scale_is_the_problem_of_the_gaussian_exactly():
    std = 0.5 + 0.1 * jnp.arange(12.0)
    diagonal = _problem(
        OperatorGaussian(lx.DiagonalLinearOperator(std), mean=8.0 * jnp.ones(12))
    )
    gaussian = _problem(Gaussian(8.0 * jnp.ones(12), std))
    white = jax.random.normal(jax.random.key(4), (12,))
    assert diagonal.size == gaussian.size
    np.testing.assert_array_equal(diagonal.cost(white), gaussian.cost(white))
    np.testing.assert_array_equal(
        jax.grad(diagonal.cost)(white), jax.grad(gaussian.cost)(white)
    )


def test_the_prior_must_cover_the_leaf():
    problem = _problem(OperatorGaussian(lx.DiagonalLinearOperator(jnp.ones(6))))
    with pytest.raises(ValueError, match=r"prior of 6 values and the leaf holds 12"):
        problem.decode(jnp.zeros(6))


class _ForcedLorenz96(Lorenz96):
    """Lorenz-96 with a basis forcing added to its tendency."""

    forcing: BasisForcing | None = None

    def vector_field(self, t, state, args=None):
        x_dot = super().vector_field(t, state, args).x
        return L96State(x=x_dot + self.forcing(t))


def test_a_kronecker_prior_on_basis_coefficients_is_a_default_unknown():
    """``BasisForcing(coeffs=with_prior(..., OperatorGaussian(kron)))``, sesmax#325.

    The prior on the (K, M) coefficients is on the leaf, so a problem with no
    unknowns finds it, and its estimate is that of the dense factor's prior.
    """
    K, M = 2, 12
    # unit-scale factors, so that the data and not the prior set the estimate
    L_t, L_s = 5.0 * _lower(K, 5), 5.0 * _lower(M, 6)
    times = HatInTime(knots=jnp.array([0.0, WINDOW.dt * WINDOW.n_steps]))
    spatial = SpatialBasis.from_array(jnp.eye(M))

    def model(coeffs) -> _ForcedLorenz96:
        forcing = BasisForcing(
            coeffs=coeffs, spatial=spatial, temporal=times, grid_shape=(M,)
        )
        return _ForcedLorenz96(params=L96Params(F=8.0), forcing=forcing)

    truth_coeffs = jnp.stack([jnp.sin(jnp.arange(12.0)), jnp.cos(jnp.arange(12.0))])
    state = L96State(x=8.0 + jnp.sin(jnp.arange(12.0)))
    seen = WINDOW.run(model(truth_coeffs), state).x
    kron = OperatorGaussian(
        gaussx_linalg.Kronecker(
            lx.MatrixLinearOperator(L_t, lx.lower_triangular_tag),
            lx.MatrixLinearOperator(L_s, lx.lower_triangular_tag),
        ),
        mean=jnp.zeros((K, M)),
    )
    problem = Problem(
        model=model(with_prior(jnp.zeros((K, M)), kron)),
        state=state,
        window=WINDOW,
        observations=Observations(values=seen, std=0.1, operator=lambda s: s.x),
        # Gauss-Newton takes forward-mode derivatives of the trajectory
        adjoint=dfx.DirectAdjoint(),
    )
    assert list(problem.resolved_unknowns()) == ["forcing.coeffs"]
    assert problem.size == K * M
    dense = OperatorGaussian(
        lx.MatrixLinearOperator(jnp.kron(L_t, L_s), lx.lower_triangular_tag),
        mean=jnp.zeros((K, M)),
    )
    reference = dataclasses.replace(problem, unknowns={"forcing.coeffs": dense})
    method = LeastSquares(GaussNewtonCG(rtol=1e-10, atol=1e-10))
    found = estimate(problem, method=method).estimate["forcing.coeffs"]
    expected = estimate(reference, method=method).estimate["forcing.coeffs"]
    assert found.shape == (K, M)
    np.testing.assert_allclose(found, expected, rtol=1e-8, atol=1e-10)
    # the data pull the coefficients from the prior mean towards the truth
    assert float(jnp.linalg.norm(found - truth_coeffs)) < 0.5 * float(
        jnp.linalg.norm(truth_coeffs)
    )
