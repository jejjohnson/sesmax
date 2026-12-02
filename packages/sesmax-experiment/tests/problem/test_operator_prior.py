"""A Gaussian unknown whose scale is a gaussx operator (sesmax#320).

Lorenz-96 with 12 variables whose forcing is a field. Its prior has the
Kronecker scale ``L_t ⊗ L_s`` of a separable 3 x 4 prior. The cost of the
problem is that of the same problem with the dense factor, and a diagonal
scale gives the problem of today's diagonal ``Gaussian`` exactly.
"""

from __future__ import annotations

import gaussx
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import pytest

from sesmax_experiment.problem import (
    Gaussian,
    Observations,
    OperatorGaussian,
    Problem,
    Window,
)
from sesmax_testing import L96State, Lorenz96


WINDOW = Window(dt=0.05, n_steps=5)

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
        gaussx.Kronecker(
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
