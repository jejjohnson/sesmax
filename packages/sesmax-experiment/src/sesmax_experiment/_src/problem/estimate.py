"""How a problem is solved, the verbs, and what an estimate comes back with."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol

import equinox as eqx
import jax.numpy as jnp
import optimistix as optx
from argminax.curvature import gauss_newton
from argminax.diagnose import averaging_kernel, degrees_of_freedom
from jaxtyping import Array, Bool, Float, PyTree

from sesmax_experiment._src.problem.problem import Problem


class Result(eqx.Module):
    """An estimate, with what is needed to judge it.

    Attributes:
        estimate: ``z_hat`` by path; a leaf that carries a prior is given in
            its stored coordinates.
        white: ``w_hat``, the same in whitened coordinates.
        covariance: ``P``, the whitened Gauss-Newton posterior covariance
            ``(I + J_r^T J_r)^-1``, or ``None`` where a method gives none.
        dof_signal: ``d_s = D_z - tr P``, or ``None`` with no covariance.
        cost_start: ``J`` at the prior mean.
        cost_end: ``J`` at the estimate.
        expected_cost: ``1/2 N_y``, the expected cost at the minimum when
            the priors and the error are right.
        converged: Whether the method reports success.
        n_evaluations: The number of steps the method took.
    """

    estimate: dict[str, PyTree]
    white: Float[Array, " control"]
    covariance: Float[Array, "control control"] | None
    dof_signal: Float[Array, ""] | None
    cost_start: Float[Array, ""]
    cost_end: Float[Array, ""]
    expected_cost: Float[Array, ""]
    converged: Bool[Array, ""]
    n_evaluations: int = eqx.field(static=True)

    def diagnose(self) -> Mapping[str, Float[Array, ""]]:
        """The cost summaries: start, end, the expected end and their ratio.

        A ratio near 1 says the priors and the observation error agree with
        the data. Innovations, chi-squared by observation and spread come with
        sesmax#274.
        """
        return {
            "cost_start": self.cost_start,
            "cost_end": self.cost_end,
            "expected_cost": self.expected_cost,
            "cost_ratio": self.cost_end / self.expected_cost,
        }


class Method(Protocol):
    """How a problem is solved. Nothing in here is an algorithm of ours."""

    def __call__(self, problem: Problem) -> Result:
        """Solve the problem."""
        ...


def _posterior(problem: Problem, white: Array) -> tuple[Array, Array]:
    """The whitened Gauss-Newton covariance and the degrees of freedom for signal.

    argminax builds the Laplace posterior from the residual ``(w, r)``, whose
    Jacobian is reached by reverse passes, which the default adjoint allows.
    """
    posterior = gauss_newton(
        lambda w, _: problem.residual(w), white, dense=True, jac="bwd"
    )
    covariance = posterior.covariance().as_matrix()
    dof = degrees_of_freedom(averaging_kernel(posterior)).value
    return covariance, dof


class Minimise(eqx.Module):
    """Minimise ``J(w)`` with an optimistix minimiser, from ``w = 0``.

    BFGS needs only reverse mode, so the problem's default adjoint serves.
    After the minimum the Gauss-Newton posterior is formed in whitened
    coordinates, unless ``posterior`` is ``False``.

    Attributes:
        solver: An optimistix minimiser, such as ``optx.BFGS(rtol, atol)``.
        max_steps: The most steps the minimiser may take.
        posterior: Whether to compute the covariance and ``d_s``.
    """

    solver: optx.AbstractMinimiser
    max_steps: int = eqx.field(static=True, default=10_000)
    posterior: bool = eqx.field(static=True, default=True)

    def __call__(self, problem: Problem) -> Result:
        """Solve the problem: the minimum, its cost and its posterior."""
        if problem.observations is None:
            raise ValueError("Minimise needs a problem with observations.")
        start = jnp.zeros(problem.size)
        solution = optx.minimise(
            lambda w, _: problem.cost(w),
            self.solver,
            start,
            max_steps=self.max_steps,
            throw=False,
        )
        white = solution.value
        covariance, dof = _posterior(problem, white) if self.posterior else (None, None)
        return Result(
            estimate=problem.decode(white),
            white=white,
            covariance=covariance,
            dof_signal=dof,
            cost_start=problem.cost(start),
            cost_end=problem.cost(white),
            expected_cost=jnp.asarray(0.5 * problem.observations.count),
            converged=solution.result == optx.RESULTS.successful,
            n_evaluations=int(solution.stats["num_steps"]),
        )


def simulate(problem: Problem, *, at: Float[Array, " control"] | None = None) -> Any:
    """``x_t(mu_z)``, or ``x_t(z)`` at a whitened control, over the window.

    No unknown is estimated: the unknowns sit at their prior means, or at
    ``at``. This is the verb of the run half (``sesmax_experiment.sim``) for
    a problem instead of a run spec.

    Args:
        problem: The problem; it needs no observations.
        at: A whitened control, or ``None`` for ``w = 0``.

    Returns:
        The states after each step, stacked along a leading axis.
    """
    white = jnp.zeros(problem.size) if at is None else at
    return problem.run(white)


def estimate(problem: Problem, *, method: Method) -> Result:
    """``z_hat = argmin J(z)``: the unknowns of a problem, by a method.

    Args:
        problem: The problem, with observations.
        method: How it is solved, such as ``Minimise(optx.BFGS(...))``.

    Returns:
        The estimate and what is needed to judge it.
    """
    return method(problem)
