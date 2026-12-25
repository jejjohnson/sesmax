"""How a problem is solved, the verbs, and what an estimate comes back with."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple, Protocol

import equinox as eqx
import jax.numpy as jnp
import optimistix as optx
from argminax.curvature import gauss_newton
from argminax.diagnose import averaging_kernel, degrees_of_freedom
from jaxtyping import Array, Bool, Float, PyTree

from sesmax_experiment._src.problem.fit import (
    FitCheckpointing,
    Iterate,
    best_iterate,
    initial_iterate,
    stepped_minimise,
)
from sesmax_experiment._src.problem.problem import Problem


class EstimateResult(eqx.Module):
    """An estimate, with what is needed to judge it.

    Attributes:
        estimate: ``z_hat`` by path; a leaf that carries a prior is given in
            its stored coordinates. A filter gives the state at the last saved
            time (see ``trajectory``).
        white: ``w_hat``, the same in whitened coordinates; for an unknown
            that is a ``ControlMap``, its latent coordinates whitened by
            its penalty, which ``Problem.latent`` turns into ``ω``.
        covariance: ``P``, the whitened Gauss-Newton posterior covariance
            ``(I + J_r^T J_r)^-1``, or ``None`` where a method gives none;
            ``Problem.unknown_covariance`` maps it to each unknown, as
            ``Φ P Φᵀ`` for a basis.
        dof_signal: ``d_s = D_z - tr P``, or ``None`` with no covariance.
        cost_start: ``J`` at the prior mean.
        cost_end: ``J`` at the estimate.
        expected_cost: ``1/2 N_y``, the expected cost at the minimum when
            the priors and the error are right.
        converged: Whether the method reports success.
        n_evaluations: The number of steps the method took.
        members: The whitened ensemble ``(N_E, D_z)`` of an ensemble method,
            or ``None``; its spread stands in for ``covariance``.
        innovation: ``d = r(0)``, the stacked misfit at the prior mean, in
            units of ``sigma_eps`` (zero where masked), or ``None``.
        analysis_residual: ``r(w_hat)``, the same at the estimate, or ``None``.
            For a filter it is the misfit of the analysis mean at each saved
            time, and ``cost_end`` is ``½‖r_a‖²``.
        trajectory: The analysis mean at the ``T`` saved times, stacked along
            a leading axis in the structure of the state, for a filter, which
            estimates the state at each time and not one run of the model;
            ``None`` otherwise.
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
    members: Float[Array, "member control"] | None = None
    innovation: Float[Array, " stacked"] | None = None
    analysis_residual: Float[Array, " stacked"] | None = None
    trajectory: PyTree | None = None

    def diagnose(self) -> Mapping[str, Float[Array, ""]]:
        """The cost summaries, and the consistency of the innovations and spread.

        ``cost_ratio`` near 1 says the priors and the observation error agree
        with the data. With the innovation ``d`` of the prior mean and the
        residual ``r_a`` at the estimate, both in units of ``sigma_eps``, the
        whitened innovation covariance is ``S = I + J_r J_r^T``, and for a
        linear operator ``S^-1 d = r_a``, so ``chi2 = d^T r_a / N_y`` (the
        statistic of filterax's ``chi2_normalized``) averages to 1 when the
        priors and the error are right. It is also Desroziers et al.'s (2005)
        diagnosis of the observation error in these units, ``E[r_a d^T] = I``.
        filterax is an optional extra of the package, so the two sums are
        written here.
        ``innovation_mean`` and ``innovation_rms`` are over the ``N_y``
        values that carry weight. ``spread`` is the RMS whitened spread of the
        estimate, from ``covariance`` or ``members`` (1 is the prior's).

        Returns:
            ``cost_start``, ``cost_end``, ``expected_cost`` and
            ``cost_ratio``; ``innovation_mean``, ``innovation_rms`` and
            ``chi2`` where the result has its residuals; ``spread`` where it
            has a covariance or members.
        """
        out = {
            "cost_start": self.cost_start,
            "cost_end": self.cost_end,
            "expected_cost": self.expected_cost,
            "cost_ratio": self.cost_end / self.expected_cost,
        }
        if self.innovation is not None and self.analysis_residual is not None:
            n_obs = 2.0 * self.expected_cost
            d = self.innovation
            out["innovation_mean"] = jnp.sum(d) / n_obs
            out["innovation_rms"] = jnp.sqrt(jnp.sum(d**2) / n_obs)
            out["chi2"] = jnp.dot(d, self.analysis_residual) / n_obs
        if self.covariance is not None:
            out["spread"] = jnp.sqrt(jnp.mean(jnp.diag(self.covariance)))
        elif self.members is not None:
            out["spread"] = jnp.sqrt(jnp.mean(jnp.var(self.members, axis=0, ddof=1)))
        return out


class EstimationMethod(Protocol):
    """How a problem is solved. Nothing in here is an algorithm of ours."""

    def __call__(self, problem: Problem) -> EstimateResult:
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

    Without ``monitors``, ``record``, ``checkpointing`` or ``start`` the fit
    is one compiled ``optx.minimise``. With any of them it is stepped from the
    host, an iteration at a time, and watched as a run is: each iteration is
    a chunk, the monitors are asked with the problem as the model and an
    :class:`Iterate` as the state, the record gets the line of a run (through
    the run's ``HealthRecord``), and the checkpoint holds the minimiser's
    state as well as the control, so that a fit continued from it is the
    uninterrupted one. The control equals that of the compiled call. A
    monitor that asks to stop raises ``sesmax_experiment.run.RunStopped``,
    whose ``frame.state`` is the iterate to continue from. One that asks as
    ``complete``, as ``HeldOutMonitor`` does, ends the fit instead: the estimate
    comes back with ``converged`` false. A monitor with an iterate in ``best``
    decides which one the estimate is, and the last one is not kept. An earlier
    one is not the minimum, so ``converged`` is false for it too, even when the
    minimiser ran to its end.

    Attributes:
        solver: An optimistix minimiser, such as ``optx.BFGS(rtol, atol)``.
        max_steps: The most steps the minimiser may take, counted from the
            start of the fit.
        posterior: Whether to compute the covariance and ``d_s``.
        monitors: Fit monitors, such as ``CostMonitor()`` and
            ``ExpectedCostMonitor(n_obs)`` (``sesmax_experiment.monitor``).
        record: A ``MetricWriter``, such as ``pipekit_experiment.JSONLWriter``,
            for a line of numbers per iteration.
        checkpointing: When and where to write ``(w_i, s_i)``.
        start: An iterate to continue from, as ``FitCheckpointing.latest`` or a
            stopped fit gives it.
    """

    solver: optx.AbstractMinimiser
    max_steps: int = eqx.field(static=True, default=10_000)
    posterior: bool = eqx.field(static=True, default=True)
    monitors: Sequence[Any] = eqx.field(static=True, default=(), converter=tuple)
    record: Any = eqx.field(static=True, default=None)
    checkpointing: FitCheckpointing | None = eqx.field(static=True, default=None)
    start: Iterate | None = None

    @property
    def watched(self) -> bool:
        """Whether the fit is stepped from the host."""
        return bool(self.monitors) or any(
            x is not None for x in (self.record, self.checkpointing, self.start)
        )

    def initial(
        self, problem: Problem, white: Float[Array, " control"] | None = None
    ) -> Iterate:
        """The minimiser's state at ``white`` (``w = 0`` by default), before a step.

        It is the structure ``FitCheckpointing.latest`` reads into; a fit started
        from the control of another fit has none of its memory.
        """
        return initial_iterate(problem, self.solver, white)

    def __call__(self, problem: Problem) -> EstimateResult:
        """Solve the problem: the minimum, its cost and its posterior."""
        if not problem.observation_sets():
            raise ValueError("Minimise needs a problem with observations.")
        if self.watched:
            iterate, converged = stepped_minimise(
                problem,
                self.solver,
                max_steps=self.max_steps,
                monitors=self.monitors,
                record=self.record,
                checkpointing=self.checkpointing,
                start=self.start,
            )
            best = best_iterate(self.monitors, iterate)
            return gauss_newton_result(
                problem,
                best.white,
                # an earlier iterate is not the minimum that the minimiser found
                converged=converged & (best.index == iterate.index),
                n_evaluations=iterate.index,
                posterior=self.posterior,
            )
        white, converged, count = _minimised(problem, self.solver, self.max_steps)
        return gauss_newton_result(
            problem,
            white,
            converged=converged,
            n_evaluations=int(count),
            posterior=self.posterior,
        )


# The problem is an argument of what is compiled, here and in `fit` and `methods`: a
# closure over it would compile again for every window, and its compiled code would keep
# the arrays of that window.


@eqx.filter_jit
def _minimised(
    problem: Problem, solver: optx.AbstractMinimiser, max_steps: int
) -> tuple[Array, Array, Array]:
    """The control at the minimum, whether the solver converged, and its steps."""
    solution = optx.minimise(
        lambda w, _: problem.cost(w),
        solver,
        jnp.zeros(problem.size),
        max_steps=max_steps,
        throw=False,
    )
    converged = solution.result == optx.RESULTS.successful
    return solution.value, converged, solution.stats["num_steps"]


class _Judged(NamedTuple):
    """What `gauss_newton_result` computes at a minimum."""

    estimate: dict[str, PyTree]
    covariance: Array | None
    dof_signal: Array | None
    cost_start: Array
    cost_end: Array
    innovation: Array
    analysis_residual: Array


@eqx.filter_jit
def _judged(problem: Problem, white: Array, posterior: bool) -> _Judged:
    covariance, dof = _posterior(problem, white) if posterior else (None, None)
    start = jnp.zeros(problem.size)
    return _Judged(
        estimate=problem.decode(white),
        covariance=covariance,
        dof_signal=dof,
        cost_start=problem.cost(start),
        cost_end=problem.cost(white),
        innovation=problem.misfit(start),
        analysis_residual=problem.misfit(white),
    )


def gauss_newton_result(
    problem: Problem,
    white: Float[Array, " control"],
    *,
    converged: Bool[Array, ""],
    n_evaluations: int,
    posterior: bool,
) -> EstimateResult:
    """The ``EstimateResult`` of a gradient method at its minimum ``white``.

    The covariance and ``d_s`` are the whitened Gauss-Newton posterior at the
    minimum, unless ``posterior`` is ``False``.
    """
    return EstimateResult(
        **_judged(problem, white, posterior)._asdict(),
        white=white,
        expected_cost=jnp.asarray(0.5 * problem.count),
        converged=converged,
        n_evaluations=n_evaluations,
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


def estimate(problem: Problem, *, method: EstimationMethod) -> EstimateResult:
    """``z_hat = argmin J(z)``: the unknowns of a problem, by a method.

    ``Minimise`` and ``LeastSquares`` compile once for all problems of the same shapes
    and settings, such as the windows of a year. Pad the observations of the windows
    to one length for that (``PointObservations.valid``), count the time from the start
    of each window, since a ``TimeWindow`` is a setting, and give them the same
    functions, not a new ``lambda`` each time.

    Args:
        problem: The problem, with observations.
        method: How it is solved, such as ``Minimise(optx.BFGS(...))``.

    Returns:
        The estimate and what is needed to judge it.
    """
    return method(problem)
