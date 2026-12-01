"""Least-squares, ensemble and variational methods: thin wrappers around the stack.

Each hands a :class:`Problem` to a library that owns the algorithm (optimistix
or argminax, filterax, vardax) and returns a :class:`Result`. None of them is
an algorithm of ours.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
import optimistix as optx
from jax.flatten_util import ravel_pytree
from jaxtyping import Array, Float

from sesmax_experiment._src.problem.estimate import Result, gauss_newton_result
from sesmax_experiment._src.problem.problem import STATE, Observations, Problem
from sesmax_param.priors import Gaussian


def _needs_observations(problem: Problem, method: str) -> None:
    if not problem.observation_sets():
        raise ValueError(f"{method} needs a problem with observations.")


class LeastSquares(eqx.Module):
    """Minimise ``J(w) = 1/2 ||(w, r(w))||^2`` with a least-squares solver, from 0.

    The solver sees the residual ``(w, r)`` of ``Problem.residual``, so a
    Gauss-Newton method forms ``I + J_r^T J_r`` from Jacobian products. Both
    optimistix's ``LevenbergMarquardt`` and argminax's ``GaussNewtonCG`` take
    forward-mode products through the window, which diffrax's default
    adjoint refuses: give the problem ``adjoint=diffrax.DirectAdjoint()``.
    After the minimum the Gauss-Newton posterior is formed as for
    ``Minimise``.

    Attributes:
        solver: An optimistix least-squares solver, such as
            ``optx.LevenbergMarquardt(rtol, atol)`` or
            ``argminax.solve.GaussNewtonCG(rtol, atol)``.
        max_steps: The most steps the solver may take.
        posterior: Whether to compute the covariance and ``d_s``.
    """

    solver: optx.AbstractLeastSquaresSolver
    max_steps: int = eqx.field(static=True, default=10_000)
    posterior: bool = eqx.field(static=True, default=True)

    def __call__(self, problem: Problem) -> Result:
        """Solve the problem: the minimum, its cost and its posterior."""
        _needs_observations(problem, "LeastSquares")
        solution = optx.least_squares(
            lambda w, _: problem.residual(w),
            self.solver,
            jnp.zeros(problem.size),
            max_steps=self.max_steps,
            throw=False,
        )
        return gauss_newton_result(
            problem,
            solution.value,
            converged=solution.result == optx.RESULTS.successful,
            n_evaluations=int(solution.stats["num_steps"]),
            posterior=self.posterior,
        )


class Ensemble(eqx.Module):
    """An ensemble Kalman process of filterax over the whitened control.

    ``n_members`` controls are drawn from the whitened prior ``N(0, I)``, and
    the process moves them to fit ``G(w) = -r(w)`` to zero with an identity
    noise, so that the data it fits are the misfit of ``Problem.misfit``.
    The prior enters once, through the draw: EKI run to its pseudo-time of 1
    from prior members is the Gaussian posterior for a linear ``r``, and
    fitting ``w`` as data as well would count the prior a second time. Each
    member is run through the window by ``Problem.misfit``. The estimate is
    the mean of the final members; the members themselves are kept in
    ``Result.members``, and there is no covariance.

    Attributes:
        process: A filterax run loop, such as ``filterax.EKI``, built as
            ``process(forward_fn=, obs=, noise_cov=, **settings)`` and run
            with ``.run(members)``.
        n_members: ``N_E``.
        seed: The seed of the draw of the members.
        settings: More keyword arguments of ``process`` (``scheduler``,
            ``config``).
    """

    process: Any = eqx.field(static=True)
    n_members: int = eqx.field(static=True)
    seed: int = eqx.field(static=True, default=0)
    settings: Mapping[str, Any] = eqx.field(default_factory=dict)

    def __call__(self, problem: Problem) -> Result:
        """Solve the problem: the mean of the members, and the members."""
        _needs_observations(problem, "Ensemble")

        @jax.jit
        def forward(white: Float[Array, " control"]) -> Float[Array, " data"]:
            # G(w) = -r(w), so y - G(w) = r(w); the prior is in the draw
            return -problem.misfit(white)

        start = jnp.zeros(problem.size)
        size = jax.eval_shape(forward, start).shape[0]
        members = jax.random.normal(
            jax.random.key(self.seed), (self.n_members, problem.size)
        )
        noise = lx.IdentityLinearOperator(jax.ShapeDtypeStruct((size,), start.dtype))
        out = self.process(
            forward_fn=forward, obs=jnp.zeros(size), noise_cov=noise, **self.settings
        ).run(members)
        return Result(
            estimate=problem.decode(out.mean),
            white=out.mean,
            covariance=None,
            dof_signal=None,
            cost_start=problem.cost(start),
            cost_end=problem.cost(out.mean),
            expected_cost=jnp.asarray(0.5 * problem.count),
            converged=jnp.asarray(out.converged),
            n_evaluations=out.n_iterations,
            members=out.particles,
            innovation=problem.misfit(start),
            analysis_residual=problem.misfit(out.mean),
        )


class Variational(eqx.Module):
    """vardax's 4D-Var on a problem whose one unknown is the initial state.

    The problem's model is driven through ``sesmax_core.da.VardaxForwardModel``,
    which passes the window's ``t0`` to every step, so it is exact for an
    autonomous model. Its window of ``T`` steps is vardax's window of ``T + 1``
    times with nothing seen at the first; a window of ``ts`` on the step grid,
    up to step ``N``, is one of ``N + 1`` times with nothing seen at the steps
    between them. Its one ``Observations`` gives the operator, the values, the
    mask and a diagonal error that is the same at every step. The prior of
    ``"state"`` gives the background and a diagonal background covariance.
    ``WeakFourDVar`` also needs ``model_err_cov_op`` in ``settings``; its model
    errors come back as ``Result.estimate["model_error"]``, shape
    ``(N, D_x)`` with ``N`` the last step.

    vardax reports no status or step count, so ``converged`` says only that
    the analysis is finite and ``n_evaluations`` is 0. ``cost_end`` is the
    problem's cost at the analysed initial state, without model error.

    Attributes:
        variational: A vardax 4D-Var class, ``vardax.WeakFourDVar`` or
            ``vardax.StrongFourDVar``.
        settings: More keyword arguments of it (``model_err_cov_op``,
            ``minimiser``, ``max_steps``, ``cov_solver``); the covariances
            are solved with ``lx.AutoLinearSolver(well_posed=True)`` unless
            ``cov_solver`` is given.
    """

    variational: Any = eqx.field(static=True)
    settings: Mapping[str, Any] = eqx.field(default_factory=dict)

    def __call__(self, problem: Problem) -> Result:
        """Solve the problem: the analysed initial state, and the model error."""
        try:
            import vardax

            from sesmax_core.da import VardaxForwardModel
        except ImportError as exc:
            raise ImportError(
                "Variational needs vardax: install sesmax-experiment[da]."
            ) from exc
        unknowns = problem.resolved_unknowns()
        if list(unknowns) != [STATE]:
            raise ValueError(
                "Variational estimates the initial state only: give "
                f"unknowns={{'state': ...}}, not {sorted(unknowns)}."
            )
        steps = problem.window._on_grid()
        if steps is None or len(set(steps)) != len(steps):
            raise ValueError(
                "Variational needs a window on the step grid: n_steps, or ts "
                "that each fall on a different step of dt."
            )
        sets = problem.observation_sets()
        if len(sets) != 1 or not isinstance(sets[0], Observations):
            raise ValueError("Variational needs one set of Observations.")
        obs = sets[0]
        n_obs = obs.values.shape[-1]
        if obs.std.ndim == 2 and obs.std.shape[0] != 1:
            raise ValueError("Variational needs an observation error constant in time.")
        std = obs.std[0] if obs.std.ndim == 2 else obs.std
        variance = jnp.broadcast_to(std, (n_obs,)) ** 2

        prior = unknowns[STATE]
        if not isinstance(prior, Gaussian):
            raise ValueError("Variational needs a Gaussian prior on the state.")
        flat, unravel = ravel_pytree(problem.state)
        mean = jnp.broadcast_to(ravel_pytree(prior.mean)[0], flat.shape)
        std = jnp.broadcast_to(ravel_pytree(prior.std)[0], flat.shape)
        mask = jnp.ones_like(obs.values) if obs.mask is None else obs.mask
        # vardax's window holds x_0 .. x_N; nothing is seen at x_0 or between ts
        rows = jnp.asarray(steps)
        grid = jnp.zeros((steps[-1] + 1, n_obs), obs.values.dtype)
        values = grid.at[rows].set(obs.values)[None]
        seen = grid.at[rows].set(mask.astype(grid.dtype))
        settings = {"cov_solver": lx.AutoLinearSolver(well_posed=True)}
        settings.update(self.settings)
        method = self.variational(
            forward=VardaxForwardModel(
                model=problem.model,
                template=problem.state,
                dt=problem.window.dt,
                t0=problem.window.t0,
            ),
            obs_op=lambda x: obs.operator(unravel(x)),
            prior_mean=mean,
            prior_cov_op=lx.DiagonalLinearOperator(std**2),
            obs_cov_op=lx.DiagonalLinearOperator(variance),
            **settings,
        )
        analysis = method(vardax.Batch1D(input=values, mask=seen[None]))
        # WeakFourDVar gives (x_0, eta) per window, StrongFourDVar x_0
        weak = isinstance(analysis, tuple)
        x0 = analysis[0][0] if weak else analysis[0]
        white = (x0 - mean) / std
        estimate = {STATE: unravel(x0)}
        if weak:
            estimate["model_error"] = analysis[1][0]
        return Result(
            estimate=estimate,
            white=white,
            covariance=None,
            dof_signal=None,
            cost_start=problem.cost(jnp.zeros(problem.size)),
            cost_end=problem.cost(white),
            expected_cost=jnp.asarray(0.5 * problem.count),
            converged=jnp.all(jnp.isfinite(x0)),
            n_evaluations=0,
            innovation=problem.misfit(jnp.zeros(problem.size)),
            analysis_residual=problem.misfit(white),
        )
