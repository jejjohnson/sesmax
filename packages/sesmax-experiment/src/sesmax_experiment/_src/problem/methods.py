"""Least-squares, ensemble and variational methods: thin wrappers around the stack.

Each hands a :class:`Problem` to a library that owns the algorithm (optimistix
or argminax, filterax, vardax) and returns an :class:`EstimateResult`. None of them is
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

from sesmax_core import TransformedModel
from sesmax_experiment._src.problem.estimate import EstimateResult, gauss_newton_result
from sesmax_experiment._src.problem.problem import (
    STATE,
    Observations,
    Problem,
    _Whitened,
)
from sesmax_param.priors import Gaussian, MaskedGaussian, OperatorGaussian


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

    def __call__(self, problem: Problem) -> EstimateResult:
        """Solve the problem: the minimum, its cost and its posterior."""
        _needs_observations(problem, "LeastSquares")
        white, converged, count = _least_squares(problem, self.solver, self.max_steps)
        return gauss_newton_result(
            problem,
            white,
            converged=converged,
            n_evaluations=int(count),
            posterior=self.posterior,
        )


@eqx.filter_jit
def _least_squares(
    problem: Problem, solver: optx.AbstractLeastSquaresSolver, max_steps: int
) -> tuple[Array, Array, Array]:
    """The control at the minimum, whether the solver converged, and its steps."""
    solution = optx.least_squares(
        lambda w, _: problem.residual(w),
        solver,
        jnp.zeros(problem.size),
        max_steps=max_steps,
        throw=False,
    )
    converged = solution.result == optx.RESULTS.successful
    return solution.value, converged, solution.stats["num_steps"]


class _Codec(eqx.Module):
    """An encoder and a decoder, as ``.encode`` and ``.decode``."""

    to_latent: Any
    from_latent: Any

    def encode(self, value: Any) -> Any:
        return self.to_latent(value)

    def decode(self, latent: Any) -> Any:
        return self.from_latent(latent)


class _FlatCodec(eqx.Module):
    """The state codec on flat vectors, as filterax's ensembles hold them."""

    codec: _Codec
    template: Any

    def encode(self, flat: Float[Array, " state"]) -> Float[Array, " latent"]:
        _, unravel = ravel_pytree(self.template)
        return self.codec.encode(unravel(flat))

    def decode(self, latent: Float[Array, " latent"]) -> Float[Array, " state"]:
        return ravel_pytree(self.codec.decode(latent))[0]


def _state_codec(problem: Problem) -> tuple[_Codec, int]:
    """The map between the state and its latent control, and the latent size."""
    prior = problem.resolved_unknowns()[STATE]
    if isinstance(prior, MaskedGaussian):
        raise ValueError(
            "A latent filter needs a state whose control is a Gaussian or a "
            "ControlMap; a MaskedGaussian state has no encoder."
        )
    ((_, size, decoder),) = problem._layout()
    if isinstance(decoder, _Whitened):
        return _Codec(decoder.encode, decoder), size
    if isinstance(prior, OperatorGaussian):

        def whiten(state: Any, prior: OperatorGaussian = prior) -> Array:
            return prior.whiten(ravel_pytree(state)[0])

        return _Codec(whiten, decoder), size
    flat, _ = ravel_pytree(problem.state)
    mean = jnp.broadcast_to(ravel_pytree(prior.mean)[0], flat.shape)
    std = jnp.broadcast_to(ravel_pytree(prior.std)[0], flat.shape)

    def encode(state: Any, mean: Array = mean, std: Array = std) -> Array:
        return (ravel_pytree(state)[0] - mean) / std

    return _Codec(encode, decoder), size


class Ensemble(eqx.Module):
    """An ensemble Kalman process of filterax over the whitened control.

    ``n_members`` controls are drawn from the whitened prior ``N(0, I)``, and
    the process moves them to fit ``G(w) = -r(w)`` to zero with an identity
    noise, so that the data it fits are the misfit of ``Problem.misfit``.
    The prior enters once, through the draw: fitting ``w`` as data as well would
    count it a second time. For a linear ``r``, EKI run to its pseudo-time of 1
    from prior members ends near the posterior mean but with members too close
    together, because it does not perturb the data: on a linear test their
    standard deviation was 0.54 to 0.69 of the exact one, and their mean up to
    0.6 of it away. Read their spread as an indication, not an uncertainty; the
    transform update ``filterax.processes.ETKI`` is exact there. Each
    member is run through the window by ``Problem.misfit``. The estimate is
    the mean of the final members; the members themselves are kept in
    ``EstimateResult.members``, and there is no covariance.

    A latent filter, ``filterax.LatentETKF`` (any ``process`` with an
    ``assimilate`` method), runs instead through the window on a problem whose
    one unknown is the state, a ``Gaussian`` or a ``ControlMap`` such as
    a basis. Its latent coordinates are the state's block of the control,
    ``u``, so the members are drawn from ``N(0, I)`` there. The filter is
    built as ``process(latent_map=, dynamics=, obs_op=, **settings)``: the
    latent map is the unknown's decoder and its encoder; the dynamics are
    the model in the latent coordinates, a ``sesmax_core.TransformedModel``
    (a Galerkin projection for a basis) stepped by
    ``sesmax_core.da.FilteraxDynamics``; and ``obs_op`` is the operator of the
    problem's one ``Observations``, which filterax lifts through the decoder
    (``filterax.LiftedObs``). The forecast steps once from each saved time to
    the next, so the window must save after every step, and the observation
    error must be constant in time and unmasked. ``EstimateResult.trajectory`` holds
    the analysis mean at each saved time, ``estimate`` the state at the
    last, ``white`` and ``members`` the latent analysis at the last.

    Attributes:
        process: A filterax run loop, such as ``filterax.EKI``, built as
            ``process(forward_fn=, obs=, noise_cov=, **settings)`` and run
            with ``.run(members)``; or a latent filter such as
            ``filterax.LatentETKF``.
        n_members: ``N_E``.
        seed: The seed of the draw of the members.
        settings: More keyword arguments of ``process`` (``scheduler``,
            ``config``).
    """

    process: Any = eqx.field(static=True)
    n_members: int = eqx.field(static=True)
    seed: int = eqx.field(static=True, default=0)
    settings: Mapping[str, Any] = eqx.field(default_factory=dict)

    def __call__(self, problem: Problem) -> EstimateResult:
        """Solve the problem: the mean of the members, and the members."""
        _needs_observations(problem, "Ensemble")
        if hasattr(self.process, "assimilate"):
            return self._filter(problem)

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
        return EstimateResult(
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

    def _filter(self, problem: Problem) -> EstimateResult:
        """A latent filter through the window: the analysis at each saved time."""
        try:
            from sesmax_core.da import FilteraxDynamics
        except ImportError as exc:
            raise ImportError(
                "A latent filter needs filterax: install sesmax-experiment[da]."
            ) from exc
        unknowns = problem.resolved_unknowns()
        if problem.rest is not None:
            raise ValueError(
                "A latent filter compares the states of the model alone, so it takes "
                "no rest: use Minimise or LeastSquares."
            )
        if list(unknowns) != [STATE]:
            raise ValueError(
                "A latent filter estimates the state only: give "
                f"unknowns={{'state': ...}}, not {sorted(unknowns)}."
            )
        window = problem.window
        if window._on_grid() != list(range(1, window.size + 1)):
            raise ValueError(
                "A latent filter steps once between saved times: give a window "
                "that saves after every step (n_steps, or ts on every step)."
            )
        sets = problem.observation_sets()
        if len(sets) != 1 or not isinstance(sets[0], Observations):
            raise ValueError("A latent filter needs one set of Observations.")
        obs = sets[0]
        if obs.mask is not None:
            raise ValueError("A latent filter needs Observations without a mask.")
        n_obs = obs.values.shape[-1]
        if obs.std.ndim == 2 and obs.std.shape[0] != 1:
            raise ValueError(
                "A latent filter needs an observation error constant in time."
            )
        std = jnp.broadcast_to(obs.std[0] if obs.std.ndim == 2 else obs.std, (n_obs,))

        codec, size = _state_codec(problem)
        _, unravel = ravel_pytree(problem.state)
        latent = jnp.zeros(size, ravel_pytree(problem.state)[0].dtype)
        dynamics = FilteraxDynamics(
            model=TransformedModel(
                inner=problem.model, encode=codec.encode, decode=codec.decode
            ),
            template=latent,
        )

        def operator(flat: Float[Array, " state"]) -> Float[Array, " obs"]:
            return obs.operator(unravel(flat))

        flow = self.process(
            latent_map=_FlatCodec(codec, problem.state),
            dynamics=dynamics,
            obs_op=operator,
            **self.settings,
        )
        members = jax.random.normal(
            jax.random.key(self.seed), (self.n_members, size), latent.dtype
        )
        times = window.times
        out = flow.assimilate(
            members,
            [(obs.values[i], times[i]) for i in range(window.size)],
            lx.DiagonalLinearOperator(std**2),
            t0=window.t0,
            in_x_space=False,
        )
        means = jnp.mean(out.analysis_history, axis=1)
        trajectory = jax.vmap(unravel)(means)
        predicted = jax.vmap(obs.operator)(trajectory)
        residual = jnp.ravel((obs.values - predicted) / std)
        start = jnp.zeros(problem.size)
        white = jnp.mean(out.particles_z, axis=0)
        return EstimateResult(
            estimate={STATE: unravel(means[-1])},
            white=white,
            covariance=None,
            dof_signal=None,
            cost_start=problem.cost(start),
            cost_end=0.5 * jnp.sum(residual**2),
            expected_cost=jnp.asarray(0.5 * problem.count),
            converged=jnp.all(jnp.isfinite(means)),
            n_evaluations=window.size,
            members=out.particles_z,
            innovation=problem.misfit(start),
            analysis_residual=residual,
            trajectory=trajectory,
        )


class VariationalMethod(eqx.Module):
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
    errors come back as ``EstimateResult.estimate["model_error"]``, shape
    ``(N, D_x)`` with ``N`` the last step.

    vardax reports no status or step count, so ``converged`` says only that
    the analysis is finite and ``n_evaluations`` is 0. ``cost_end`` is the
    problem's cost at the analysed initial state, without model error.

    A retrieval (a window of one time, ``TimeWindow.at``, with or without a
    model) has no window of steps for 4D-Var, so it is refused; its cost is
    the same least-squares cost, which ``Minimise`` and ``LeastSquares``
    solve.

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

    def __call__(self, problem: Problem) -> EstimateResult:
        """Solve the problem: the analysed initial state, and the model error."""
        if problem.model is None or problem.window.single:
            raise ValueError(
                "VariationalMethod runs vardax's 4D-Var over a window of steps of a "
                "model; a retrieval at one time (TimeWindow.at) is solved by "
                "Minimise or LeastSquares."
            )
        try:
            import vardax

            from sesmax_core.da import VardaxForwardModel
        except ImportError as exc:
            raise ImportError(
                "VariationalMethod needs vardax: install sesmax-experiment[da]."
            ) from exc
        unknowns = problem.resolved_unknowns()
        if problem.rest is not None:
            raise ValueError(
                "VariationalMethod compares the states of the model alone, so it takes "
                "no rest: use Minimise or LeastSquares."
            )
        if list(unknowns) != [STATE]:
            raise ValueError(
                "VariationalMethod estimates the initial state only: give "
                f"unknowns={{'state': ...}}, not {sorted(unknowns)}."
            )
        steps = problem.window._on_grid()
        if steps is None or len(set(steps)) != len(steps):
            raise ValueError(
                "VariationalMethod needs a window on the step grid: n_steps, or ts "
                "that each fall on a different step of dt."
            )
        sets = problem.observation_sets()
        if len(sets) != 1 or not isinstance(sets[0], Observations):
            raise ValueError("VariationalMethod needs one set of Observations.")
        obs = sets[0]
        n_obs = obs.values.shape[-1]
        if obs.std.ndim == 2 and obs.std.shape[0] != 1:
            raise ValueError(
                "VariationalMethod needs an observation error constant in time."
            )
        std = obs.std[0] if obs.std.ndim == 2 else obs.std
        variance = jnp.broadcast_to(std, (n_obs,)) ** 2

        prior = unknowns[STATE]
        if not isinstance(prior, Gaussian):
            raise ValueError("VariationalMethod needs a Gaussian prior on the state.")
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
        return EstimateResult(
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
