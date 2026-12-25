"""Twin experiments: a truth, observations of it, an estimate and its error."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
from diagnostix.skill import rmse
from jax.flatten_util import ravel_pytree
from jaxtyping import Array, Float, PRNGKeyArray, PyTree

from sesmax_core.train import rollout
from sesmax_experiment._src.problem.estimate import (
    EstimateResult,
    EstimationMethod,
    estimate,
)
from sesmax_experiment._src.problem.observations import (
    PointObservations,
    observation_operator,
)
from sesmax_experiment._src.problem.problem import STATE, Observations, Problem


class TwinResult(eqx.Module):
    """An estimate next to the truth it was made from.

    Attributes:
        result: The estimate.
        truth: The true value of each unknown, by path, in the coordinates of
            the estimate (a leaf that carries a prior in its stored ones); for
            a filter, the state at the last saved time.
        rmse: The RMS error of the estimate, by path.
        prior_rmse: The RMS error of the prior mean, by path.
        observations: The synthetic observations the estimate was made from.
        held_out: Those of the set that was left out, or ``None``.
    """

    result: EstimateResult
    truth: dict[str, PyTree]
    rmse: dict[str, Float[Array, ""]]
    prior_rmse: dict[str, Float[Array, ""]]
    observations: Any
    held_out: Any = None


def _draw(
    obs: Observations | PointObservations,
    model: Any,
    problem: Problem,
    trajectory: PyTree,
    key: PRNGKeyArray,
) -> Observations | PointObservations:
    """``y = h(x_truth) + eps``, with ``eps ~ N(0, sigma_eps^2)`` diagonal."""
    if isinstance(obs, Observations):
        seen = jax.vmap(obs.operator)(trajectory)
    else:
        reading = observation_operator(obs, model, problem.window)
        seen = reading(trajectory)
        # a row with no weight reads NaN; it stays without weight
        seen = jnp.where(reading.weight(problem.state), seen, 0.0)
    noise = jnp.broadcast_to(obs.std, seen.shape) * jax.random.normal(key, seen.shape)
    return dataclasses.replace(obs, values=seen + noise)


def _rms(a: PyTree, b: PyTree) -> Float[Array, ""]:
    return rmse(ravel_pytree(a)[0], ravel_pytree(b)[0])


def twin(
    truth: Any,
    problem: Problem,
    *,
    method: EstimationMethod | Callable[[Any], EstimationMethod],
    key: PRNGKeyArray,
    start: PyTree | None = None,
    spinup: int = 0,
    leave_out: int | None = None,
) -> TwinResult:
    """Truth from a model, observations from the truth, an estimate, its error.

    The truth starts at ``start`` (``problem.state`` by default), is spun up
    by ``spinup`` steps of the window's ``dt`` with ``truth`` so that it lies
    on its attractor, and is run over the window. When the state is an
    unknown, ``start`` or a ``spinup`` is required: a truth that starts at
    the background would make the state part of the twin a best case. Each
    set of the problem's observations is replaced by a draw
    ``y = h(x_truth) + eps`` from its own operator, error and mask, with
    ``key``, and ``method`` estimates the unknowns of the problem from them.
    The model that makes the truth must not be the one that assimilates it,
    or the twin shows the method in its best case. A filter, whose result
    carries a ``trajectory``, estimates the state at the last saved time, so
    its state is compared with the truth there, and the prior mean of the
    state with the background run over the window by the problem's model.

    A retrieval (``model=None``, ``TimeWindow.at``) has no model to make the
    truth: ``truth`` is ``None``, the true state is ``start`` and is observed
    as it is, and there is no spin-up.

    Args:
        truth: The model that makes the truth, such as
            ``Lorenz96.create(F=8.0)`` when the problem's model has F = 7;
            ``None`` for a retrieval.
        problem: The problem; its observations give the operators, errors
            and masks, and their values are replaced.
        method: How the problem is solved. With ``leave_out``, a function from the
            draw of the set left out to the method, such as ``lambda held_out:
            Minimise(solver, monitors=(HeldOutMonitor(held_out),))``.
        key: The key of the noise draws.
        start: The truth's state before the spin-up; ``problem.state`` by
            default.
        spinup: Steps of ``dt`` to spin the truth up before the window. The
            spin-up starts at ``t0`` and its time is not carried, so it suits
            an autonomous model.
        leave_out: Which set of the problem's observations, such as one satellite of
            several, is drawn and not given to the estimate; ``None`` for no set.

    Returns:
        The estimate, the truth and the RMS errors of the estimate and of the
        prior mean by path.

    Raises:
        ValueError: If ``truth`` is the problem's model, the problem has no
            observations or has a rest, a retrieval is given a truth model or a spin-up,
            the window is one time (``TimeWindow.at``) and a ``spinup`` is given,
            the state is an unknown and neither ``start``
            nor a ``spinup`` is given, or ``leave_out`` is not one of two or more
            sets, or is given with an unknown of the observations, or ``method`` is
            a function from the set left out without it, or the reverse.
    """
    if problem.model is None:
        if truth is not None or spinup:
            raise ValueError(
                "twin of a retrieval (a problem with no model) takes truth=None "
                "and no spinup: the truth is the state given as start=."
            )
    elif spinup and problem.window.single:
        raise ValueError(
            "twin takes no spinup with a window of one time (TimeWindow.at): the "
            "truth is the state given as start=, and no model is run."
        )
    # False for another structure, else a boolean array of the leaves
    elif bool(eqx.tree_equal(truth, problem.model)):
        raise ValueError(
            "twin needs a truth model that is not the assimilating one: the "
            "twin would show the method in its best case."
        )
    if problem.rest is not None:
        raise ValueError(
            "twin draws its observations from the truth model alone, so it takes no "
            "problem with a rest."
        )
    sets = problem.observation_sets()
    if not sets:
        raise ValueError("twin needs a problem with observations to draw.")
    estimated = problem.resolved_unknowns()
    if leave_out is not None:
        if len(sets) < 2 or not 0 <= leave_out < len(sets):
            raise ValueError(
                f"twin: leave_out={leave_out} must be one of the sets of observations, "
                f"of which there are {len(sets)}, and leave another"
            )
        if any(path.split(".")[0] == "observations" for path in estimated):
            raise ValueError(
                "twin takes no leave_out with an unknown of the observations, whose "
                "path counts the sets"
            )
    if (
        start is None
        and not spinup
        and any(path == STATE or path.startswith(f"{STATE}.") for path in estimated)
    ):
        raise ValueError(
            "twin needs start= or spinup= > 0 when the state is an unknown: a "
            "truth that starts at the background, problem.state, would show "
            "the state's estimate in its best case."
        )
    window = problem.window
    x0 = problem.state if start is None else start
    if spinup:
        spun = rollout(truth, x0, dt=window.dt, n_steps=spinup, t0=window.t0)
        x0 = jax.tree.map(lambda leaf: leaf[-1], spun)
    trajectory = window.run(truth, x0)
    keys = jax.random.split(key, len(sets))
    drawn = tuple(
        _draw(obs, truth, problem, trajectory, k)
        for obs, k in zip(sets, keys, strict=True)
    )
    held_out = None
    if leave_out is not None:
        held_out = drawn[leave_out]
        drawn = drawn[:leave_out] + drawn[leave_out + 1 :]
        if isinstance(method, eqx.Module):
            raise ValueError(
                "twin with leave_out takes method as a function from the set left out "
                f"to the method, not the {type(method).__name__} itself"
            )
        method = method(held_out)
    observations = drawn[0] if len(drawn) == 1 else drawn
    observed = dataclasses.replace(problem, observations=observations)
    result = estimate(observed, method=method)
    if not isinstance(result, EstimateResult):
        raise ValueError(
            f"twin: the method gave a {type(result).__name__} and not an "
            "EstimateResult; a function from the set left out needs leave_out"
        )

    true_problem = dataclasses.replace(problem, model=truth, state=x0)
    prior = problem.decode(jnp.zeros(problem.size))
    truth_by_path = {path: true_problem._target(path) for path in prior}
    if result.trajectory is not None:
        # a filter estimates the state at the last saved time: compare it,
        # and the background run free over the window, with the truth there
        truth_by_path[STATE] = jax.tree.map(lambda leaf: leaf[-1], trajectory)
        free = window.run(problem.model, prior[STATE])
        prior = {**prior, STATE: jax.tree.map(lambda leaf: leaf[-1], free)}
    return TwinResult(
        result=result,
        truth=truth_by_path,
        rmse={p: _rms(result.estimate[p], v) for p, v in truth_by_path.items()},
        prior_rmse={p: _rms(prior[p], v) for p, v in truth_by_path.items()},
        observations=observations,
        held_out=held_out,
    )
