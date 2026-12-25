"""Bilevel problems: scales ``nu`` learned through the estimate ``z_hat(nu)``.

The inner problem is a :class:`Problem` at nu, solved by a :class:`Minimise`;
the outer loss reads its estimate. argminax's ``hypergradient`` carries the
gradient through the inner minimum by the implicit function theorem, and an
optax transform steps nu from the host, one compiled outer step at a time.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import equinox as eqx
import jax
import jax.numpy as jnp
from argminax.adjoint import hypergradient
from jax.core import Tracer
from jaxtyping import Array, Bool, Float

from sesmax_experiment._src.problem.estimate import Minimise
from sesmax_experiment._src.problem.observations import PointObservations
from sesmax_experiment._src.problem.problem import (
    OBSERVATIONS,
    Observations,
    Problem,
)
from sesmax_param.priors import Gaussian


if TYPE_CHECKING:
    import optax


class BilevelResult(eqx.Module):
    """The learned scales, the path that led to them, and the problem at them.

    Attributes:
        nu: nu_hat, the scales after the last outer step, shape ``(D_nu,)``.
        problem: ``over(problem, nu_hat)``, the inner problem at the learned scales,
            ready for ``estimate``.
        path: nu before each outer step and after the last, shape
            ``(K + 1, D_nu)`` for ``K`` steps.
        loss: L(z_hat(nu_k)) at each nu_k before its step, shape ``(K,)``.
        gradient: dL/dnu at each nu_k, shape ``(K, D_nu)``.
    """

    nu: Float[Array, " nu"]
    problem: Problem
    path: Float[Array, "step_1 nu"]
    loss: Float[Array, " step"]
    gradient: Float[Array, "step nu"]


def _any_concrete(flags: Array) -> bool:
    # evaluated now even inside a jit trace, where the array is a constant
    with jax.ensure_compile_time_eval():
        return bool(jnp.any(flags))


def _all_concrete(flags: Array) -> bool:
    with jax.ensure_compile_time_eval():
        return bool(jnp.all(flags))


def with_prior_std(problem: Problem, path: str, std: Float[Array, "*shape"]) -> Problem:
    """The problem with sigma of one Gaussian unknown replaced, and nothing else.

    The unknowns are those the problem resolves (its own, or the defaults of
    ``default_priors``), so a problem with default unknowns comes back with them
    written out. ``std`` may be traced, so an outer problem can differentiate
    through it.

    Args:
        problem: The problem.
        path: The path of the unknown, such as ``"state"`` or ``"params.F"``.
        std: The new standard deviation sigma, broadcast against the leaf.

    Returns:
        The problem whose unknown at ``path`` is ``Gaussian(μ, std)``.

    Raises:
        KeyError: If ``path`` is not an unknown of the problem.
        TypeError: If the unknown at ``path`` is not a ``Gaussian``.
        ValueError: If a concrete ``std`` is not positive.

    Examples:
        >>> import jax.numpy as jnp
        >>> import sesmax_experiment.problem as sxe
        >>> background = jnp.zeros(3)
        >>> problem = sxe.Problem(
        ...     model=None,
        ...     state=background,
        ...     window=sxe.TimeWindow.at(),
        ...     observations=sxe.Observations(
        ...         values=jnp.ones((1, 3)), std=0.5, operator=lambda x: x
        ...     ),
        ...     unknowns={"state": sxe.Gaussian(background, 1.0)},
        ... )
        >>> wider = sxe.with_prior_std(problem, "state", jnp.asarray(2.0))
        >>> wider.unknowns["state"].std
        Array(2., dtype=float32, weak_type=True)
    """
    if not isinstance(std, Tracer) and not _all_concrete(jnp.asarray(std) > 0):
        raise ValueError(f"'std' must be positive, got {std!r}.")
    unknowns = problem.resolved_unknowns()
    if path not in unknowns:
        raise KeyError(
            f"{path!r} is not an unknown of the problem; its unknowns are "
            f"{sorted(unknowns)}."
        )
    prior = unknowns[path]
    if not isinstance(prior, Gaussian):
        raise TypeError(
            f"The unknown {path!r} is a {type(prior).__name__}, which has no "
            "single sigma to replace: with_prior_std takes a Gaussian unknown."
        )
    unknowns[path] = Gaussian(prior.mean, std)
    return dataclasses.replace(problem, unknowns=unknowns)


def misfit(
    problem: Problem,
    white: Float[Array, " control"],
    mask: Bool[Array, "time obs"] | None = None,
    *,
    held_out: Observations
    | PointObservations
    | Sequence[Observations | PointObservations]
    | None = None,
) -> Float[Array, ""]:
    """The mean of (y - h(x(z_hat)))² over observations that the fit does not see.

    This is the mean squared misfit on held-out values in observation units,
    not ``Problem.misfit``, the stacked whitened residual. It is the square of
    ``diagnostix.skill.rmse`` over the same values, not divided by sigma_eps.

    The values are said in one of two ways:

    - ``mask`` selects them among those of the problem's one ``Observations`` set,
      whatever its own mask: the inner cost leaves them out there (``~mask``).
    - ``held_out`` is a set of its own, such as the track of a satellite that the
      problem does not have. The mean is over the values that carry weight in it.

    Args:
        problem: The problem.
        white: The whitened control w_hat of the estimate, such as
            ``EstimateResult.white``.
        mask: Which values of the problem's own set count, shape ``(T, D_y)``.
        held_out: One set of observations or several, not among the problem's.

    Returns:
        The mean squared misfit, a scalar. It is NaN if no value of ``held_out``
        carries weight.

    Raises:
        TypeError: If neither or both of ``mask`` and ``held_out`` are given, or with
            ``mask`` the problem has not exactly one ``Observations`` set.
        ValueError: If ``mask`` does not have the shape of the values, or
            (when concrete) selects nothing, or ``held_out`` is an empty sequence, or
            it is given and an unknown is a leaf of the problem's observations.

    Examples:
        >>> import jax.numpy as jnp
        >>> import sesmax_experiment.problem as sxe
        >>> def seen(values):
        ...     return sxe.Observations(
        ...         values=values, std=1.0, operator=lambda x: x
        ...     )
        >>> problem = sxe.Problem(
        ...     model=None,
        ...     state=jnp.zeros(2),
        ...     window=sxe.TimeWindow.at(),
        ...     observations=seen(jnp.array([[1.0, 3.0]])),
        ...     unknowns={"state": sxe.Gaussian(jnp.zeros(2), 1.0)},
        ... )
        >>> sxe.misfit(problem, jnp.zeros(2), jnp.array([[False, True]]))
        Array(9., dtype=float32)
        >>> sxe.misfit(
        ...     problem, jnp.zeros(2), held_out=seen(jnp.array([[1.0, 2.0]]))
        ... )
        Array(2.5, dtype=float32)
    """
    if (mask is None) == (held_out is None):
        raise TypeError("misfit takes a mask or a held_out set, and not both.")
    if held_out is not None:
        if any(
            path.split(".")[0] == OBSERVATIONS for path in problem.resolved_unknowns()
        ):
            raise ValueError(
                "misfit: an unknown of the observations of the problem says nothing "
                "about those held out."
            )
        unseen = dataclasses.replace(problem, observations=held_out)
        if not unseen.observation_sets():
            raise ValueError("misfit: held_out has no set of observations.")
    else:
        sets = problem.observation_sets()
        if len(sets) != 1 or not isinstance(sets[0], Observations):
            raise TypeError(
                "misfit with a mask reads one Observations set; the problem has "
                f"{[type(obs).__name__ for obs in sets]}: give held_out."
            )
        if mask.shape != sets[0].values.shape:
            raise ValueError(
                f"'mask' has shape {mask.shape}, but the values have shape "
                f"{sets[0].values.shape}."
            )
        if not isinstance(mask, Tracer) and not _any_concrete(mask):
            raise ValueError("'mask' selects no value: the mean misfit is undefined.")
        one = dataclasses.replace(sets[0], mask=mask)
        alone = isinstance(problem.observations, Observations)
        # a sequence stays one: a path of the unknowns counts its sets
        unseen = dataclasses.replace(problem, observations=one if alone else (one,))
    differences = unseen._differences(white)
    total = sum(jnp.sum(diff**2) for diff, _, _ in differences)
    count = sum(
        diff.size if weight is None else jnp.sum(weight)
        for diff, weight, _ in differences
    )
    return total / count


def bilevel(
    problem: Problem,
    *,
    outer: Callable[[Problem, Float[Array, " control"]], Float[Array, ""]],
    over: Callable[[Problem, Float[Array, " nu"]], Problem],
    nu0: Float[Array, " nu"],
    method: Minimise,
    optimiser: optax.GradientTransformation,
    n_steps: int = 50,
) -> BilevelResult:
    """``nu_hat = argmin_nu L(z_hat(nu))``, by the implicit gradient.

        z_hat(nu) = argmin_z J(z; nu)

        dL/dnu = ∂_nu L - (∂²_z∂nu J)ᵀ (∂²_zz J)⁻¹ ∂_z L

    J(w; nu) is the cost of ``over(problem, nu)`` in its whitened control w
    (``D_z`` values), and L is ``outer`` at the problem and the inner minimum w_hat(nu).
    The gradient is argminax's ``hypergradient`` with optimistix's
    ``ImplicitAdjoint``: one linear solve with the inner Hessian per outer
    step, by Hessian-vector products, so the window's solves need forward
    mode: give the problem ``adjoint=diffrax.DirectAdjoint()``. With the
    default ``RecursiveCheckpointAdjoint`` argminax raises a
    ``ValidationError`` before any solve.

    Algorithm:
        1. At nu_k, solve w_hat = argmin_w J(w; nu_k) from w = 0 with
           ``method.solver``, and take L(w_hat) and dL/dnu from ``hypergradient``.
        2. The inner solve raises a ``RuntimeError`` from optimistix when it
           does not converge, so no gradient is taken through it.
        3. Step nu_{k+1} = nu_k + u_k with the update u_k of ``optimiser``.

    Each outer step is compiled once (``eqx.filter_jit``) and stepped from the
    host, as a watched ``Minimise`` is. The formula holds at a stationary
    point, so tighten the solver's tolerances: the error of the gradient is
    of the order of the inner gradient norm at w_hat. In a made-up ocean of 432
    corrections it was within 5 % once the inner gradient had fallen to 0.3 % of
    its first norm, and 40 to 160 % off at 0.6 to 3 %, where a fit stopped after a
    few tens of iterations may well be.

    One window is mostly weather. To learn on several, step each with ``n_steps=1``
    and join the gradients, or put the windows in one problem.

    Args:
        problem: The inner problem, with observations and a forward-mode
            adjoint.
        outer: L, of the problem at nu and the whitened inner estimate w_hat, such
            as ``lambda p, w: misfit(p, w, held_out=left_out_tracks)``.
        over: The problem at nu, such as ``lambda p, nu: with_prior_std(p,
            "state", jnp.exp(nu))``.
        nu0: The starting scales nu_0, shape ``(D_nu,)``.
        method: The inner solve, a ``Minimise`` without monitors, record,
            checkpointing or start; its ``max_steps`` bounds each solve.
        optimiser: An optax transform for nu, such as ``optax.adam(0.1)``.
        n_steps: The number of outer steps K.

    Returns:
        The learned nu_hat, the problem at it, and the path, losses and gradients.

    Raises:
        TypeError: If ``method`` is not a ``Minimise``.
        ValueError: If ``method`` is watched or ``n_steps`` is not positive.
        RuntimeError: If an inner solve did not converge.
        argminax.ValidationError: If the inner cost has no Hessian-vector
            product (the problem's adjoint is reverse-only).

    Examples:
        A scalar retrieval whose prior sigma = e^nu is learned from a held-out
        value; the outer loss falls:

        >>> import diffrax as dfx
        >>> import jax.numpy as jnp
        >>> import optax
        >>> import optimistix as optx
        >>> import sesmax_experiment.problem as sxe
        >>> held_out = jnp.array([[False, True]])
        >>> problem = sxe.Problem(
        ...     model=None,
        ...     state=jnp.zeros(1),
        ...     window=sxe.TimeWindow.at(),
        ...     observations=sxe.Observations(
        ...         values=jnp.array([[2.0, 2.0]]),
        ...         std=1.0,
        ...         operator=lambda x: jnp.concatenate([x, x]),
        ...         mask=~held_out,
        ...     ),
        ...     unknowns={"state": sxe.Gaussian(jnp.zeros(1), 0.5)},
        ...     adjoint=dfx.DirectAdjoint(),
        ... )
        >>> tuned = sxe.bilevel(
        ...     problem,
        ...     outer=lambda p, w: sxe.misfit(p, w, held_out),
        ...     over=lambda p, nu: sxe.with_prior_std(p, "state", jnp.exp(nu)),
        ...     nu0=jnp.zeros(1),
        ...     method=sxe.Minimise(optx.BFGS(rtol=1e-6, atol=1e-6)),
        ...     optimiser=optax.sgd(0.5),
        ...     n_steps=5,
        ... )
        >>> tuned.path.shape, tuned.loss.shape, tuned.gradient.shape
        ((6, 1), (5,), (5, 1))
        >>> bool(tuned.loss[-1] < tuned.loss[0])
        True

    References:
        Blondel, M. et al. (2022). Efficient and modular implicit
        differentiation. NeurIPS 35. arXiv:2105.15183.

        Franceschi, L. et al. (2018). Bilevel programming for hyperparameter
        optimization and meta-learning. ICML. arXiv:1806.04910.
    """
    if not isinstance(method, Minimise):
        raise TypeError(
            f"bilevel solves the inner problem with a Minimise, got "
            f"{type(method).__name__}: argminax's hypergradient differentiates "
            "an optimistix minimiser."
        )
    if method.watched:
        raise ValueError(
            "bilevel compiles each inner solve inside the outer gradient: give "
            "a Minimise without monitors, record, checkpointing or start."
        )
    if isinstance(n_steps, bool) or not isinstance(n_steps, int) or n_steps < 1:
        raise ValueError(f"'n_steps' must be a positive integer, got {n_steps!r}.")
    nu = jnp.asarray(nu0)
    start = jnp.zeros(problem.size, dtype=jnp.result_type(float))

    def inner_cost(white: Array, hyper: Array) -> Array:
        # J(w; nu)
        return over(problem, hyper).cost(white)

    def outer_loss(white: Array, hyper: Array) -> Array:
        # L(w_hat(nu); nu)
        return outer(over(problem, hyper), white)

    @eqx.filter_jit
    def step(hyper: Array, state: Any) -> tuple[Array, Any, Array, Array]:
        solution = hypergradient(
            outer_loss,
            inner_cost,
            method.solver,
            start,
            hyper,
            max_steps=method.max_steps,
        )
        updates, state = optimiser.update(solution.gradient, state, hyper)
        return hyper + jnp.asarray(updates), state, solution.value, solution.gradient

    state = optimiser.init(nu)
    path, losses, gradients = [nu], [], []
    for _ in range(n_steps):
        new_nu, state, loss, gradient = step(nu, state)
        losses.append(loss)
        gradients.append(gradient)
        nu = new_nu
        path.append(nu)
    return BilevelResult(
        nu=nu,
        problem=over(problem, nu),
        path=jnp.stack(path),
        loss=jnp.stack(losses),
        gradient=jnp.stack(gradients),
    )
