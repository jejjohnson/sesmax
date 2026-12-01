"""A window, its observations, and a problem that says what is unknown and how well."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import diffrax as dfx
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.tree_util as jtu
import paramax
from jax.flatten_util import ravel_pytree
from jaxtyping import Array, Bool, Float, PyTree

from sesmax_core.train import rollout
from sesmax_experiment._src.components import components
from sesmax_experiment._src.problem.observations import (
    PointObservations,
    observation_operator,
)
from sesmax_param.priors import Gaussian, WithPrior, priors as term_priors


STATE = "state"


class Window(eqx.Module):
    """The assimilation window: ``T`` steps of ``dt`` from ``t0``.

    Attributes:
        dt: The step.
        n_steps: The number of steps ``T``; the trajectory holds the states
            after each of them.
        t0: The start time.
    """

    dt: float = eqx.field(static=True)
    n_steps: int = eqx.field(static=True)
    t0: float = eqx.field(static=True, default=0.0)


class Observations(eqx.Module):
    """``y_t`` at every step of the window, with a diagonal error.

    ``operator`` maps one state to the ``D_y`` values seen at a step, and is
    applied to each of the ``T`` saved states. A value where ``mask`` is
    ``False`` carries no weight.

    Attributes:
        values: The observations, shape ``(T, D_y)``.
        std: Their standard deviation ``sigma_eps``, broadcast to ``values``.
        operator: ``h``, from a state to ``(D_y,)`` values.
        mask: Which values count, shape ``(T, D_y)``, or ``None`` for all.
    """

    values: Float[Array, "time obs"]
    std: Float[Array, "*broadcast"] = eqx.field(converter=jnp.asarray)
    operator: Callable[[PyTree], Float[Array, " obs"]] = eqx.field(static=True)
    mask: Bool[Array, "time obs"] | None = None

    @property
    def count(self) -> int:
        """``N_y``, the number of values that carry weight."""
        if self.mask is None:
            return int(jnp.size(self.values))
        return int(jnp.sum(self.mask))


def _parts(path: str) -> list[str]:
    return [part for part in path.split(".") if part]


def _child(node: Any, part: str) -> Any:
    if isinstance(node, list | tuple):
        return node[int(part)]
    if isinstance(node, Mapping):
        return node[part]
    return getattr(node, part)


def _get(root: Any, parts: list[str]) -> Any:
    for part in parts:
        root = _child(root, part)
    return root


def _set(root: Any, parts: list[str], value: Any) -> Any:
    """``root`` with the node at ``parts`` replaced by ``value``.

    A node that carries a prior (a ``WithPrior``) keeps it, and its stored
    value is replaced, because the prior is on the stored value.
    """
    if not parts:
        return value
    node = _get(root, parts)
    if isinstance(node, WithPrior):
        return eqx.tree_at(lambda r: _get(r, parts).stored, root, value)
    return eqx.tree_at(lambda r: _get(r, parts), root, value)


def _reject_transforms(path: str, target: Any) -> None:
    """Raise if an unknown holds a constrained leaf such as ``positive(8.0)``.

    A ``paramax.Parameterize`` keeps its transform (``softplus``) as a leaf,
    which cannot be a control, and a prior on the constrained value would
    not say what the stored value is.
    """
    leaves = jtu.tree_leaves(
        target, is_leaf=lambda leaf: isinstance(leaf, paramax.Parameterize)
    )
    if any(isinstance(leaf, paramax.Parameterize) for leaf in leaves):
        raise ValueError(
            f"The unknown {path!r} holds a constrained leaf (a paramax "
            "Parameterize, such as positive(...)). Put the prior on the "
            "unconstrained value: store the leaf with sesmax_param.with_prior "
            "instead of positive, or name the unconstrained leaf in the path."
        )


def priors(model: Any, state: PyTree) -> dict[str, Gaussian]:
    """All the priors the packages below declare for a model and a background.

    The priors of the terms come from ``sesmax_param.priors`` (each leaf that
    carries one), and those of the model's state and its own parameters from
    the ``priors`` of each registered ``Component``; a component's entry
    replaces a term's of the same path. An experiment holds no priors of its
    own.

    Args:
        model: The model.
        state: The background state, which a component's prior may centre on.

    Returns:
        A dict from a path (``"state"``, ``"params.F"``, a path in the terms)
        to its prior.
    """
    merged: dict[str, Gaussian] = dict(term_priors(model))
    for component in components().values():
        if component.priors is not None:
            merged.update(component.priors(model, state))
    return merged


class Problem(eqx.Module):
    """What is known, what is unknown and how well.

    ``J(z) = 1/2 ||z - mu_z||^2_(Sigma_z^-1)``
    ``+ 1/2 sum_t ||y_t - h(x_t(z))||^2_(Sigma_eps^-1)``

    The control ``z`` stacks the unknowns, and the whitened control ``w``,
    with ``z = mu_z + Sigma_z^(1/2) w``, is what every method takes, so the
    prior term is ``1/2 ||w||^2``. ``unknowns`` maps a path to its prior:
    ``"state"`` for the initial state, ``"params.F"`` or a path in the terms
    of the model for a leaf. What is not listed is fixed. Where it is
    ``None`` it is ``priors(model, state)``, all that the packages below
    declare; an entry given here replaces the default of the same path. A leaf
    that carries a prior (``sesmax_param.WithPrior``) is estimated in its
    stored coordinates.

    ``observations`` is one set or several, one per instrument, each an
    ``Observations`` (the same values at every step) or a
    ``PointObservations`` (values at places and times, read through the
    observables of the model); their misfits stack in ``r``.

    The trajectory goes through ``rollout``, which carries the time, with the
    problem's ``adjoint``. Estimation on a chaotic model loses digits, so run
    it with ``jax.enable_x64``.

    Attributes:
        model: The model.
        state: The state the window starts from, and the background.
        window: The window.
        observations: The observations, a sequence of sets, or ``None`` to
            only simulate.
        unknowns: A path to its prior, or ``None`` for the defaults.
        adjoint: The adjoint of each step's solve; the default gives reverse
            mode, which a gradient method needs.
    """

    model: Any
    state: PyTree
    window: Window
    observations: (
        Observations
        | PointObservations
        | Sequence[Observations | PointObservations]
        | None
    )
    unknowns: Mapping[str, Gaussian] | None = None
    adjoint: Any = eqx.field(static=True, default=dfx.RecursiveCheckpointAdjoint())

    def resolved_unknowns(self) -> dict[str, Gaussian]:
        """The unknowns: the given ones, or ``priors(model, state)``."""
        if self.unknowns is None:
            return priors(self.model, self.state)
        return dict(self.unknowns)

    def _target(self, path: str) -> Any:
        parts = _parts(path)
        if parts[0] == STATE:
            node = _get(self.state, parts[1:])
        else:
            node = _get(self.model, parts)
        target = node.stored if isinstance(node, WithPrior) else node
        _reject_transforms(path, target)
        return target

    def _layout(self) -> list[tuple[str, Gaussian, Array, Array, Callable]]:
        layout = []
        for path, prior in self.resolved_unknowns().items():
            flat, unravel = ravel_pytree(self._target(path))
            mean = jnp.broadcast_to(ravel_pytree(prior.mean)[0], flat.shape)
            std = jnp.broadcast_to(ravel_pytree(prior.std)[0], flat.shape)
            layout.append((path, prior, mean, std, unravel))
        return layout

    @property
    def size(self) -> int:
        """``D_z``, the number of controls."""
        return sum(int(mean.size) for _, _, mean, _, _ in self._layout())

    def decode(self, white: Float[Array, " control"]) -> dict[str, PyTree]:
        """``z = mu_z + Sigma_z^(1/2) w``, as named pieces in their own structure.

        Args:
            white: The whitened control ``w``, shape ``(D_z,)``.

        Returns:
            A dict from each path of the unknowns to its value.
        """
        pieces: dict[str, PyTree] = {}
        start = 0
        for path, _, mean, std, unravel in self._layout():
            stop = start + mean.size
            pieces[path] = unravel(mean + std * white[start:stop])
            start = stop
        return pieces

    def apply(self, white: Float[Array, " control"]) -> tuple[Any, PyTree]:
        """The model and the initial state with the decoded control in place."""
        model, state = self.model, self.state
        for path, value in self.decode(white).items():
            parts = _parts(path)
            if parts[0] == STATE:
                state = _set(state, parts[1:], value)
            else:
                model = _set(model, parts, value)
        return model, state

    def run(self, white: Float[Array, " control"]) -> PyTree:
        """``x_t(z)`` for ``t = 1 .. T``, stacked along a leading axis."""
        model, state = self.apply(white)
        return rollout(
            model,
            state,
            dt=self.window.dt,
            n_steps=self.window.n_steps,
            t0=self.window.t0,
            adjoint=self.adjoint,
        )

    def observation_sets(self) -> tuple[Observations | PointObservations, ...]:
        """The sets of observations, in order; empty with none."""
        if self.observations is None:
            return ()
        if isinstance(self.observations, Observations | PointObservations):
            return (self.observations,)
        return tuple(self.observations)

    @property
    def count(self) -> int:
        """``N_y``, the number of values that carry weight, over every set."""
        total = 0
        for obs in self.observation_sets():
            if isinstance(obs, Observations):
                total += obs.count
            else:
                reading = observation_operator(obs, self.model, self.window)
                total += int(jnp.sum(reading.weight(self.state)))
        return total

    def misfit(self, white: Float[Array, " control"]) -> Float[Array, " stacked"]:
        """``r = (y - h(x(z))) / sigma_eps``, stacked over the sets, 0 where masked."""
        sets = self.observation_sets()
        if not sets:
            raise ValueError("Problem.misfit needs observations.")
        model, _ = self.apply(white)
        trajectory = self.run(white)
        pieces = []
        for obs in sets:
            if isinstance(obs, Observations):
                predicted = jax.vmap(obs.operator)(trajectory)
                if obs.mask is None:
                    scaled = (obs.values - predicted) / obs.std
                else:
                    # std is 1 where a row has no weight (it may be 0 there),
                    # so the cotangent of the dropped branch stays finite
                    std = jnp.where(obs.mask, obs.std, 1.0)
                    scaled = jnp.where(obs.mask, (obs.values - predicted) / std, 0.0)
            else:
                reading = observation_operator(obs, model, self.window)
                weight = reading.weight(self.state)
                std = jnp.where(weight, obs.std, 1.0)
                scaled = jnp.where(
                    weight, (obs.values - reading(trajectory)) / std, 0.0
                )
            pieces.append(jnp.ravel(scaled))
        return jnp.concatenate(pieces)

    def residual(self, white: Float[Array, " control"]) -> Float[Array, " stacked"]:
        """``(w, r)``: the least-squares form, with ``J = 1/2 ||(w, r)||^2``."""
        return jnp.concatenate([white, self.misfit(white)])

    def cost(self, white: Float[Array, " control"]) -> Float[Array, ""]:
        """``J(w) = 1/2 ||w||^2 + 1/2 ||r(w)||^2``."""
        return 0.5 * jnp.sum(self.residual(white) ** 2)
