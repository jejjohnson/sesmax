"""A window, its observations, and a problem that says what is unknown and how well."""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from itertools import pairwise
from typing import Any, Protocol, runtime_checkable

import diffrax as dfx
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsl
import jax.tree_util as jtu
import paramax
from integrix.adjoint import to_diffrax_adjoint
from jax.flatten_util import ravel_pytree
from jaxtyping import Array, Bool, Float, PRNGKeyArray, PyTree

from sesmax_core.forcing import Covariates
from sesmax_core.train import rollout
from sesmax_experiment._src.components import components
from sesmax_experiment._src.problem.observations import (
    PointObservations,
    observation_operator,
)
from sesmax_param.priors import (
    Gaussian,
    MaskedGaussian,
    OperatorGaussian,
    WithPrior,
    priors as term_priors,
)


STATE = "state"
OBSERVATIONS = "observations"
REST = "rest"


#: A save time within this many steps of a step of the grid is on the grid.
ON_GRID = 1e-6


def _save_times(ts: Any) -> tuple[float, ...] | None:
    return None if ts is None else tuple(float(t) for t in jnp.ravel(jnp.asarray(ts)))


def _sampled_at(model: Any, starts: Float[Array, " step"]) -> Any:
    """The model with what it can compute ahead at the starts of its steps."""
    ahead = getattr(model, "sampled_at", None)
    return model if ahead is None else ahead(starts)


class TimeWindow(eqx.Module):
    """The assimilation window: ``T`` steps of ``dt`` from ``t0``, or ``T`` given times.

    With ``n_steps`` the states are saved after each step, at
    ``t0 + n dt`` for ``n = 1 .. T``. With ``ts`` they are saved at the given
    times, whatever the solver step: the solver takes steps of ``dt`` from
    ``t0`` and stops at each save time with a shorter step, then carries on
    from the step grid. When every time is on the step grid (within
    ``ON_GRID`` of a step) no step is shortened, and the trajectory is that of
    ``TimeWindow(dt, n_steps, t0)`` at those steps, to the bit.

    With ``n_steps=0`` (``TimeWindow.at(t0)``) the window is the one time ``t0``:
    the state is saved as it is, ``T = 1``, and no model is run, which is the
    window of a retrieval from one image. ``TimeWindow(dt, n_steps=0)`` is the
    same window, with a ``dt`` that is never used.

    Attributes:
        dt: The step of the solver.
        n_steps: The number of steps ``T``; the trajectory holds the states
            after each of them, or the state at ``t0`` alone when it is 0.
            ``None`` when ``ts`` is given.
        t0: The start time.
        ts: The save times, increasing and after ``t0``, shape ``(T,)``, or
            ``None`` to save after every step.

    Raises:
        ValueError: If neither or both of ``n_steps`` and ``ts`` are given,
            ``n_steps`` is negative, or the times are not increasing and
            after ``t0``, or the first is within ``ON_GRID`` steps of ``t0``.
    """

    dt: float = eqx.field(static=True)
    n_steps: int | None = eqx.field(static=True, default=None)
    t0: float = eqx.field(static=True, default=0.0)
    ts: tuple[float, ...] | None = eqx.field(
        static=True, default=None, converter=_save_times
    )

    def __check_init__(self) -> None:
        if (self.n_steps is None) == (self.ts is None):
            raise ValueError("A TimeWindow takes n_steps or ts, and not both.")
        if self.n_steps is not None and self.n_steps < 0:
            raise ValueError(
                f"A TimeWindow's n_steps must be 0 or more; got {self.n_steps}."
            )
        if self.ts is not None:
            edges = (self.t0, *self.ts)
            if not self.ts or any(b <= a for a, b in pairwise(edges)):
                raise ValueError(
                    "A TimeWindow's ts must be increasing and after t0; "
                    f"got t0={self.t0} and ts={self.ts}."
                )
            # a time within ON_GRID steps of t0 would round to step 0, the state at t0
            if self.ts[0] - self.t0 <= ON_GRID * self.dt:
                raise ValueError(
                    "A TimeWindow's first save time must be more than ON_GRID steps "
                    f"after t0, or it is the state at t0; got t0={self.t0}, "
                    f"dt={self.dt} and ts[0]={self.ts[0]}."
                )

    @classmethod
    def at(cls, t0: float = 0.0) -> TimeWindow:
        """The window of one time ``t0``, with no step: ``T = 1``, no model run.

        Args:
            t0: The time of the state.

        Returns:
            ``TimeWindow(dt=0.0, n_steps=0, t0=t0)``.

        Examples:
            >>> import jax.numpy as jnp
            >>> window = TimeWindow.at(t0=2.0)
            >>> window.single, window.size, window.times.tolist()
            (True, 1, [2.0])
            >>> window.run(None, jnp.ones(3)).shape
            (1, 3)
        """
        return cls(dt=0.0, n_steps=0, t0=t0)

    @property
    def single(self) -> bool:
        """Whether the window is the one time ``t0``, with no step."""
        return self.n_steps == 0

    @property
    def size(self) -> int:
        """``T``, the number of saved states."""
        if self.single:
            return 1
        return len(self.ts) if self.ts is not None else int(self.n_steps or 0)

    @property
    def times(self) -> Float[Array, " time"]:
        """The times of the saved states, shape ``(T,)``."""
        if self.single:
            return jnp.asarray([self.t0])
        if self.ts is not None:
            return jnp.asarray(self.ts)
        return self.t0 + self.dt * jnp.arange(1, self.size + 1)

    def _on_grid(self) -> list[int] | None:
        """The step at each save time, or ``None`` if one is off the step grid."""
        if self.single:
            return [0]
        if self.ts is None:
            return list(range(1, self.size + 1))
        steps = [(t - self.t0) / self.dt for t in self.ts]
        if all(abs(n - round(n)) <= ON_GRID for n in steps):
            return [round(n) for n in steps]
        return None

    def _grid(self) -> tuple[list[float], list[int]]:
        """The ends of the solver's steps, and which of them are the save times."""
        assert self.ts is not None
        ends: list[float] = []
        saved: list[int] = []
        n = 1
        for t in self.ts:
            # the steps of dt before t, then one to t; a step within ON_GRID of t is t
            while self.t0 + n * self.dt < t - ON_GRID * self.dt:
                ends.append(self.t0 + n * self.dt)
                n += 1
            if self.t0 + n * self.dt <= t + ON_GRID * self.dt:
                n += 1
            ends.append(t)
            saved.append(len(ends) - 1)
        return ends, saved

    def run(self, model: Any, state: PyTree, *, adjoint: Any = None) -> PyTree:
        """The states at the save times, stacked along a leading axis of ``T``.

        The time is carried, so a model with a forcing in time sees the time
        of each step. A window of one time (``TimeWindow.at``) returns the state
        with a leading axis of 1 and does not run the model.

        Args:
            model: The model, with ``step(state, dt, t0=...)``; it may be
                ``None`` for a window of one time. If it has a method
                ``sampled_at(times)``, as ``SeaLevelQG`` has, the model that this
                gives for the starts of the steps is run in its place.
            state: The state at ``t0``.
            adjoint: The adjoint of each step's solve, as for ``rollout``;
                ``None`` keeps the model's default.

        Returns:
            The states after each step, or at each of ``ts``: ``(T, ...)`` in
            each leaf.
        """
        if self.single:
            return jtu.tree_map(lambda leaf: jnp.asarray(leaf)[None], state)
        steps = self._on_grid()
        if steps is not None:
            starts = self.t0 + self.dt * jnp.arange(steps[-1])
            trajectory = rollout(
                _sampled_at(model, starts),
                state,
                dt=self.dt,
                n_steps=steps[-1],
                t0=self.t0,
                adjoint=adjoint,
            )
            if self.ts is None:
                return trajectory
            index = jnp.asarray(steps) - 1
            return jtu.tree_map(lambda leaf: leaf[index], trajectory)
        ends, saved = self._grid()
        starts = jnp.asarray([self.t0, *ends[:-1]])
        sizes = jnp.asarray(ends) - starts
        kw = {} if adjoint is None else {"adjoint": to_diffrax_adjoint(adjoint)}

        model = _sampled_at(model, starts)

        def advance(
            current: PyTree, step: tuple[Array, Array]
        ) -> tuple[PyTree, PyTree]:
            t, h = step
            after = model.step(current, h, t0=t, **kw)
            return after, after

        _, trajectory = jax.lax.scan(advance, state, (starts, sizes))
        index = jnp.asarray(saved)
        return jtu.tree_map(lambda leaf: leaf[index], trajectory)


class Observations(eqx.Module):
    """``y_t`` at every saved state of the window, with a diagonal error.

    ``operator`` maps one state to the ``D_y`` values seen at a saved time,
    and is applied to each of the ``T`` saved states. A value where ``mask``
    is ``False`` carries no weight. The operator is a node of the problem's
    pytree, so an ``eqx.Module`` operator exposes its leaves (an instrument's
    shift, its ``Covariates``) to a path of the unknowns.

    Attributes:
        values: The observations, shape ``(T, D_y)``.
        std: Their standard deviation ``sigma_eps``, broadcast to ``values``.
        operator: ``h``, from a state to ``(D_y,)`` values.
        mask: Which values count, shape ``(T, D_y)``, or ``None`` for all.
    """

    values: Float[Array, "time obs"]
    std: Float[Array, "*broadcast"] = eqx.field(converter=jnp.asarray)
    operator: Callable[[PyTree], Float[Array, " obs"]]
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
    value is replaced, because the prior is on the stored value. A path
    through a ``Covariates`` entry (``covariates.fields.<name>...``) promotes
    that entry, so the gradient reaches the value put in its place.
    """
    if not parts:
        return value
    node = _get(root, parts)
    if isinstance(node, WithPrior):
        root = eqx.tree_at(lambda r: _get(r, parts).stored, root, value)
    else:
        root = eqx.tree_at(lambda r: _get(r, parts), root, value)
    for i in range(len(parts) - 2, -1, -1):
        node = _get(root, parts[:i])
        if isinstance(node, Covariates) and parts[i] == "fields":
            promoted = node.promote(parts[i + 1])
            root = eqx.tree_at(lambda r, i=i: _get(r, parts[:i]), root, promoted)
    return root


def _reject_whole_covariates(path: str, root: Any, parts: list[str]) -> None:
    """Raise if a path ends at a ``Covariates`` or at its ``fields``.

    Only a path through ``fields.<name>`` promotes that covariate (see
    ``_set``); a path to the whole set would be a control that the model
    never reads, with a gradient of exactly zero.
    """
    for i in range(len(parts) + 1):
        if not isinstance(_get(root, parts[:i]), Covariates):
            continue
        if i == len(parts) or parts[i:] == ["fields"]:
            raise ValueError(
                f"The unknown {path!r} names a whole Covariates, which is never "
                "promoted, so its control would get no gradient. Name one "
                "covariate: append '.fields.<name>' to the path to the Covariates."
            )


def _reject_transforms(path: str, target: Any) -> None:
    """Raise if an unknown holds a constrained leaf.

    Such a leaf is ``Reparametrised("softplus").parameter(8.0)``, for one. A
    ``paramax.Parameterize`` keeps its transform (``softplus``) in the pytree,
    which cannot be a control, and a prior on the constrained value would
    not say what the stored value is.
    """
    leaves = jtu.tree_leaves(
        target, is_leaf=lambda leaf: isinstance(leaf, paramax.Parameterize)
    )
    if any(isinstance(leaf, paramax.Parameterize) for leaf in leaves):
        raise ValueError(
            f"The unknown {path!r} holds a constrained leaf (a paramax "
            "Parameterize, such as Reparametrised('softplus').parameter(...)). "
            "Put the prior on the unconstrained value: store the leaf with "
            "sesmax_param.with_prior instead of Reparametrised, or name the "
            "unconstrained leaf in the path."
        )


@runtime_checkable
class ControlMap(Protocol):
    """A map from the numbers a method moves to an unknown, with its penalty.

    ``z = g_dec(ω)`` and ``R(ω)``: the structure of vardax's
    ``StateParameterization``, which a reduced basis
    (``vardax.LinearParameterization``), a coordinate network
    (``vardax.NeuralFieldParameterization``) and the whitening map
    (``Gaussian``, ``OperatorGaussian``) satisfy. An entry of
    ``Problem.unknowns`` is a ``Gaussian``, a ``MaskedGaussian``, an
    ``OperatorGaussian`` or any object of this shape.

    ``Problem`` takes the penalty to be a quadratic with a positive definite
    Hessian ``H``, ``R(ω) = R(ω̂) + ½ (ω - ω̂)ᵀ H (ω - ω̂)``, and checks it
    (an error otherwise). That holds for a basis with a Gaussian prior on its
    coefficients and for a weight decay ``β > 0``; it fails for a zero weight
    decay and for any term of higher order. The whitened control is centred
    on the minimiser ``ω̂``, found from the gradient and the Hessian at
    ``ω₀ = init_control()``, so every method starts at ``ω̂``, not at
    ``ω₀``: for a network with a weight decay about zero
    (``vardax.NeuralFieldParameterization``) that is the zero network, so
    centre its penalty on the weights to start from. An ensemble
    method also needs the way back, ``encode(z) -> ω``; a
    ``vardax.LinearParameterization`` without one is projected on its basis
    by least squares.

    Examples:
        >>> import jax.numpy as jnp
        >>> class Direct:
        ...     def decode(self, theta, t=None):
        ...         return theta
        ...
        ...     def penalty(self, theta):
        ...         return 0.5 * jnp.sum(theta**2)
        ...
        ...     def init_control(self, *, key=None):
        ...         return jnp.zeros(4)
        >>> isinstance(Direct(), ControlMap)
        True
    """

    def decode(self, theta: Any, t: float | None = None) -> Any:
        """``z = g_dec(ω)``, the unknown from its control."""
        ...

    def penalty(self, theta: Any) -> Float[Array, ""]:
        """``R(ω)``, the prior term in the control."""
        ...

    def init_control(self, *, key: PRNGKeyArray | None = None) -> Any:
        """``ω₀``, a control at which the penalty's Hessian is taken."""
        ...


Unknown = Gaussian | MaskedGaussian | OperatorGaussian | ControlMap


class _Whitened(eqx.Module):
    """A parameterization seen in the coordinates ``u = Lᵀ (ω - ω̂)``.

    ``L Lᵀ = H`` is the Cholesky factor of the penalty's Hessian and ``ω̂``
    its minimiser, so a quadratic penalty is ``R(ω̂) + ½‖u‖²``, the prior term
    of a whitened unknown up to a constant. For a ``Gaussian`` this map is the
    identity.

    Attributes:
        map: The parameterization.
        start: ``ω̂``, the minimiser of the penalty, flattened; ``u = 0``.
        factor: ``L``, lower triangular, shape ``(D_ω, D_ω)``.
        template: The target leaf or pytree the decoded value is shaped as.
    """

    map: Any
    start: Float[Array, " latent"]
    factor: Float[Array, "latent latent"]
    template: PyTree

    @classmethod
    def build(cls, parameterization: Any, template: PyTree) -> _Whitened:
        """Whiten a map's penalty about its minimiser, checking it is quadratic.

        With ``g`` and ``H`` the gradient and the Hessian of ``R`` at
        ``ω₀ = init_control()``, the minimiser is ``ω̂ = ω₀ - H⁻¹ g``. The
        penalty is then checked at a second point, one prior standard
        deviation from ``ω̂`` along a fixed direction ``v``: its Hessian there
        must be ``H`` and its value ``R(ω̂) + ½‖v‖²``. The checks run where the
        problem is evaluated, under ``jit`` as well, through
        ``equinox.error_if``.

        Raises:
            equinox.EquinoxRuntimeError: If ``H`` is not positive definite (a
                zero weight decay, a penalty flat along a direction), or if the
                penalty is not quadratic (a quartic term, a penalty that is
                not twice differentiable).
        """
        start, unravel = ravel_pytree(parameterization.init_control())

        def penalty(flat: Float[Array, " latent"]) -> Float[Array, ""]:
            return parameterization.penalty(unravel(flat))

        def hessian_at(flat: Float[Array, " latent"]) -> Float[Array, "latent latent"]:
            hessian = jax.hessian(penalty)(flat)
            return 0.5 * (hessian + hessian.T)

        hessian = hessian_at(start)
        factor = jnp.linalg.cholesky(hessian)
        definite = jnp.all(jnp.isfinite(factor))
        factor = eqx.error_if(
            factor,
            ~definite,
            "The penalty of a ControlMap has a Hessian at init_control() that is "
            "not positive definite (a zero weight decay, or a penalty flat along "
            "some direction), so it is no Gaussian prior on the control: give a "
            "penalty with a positive definite Hessian.",
        )
        centre = start - jsl.cho_solve((factor, True), jax.grad(penalty)(start))
        direction = jax.random.normal(jax.random.key(0), start.shape, start.dtype)
        probe = centre + jsl.solve_triangular(factor.T, direction, lower=False)
        tol = math.sqrt(float(jnp.finfo(start.dtype).eps))
        rise = 0.5 * jnp.sum(direction**2)
        # traced tolerances, so no jnp.allclose
        same_hessian = jnp.max(jnp.abs(hessian_at(probe) - hessian)) <= tol * jnp.max(
            jnp.abs(hessian)
        )
        same_value = jnp.abs(penalty(probe) - penalty(centre) - rise) <= tol * (
            1.0 + rise
        )
        factor = eqx.error_if(
            factor,
            definite & ~(same_hessian & same_value),
            "The penalty of a ControlMap is not quadratic: its Hessian or its "
            "value one standard deviation from its minimum is not that of the "
            "quadratic at init_control(). Problem whitens the penalty and would "
            "drop the rest; give a quadratic penalty (a Gaussian prior on the "
            "control, a weight decay).",
        )
        return cls(parameterization, centre, factor, template)

    @property
    def size(self) -> int:
        return int(self.start.size)

    def latent(self, white: Float[Array, " latent"]) -> Any:
        """``ω = ω̂ + L⁻ᵀ u``, in the structure of ``init_control``."""
        _, unravel = ravel_pytree(self.map.init_control())
        step = jsl.solve_triangular(self.factor.T, white, lower=False)
        return unravel(self.start + step)

    def __call__(self, white: Float[Array, " latent"]) -> PyTree:
        """The unknown, shaped as its target, from ``u``."""
        value = self.map.decode(self.latent(white))
        if jtu.tree_structure(value) == jtu.tree_structure(self.template) and all(
            jnp.shape(a) == jnp.shape(b)
            for a, b in zip(
                jtu.tree_leaves(value), jtu.tree_leaves(self.template), strict=True
            )
        ):
            return value
        flat, unravel = ravel_pytree(self.template)
        values = ravel_pytree(value)[0]
        if values.size != flat.size:
            raise ValueError(
                f"A parameterization decodes to {values.size} values, its "
                f"unknown holds {flat.size}: give a map onto the whole leaf."
            )
        return unravel(values)

    def encode(self, value: PyTree) -> Float[Array, " latent"]:
        """``u = Lᵀ (g_enc(z) - ω̂)``, the way back an ensemble method needs.

        ``g_enc`` is the map's own ``encode``, or for a linear basis with a
        ``background`` (``vardax.LinearParameterization``) the least-squares
        coefficients ``Φ⁺ (z - μ)``.

        Raises:
            TypeError: If the map has neither.
        """
        flat = ravel_pytree(value)[0]
        if hasattr(self.map, "encode"):
            theta = self.map.encode(value)
        elif hasattr(self.map, "background") and hasattr(
            getattr(self.map, "basis", None), "design_matrix"
        ):
            background = jnp.ravel(self.map.background)
            theta = jnp.linalg.lstsq(self.map.basis.design_matrix, flat - background)[0]
        else:
            raise TypeError(
                f"{type(self.map).__name__} has no encode(z) and is not a linear "
                "basis, so an ensemble cannot start from it: give the map an "
                "encode method."
            )
        return self.factor.T @ (ravel_pytree(theta)[0] - self.start)


def default_priors(
    model: Any, state: PyTree
) -> dict[str, Gaussian | MaskedGaussian | OperatorGaussian]:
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
    merged: dict[str, Gaussian | MaskedGaussian | OperatorGaussian] = dict(
        term_priors(model)
    )
    for component in components().values():
        if component.priors is not None:
            merged.update(component.priors(model, state))
    return merged


def _in_order(entries: Mapping[str, Any] | None) -> OrderedDict[str, Any] | None:
    """The entries of a mapping in one whose order a ``jit`` keeps.

    It hands a plain dict back with its keys sorted, and the blocks of the control
    would then be in another order inside a compiled method than outside it.
    """
    return None if entries is None else OrderedDict(entries)


class Problem(eqx.Module):
    """What is known, what is unknown and how well.

    ``J(z) = 1/2 ||z - mu_z||^2_(Sigma_z^-1)``
    ``+ 1/2 sum_t ||y_t - h(x_t(z))||^2_(Sigma_eps^-1)``

    The control ``z`` stacks the unknowns, and the whitened control ``w``,
    with ``z = mu_z + Sigma_z^(1/2) w``, is what every method takes, so the
    prior term is ``1/2 ||w||^2``. An unknown may instead be any
    ``ControlMap``, ``z = g_dec(ω)`` with a penalty ``R(ω)``, such as a
    reduced basis ``z = μ_z + Φ ω`` (``vardax.LinearParameterization``); its
    block of ``w`` is then ``u = Lᵀ (ω - ω̂)`` with ``L Lᵀ`` the Hessian of
    the quadratic ``R`` and ``ω̂`` its minimiser, so the prior term stays
    ``1/2 ||w||^2`` (``R(ω) - R(ω̂)``) and the problem has one
    control per mode. The trajectory is still that of the full model.
    ``unknowns`` maps a path to its prior:
    ``"state"`` for the initial state, ``"params.F"`` or a path in the terms
    of the model for a leaf, or a path that starts at the observations
    (``"observations.operator.shift"``; ``"observations.1.instrument.gain"``
    for the second of several sets) for a leaf of an observation operator.
    What is not listed is fixed. A ``Covariates`` entry is known unless a path
    names it (``"observations.operator.covariates.fields.gain"``), and then
    it is estimated like any leaf. Where it is
    ``None`` it is ``default_priors(model, state)``, all that the packages below
    declare; an entry given here replaces the default of the same path. A leaf
    that carries a prior (``sesmax_param.WithPrior``) is estimated in its
    stored coordinates. A ``MaskedGaussian`` holds one control per active
    cell of its leaf and puts zero on the others. An ``OperatorGaussian``,
    ``z = μ + L ω`` with ``Σ_z = L Lᵀ`` and L a gaussx or lineax operator
    (a Kronecker product, a low-rank update), is whitened by its own L: its
    block of ``w`` is ``ω``, with no Hessian formed.

    ``observations`` is one set or several, one per instrument, each an
    ``Observations`` (the same values at every step) or a
    ``PointObservations`` (values at places and times, read through the
    observables of the model); their misfits stack in ``r``.

    The trajectory goes through ``rollout``, which carries the time, with the
    problem's ``adjoint``. Estimation on a chaotic model loses digits, so run
    it with ``jax.enable_x64``.

    A retrieval has no model and one time: ``model=None`` with
    ``TimeWindow.at(t0)``. The observations are read from the state itself, with
    no rollout, so the cost is ``1/2 ||w||^2 + 1/2 ||(y - h(x_b + Sigma^(1/2)
    w)) / sigma_eps||^2``. Its unknowns are given (there are no defaults
    without a model) and name the state or the observations; its
    observations are ``Observations``, since ``PointObservations`` read an
    observable of the model. A model with ``TimeWindow.at`` is allowed for
    ``PointObservations``, which read it exactly, but then no unknown may be a
    leaf of the model, which is never run: the unknowns name the state or the
    observations.

    ``rest`` is what the observations see and the model cannot make. For each path
    of a field of the state it holds a function of time, such as a ``BasisForcing``,
    whose value is added to that field before it is compared:
    ``y_t ≈ h(x_t(z) + Φ_t w_δ)``. The model never sees it, so it does not move the
    rest. Its coefficients are unknowns like any other, on paths that start with
    ``"rest"``, and ``rest_path`` gives the field back.

    Attributes:
        model: The model, or ``None`` for a retrieval with ``TimeWindow.at``.
        state: The state the window starts from, and the background.
        window: The window.
        observations: The observations, a sequence of sets, or ``None`` to
            only simulate.
        unknowns: A path to its prior (a ``Gaussian`` or a
            ``MaskedGaussian`` or an ``OperatorGaussian``) or to a
            ``ControlMap``, or ``None`` for
            the defaults.
        adjoint: The adjoint of each step's solve; the default gives reverse
            mode, which a gradient method needs.
        rest: A path in the state (``"sea_level"``) to a function of time that gives
            an array of the shape of that field, or ``None`` for no rest.

    Examples:
        A sea level that rises evenly, which a model at rest cannot make. The rest is
        one flat shape whose amplitude is unknown, and half of the misfit goes into
        it, because its prior and the error are equally wide:

        >>> import jax.numpy as jnp
        >>> from sesmax_param import BasisForcing, ConstantInTime, SpatialBasis
        >>> rise = BasisForcing(
        ...     coeffs=jnp.zeros(1),
        ...     spatial=SpatialBasis.from_array(jnp.ones((1, 1))),
        ...     temporal=ConstantInTime(1),
        ...     grid_shape=(1,),
        ... )
        >>> problem = Problem(
        ...     model=None,
        ...     state={"sea_level": jnp.zeros(1)},
        ...     window=TimeWindow.at(),
        ...     observations=Observations(
        ...         values=jnp.array([[2.0]]),
        ...         std=1.0,
        ...         operator=lambda x: x["sea_level"],
        ...     ),
        ...     unknowns={"rest.sea_level.coeffs": Gaussian(jnp.zeros(1), 1.0)},
        ...     rest={"sea_level": rise},
        ... )
        >>> problem.misfit(jnp.array([1.0])).tolist()
        [1.0]
        >>> problem.rest_path(jnp.array([1.0]))["sea_level"].tolist()
        [[1.0]]
    """

    model: Any
    state: PyTree
    window: TimeWindow
    observations: (
        Observations
        | PointObservations
        | Sequence[Observations | PointObservations]
        | None
    )
    unknowns: Mapping[str, Unknown] | None = eqx.field(
        default=None, converter=_in_order
    )
    adjoint: Any = eqx.field(static=True, default=dfx.RecursiveCheckpointAdjoint())
    rest: Mapping[str, Callable[[Any], Array]] | None = eqx.field(
        default=None, converter=_in_order
    )

    def __check_init__(self) -> None:
        if self.model is not None:
            if self.window.single:
                self._check_single_unknowns()
            return
        if not self.window.single:
            raise ValueError(
                "A Problem with no model cannot run a window of steps: give a "
                "model, or TimeWindow.at(t0) for a retrieval at one time."
            )
        if self.unknowns is None and not self.resolved_unknowns():
            raise ValueError(
                "A Problem with no model has no default priors: give the "
                "unknowns, such as {'state': Gaussian(background, std)}."
            )
        if any(isinstance(obs, PointObservations) for obs in self.observation_sets()):
            raise ValueError(
                "A Problem with no model cannot read PointObservations, which "
                "read an observable of the model: give Observations, whose "
                "operator reads the state."
            )

    def _check_single_unknowns(self) -> None:
        # the misfit of a one-time window reads the state and the observations
        # alone, so a leaf of the model would have a zero gradient
        for path in self.resolved_unknowns():
            if _parts(path)[0] not in (STATE, OBSERVATIONS) and not self._of_rest(path):
                raise ValueError(
                    f"The unknown {path!r} is a leaf of the model, and a window "
                    "of one time (TimeWindow.at, n_steps=0) never runs the model, so "
                    "the data would not constrain it: give unknowns that name "
                    "the state ('state...') or the observations "
                    "('observations...'), or a window of steps."
                )

    def resolved_unknowns(self) -> dict[str, Unknown]:
        """The unknowns: the given ones, or the priors that the parts carry.

        Those are ``default_priors(model, state)`` and the priors on the leaves of the
        rest.
        """
        if self.unknowns is None:
            retrieval = self.model is None
            declared = {} if retrieval else default_priors(self.model, self.state)
            return {**declared, **term_priors({REST: self.rest})}
        return dict(self.unknowns)

    def _of_rest(self, path: str) -> bool:
        """Whether a path names a leaf of the rest, and not one of a model's own."""
        return self.rest is not None and _parts(path)[0] == REST

    def _target(self, path: str) -> Any:
        parts = _parts(path)
        if parts[0] == STATE:
            root, parts = self.state, parts[1:]
        elif parts[0] == OBSERVATIONS:
            root, parts = self.observations, parts[1:]
        elif self._of_rest(path):
            root, parts = self.rest, self._rest_parts(path)
        else:
            if self.model is None:
                raise ValueError(
                    f"The unknown {path!r} names a leaf of the model, and the "
                    "problem has no model: name the state ('state...') or the "
                    "observations ('observations...')."
                )
            root = self.model
        _reject_whole_covariates(path, root, parts)
        node = _get(root, parts)
        target = node.stored if isinstance(node, WithPrior) else node
        _reject_transforms(path, target)
        return target

    def _layout(self) -> list[tuple[str, int, Callable[[Array], PyTree]]]:
        """Each unknown: its path, its number of controls and its decoder."""
        layout: list[tuple[str, int, Callable[[Array], PyTree]]] = []
        for path, prior in self.resolved_unknowns().items():
            target = self._target(path)
            if isinstance(prior, MaskedGaussian):
                if prior.mask.shape != jnp.shape(target):
                    raise ValueError(
                        f"The mask of the unknown {path!r} has shape "
                        f"{prior.mask.shape}, the leaf {jnp.shape(target)}."
                    )
                layout.append((path, prior.size, prior.decode))
                continue
            if isinstance(prior, OperatorGaussian):
                # already whitened by its scale L, so its block is ω itself
                flat, unravel = ravel_pytree(target)
                if prior.size != flat.size:
                    raise ValueError(
                        f"The unknown {path!r} has a prior of {prior.size} "
                        f"values and the leaf holds {flat.size}: give a scale "
                        "with one column per value of the leaf."
                    )

                def scaled(white, prior=prior, unravel=unravel):
                    return unravel(jnp.ravel(prior.decode(white)))

                layout.append((path, prior.size, scaled))
                continue
            if not isinstance(prior, Gaussian):
                if not isinstance(prior, ControlMap):
                    raise TypeError(
                        f"The unknown {path!r} is a {type(prior).__name__}: give "
                        "a Gaussian, a MaskedGaussian, an OperatorGaussian or a "
                        "map with decode, penalty and init_control (vardax's "
                        "StateParameterization)."
                    )
                whitened = _Whitened.build(prior, target)
                layout.append((path, whitened.size, whitened))
                continue
            flat, unravel = ravel_pytree(target)
            mean = jnp.broadcast_to(ravel_pytree(prior.mean)[0], flat.shape)
            std = jnp.broadcast_to(ravel_pytree(prior.std)[0], flat.shape)

            def decoder(white, mean=mean, std=std, unravel=unravel):
                return unravel(mean + std * white)

            layout.append((path, int(flat.size), decoder))
        return layout

    @property
    def size(self) -> int:
        """``D_z``, the number of controls."""
        return sum(size for _, size, _ in self._layout())

    def decode(self, white: Float[Array, " control"]) -> dict[str, PyTree]:
        """``z = mu_z + Sigma_z^(1/2) w``, as named pieces in their own structure.

        A ``MaskedGaussian`` unknown takes one control per active cell and is
        zero on the other cells. An ``OperatorGaussian`` takes ``ω`` and gives
        ``μ + L ω``. A ``ControlMap`` takes ``u`` and gives
        ``g_dec(ω̂ + L⁻ᵀ u)``.

        Args:
            white: The whitened control ``w``, shape ``(D_z,)``.

        Returns:
            A dict from each path of the unknowns to its value.
        """
        pieces: dict[str, PyTree] = {}
        start = 0
        for path, size, decoder in self._layout():
            pieces[path] = decoder(white[start : start + size])
            start += size
        return pieces

    def _blocks(self, white: Float[Array, " control"]) -> dict[str, Array]:
        """Each unknown's block of the control, by path."""
        blocks: dict[str, Array] = {}
        start = 0
        for path, size, _ in self._layout():
            blocks[path] = white[start : start + size]
            start += size
        return blocks

    def latent(self, white: Float[Array, " control"]) -> dict[str, PyTree]:
        """The control of each unknown in its own coordinates, by path.

        ``w`` itself for a ``Gaussian``, a ``MaskedGaussian`` or an
        ``OperatorGaussian``, and
        ``ω = ω̂ + L⁻ᵀ u`` for a ``ControlMap``, in the structure of its
        ``init_control`` (the coefficients of a basis).

        Args:
            white: The control ``w``, shape ``(D_z,)``.

        Returns:
            A dict from each path of the unknowns to its control.
        """
        out: dict[str, PyTree] = {}
        blocks = self._blocks(white)
        for path, _, decoder in self._layout():
            block = blocks[path]
            out[path] = (
                decoder.latent(block) if isinstance(decoder, _Whitened) else block
            )
        return out

    def unknown_covariance(
        self,
        white: Float[Array, " control"],
        covariance: Float[Array, "control control"],
    ) -> dict[str, Float[Array, "value value"]]:
        """The covariance of each unknown, flattened, from that of the control.

        ``J_k P_kk J_kᵀ`` with ``J_k`` the Jacobian of the unknown's decoder at
        ``white``: ``diag(sigma) P diag(sigma)`` for a ``Gaussian``, ``L P Lᵀ``
        for an ``OperatorGaussian`` and ``Φ P_ω Φᵀ`` for a basis, so the part
        of an unknown outside the basis has none. The covariances between
        unknowns are left out.

        Args:
            white: The control at which the decoders are linearised.
            covariance: ``P``, shape ``(D_z, D_z)``, such as
                ``EstimateResult.covariance``.

        Returns:
            A dict from each path to its ``(D, D)`` covariance, with ``D`` the
            number of values of the unknown.
        """
        out: dict[str, Array] = {}
        start = 0
        for path, size, decoder in self._layout():
            block = white[start : start + size]
            jacobian = jax.jacfwd(lambda b, d=decoder: ravel_pytree(d(b))[0])(block)
            piece = covariance[start : start + size, start : start + size]
            out[path] = jacobian @ piece @ jacobian.T
            start += size
        return out

    def _rest_parts(self, path: str) -> list[str]:
        """``rest.<field>.<leaf>`` as the key of the field and the parts of the leaf."""
        assert self.rest is not None
        inside = path.removeprefix(f"{REST}.")
        for field in self.rest:
            if inside == field or inside.startswith(f"{field}."):
                return [field, *_parts(inside.removeprefix(field))]
        raise ValueError(
            f"The unknown {path!r} names no field of the rest, which holds "
            f"{list(self.rest)}."
        )

    def _placed(self, white: Float[Array, " control"]) -> tuple[Any, PyTree, Any, Any]:
        """The model, the first state, the observations and the rest, as decoded."""
        model, state, observations = self.model, self.state, self.observations
        rest = self.rest
        for path, value in self.decode(white).items():
            parts = _parts(path)
            if parts[0] == STATE:
                state = _set(state, parts[1:], value)
            elif parts[0] == OBSERVATIONS:
                observations = _set(observations, parts[1:], value)
            elif self._of_rest(path):
                rest = _set(rest, self._rest_parts(path), value)
            else:
                model = _set(model, parts, value)
        return model, state, observations, rest

    def apply(self, white: Float[Array, " control"]) -> tuple[Any, PyTree]:
        """The model and the initial state with the decoded control in place."""
        model, state, _, _ = self._placed(white)
        return model, state

    def run(self, white: Float[Array, " control"]) -> PyTree:
        """``x_t(z)`` at the ``T`` saved times, stacked along a leading axis.

        The path of the model alone: `rest_path` gives what is added to it.
        """
        model, state = self.apply(white)
        return self.window.run(model, state, adjoint=self.adjoint)

    def rest_path(self, white: Float[Array, " control"]) -> dict[str, Array]:
        """``Φ_t w_δ``, the rest at the saved times, by the path of its field.

        Args:
            white: The control ``w``, shape ``(D_z,)``.

        Returns:
            For each field of the rest its values, ``(T, ...)``; empty without a rest.
        """
        return self._rest_at_times(self._placed(white)[3])

    def _rest_at_times(self, rest: Any) -> dict[str, Array]:
        # a leaf that carries a prior holds its stored value
        return {
            path: jax.vmap(paramax.unwrap(part))(self.window.times)
            for path, part in (rest or {}).items()
        }

    def _with_rest(self, trajectory: PyTree, rest: Any) -> PyTree:
        """``x_t + Φ_t w_δ``, the states that the observations see."""
        for path, added in self._rest_at_times(rest).items():
            parts = _parts(path)
            field = _get(trajectory, parts)
            if jnp.shape(added) != jnp.shape(field):
                raise ValueError(
                    f"The rest of {path!r} has the shape {jnp.shape(added)[1:]} at one "
                    f"time, and that field of the state {jnp.shape(field)[1:]}."
                )
            trajectory = _set(trajectory, parts, field + added)
        return trajectory

    def observation_sets(
        self, observations: Any = None
    ) -> tuple[Observations | PointObservations, ...]:
        """The sets of observations, in order; empty with none.

        Args:
            observations: Sets to split in place of the problem's own, such as
                those with a control in place; ``None`` for the problem's.
        """
        if observations is None:
            observations = self.observations
        if observations is None:
            return ()
        if isinstance(observations, Observations | PointObservations):
            return (observations,)
        return tuple(observations)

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

    def _differences(
        self, white: Float[Array, " control"]
    ) -> list[tuple[Array, Array | None, Array]]:
        """For each set: ``y - h(x(z))``, 0 without weight, the weight and the error.

        The weight is ``None`` where every value has some, and the error is 1 where
        there is none.
        """
        model, state, observations, rest = self._placed(white)
        trajectory = self.window.run(model, state, adjoint=self.adjoint)
        trajectory = self._with_rest(trajectory, rest)
        found: list[tuple[Array, Array | None, Array]] = []
        for obs in self.observation_sets(observations):
            if isinstance(obs, Observations):
                predicted = jax.vmap(obs.operator)(trajectory)
                weight = obs.mask
            else:
                reading = observation_operator(obs, model, self.window)
                predicted = reading(trajectory)
                weight = reading.weight(self.state)
            difference = obs.values - predicted
            if weight is None:
                found.append((difference, None, obs.std))
                continue
            # std may be 0 and the difference NaN where a row has no weight: replaced
            # here, so the cotangent of the dropped branch stays finite
            std = jnp.where(weight, obs.std, 1.0)
            found.append((jnp.where(weight, difference, 0.0), weight, std))
        return found

    def misfit(self, white: Float[Array, " control"]) -> Float[Array, " stacked"]:
        """``r = (y - h(x(z))) / sigma_eps``, stacked over the sets, 0 where masked."""
        if not self.observation_sets():
            raise ValueError("Problem.misfit needs observations.")
        return jnp.concatenate(
            [jnp.ravel(diff / std) for diff, _, std in self._differences(white)]
        )

    def residual(self, white: Float[Array, " control"]) -> Float[Array, " stacked"]:
        """``(w, r)``: the least-squares form, with ``J = 1/2 ||(w, r)||^2``."""
        return jnp.concatenate([white, self.misfit(white)])

    def cost(self, white: Float[Array, " control"]) -> Float[Array, ""]:
        """``J(w) = 1/2 ||w||^2 + 1/2 ||r(w)||^2``."""
        return 0.5 * jnp.sum(self.residual(white) ** 2)
