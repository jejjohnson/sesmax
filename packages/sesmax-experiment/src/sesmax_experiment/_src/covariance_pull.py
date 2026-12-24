"""A pull for back-and-forth nudging that interpolates the misfit of a pass.

`gridded_pulls` pull each node under a track by a share of its misfit that is set by
hand. Here the misfit of all the points of one step is the data of a small optimal
interpolation, whose covariance is that of the error of the model.
"""

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import kernellib as kl
import numpy as np
from functax.geometry import Axis, Points, RectilinearGrid
from functax.interp import Linear
from gaussx_infer import predict_mean
from jaxtyping import Array, ArrayLike, Bool, Float, PyTree, ScalarLike

from sesmax_experiment._src.mapping import (
    Reversible,
    padded_rows,
    solved,
)
from sesmax_experiment._src.problem.observations import PointObservations


__all__ = ["CovariancePull", "PassPulls", "pass_pulls"]


class PassPulls(eqx.Module):
    """The points that a model meets at each step of a window, padded to one number.

    Attributes:
        coords: Their places (y, x).
        values: What was observed there.
        held: Whether a row is a point, or only pads.
    """

    coords: Float[Array, "time point space"]
    values: Float[Array, "time point"]
    held: Bool[Array, "time point"]


def pass_pulls(
    observations: PointObservations, times: Float[ArrayLike, " time"]
) -> PassPulls:
    """The points of the passes at the nearest step of a window.

    A point belongs to one step, so a pass pulls once in each run that arrives there. A
    run arrives at every step but the one it starts from, so the first run forward does
    not meet a pass at the first step: the first run back does, with two sweeps. The
    memory is that of the step with the most points, times the number of steps.

    Args:
        observations: The points, whose ``coords`` are (y, x). The rows that are not
            ``valid``, or that lie more than half a step outside the window, are left
            out.
        times: The evenly spaced times of the steps.

    Returns:
        The points at every step.

    Raises:
        ValueError: If there are fewer than two times, or they are not evenly spaced.

    Examples:
        >>> import jax.numpy as jnp
        >>> from sesmax_experiment.problem import PointObservations
        >>> seen = PointObservations(
        ...     values=jnp.array([0.2, 0.4, 0.3]),
        ...     std=0.01,
        ...     coords=jnp.zeros((3, 2)),
        ...     times=jnp.array([0.1, 1.9, 2.2]),
        ...     valid=jnp.array([True, True, True]),
        ...     observable="ssh",
        ... )
        >>> pass_pulls(seen, [0.0, 1.0, 2.0]).held.sum(axis=1).tolist()
        [1, 0, 2]
    """
    steps = np.asarray(times, dtype=float)
    lengths = np.diff(steps)
    if len(steps) < 2 or not np.allclose(lengths, lengths[0]) or lengths[0] <= 0.0:
        raise ValueError(
            "pass_pulls: the times must be two or more, increasing and evenly spaced"
        )
    index = np.rint((np.asarray(observations.times) - steps[0]) / lengths[0])
    inside = np.asarray(observations.valid) & (index >= 0) & (index < len(steps))
    rows = [np.flatnonzero(inside & (index == step)) for step in range(len(steps))]
    padded, held = padded_rows(rows)
    return PassPulls(
        coords=jnp.where(held[..., None], observations.coords[padded], 0.0),
        values=jnp.where(held, observations.values[padded], 0.0),
        held=jnp.asarray(held),
    )


def _arrays(axes: tuple[ArrayLike, ArrayLike]) -> tuple[Array, Array]:
    y, x = axes
    return jnp.asarray(y), jnp.asarray(x)


class CovariancePull(eqx.Module):
    """A model that is pulled by an interpolation of the misfit of a pass.

    With r the misfit at the points S of a step, K the covariance of the error of the
    model with a variance of one, and ρ² the variance of the noise over that of the
    error,

        δx = K(·, S) (K(S, S) + ρ² I)⁻¹ r,

    the analysis step of a Kalman filter whose covariance does not change in time. The
    pull reaches the nodes beside a track as far as the errors are correlated, and the
    points of a pass, which say much the same, share it. `gridded_pulls` need no
    covariance and also pull before and after a pass.

    The map is the one array of the state, such as the sea level of `SeaLevelQG`, and
    is read at the points in straight lines between the nodes. A point beyond the outer
    nodes does not pull. The nodes of the rim are pulled as the others are. Give it to
    `back_and_forth` in place of the model, with `pass_pulls`.

    Attributes:
        model: The model, whose own ``nudged`` is not used.
        axes: The evenly spaced y and x of the nodes.
        kernel: K, on places (y, x), such as an ``RBF`` whose length is the width of
            the errors of the model.
        noise: ρ². A larger one trusts the model more. An error of the model as large
            as the noise is ρ² = 1.
        sea: Which nodes the pull may move, such as those that are not land, or
            ``None`` for all.

    Examples:
        One point, seen once. Without noise, the map takes its value there:

        >>> import jax.numpy as jnp
        >>> import kernellib as kl
        >>> nodes = jnp.arange(3.0)
        >>> pull = CovariancePull(None, (nodes, nodes), kl.RBF(), 0.0)
        >>> point = (jnp.array([[1.0, 1.0]]), jnp.array([0.5]), jnp.array([True]))
        >>> pulled = pull.nudged(jnp.zeros((3, 3)), *point)
        >>> [f"{value:.2f}" for value in pulled[1]]
        ['0.30', '0.50', '0.30']
    """

    model: Reversible
    axes: tuple[Float[Array, " y"], Float[Array, " x"]] = eqx.field(converter=_arrays)
    kernel: kl.AbstractKernel
    noise: Float[Array, ""] = eqx.field(converter=jnp.asarray)
    sea: Bool[Array, "y x"] | None = None

    def step(
        self,
        state: PyTree,
        dt: ScalarLike,
        *,
        t0: ScalarLike = 0.0,
        adjoint: Any = None,
    ) -> PyTree:
        """The state at ``t0 + dt``, by the model."""
        return self.model.step(state, dt, t0=t0, adjoint=adjoint)

    def step_back(
        self, state: PyTree, dt: ScalarLike, *, t0: ScalarLike = 0.0
    ) -> PyTree:
        """The state at ``t0 − dt``, by the model."""
        return self.model.step_back(state, dt, t0=t0)

    def nudged(
        self,
        state: PyTree,
        coords: Float[Array, "point space"],
        values: Float[Array, " point"],
        held: Bool[Array, " point"],
    ) -> PyTree:
        """The state after the pull of the points of one step.

        Args:
            state: The state, with the map as its one array.
            coords: The places (y, x) of the points.
            values: What was observed there.
            held: Which rows are points. The others have no weight, nor have the points
                beyond the outer nodes.

        Returns:
            The state with the map x + δx.

        Raises:
            ValueError: If the state is not one array on the nodes of ``axes``.
        """
        leaves, structure = jax.tree.flatten(state)
        shape = tuple(len(axis) for axis in self.axes)
        if len(leaves) != 1 or leaves[0].shape != shape:
            raise ValueError(
                f"CovariancePull: the state must be one map of the shape {shape}, not "
                f"{[leaf.shape for leaf in leaves]}"
            )
        (current,) = leaves
        # the map has no value to compare with a point beyond its outer nodes
        edges = jnp.array([[jnp.min(axis), jnp.max(axis)] for axis in self.axes])
        within = (coords >= edges[:, 0]) & (coords <= edges[:, 1])
        held = held & jnp.all(within, axis=1)
        grid = RectilinearGrid(tuple(Axis(axis) for axis in self.axes))
        reading = Linear().plan(grid, Points(coords, valid=held))
        misfit = jnp.where(held, values - reading(current.reshape(-1)), 0.0)
        # near the origin, where products of coordinates keep the digits of a lag
        centre = jnp.stack([jnp.mean(axis) for axis in self.axes])
        origin = centre if self.kernel.is_stationary else jnp.zeros_like(centre)
        nodes = jnp.stack(jnp.meshgrid(*self.axes, indexing="ij"), axis=-1)
        sources = coords - origin
        # (K_SS + ρ² I) c = r, with c = 0 on the rows that only pad
        variance = jnp.full(len(values), self.noise)
        solution = solved(
            self.kernel, sources, misfit, variance, held, "CovariancePull"
        )
        cross = self.kernel(nodes.reshape(-1, len(shape)) - origin, sources)
        increment = predict_mean(solution, cross).reshape(shape)
        if self.sea is not None:
            increment = jnp.where(self.sea, increment, 0.0)
        return jax.tree.unflatten(structure, [current + increment])
