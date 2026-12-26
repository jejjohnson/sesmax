"""One covariance from several: its settings change by place, and it may drift.

Eddies in a jet are tall, short lived and carried east, and those of a gyre low, long
lived and carried west. `blended_covariance` joins a covariance for each such class into
one without a jump, and `drifting_covariance` gives a class its drift, wave packets
included. Both are compositions of kernellib's kernels.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

import equinox as eqx
import jax
import jax.numpy as jnp
import kernellib as kl
from jaxtyping import Array, ArrayLike, Float, ScalarLike


__all__ = ["blended_covariance", "drifting_covariance"]

#: How far the weights at a point may add up to something other than one.
_TOLERANCE = 1e-4

#: A weight that counts as zero over a patch: the rounding of cos² at its end is less.
_NO_WEIGHT = 1e-12


class _RootWeight(eqx.Module):
    """√w_c(s), the amplitude of one class."""

    weights: Callable[[Float[Array, " coord"]], Float[Array, " class"]]
    index: int = eqx.field(static=True)

    def __call__(self, point: Float[Array, " coord"]) -> Float[Array, ""]:
        """The root at one point, with a slope of zero where the weight is zero."""
        weight = self.weights(point)[self.index]
        present = weight > 0.0
        return jnp.where(present, jnp.sqrt(jnp.where(present, weight, 1.0)), 0.0)


class _CheckedWeights(eqx.Module):
    """w(s), or an error where the classes that are kept do not add up to one."""

    weights: Callable[[Float[Array, " coord"]], Float[ArrayLike, " class"]]
    count: int = eqx.field(static=True)
    kept: tuple[int, ...] = eqx.field(static=True)

    def __call__(self, point: Float[Array, " coord"]) -> Float[Array, " class"]:
        """The weights of the classes at one point."""
        weights = jnp.asarray(self.weights(point))
        if weights.shape != (self.count,):
            raise ValueError(
                f"blended_covariance: the weights have the shape {weights.shape}, and "
                f"there are {self.count} classes"
            )
        # ∑_c w_c = 1, and w_c ≥ 0 but for round-off
        total = jnp.sum(weights[jnp.array(self.kept)])
        off = jnp.abs(total - 1.0) > _TOLERANCE
        return eqx.error_if(
            weights,
            off | jnp.any(weights < -_TOLERANCE) | ~jnp.all(jnp.isfinite(weights)),
            "blended_covariance: the weights must be positive and add up to one, over "
            "the classes that `points` left in",
        )


def blended_covariance(
    kernels: Mapping[str, kl.AbstractKernel],
    weights: Callable[[Float[Array, " coord"]], Float[ArrayLike, " class"]],
    *,
    points: Float[ArrayLike, "point coord"] | None = None,
) -> kl.Sum:
    """A covariance whose size, scales and drift change by place without a jump.

    With a covariance k_c and a weight w_c(s) ≥ 0 for each of the C classes, and
    ∑_c w_c = 1,

        k(s, s′) = ∑_c √w_c(s) k_c(s, s′) √w_c(s′),

    a sum of `kernellib.Modulated`, so it is a covariance for every choice of weights.
    Where one class has all the weight it is that class, and its variance is the
    weighted mean ∑_c w_c(s) k_c(s, s) of theirs.

    **The cost is at the borders.** The classes are independent, so two points inside
    a border lose correlation by the factor ∑_c √(w_c(s) w_c(s′)). For two classes with
    the weights cos² and sin² across a border of width W it is cos(π d / 2W) for points
    d apart, everywhere in the border: 0.95 for 100 km in 500 km. A straight ramp is
    worse at its ends, 0.89. So make a border several times wider than an eddy.

    The cost of a call grows with the number of classes. Give ``points``, those of the
    patch, to leave out the classes whose weight is below 1e-12 at all of them.

    It is not stationary, so `optimal_interpolation` does not move the origin: use
    double precision, or put the origin near the patch.

    Args:
        kernels: k_c by the name of its class, in the order of the weights: any kernels
            of kernellib on the same points (t, y, x), such as a sum of scales, a
            `wave_packet_covariance` or a `drifting_covariance`.
        weights: w(s), from a point to the C weights, such as a map read between its
            cells. It is given the whole point, time first, and must go through
            ``jax.vmap``.
        points: The points (t, y, x) that the covariance will be read at, those of the
            maps too, or ``None`` to keep every class.

    Returns:
        k, a kernel on the same points, with one part per class in ``k.kernels``.

    Raises:
        ValueError: If there is no class, or the weights are not one number per class.
        EquinoxRuntimeError: At a point where the weights are negative or do not add up
            to one, or a class that ``points`` left out has a weight, when the kernel
            is called there.

    Examples:
        A jet with eddies of 20 cm beside a gyre of 5 cm. The border is 400 km wide and
        has its middle at y = 0:

        >>> import jax.numpy as jnp
        >>> import kernellib as kl
        >>> import numpy as np
        >>> def weights(point):
        ...     across = jnp.clip(point[1] / 400.0 + 0.5, 0.0, 1.0)
        ...     angle = 0.5 * jnp.pi * across
        ...     return jnp.array([jnp.sin(angle) ** 2, jnp.cos(angle) ** 2])
        >>> scales = jnp.array([10.0, 80.0, 80.0])
        >>> jet = kl.RBF(lengthscale=scales, variance=0.2**2)
        >>> gyre = kl.RBF(lengthscale=2.0 * scales, variance=0.05**2)
        >>> classes = {"jet": jet, "gyre": gyre}
        >>> kernel = blended_covariance(classes, weights)
        >>> places = jnp.array(
        ...     [[0.0, 500.0, 0.0], [0.0, 0.0, 0.0], [0.0, -500.0, 0.0]]
        ... )
        >>> std = jnp.sqrt(kernel.diag(places))
        >>> print(np.asarray(std).round(3))
        [0.2   0.146 0.05 ]

        A patch that lies in the jet needs one class:

        >>> patch = blended_covariance(classes, weights, points=places[:1])
        >>> len(patch.kernels)
        1
    """
    if not kernels:
        raise ValueError("blended_covariance: give at least one class")
    kept = tuple(range(len(kernels)))
    checked = _CheckedWeights(weights, len(kernels), kept)
    if points is not None:
        there = jax.vmap(checked)(jnp.asarray(points))
        kept = tuple(
            index for index in kept if bool(jnp.any(there[:, index] > _NO_WEIGHT))
        )
        if not kept:
            raise ValueError("blended_covariance: points must not be empty")
        checked = _CheckedWeights(weights, len(kernels), kept)
    classes = tuple(kernels.values())
    # √w_c(s) k_c(s, s′) √w_c(s′)
    return kl.Sum(
        *(kl.Modulated(classes[index], _RootWeight(checked, index)) for index in kept)
    )


class _BackAlongTheDrift(eqx.Module):
    """(t, s) ↦ (t, s − v (t − t_r)), where the water at s was at the time t_r."""

    velocity: Float[Array, " space"]
    reference: Float[Array, ""]

    def __call__(self, point: Float[Array, " coord"]) -> Float[Array, " coord"]:
        """The point in the frame that moves with v."""
        if self.velocity.shape != (point.shape[0] - 1,):
            # one number would broadcast, and drift along every axis at once
            raise ValueError(
                f"drifting_covariance: the velocity has {self.velocity.shape[0]} "
                f"values, not one value per axis of a place, {point.shape[0] - 1}"
            )
        moved = self.velocity * (point[0] - self.reference)
        return point.at[1:].add(-moved)


def drifting_covariance(
    kernel: kl.AbstractKernel,
    velocity: Float[ArrayLike, " space"],
    *,
    reference: ScalarLike = 0.0,
) -> kl.Warped:
    """The covariance of a field that drifts while it changes.

        k_v(t, s; t′, s′) = k(t, s − v (t − t_r); t′, s′ − v (t′ − t_r))

    is k in a frame that moves with the velocity v, a `kernellib.Warped`, so it is a
    covariance for every k. Unlike `kernellib.Advected` it takes a kernel that is not
    stationary, such as a `wave_packet_covariance`, whose centres then move, and it
    reads the time from the first column, as the covariances here do.

    At the time t_r the frame is that of the map. Packets have edges: those of a box
    cover it at t_r, and |v| T of one side of it is bare a time T later. So put t_r in
    the middle of the window, and give the packets a box that is |v| T / 2 wider on each
    side.

    kernellib does not see that a stationary k stays stationary here, and
    `optimal_interpolation` then does not move the origin. In single precision use
    ``Advected`` with ``.select((1, 2, 0))`` for such a k.

    Args:
        kernel: k, on points (t, *place).
        velocity: v, one value per axis of a place, in the same order, (north, east) for
            (y, x). Its units are those of a place over those of the time.
        reference: t_r, the time at which the frame is that of the map.

    Returns:
        k_v, on the same points.

    Raises:
        ValueError: If the velocity is not a vector, or, when the kernel is called,
            if it has another number of values than a place has axes.

    Examples:
        Eddies that move 4 km per day to the west. Ten days later the most similar
        point is 40 km west:

        >>> import jax.numpy as jnp
        >>> import kernellib as kl
        >>> import numpy as np
        >>> still = kl.RBF(lengthscale=jnp.array([30.0, 80.0, 80.0]))
        >>> kernel = drifting_covariance(still, (0.0, -4.0))
        >>> here = jnp.zeros((1, 3))
        >>> later = jnp.array(
        ...     [[10.0, 0.0, -40.0], [10.0, 0.0, 0.0], [10.0, 0.0, 40.0]]
        ... )
        >>> print(np.asarray(kernel(here, later)).round(3))
        [[0.946 0.835 0.574]]
    """
    velocity = jnp.asarray(velocity, dtype=float)
    if velocity.ndim != 1:
        raise ValueError(
            f"drifting_covariance: the velocity has the shape {velocity.shape}, not "
            "one value per axis of a place"
        )
    return kl.Warped(
        kernel, _BackAlongTheDrift(velocity, jnp.asarray(reference, dtype=float))
    )
