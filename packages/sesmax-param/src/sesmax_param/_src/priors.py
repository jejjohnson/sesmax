"""Priors on the leaves of a model, and the walk that reads them by path.

A prior is attached to the leaf it describes (SP-4, SP-8 of the param
design, decided on 1 December 2026): :func:`with_prior` wraps a leaf in a
:class:`WithPrior`, a paramax ``AbstractUnwrappable``, which ``Model``
unwraps before its own methods run, so the model computes with the plain
value. :func:`priors` walks the model's pytree and returns the prior of each
wrapped leaf by its path. A leaf without a prior is fixed.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import equinox as eqx
import gaussx_infer
import jax
import jax.numpy as jnp
import jax.tree_util as jtu
import lineax as lx
import numpy as np
import paramax
from jaxtyping import Array, ArrayLike, Bool, Float, Int, PRNGKeyArray, PyTree


def _as_arrays(tree: Any) -> Any:
    return jtu.tree_map(jnp.asarray, tree)


class Gaussian(eqx.Module):
    """N(mu, sigma^2), with a diagonal covariance.

    The prior of one leaf: ``mean`` and ``std`` broadcast against it. The
    mean may also be a pytree, such as the background of a whole state, which
    an experiment's problem flattens; the methods below take arrays. A prior
    whose square root is an operator (a Kronecker product, a low-rank
    update) is :class:`OperatorGaussian`, of which this is the diagonal case.

    It is the whitening map of an experiment's control, and it satisfies
    vardax's ``StateParameterization`` protocol as that map: ``decode`` is
    ``z = mu + sigma w``, ``penalty`` is ``½‖w‖²`` and ``init_control`` is
    ``w = 0``. A basis or a decoder is another such map.

    Attributes:
        mean: The mean ``mu``.
        std: The standard deviation ``sigma``, positive.

    Examples:
        >>> g = Gaussian(mean=7.0, std=2.0)
        >>> float(g.decode(1.5)), float(g.whiten(10.0))
        (10.0, 1.5)
        >>> float(g.penalty(jnp.array([3.0, 4.0])))
        12.5
    """

    mean: PyTree[Float[Array, "*shape"]] = eqx.field(converter=_as_arrays)
    std: PyTree[Float[Array, "*shape"]] = eqx.field(converter=_as_arrays)

    def decode(
        self, white: ArrayLike, t: float | None = None
    ) -> Float[Array, "*shape"]:
        """``z = mu + sigma w``: a value from its whitened coordinate.

        Args:
            white: The whitened coordinate ``w``.
            t: Unused; the map does not depend on time.

        Returns:
            The value ``z``.
        """
        del t
        return self.mean + self.std * jnp.asarray(white)

    def penalty(self, white: ArrayLike) -> Float[Array, ""]:
        """``R(w) = ½‖w‖²``, the prior term in whitened coordinates."""
        return 0.5 * jnp.sum(jnp.asarray(white) ** 2)

    def init_control(self, *, key: Any = None) -> Float[Array, "*shape"]:
        """``w = 0``, the whitened coordinate of the mean, shaped like it.

        Args:
            key: Unused; the start is the mean.
        """
        del key
        return jnp.zeros(
            jnp.broadcast_shapes(jnp.shape(self.mean), jnp.shape(self.std))
        )

    def whiten(self, value: ArrayLike) -> Float[Array, "*shape"]:
        """``w = (z - mu) / sigma``: the whitened coordinate of a value."""
        return (jnp.asarray(value) - self.mean) / self.std

    def log_prob(self, value: ArrayLike) -> Float[Array, ""]:
        """``log N(z; mu, sigma^2)``, summed over the elements."""
        white = self.whiten(value)
        log_norm = jnp.log(self.std) + 0.5 * jnp.log(2.0 * jnp.pi)
        return jnp.sum(-0.5 * white**2 - log_norm * jnp.ones_like(white))


class OperatorGaussian(eqx.Module):
    """N(μ, L Lᵀ), with a scale operator L: gaussx's ``GaussianPrior`` on a leaf.

    The whitened control is ``ω = L⁻¹ (z - μ)``, of length ``N``, and
    ``decode`` is ``z = μ + L ω`` shaped like the mean, so the prior term is
    ``½‖ω‖²`` as for :class:`Gaussian`. Every map goes through the structure
    of L (``gaussx_infer.GaussianPrior``): a Kronecker product ``A ⊗ B`` works per
    factor and takes the control as the coefficient array flattened
    row-major, a low-rank update applies Woodbury, a diagonal divides. A
    diagonal ``L = diag(sigma)`` is :class:`Gaussian` ``(mu, sigma)``.

    It satisfies the same ``decode``, ``penalty`` and ``init_control``
    protocol as :class:`Gaussian`, so it is an entry of an experiment's
    unknowns or the prior of a leaf (:func:`with_prior`).

    Attributes:
        prior: gaussx's prior on the flattened value, ``loc`` of shape
            ``(N,)`` and the square scale L.
        shape: The shape of the value ``z``, that of the mean given; ``(N,)``
            without one.

    Examples:
        >>> import gaussx_infer
        >>> import gaussx_linalg
        >>> import lineax as lx
        >>> L_t = lx.MatrixLinearOperator(
        ...     jnp.array([[1.0, 0.0], [0.5, 2.0]]), lx.lower_triangular_tag
        ... )
        >>> L_s = lx.DiagonalLinearOperator(jnp.array([1.0, 2.0, 4.0]))
        >>> g = OperatorGaussian(
        ...     gaussx_linalg.Kronecker(L_t, L_s), mean=jnp.ones((2, 3))
        ... )
        >>> g.size, g.decode(jnp.zeros(6)).shape
        (6, (2, 3))
        >>> g.decode(jnp.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])).tolist()
        [[2.0, 1.0, 1.0], [1.5, 1.0, 1.0]]
        >>> g.whiten(g.decode(jnp.arange(6.0))).tolist()
        [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    """

    prior: gaussx_infer.GaussianPrior
    shape: tuple[int, ...] = eqx.field(static=True)

    def __init__(
        self, scale: lx.AbstractLinearOperator, mean: ArrayLike | None = None
    ) -> None:
        """Build the prior from its scale and its mean.

        Args:
            scale: The square, non-singular scale L, with ``L Lᵀ = Σ``.
            mean: The mean ``μ``, of any shape with ``N`` elements, or
                ``None`` for zeros of shape ``(N,)``.

        Raises:
            ValueError: If the scale is not square or the mean does not have
                ``N`` elements.
        """
        if mean is None:
            self.prior = gaussx_infer.GaussianPrior(scale=scale)
            self.shape = (scale.in_size(),)
            return
        mean = jnp.asarray(mean)
        if mean.size != scale.in_size():
            raise ValueError(
                f"OperatorGaussian: the mean has {mean.size} elements and the "
                f"scale is {scale.out_size()} x {scale.in_size()}: give a mean "
                "with one element per column of the scale."
            )
        self.prior = gaussx_infer.GaussianPrior(mean.reshape(-1), scale)
        self.shape = tuple(mean.shape)

    @property
    def size(self) -> int:
        """``N``, the number of controls and of values."""
        return int(self.prior.loc.shape[0])

    @property
    def mean(self) -> Float[Array, "*shape"]:
        """The mean ``μ``, shaped like the value."""
        return self.prior.loc.reshape(self.shape)

    @property
    def scale(self) -> lx.AbstractLinearOperator:
        """The scale operator L."""
        return self.prior.scale

    def decode(
        self, white: ArrayLike, t: float | None = None
    ) -> Float[Array, "*shape"]:
        """``z = μ + L ω``: a value from its whitened coordinate.

        Args:
            white: The whitened coordinate ``ω``, ``N`` values in any shape.
            t: Unused; the map does not depend on time.

        Returns:
            The value ``z``, shaped like the mean.
        """
        del t
        white = jnp.reshape(jnp.asarray(white), (self.size,))
        return self.prior.unwhiten(white).reshape(self.shape)

    def whiten(self, value: ArrayLike) -> Float[Array, " N"]:
        """``ω = L⁻¹ (z - μ)``: the whitened coordinate of a value, flat."""
        return self.prior.whiten(jnp.reshape(jnp.asarray(value), (self.size,)))

    def penalty(self, white: ArrayLike) -> Float[Array, ""]:
        """``R(ω) = ½‖ω‖²``, the prior term in whitened coordinates."""
        return 0.5 * jnp.sum(jnp.asarray(white) ** 2)

    def init_control(self, *, key: Any = None) -> Float[Array, " N"]:
        """``ω = 0``, the whitened coordinate of the mean.

        Args:
            key: Unused; the start is the mean.
        """
        del key
        return jnp.zeros(self.size, self.prior.loc.dtype)

    def log_prob(self, value: ArrayLike) -> Float[Array, ""]:
        """``log N(z; μ, L Lᵀ) = -½‖ω‖² - log|det L| - (N/2) log 2π``."""
        return self.prior.log_prob(jnp.reshape(jnp.asarray(value), (self.size,)))

    def sample(self, key: PRNGKeyArray) -> Float[Array, "*shape"]:
        """A draw ``z = μ + L ω`` with ``ω ~ N(0, I)``, shaped like the mean."""
        return self.prior.sample(key).reshape(self.shape)


class MaskedGaussian(eqx.Module):
    """N(mu, sigma^2) on the active cells of a field, which is zero elsewhere.

    The control holds one value per active cell, ``omega`` of shape
    ``(D_active,)``, and ``decode`` scatters ``mu + sigma omega`` onto the
    grid, so a gradient on an inactive cell is never computed. ``mean`` and
    ``std`` of ``prior`` broadcast against the whole field and are read at
    the active cells. It is an entry of an experiment's unknowns
    (``{"forcing.flux": MaskedGaussian(mask=source_cells, prior=prior)}``)
    or the prior of a leaf (``with_prior(field, MaskedGaussian(...))``).

    Attributes:
        mask: Where the field is unknown, a boolean array of its shape.
        prior: The prior on the active cells.
        indices: The flat indices of the active cells, shape
            ``(D_active,)``, found once from ``mask``.

    Examples:
        >>> import jax.numpy as jnp
        >>> active = jnp.array([[True, False], [False, True]])
        >>> masked = MaskedGaussian(active, Gaussian(1.0, 0.5))
        >>> masked.size
        2
        >>> masked.decode(jnp.array([2.0, -2.0])).tolist()
        [[2.0, 0.0], [0.0, 0.0]]
        >>> masked.whiten(jnp.array([[2.0, 9.0], [9.0, 0.0]])).tolist()
        [2.0, -2.0]
    """

    mask: Bool[Array, "*shape"]
    prior: Gaussian
    indices: Int[Array, " active"]

    def __init__(self, mask: ArrayLike, prior: Gaussian) -> None:
        self.mask = jnp.asarray(mask, dtype=bool)
        self.prior = prior
        self.indices = jnp.asarray(np.flatnonzero(np.asarray(mask, dtype=bool)))

    @property
    def size(self) -> int:
        """``D_active``, the number of active cells and of controls."""
        return int(self.indices.shape[0])

    def _active(self, tree: Any) -> Float[Array, " active"]:
        return jnp.broadcast_to(jnp.asarray(tree), self.mask.shape).reshape(-1)[
            self.indices
        ]

    @property
    def mean(self) -> Float[Array, " active"]:
        """``mu`` at the active cells."""
        return self._active(self.prior.mean)

    @property
    def std(self) -> Float[Array, " active"]:
        """``sigma`` at the active cells."""
        return self._active(self.prior.std)

    def decode(
        self, white: ArrayLike, t: float | None = None
    ) -> Float[Array, "*shape"]:
        """The field: ``mu + sigma w`` at the active cells, zero elsewhere.

        Args:
            white: The whitened coordinates ``w``, shape ``(D_active,)``.
            t: Unused; the map does not depend on time.

        Returns:
            The field, shaped like ``mask``.
        """
        del t
        active = self.mean + self.std * jnp.asarray(white)
        flat = jnp.zeros(self.mask.size, active.dtype).at[self.indices].set(active)
        return flat.reshape(self.mask.shape)

    def whiten(self, value: ArrayLike) -> Float[Array, " active"]:
        """``w = (z - mu) / sigma`` at the active cells; the rest is ignored."""
        return (self._active(value) - self.mean) / self.std

    def penalty(self, white: ArrayLike) -> Float[Array, ""]:
        """``R(w) = ½‖w‖²`` over the active cells."""
        return 0.5 * jnp.sum(jnp.asarray(white) ** 2)

    def init_control(self, *, key: Any = None) -> Float[Array, " active"]:
        """``w = 0`` at the active cells.

        Args:
            key: Unused; the start is the mean.
        """
        del key
        return jnp.zeros(self.size)

    def log_prob(self, value: ArrayLike) -> Float[Array, ""]:
        """``log N(z; mu, sigma^2)``, summed over the active cells."""
        white = self.whiten(value)
        log_norm = jnp.log(self.std) + 0.5 * jnp.log(2.0 * jnp.pi)
        return jnp.sum(-0.5 * white**2 - log_norm)


class WithPrior(paramax.AbstractUnwrappable[Array]):
    """A leaf and the prior on its stored value.

    ``paramax.unwrap``, which every ``Model`` applies before its methods
    run, replaces it by ``transform(stored)``, or by ``stored`` when there is
    no transform. The prior is on ``stored``, so a positive leaf is stored as
    its logarithm with a Gaussian prior there (:func:`lognormal`). The prior
    sits under a ``paramax.NonTrainable``, so ``trainable_mask`` leaves it out
    of an optimiser's update and only ``stored`` is trained.

    Attributes:
        stored: The stored value, the leaf an estimation changes.
        wrapped_prior: The prior on ``stored``, under ``NonTrainable``.
        transform: A map from the stored value to the value the model uses,
            or ``None`` for the identity.
    """

    stored: Float[Array, "*shape"]
    wrapped_prior: paramax.NonTrainable
    transform: Callable[[Array], Array] | None = eqx.field(static=True, default=None)

    @property
    def prior(self) -> Gaussian | MaskedGaussian | OperatorGaussian:
        """The prior on the stored value."""
        return self.wrapped_prior.tree

    def unwrap(self) -> Array:
        """The value the model computes with."""
        if self.transform is None:
            return self.stored
        return self.transform(self.stored)


def with_prior(
    value: ArrayLike, prior: Gaussian | MaskedGaussian | OperatorGaussian
) -> WithPrior:
    """A leaf with a prior; a leaf without one is fixed.

    Args:
        value: The leaf's value, which is its stored value.
        prior: The prior on it.

    Returns:
        A :class:`WithPrior`, which a ``Model`` unwraps to ``value``.

    Examples:
        >>> import paramax
        >>> leaf = with_prior(0.17, Gaussian(0.17, 0.05))
        >>> round(float(paramax.unwrap(leaf)), 6), round(float(leaf.prior.std), 6)
        (0.17, 0.05)
    """
    return WithPrior(
        stored=jnp.asarray(value), wrapped_prior=paramax.NonTrainable(prior)
    )


def lognormal(median: float, std: float) -> WithPrior:
    """A positive leaf with ``log z ~ N(log median, sigma^2)``.

    The leaf is stored as its logarithm, the prior is on that, and the model
    computes with ``exp`` of it, so it stays positive and is known to a
    factor of about ``exp(sigma)``.

    Args:
        median: The median of ``z``, positive.
        std: The standard deviation ``sigma`` of ``log z``.

    Returns:
        A :class:`WithPrior` that a ``Model`` unwraps to ``median``.

    Raises:
        ValueError: If ``median`` is not positive.

    Examples:
        >>> import paramax
        >>> rate = lognormal(1e-6, 0.5)
        >>> round(float(paramax.unwrap(rate)), 12), float(rate.prior.std)
        (1e-06, 0.5)
    """
    if not median > 0.0:
        raise ValueError(f"lognormal: the median must be positive, got {median!r}.")
    log_median = jnp.log(jnp.asarray(median))
    return WithPrior(
        stored=log_median,
        wrapped_prior=paramax.NonTrainable(Gaussian(log_median, std)),
        transform=jnp.exp,
    )


def _key_name(key: Any) -> str:
    if isinstance(key, jtu.GetAttrKey):
        return key.name
    if isinstance(key, jtu.SequenceKey):
        return str(key.idx)
    if isinstance(key, jtu.DictKey):
        return str(key.key)
    if isinstance(key, jtu.FlattenedIndexKey):
        return str(key.key)
    return str(key)


def path_name(path: tuple[Any, ...]) -> str:
    """The dotted name of a ``jax.tree_util`` key path, as ``priors`` writes it.

    Args:
        path: A key path from ``jax.tree_util.tree_flatten_with_path``.

    Returns:
        Its keys joined with ``.``, such as ``"terms.terms.2.coefficient"``.
    """
    return ".".join(_key_name(key) for key in path)


def priors(
    model: PyTree,
) -> dict[str, Gaussian | MaskedGaussian | OperatorGaussian]:
    """The prior of every leaf of a model that carries one, by path.

    Walks the pytree with ``jax.tree_util``; each :class:`WithPrior` gives one
    entry, named by the attributes and indices that lead to it (see
    :func:`path_name`). A leaf without a prior is fixed and is absent.

    Args:
        model: A model, a term or any pytree.

    Returns:
        A dict from a dotted path to the prior (a :class:`Gaussian`, a
        :class:`MaskedGaussian` or an :class:`OperatorGaussian`) on that
        leaf's stored value, in the order of the pytree.

    Examples:
        >>> import equinox as eqx
        >>> class Drag(eqx.Module):
        ...     coefficient: object
        ...     depth: float
        >>> drag = Drag(coefficient=lognormal(1e-6, 0.5), depth=100.0)
        >>> list(priors(drag))
        ['coefficient']
    """
    found, _ = jax.tree_util.tree_flatten_with_path(
        model, is_leaf=lambda node: isinstance(node, WithPrior)
    )
    return {
        path_name(path): node.prior
        for path, node in found
        if isinstance(node, WithPrior)
    }
