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
import jax
import jax.numpy as jnp
import jax.tree_util as jtu
import paramax
from jaxtyping import Array, ArrayLike, Float, PyTree


def _as_arrays(tree: Any) -> Any:
    return jtu.tree_map(jnp.asarray, tree)


class Gaussian(eqx.Module):
    """N(mu, sigma^2), with a diagonal covariance.

    The prior of one leaf: ``mean`` and ``std`` broadcast against it. The
    mean may also be a pytree, such as the background of a whole state, which
    an experiment's problem flattens; the methods below take arrays. It
    stands in for gaussx's Gaussian prior free of NumPyro
    (jejjohnson/gaussx#888) until that is released.

    Attributes:
        mean: The mean ``mu``.
        std: The standard deviation ``sigma``, positive.

    Examples:
        >>> g = Gaussian(mean=7.0, std=2.0)
        >>> float(g.unwhiten(1.5)), float(g.whiten(10.0))
        (10.0, 1.5)
    """

    mean: PyTree[Float[Array, "*shape"]] = eqx.field(converter=_as_arrays)
    std: PyTree[Float[Array, "*shape"]] = eqx.field(converter=_as_arrays)

    def unwhiten(self, white: ArrayLike) -> Float[Array, "*shape"]:
        """``z = mu + sigma w``: a value from its whitened coordinate."""
        return self.mean + self.std * jnp.asarray(white)

    def whiten(self, value: ArrayLike) -> Float[Array, "*shape"]:
        """``w = (z - mu) / sigma``: the whitened coordinate of a value."""
        return (jnp.asarray(value) - self.mean) / self.std

    def log_prob(self, value: ArrayLike) -> Float[Array, ""]:
        """``log N(z; mu, sigma^2)``, summed over the elements."""
        white = self.whiten(value)
        log_norm = jnp.log(self.std) + 0.5 * jnp.log(2.0 * jnp.pi)
        return jnp.sum(-0.5 * white**2 - log_norm * jnp.ones_like(white))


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
    def prior(self) -> Gaussian:
        """The prior on the stored value."""
        return self.wrapped_prior.tree

    def unwrap(self) -> Array:
        """The value the model computes with."""
        if self.transform is None:
            return self.stored
        return self.transform(self.stored)


def with_prior(value: ArrayLike, prior: Gaussian) -> WithPrior:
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


def priors(model: PyTree) -> dict[str, Gaussian]:
    """The prior of every leaf of a model that carries one, by path.

    Walks the pytree with ``jax.tree_util``; each :class:`WithPrior` gives one
    entry, named by the attributes and indices that lead to it (see
    :func:`path_name`). A leaf without a prior is fixed and is absent.

    Args:
        model: A model, a term or any pytree.

    Returns:
        A dict from a dotted path to the :class:`Gaussian` on that leaf's
        stored value, in the order of the pytree.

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
