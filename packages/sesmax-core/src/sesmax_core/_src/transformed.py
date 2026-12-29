"""Integrate a model seen through an encoder and a decoder.

:class:`TransformedModel` wraps any :class:`~sesmax_core._src.model.Model`
with a pair of callables, an encoder ``z = g_enc(x)`` and a decoder
``x = g_dec(z)``, and integrates the model in the coordinates ``z``. By the
chain rule the wrapped model is again a model:

    dz/dt = J_enc(x) f(x, t),    x = g_dec(z),

where ``J_enc`` is the Jacobian of the encoder, applied to the tendency by one
forward-mode product. Three kinds of pair fit the slot, and they differ in what
is lost:

* **An affine map** (a :class:`~sesmax_core._src.state_affine.StateAffine`'s
  ``forward`` and ``inverse``) is exact. :class:`ScaledModel` is that case
  written out, with no Jacobian product and with a time scale as well.
* **A basis**, ``z = Φᵀ (x - μ)`` and ``x = μ + Φ z`` with orthonormal columns,
  is a Galerkin truncation. It is exact only with every mode kept; with fewer
  it drops what the kept modes exchange with the others, and
  :meth:`TransformedModel.truncation_residual` measures that exchange.
* **A learned encoder and decoder** is exact nowhere, and its Jacobian comes
  from automatic differentiation like any other.

Fitting a basis or training a pair is not done here: the core holds the slot
that vardax's bases, filterax's codecs and a network of geonnax fill.
"""

from __future__ import annotations

from collections.abc import Callable

import diffrax as dfx
import equinox as eqx
import jax
import paramax
from jaxtyping import PyTree
from systemax.core import RightHandSide

from sesmax_core._src.model import Model


class TransformedModel(Model):
    """Integrate ``inner`` in the coordinates of an encoder and a decoder.

    The state of the wrapped model is the encoded state ``z``, and its
    tendency is ``J_enc(x) f(x, t)`` at ``x = decode(z)``. Times are those of
    the inner model. With an invertible pair (``decode`` the inverse of
    ``encode``) a run decoded equals the inner model's own run; with a pair
    that loses information it is a different model, a truncation, whose cost
    :meth:`truncation_residual` reports.

    Attributes:
        inner: The model being wrapped, run in its own coordinates.
        encode: The map ``z = g_enc(x)`` from an inner state to the wrapped
            state. It must be differentiable in forward mode, since its
            Jacobian is applied to every tendency. An ``eqx.Module`` or a
            bound method of one (``StateAffine.forward``, a codec's
            ``.encode``) keeps its arrays as leaves, so ``jax.grad`` reaches
            them.
        decode: The map ``x = g_dec(z)`` from a wrapped state back to an inner
            state.

    Examples:
        A random invertible linear map on Lorenz-96: the encoded run, decoded,
        equals the plain run.

        >>> import equinox as eqx
        >>> import jax
        >>> import jax.numpy as jnp
        >>> from sesmax_core import TransformedModel
        >>> from sesmax_testing import L96State, Lorenz96
        >>> class Linear(eqx.Module):
        ...     A: jax.Array
        ...
        ...     def __call__(self, state):
        ...         return L96State(x=self.A @ state.x)
        >>> A = jnp.eye(8) + 0.1 * jax.random.normal(jax.random.key(0), (8, 8))
        >>> inner = Lorenz96.create(F=8.0)
        >>> model = TransformedModel(
        ...     inner=inner, encode=Linear(A), decode=Linear(jnp.linalg.inv(A))
        ... )
        >>> x0 = L96State(x=jnp.linspace(-1.0, 1.0, 8))
        >>> z1 = model.step(model.encode(x0), 0.05)
        >>> x1 = inner.step(x0, 0.05)
        >>> bool(jnp.allclose(model.decode(z1).x, x1.x, atol=1e-4))
        True
    """

    inner: Model
    encode: Callable[[PyTree], PyTree]
    decode: Callable[[PyTree], PyTree]

    # ------------------------------------------------------------------
    # Model contract
    # ------------------------------------------------------------------

    def vector_field(
        self, t: float, state: PyTree, args: PyTree | None = None
    ) -> PyTree:
        """Tendency in the encoded coordinates, ``J_enc(x) f(x, t)``.

        The inner tendency is taken at the decoded state ``x = decode(z)``,
        with the inner model's boundary conditions applied to it as
        :meth:`build_terms` does, and pushed through the encoder's Jacobian at
        that state by one forward-mode product, so no Jacobian is formed.

        Args:
            t: Time, in the inner model's units.
            state: The encoded state ``z``.
            args: Passed to the inner model's ``vector_field``.

        Returns:
            The tendency ``dz/dt``, with the structure of ``z``.
        """
        return _push_forward(RightHandSide(self.inner), self.encode, self.decode)(
            t, state, args
        )

    def build_terms(self) -> dfx.AbstractTerm:
        """Map the inner model's terms into the encoded coordinates.

        The chain rule is linear in the tendency, so each ``ODETerm`` of the
        inner term tree is mapped on its own, and an IMEX model's split
        between explicit and implicit terms survives the change of
        coordinates. The inner terms apply the inner boundary conditions to
        the decoded state, as they do for the inner model.

        Constrained parameters anywhere in the wrapper, in the inner model or
        in the encoder and decoder, are unwrapped before the terms are built.

        Returns:
            A term of the same shape as the inner model's.
        """
        model = paramax.unwrap(self)
        return _push_forward_term(
            model.inner.build_terms(),
            encode=model.encode,
            decode=model.decode,
        )

    def apply_boundary_conditions(self, state: PyTree) -> PyTree:
        """Apply the inner model's boundary conditions, conjugated.

        The boundaries are those of the inner model, applied to the decoded
        state ``x = decode(z)``, and only what they change is carried back:

            z + encode(bc(x)) - encode(x).

        The pair need not satisfy ``encode(decode(z)) = z``, and a learned one
        does not; were the result ``encode(bc(x))``, every call would apply
        that round trip to ``z`` and a run with no dynamics would drift. With
        boundary conditions that change nothing the state is returned as it
        is. With an invertible pair, or a basis with orthonormal columns, the
        result is ``encode(bc(decode(z)))``.

        Args:
            state: The encoded state ``z``.

        Returns:
            The encoded state with the inner boundary conditions applied.
        """
        inner_state = self.decode(state)
        filled = self.encode(self.inner.apply_boundary_conditions(inner_state))
        return jax.tree_util.tree_map(
            lambda z, a, b: z + (a - b), state, filled, self.encode(inner_state)
        )

    def diagnose(self, state: PyTree) -> PyTree:
        """Diagnostics of the inner model on the decoded state.

        Args:
            state: The encoded state ``z``.

        Returns:
            The inner model's diagnostics of ``decode(z)``, in its units.
        """
        return self.inner.diagnose(self.decode(state))

    # ------------------------------------------------------------------
    # The cost of a truncation
    # ------------------------------------------------------------------

    def truncation_residual(
        self, t: float, inner_state: PyTree, args: PyTree | None = None
    ) -> PyTree:
        """What the encoded model misses of the full model at one state.

        The rate of change of the encoded full state, ``J_enc(x) f(x, t)``,
        minus the wrapped model's tendency at the encoded state,

            s(x) = J_enc(x) f(x, t) - J_enc(x̂) f(x̂, t),    x̂ = decode(encode(x)).

        Both tendencies are taken with the inner model's boundary conditions
        applied, so a decoder that leaves the ghost cells empty is not a
        truncation.

        For a basis ``x = μ + Φ z`` with orthonormal columns this is
        ``Φᵀ f(x) - Φᵀ f(μ + ΦΦᵀ(x - μ))``, the exchange between the kept modes
        and the dropped ones that a closure would have to supply. It is zero
        for an invertible pair. Its size over that of ``J_enc(x) f(x, t)``, on
        states of the full model, is the cost of the truncation.

        Args:
            t: Time, in the inner model's units.
            inner_state: A state ``x`` of the inner model, for example one
                saved from its own run.
            args: Passed to the inner model's ``vector_field``.

        Returns:
            The residual ``s(x)``, with the structure of the encoded state.

        Examples:
            Keeping two of four coordinates of a decay leaves no residual,
            because the decay does not couple them; the affine case gives
            zero too.

            >>> import jax.numpy as jnp
            >>> from sesmax_core import TransformedModel
            >>> from sesmax_testing import L96State, Lorenz96
            >>> decay = Lorenz96.create(F=0.0, advection=False)
            >>> model = TransformedModel(
            ...     inner=decay,
            ...     encode=lambda s: s.x[:2],
            ...     decode=lambda z: L96State(x=jnp.zeros(4).at[:2].set(z)),
            ... )
            >>> x = L96State(x=jnp.array([1.0, 2.0, 3.0, 4.0]))
            >>> model.truncation_residual(0.0, x).tolist()
            [0.0, 0.0]
        """
        model = paramax.unwrap(self)
        _, encoded_tendency = jax.jvp(
            model.encode,
            (inner_state,),
            (RightHandSide(model.inner)(t, inner_state, args),),
        )
        reduced_tendency = model.vector_field(t, model.encode(inner_state), args)
        return jax.tree_util.tree_map(
            lambda a, b: a - b, encoded_tendency, reduced_tendency
        )


class _PushedForwardVectorField(eqx.Module):
    """A vector field seen through an encoder and a decoder, as a pytree.

    A closure would be a new function in every call, and miss diffrax's
    compile cache.

    Args:
        inner: The vector field in the inner model's coordinates.
        encode: The map from an inner state to an encoded one.
        decode: The map from an encoded state to an inner one.
    """

    inner: Callable[..., PyTree]
    encode: Callable[[PyTree], PyTree]
    decode: Callable[[PyTree], PyTree]

    def __call__(self, t: float, y: PyTree, args: PyTree | None = None) -> PyTree:
        inner_state = self.decode(y)
        tendency = self.inner(t, inner_state, args)
        return jax.jvp(self.encode, (inner_state,), (tendency,))[1]


def _push_forward(
    inner: Callable[..., PyTree],
    encode: Callable[[PyTree], PyTree],
    decode: Callable[[PyTree], PyTree],
) -> _PushedForwardVectorField:
    """The vector field ``z ↦ J_enc(x) inner(t, x)`` at ``x = decode(z)``."""
    return _PushedForwardVectorField(inner, encode, decode)


def _push_forward_term(
    term: dfx.AbstractTerm,
    *,
    encode: Callable[[PyTree], PyTree],
    decode: Callable[[PyTree], PyTree],
) -> dfx.AbstractTerm:
    """Map a diffrax term into encoded coordinates, structure intact.

    Recurses through ``MultiTerm`` so an IMEX split survives.

    Args:
        term: The inner model's diffrax term.
        encode: The map from an inner state to an encoded one.
        decode: The map from an encoded state to an inner one.

    Returns:
        A term of the same shape, evaluating in encoded coordinates.

    Raises:
        TypeError: If the tree holds a term that is neither a ``MultiTerm``
            nor an ``ODETerm``. A stochastic term needs Itô's correction,
            which is not a chain rule on the drift alone.
    """
    if isinstance(term, dfx.MultiTerm):
        return dfx.MultiTerm(
            *(
                _push_forward_term(sub, encode=encode, decode=decode)
                for sub in term.terms
            )
        )
    if isinstance(term, dfx.ODETerm):
        return dfx.ODETerm(_push_forward(term.vector_field, encode, decode))
    raise TypeError(
        f"TransformedModel: cannot map a {type(term).__name__}. Only ODETerm and "
        "MultiTerm are supported; a nonlinear change of variables of a "
        "stochastic term needs Itô's correction, which is not a chain rule on "
        "the drift alone."
    )
