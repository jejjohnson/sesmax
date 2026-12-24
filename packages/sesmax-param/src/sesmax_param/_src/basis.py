"""Reduced-order, differentiable basis forcing.

A :class:`BasisForcing` pairs a small, differentiable coefficient vector (the
control you solve for in DA) with a fixed spatial dictionary, a temporal gate,
and a per-mode prior. The forcing field at any time is one elementwise gating
followed by one contraction::

    eps(., t) = Phi @ (w * b(t))

where ``Phi`` is the spatial dictionary (columns are basis functions sampled on
the grid), ``w`` the coefficients, and ``b(t)`` the per-atom temporal weights.

This module takes the hats in time from functax and is otherwise
**dependency-free**: the spatial dictionary is a plain precomputed array (in
production it comes from evaluating a functax basis on a
:class:`~sesmax_core.domain.Domain`, but that is the caller's concern), and the
other temporal bases (:class:`ConstantInTime`, :class:`FourierInTime`) are
implemented directly in ``jax.numpy``. See
``content/notes/forcing_basis.md`` for the full design.

The seam that lets any :class:`~sesmax_core.forcing.ForcingProtocol` enter
a model right-hand side is the core's :class:`~sesmax_core.forcing.ForcingTerm`:
it lifts a forcing *field* ``(t, grid) -> field`` onto a state component as a
*tendency* ``(t, state, args) -> tendency``, the contract the term algebra
(:mod:`sesmax_core.terms`) evaluates. The existing QG forcing
``dq = dq + tau0 * wind_forcing`` is the special case of a one-column
``BasisForcing`` lifted by ``ForcingTerm(..., place=add_to("q"))``.
"""

from __future__ import annotations

import abc
from collections.abc import Callable

import equinox as eqx
import jax
import jax.core
import jax.numpy as jnp
import jax.tree_util as jtu
import numpy as np
import paramax
from functax.basis.features import hat_features
from jaxtyping import Array, ArrayLike, Float

from sesmax_core.forcing import ForcingProtocol
from sesmax_param._src.priors import WithPrior


class SpatialBasis(eqx.Module):
    """A precomputed spatial dictionary plus the per-mode prior std.

    ``Phi`` holds the basis functions sampled on the (flattened) grid, one per
    column. In production it is produced by evaluating a functax basis on a
    ``Domain``; here it is any precomputed array, so the basis math stays out of
    sesmax-core. ``std`` is the prior standard deviation per mode (``Lambda^{1/2}``),
    supplied by the prior layer (a kernel spectral density of eigenvalues for a
    spectral basis, or a prescribed / wavenumber law for a frame).

    Attributes:
        Phi: Dictionary of shape ``(Ngrid, m)`` on the flattened grid.
        std: Per-mode prior std of shape ``(m,)``.
    """

    Phi: Float[Array, " Ngrid m"]
    std: Float[Array, " m"]

    @classmethod
    def from_array(
        cls,
        Phi: Float[Array, " Ngrid m"],
        std: Float[Array, " m"] | None = None,
    ) -> SpatialBasis:
        """Build from a precomputed dictionary, defaulting ``std`` to ones.

        Args:
            Phi: Dictionary of shape ``(Ngrid, m)``.
            std: Optional per-mode prior std; defaults to ``ones(m)``.

        Returns:
            A :class:`SpatialBasis`.
        """
        Phi = jnp.asarray(Phi)
        std = jnp.ones(Phi.shape[1]) if std is None else jnp.asarray(std)
        return cls(Phi=Phi, std=std)

    def synthesize(self, coeffs: Float[Array, " m"]) -> Float[Array, " Ngrid"]:
        """Expand coefficients into a flat field, ``Phi @ coeffs``."""
        return self.Phi @ coeffs

    def analyze(self, field: Float[Array, " Ngrid"]) -> Float[Array, " m"]:
        """Frame analysis ``Phi^T @ field`` (adjoint of synthesis).

        Exact inverse of :meth:`synthesize` only for an orthonormal basis.
        """
        return self.Phi.T @ field

    def prior_std(self) -> Float[Array, " m"]:
        """Return the per-mode prior std ``Lambda^{1/2}``."""
        return self.std


class TemporalBasis(eqx.Module):
    """Maps a scalar time to per-atom temporal weights ``b(t)``.

    Subclasses implement :meth:`weights`. In production these wrap functax
    temporal features; the two below are implemented directly so the slice has
    no external dependency.
    """

    @abc.abstractmethod
    def weights(self, t: float) -> Float[Array, " m"] | Float[Array, "K M"]:
        """Return per-atom temporal weights at time ``t``.

        A gate that differs from atom to atom in a separable frame returns ``(K, M)``.
        """
        ...


class ConstantInTime(TemporalBasis):
    """Time-independent gate: ``b(t) = ones(m)`` (the ``Phi_t = I`` case).

    Attributes:
        m: Number of atoms.
    """

    m: int = eqx.field(static=True)

    def weights(self, t: float) -> Float[Array, " m"]:
        return jnp.ones((self.m,))


class FourierInTime(TemporalBasis):
    """Cosine temporal gate ``b_a(t) = cos(omega_a t + phase_a)``.

    A one-mode instance reproduces the temporal part of
    :class:`~sesmax_param.forcing.SeasonalWindForcing`. The frequencies and
    phases are fixed (not part of the control); they are stored as array leaves
    but excluded from gradients by :func:`control_filter`.

    Attributes:
        freqs: Angular frequencies ``omega`` of shape ``(m,)``.
        phases: Phase offsets of shape ``(m,)``.
    """

    freqs: Float[Array, " m"]
    phases: Float[Array, " m"]

    def weights(self, t: float) -> Float[Array, " m"]:
        return jnp.cos(self.freqs * t + self.phases)


class HatInTime(TemporalBasis):
    """Piecewise-linear gate on knots, so the coefficients are values at the knots.

    ``b_k(t)`` is the hat on knot ``t_k``: 1 at ``t_k``, 0 at its neighbours and
    linear in between, so ``sum_k w_k b_k(t)`` is the linear interpolant of the
    ``w_k``. Outside the knots the end values are held, as ``jnp.interp`` does.
    The knots are fixed geometry (not part of the control); they are stored as
    array leaves but excluded from gradients by :func:`control_filter`.

    Attributes:
        knots: Strictly increasing times ``t_k`` of shape ``(m,)``, which need
            not be evenly spaced.

    Raises:
        ValueError: If ``knots`` is not one-dimensional and strictly increasing.

    Examples:
        Halfway between two knots, each carries half of the weight:

        >>> import jax.numpy as jnp
        >>> hats = HatInTime(knots=jnp.array([0.0, 1.0, 3.0]))
        >>> hats.weights(0.5).tolist()
        [0.5, 0.5, 0.0]

        Past the last knot, its value is held:

        >>> hats.weights(10.0).tolist()
        [0.0, 0.0, 1.0]

        In a forcing, the coefficients are the values at the knots:

        >>> spatial = SpatialBasis.from_array(jnp.ones((2, 3)), std=jnp.ones(3))
        >>> forcing = BasisForcing(
        ...     coeffs=jnp.array([1.0, 2.0, 4.0]),
        ...     spatial=spatial,
        ...     temporal=hats,
        ...     grid_shape=(2,),
        ... )
        >>> forcing(2.0).tolist()
        [3.0, 3.0]
    """

    knots: Float[Array, " m"] = eqx.field(converter=jnp.asarray)

    def __check_init__(self) -> None:
        # Knots built inside a trace have no values to check.
        if isinstance(self.knots, jax.core.Tracer):
            return
        # NumPy, because jnp would give tracers for constants inside a trace.
        knots = np.asarray(self.knots)
        if knots.ndim != 1 or bool(np.any(np.diff(knots) <= 0.0)):
            raise ValueError(
                "HatInTime: knots must be one-dimensional and strictly increasing; "
                f"got {knots!r}."
            )

    def weights(self, t: float) -> Float[Array, " m"]:
        # b_k(t) for every knot, on a sample of one time
        return hat_features(jnp.asarray(t)[None], self.knots)[0]


class PiecewiseConstantInTime(TemporalBasis):
    """Gate that holds one row of values over each step of a uniform time grid.

        b_c(t) = V_kc,   k = ⌊(t - t₀) / Δt⌋,   t₀ + k Δt ≤ t < t₀ + (k + 1) Δt

    Before the first step the first row is held, and after the last step the
    last row. The values are fixed (not part of the control); they are stored as
    an array leaf but excluded from gradients by :func:`control_filter`.

    Attributes:
        values: Values V of shape ``(T, m)``, one row per step.
        t0: Start t₀ of the first step, a Python number.
        dt: Length Δt > 0 of a step, a Python number.

    Examples:
        Two steps of length 0.5 from t = 1, with two atoms:

        >>> import jax.numpy as jnp
        >>> steps = PiecewiseConstantInTime(
        ...     values=jnp.array([[1.0, 2.0], [3.0, 4.0]]), t0=1.0, dt=0.5
        ... )
        >>> steps.weights(1.2).tolist(), steps.weights(1.7).tolist()
        ([1.0, 2.0], [3.0, 4.0])

        Past the last step, its row is held:

        >>> steps.weights(5.0).tolist()
        [3.0, 4.0]
    """

    values: Float[Array, "T m"] = eqx.field(converter=jnp.asarray)
    t0: float = eqx.field(static=True)
    dt: float = eqx.field(static=True)

    def __check_init__(self) -> None:
        if not self.dt > 0.0:
            raise ValueError(
                f"PiecewiseConstantInTime: dt must be strictly positive; got {self.dt}."
            )
        if self.values.ndim != 2:
            raise ValueError(
                "PiecewiseConstantInTime: values must have shape (steps, atoms); "
                f"got shape {self.values.shape}."
            )

    def weights(self, t: float) -> Float[Array, " m"]:
        # k = ⌊(t - t₀) / Δt⌋, held inside 0, …, T - 1
        step = jnp.floor((t - self.t0) / self.dt).astype(jnp.int32)
        step = jnp.clip(step, 0, self.values.shape[0] - 1)
        return self.values[step]


class BasisForcing(ForcingProtocol):
    """Reduced-order forcing: a fixed space-time frame driven by a coefficient vector.

    The only learnable leaf is :attr:`coeffs` (the DA control); the dictionary,
    the temporal gate, and the prior are fixed. ``__call__`` returns a field
    shaped to the model grid; :class:`ForcingTerm` lifts it onto a state
    component as a tendency.

    The coefficients pair with the atoms one to one, ``u(t) = Φ (w ⊙ b(t))``,
    or, given as a ``(K, M)`` array, form a separable frame of ``K`` temporal
    and ``M`` spatial modes, ``u(t) = Φ cᵀ b(t)`` (vardax's ``χ W Φᵀ``), for
    any temporal gate. A gate with weights ``(K, M)`` gives each spatial mode its own
    windows, ``u(t) = Φ ∑_k b_k(t) ⊙ c_k``. Their prior is the per-mode ``std`` of the
    spatial basis, which :meth:`whiten` and :meth:`regularization` read, or a prior on
    the leaf itself (sesmax#268): ``coeffs=with_prior(c, OperatorGaussian(L,
    mean=...))`` with the mean shaped like ``c``. A Kronecker scale
    ``L_t ⊗ L_s`` on a ``(K, M)`` array is then the separable prior
    ``Σ_t ⊗ Σ_s`` on the coefficients flattened row-major, whose spatial
    factor may be a dense covariance on the grid (``Φ = I``) rather than one
    value per mode. :func:`~sesmax_param.priors.priors` finds it as
    ``"coeffs"``, an experiment's ``Problem`` estimates it in the shape of the
    mean, and a ``Model`` unwraps it before the forcing is called.

    ``SeasonalWindForcing`` is the special case of a one-column dictionary
    (``Phi = tau0_pattern[:, None]``) with a one-mode :class:`FourierInTime`.

    Attributes:
        coeffs: Learnable control of shape ``(m,)``, or ``(K, M)`` for a
            separable frame (visible to ``jax.grad``).
        spatial: Fixed spatial dictionary and prior std.
        temporal: Fixed temporal gate, ``m`` weights, or ``K`` or ``(K, M)`` for a
            separable frame.
        grid_shape: Field shape ``domain.Nx`` used to reshape the flat synthesis.

    Raises:
        ValueError: If a separable frame's ``M`` is not the number of spatial
            atoms, or, when called, the gate has weights ``(K, M)`` of another
            shape than the coefficients.

    Examples:
        Two hats in time and three cells in space, with a Kronecker prior:

        >>> import gaussx_linalg
        >>> import jax.numpy as jnp
        >>> import lineax as lx
        >>> import paramax
        >>> from sesmax_param.priors import OperatorGaussian, priors, with_prior
        >>> scale = gaussx_linalg.Kronecker(
        ...     lx.DiagonalLinearOperator(jnp.array([1.0, 2.0])),
        ...     lx.DiagonalLinearOperator(jnp.array([1.0, 0.5, 0.5])),
        ... )
        >>> prior = OperatorGaussian(scale, mean=jnp.zeros((2, 3)))
        >>> forcing = BasisForcing(
        ...     coeffs=with_prior(prior.decode(jnp.ones(6)), prior),
        ...     spatial=SpatialBasis.from_array(jnp.eye(3)),
        ...     temporal=HatInTime(knots=jnp.array([0.0, 1.0])),
        ...     grid_shape=(3,),
        ... )
        >>> list(priors(forcing))
        ['coeffs']
        >>> forcing.coeffs.stored.tolist()
        [[1.0, 0.5, 0.5], [2.0, 1.0, 1.0]]
        >>> paramax.unwrap(forcing)(0.5).tolist()
        [1.5, 0.75, 0.75]
    """

    coeffs: Float[Array, " m"] | Float[Array, "K M"]
    spatial: SpatialBasis
    temporal: TemporalBasis
    grid_shape: tuple[int, ...] = eqx.field(static=True)

    def __check_init__(self) -> None:
        # a leaf with a prior is checked by its stored value
        coeffs = (
            self.coeffs.stored if isinstance(self.coeffs, WithPrior) else self.coeffs
        )
        if jnp.ndim(coeffs) == 2 and jnp.shape(coeffs)[1] != self.spatial.Phi.shape[1]:
            raise ValueError(
                f"BasisForcing: coeffs of shape {jnp.shape(coeffs)} are "
                f"(K, M), and the spatial basis has {self.spatial.Phi.shape[1]} "
                "atoms: give M equal to the number of spatial atoms."
            )

    def __call__(self, t: float, grid: eqx.Module | None = None) -> Array:
        """Evaluate the forcing field at time ``t`` (shaped to ``grid_shape``)."""
        flat = self.spatial.synthesize(self._active(t))  # (Ngrid,)
        return flat.reshape(self.grid_shape)  # (Ny, Nx)

    def _active(self, t: float) -> Float[Array, " M"]:
        """The amplitude of each spatial mode at time ``t``."""
        b = self.temporal.weights(t)  # (m,), (K,) or (K, M)
        if jnp.ndim(b) == 2:
            if jnp.shape(b) != jnp.shape(self.coeffs):
                raise ValueError(
                    f"BasisForcing: the gate has weights of shape {jnp.shape(b)}, and "
                    f"the coeffs {jnp.shape(self.coeffs)}: they must be the same."
                )
            # ∑_k b_k(t) ⊙ c_k, (M,), for windows that differ between the modes
            return jnp.sum(b * self.coeffs, axis=0)
        if jnp.ndim(self.coeffs) == 2:
            return b @ self.coeffs  # cᵀ b(t), (M,), for a separable frame
        return self.coeffs * b  # w ⊙ b(t), (m,)

    def whiten(self, u: Float[Array, " m"]) -> BasisForcing:
        """Return a copy with the coefficients of the whitened control ``u``.

        ``coeffs = Lambda^{1/2} u`` for the per-mode ``std`` of the spatial
        basis, with ``u`` flat and the coefficients in their own shape, so a
        ``(K, M)`` array scales each column by its mode's ``std``. Used to
        precondition the variational control so the prior term is
        ``0.5 ||u||^2``. A prior on the leaf is whitened by its own
        ``OperatorGaussian`` (``decode``), as an experiment's ``Problem`` does.
        """
        u = jnp.reshape(u, jnp.shape(self.coeffs))
        w = self.spatial.prior_std() * u
        return eqx.tree_at(lambda f: f.coeffs, self, w)

    def regularization(self) -> Float[Array, " "]:
        """Prior penalty ``0.5 * sum (w / sigma)^2`` for the diagonal prior.

        Added to the variational cost. A prior on the leaf has its own
        ``penalty``, which an experiment's ``Problem`` adds.
        """
        std = self.spatial.prior_std()
        return 0.5 * jnp.sum((self.coeffs / std) ** 2)


class TransformedForcing(ForcingProtocol):
    """Apply a pointwise transform to a base forcing (e.g. log-space synthesis).

    For lognormal variables (ocean colour) synthesise in log space and map back
    with the inverse, keeping the field positive.

    Attributes:
        base: The forcing whose output is transformed.
        inverse: Pointwise map applied to the base output (e.g. ``10 ** z``).
    """

    base: ForcingProtocol
    inverse: Callable[[Array], Array] = eqx.field(static=True)

    def __call__(self, t: float, grid: eqx.Module | None = None) -> Array:
        return self.inverse(self.base(t, grid))


class SumForcing(ForcingProtocol):
    """The sum of several forcings of one field.

    Each keeps its own control, such as one `BasisForcing` for each wavelength, and
    :func:`~sesmax_param.priors.priors` finds their priors as ``forcings.0.coeffs``
    and so on.

    Attributes:
        forcings: The forcings, at least one, whose fields have one shape.

    Raises:
        ValueError: If there are no forcings.

    Examples:
        >>> import jax.numpy as jnp
        >>> from sesmax_core.forcing import ConstantForcing
        >>> both = SumForcing(
        ...     (
        ...         ConstantForcing(jnp.ones(2)),
        ...         ConstantForcing(jnp.array([0.5, 1.0])),
        ...     )
        ... )
        >>> both(0.0).tolist()
        [1.5, 2.0]
    """

    forcings: tuple[ForcingProtocol, ...] = eqx.field(converter=tuple)

    def __check_init__(self) -> None:
        if not self.forcings:
            raise ValueError("SumForcing: give at least one forcing.")

    def __call__(self, t: float, grid: eqx.Module | None = None) -> Array:
        """The sum of the fields at time ``t``."""
        first, *rest = (forcing(t, grid) for forcing in self.forcings)
        return sum(rest, start=first)


def flux_series(
    forcing: ForcingProtocol,
    times: Float[ArrayLike, " time"],
    grid: eqx.Module | None = None,
) -> Float[Array, "time ..."]:
    """The fields of a forcing at many times, with one matrix product per basis.

    A `BasisForcing` called at one time multiplies its dictionary Φ by one vector. Here
    the amplitudes a(t) of all the times are the columns of one matrix,

        [F(t₁), …, F(t_N)] = Φ [a(t₁), …, a(t_N)],

    which takes the same sums in blocks that suit the memory, forward and in the
    adjoint. A `SumForcing` is the sum of its series, and any other forcing is called
    at each time.

    Args:
        forcing: The forcing. The leaves that carry a prior are read unwrapped.
        times: The N times.
        grid: The grid that the forcing is called with.

    Returns:
        The fields, one row per time.

    Examples:
        >>> import jax.numpy as jnp
        >>> ramp = BasisForcing(
        ...     coeffs=jnp.array([0.0, 2.0]),
        ...     spatial=SpatialBasis.from_array(jnp.ones((3, 2))),
        ...     temporal=HatInTime(knots=jnp.array([0.0, 1.0])),
        ...     grid_shape=(3,),
        ... )
        >>> flux_series(ramp, [0.0, 0.5]).tolist()
        [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]
    """
    forcing, when = paramax.unwrap(forcing), jnp.asarray(times)
    if isinstance(forcing, SumForcing):
        first, *rest = (flux_series(each, when, grid) for each in forcing.forcings)
        return sum(rest, start=first)
    if isinstance(forcing, BasisForcing):
        # the gates are cheap, so a gradient evaluates them again
        amplitudes = jax.lax.map(eqx.filter_checkpoint(forcing._active), when)
        # one product of the dictionary with the amplitudes of all the times
        fields = jax.vmap(forcing.spatial.synthesize)(amplitudes)
        return fields.reshape(len(when), *forcing.grid_shape)
    return jax.lax.map(lambda t: forcing(t, grid), when)


def control_filter(forcing: BasisForcing) -> BasisForcing:
    """Boolean filter selecting only ``coeffs`` for gradient updates.

    Use with :func:`equinox.partition` so optimisers update the control vector
    only, leaving the (large) dictionary, the temporal centres/widths, and the
    prior std fixed::

        diff, static = eqx.partition(forcing, control_filter(forcing))

    Args:
        forcing: The forcing whose ``coeffs`` should be the trainable leaves.

    When ``coeffs`` carries a prior (a :class:`~sesmax_param.priors.WithPrior`,
    as on a :class:`~sesmax_param.error.ModelError`), only its stored value is
    selected and the prior stays fixed.

    Returns:
        A like-structured pytree of booleans, ``True`` only at ``coeffs``.
    """
    filt = jtu.tree_map(lambda _: False, forcing)
    if isinstance(forcing.coeffs, WithPrior):
        return eqx.tree_at(lambda f: f.coeffs.stored, filt, replace=True)
    return eqx.tree_at(lambda f: f.coeffs, filt, replace=True)


# --- vector forcing (multi-component fields) ----------------------------------
#
# The scalar :class:`BasisForcing` above synthesises one field placed onto one
# state component. A *vector* basis (e.g. functax ``divfree_basis``, whose atoms
# are divergence-free ``(u, v)`` velocities) needs a dictionary with a trailing
# component axis and a placement that writes each component onto its own state
# attribute. These mirror the scalar pieces with that one extra axis.


class VectorSpatialBasis(eqx.Module):
    """A precomputed vector dictionary plus the per-mode prior std.

    Like :class:`SpatialBasis` but every atom is an ``ncomp``-vector field, so
    ``Phi`` carries a trailing component axis. ``synthesize`` contracts the mode
    axis and keeps the components, giving a ``(Ngrid, ncomp)`` field.

    Attributes:
        Phi: Dictionary of shape ``(Ngrid, m, ncomp)`` on the flattened grid.
        std: Per-mode prior std of shape ``(m,)``.
    """

    Phi: Float[Array, " Ngrid m ncomp"]
    std: Float[Array, " m"]

    @classmethod
    def from_array(
        cls,
        Phi: Float[Array, " Ngrid m ncomp"],
        std: Float[Array, " m"] | None = None,
    ) -> VectorSpatialBasis:
        """Build from a precomputed vector dictionary, defaulting ``std`` to ones."""
        Phi = jnp.asarray(Phi)
        std = jnp.ones(Phi.shape[1]) if std is None else jnp.asarray(std)
        return cls(Phi=Phi, std=std)

    def synthesize(self, coeffs: Float[Array, " m"]) -> Float[Array, " Ngrid ncomp"]:
        """Expand coefficients into a flat vector field, summing over the modes."""
        return jnp.einsum("gmc,m->gc", self.Phi, coeffs)

    def prior_std(self) -> Float[Array, " m"]:
        """Return the per-mode prior std ``Lambda^{1/2}``."""
        return self.std


class VectorBasisForcing(ForcingProtocol):
    """Reduced-order *vector* forcing: a fixed vector frame driven by coeffs.

    The vector analogue of :class:`BasisForcing`. A single coefficient vector
    drives all components jointly (so a divergence-free dictionary yields a
    divergence-free forcing), and ``__call__`` returns a component-major field
    ``(ncomp, *grid_shape)`` that :class:`ForcingTerm` places with
    :func:`add_vector_to`.

    Attributes:
        coeffs: Learnable control of shape ``(m,)``.
        spatial: Fixed vector dictionary and prior std.
        temporal: Fixed temporal gate.
        grid_shape: Field shape ``domain.Nx`` used to reshape each component.
    """

    coeffs: Float[Array, " m"]
    spatial: VectorSpatialBasis
    temporal: TemporalBasis
    grid_shape: tuple[int, ...] = eqx.field(static=True)

    def __call__(self, t: float, grid: eqx.Module | None = None) -> Array:
        """Evaluate the vector forcing at ``t`` as ``(ncomp, *grid_shape)``."""
        b = self.temporal.weights(t)  # (m,)
        flat = self.spatial.synthesize(self.coeffs * b)  # (Ngrid, ncomp)
        ncomp = flat.shape[-1]
        comps = [flat[:, c].reshape(self.grid_shape) for c in range(ncomp)]
        return jnp.stack(comps, axis=0)  # (ncomp, Ny, Nx)

    def whiten(self, u: Float[Array, " m"]) -> VectorBasisForcing:
        """Return a copy with ``coeffs = Lambda^{1/2} u`` (diagonal prior)."""
        w = self.spatial.prior_std() * u
        return eqx.tree_at(lambda f: f.coeffs, self, w)

    def regularization(self) -> Float[Array, " "]:
        """Prior penalty ``0.5 * sum (w / sigma)^2`` for the diagonal prior."""
        std = self.spatial.prior_std()
        return 0.5 * jnp.sum((self.coeffs / std) ** 2)
