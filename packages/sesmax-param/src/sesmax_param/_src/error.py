"""Model error as a forcing in tendency units, with a separable prior.

The error of a model is a forcing we do not know. It is written in a separable
space-time basis, as vardax's ``ModelErrorBasis`` writes it,

    η(s, t) = ∑_c ∑_d χ_c(t) A_cd φ_d(s),   A_cd ~ N(0, sigma_c² sigma_d²)

but stated as a tendency: η is added to the right-hand side, inside the step,
so its prior means the same at any time step (SP-1 of the param design). The
prior sits on the coefficient leaf (SP-4, SP-8), so ``priors(model)`` lists it.
``sesmax_param.da.to_vardax`` folds the step into the temporal modes when vardax
needs increments after each step.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.core
import jax.numpy as jnp
import numpy as np
import paramax
from jaxtyping import Array, Float

from sesmax_core.forcing import ForcingProtocol
from sesmax_param._src.basis import ConstantInTime, SpatialBasis, TemporalBasis
from sesmax_param._src.priors import Gaussian, WithPrior, with_prior


class ModelError(ForcingProtocol):
    """Model error η(s, t) = ∑_c ∑_d χ_c(t) A_cd φ_d(s), in tendency units.

        A = Σ_time^½ ω Σ_space^½,   ω ~ N(0, I)
        Σ_time = diag(sigma_c²),   Σ_space = diag(sigma_d²)

    A forcing like any other: ``ForcingTerm(error, place=add_to("x"))`` adds it
    to a tendency. ``coeffs`` is the only control (``control_filter`` selects
    it); the modes and their priors are fixed. The prior of A_cd has standard
    deviation sigma_c sigma_d, so only that product has a scale: the constructors put
    the units of the tendency on the spatial sigma_d and keep sigma_c dimensionless.

    The prior is on the leaf: plain coefficients are wrapped on construction
    as ``with_prior(A, Gaussian(0, sigma_c sigma_d))``, so ``priors(model)`` lists
    them and a ``Model`` unwraps them to A. ``whiten`` and ``regularization``
    read that prior.

    Attributes:
        coeffs: Coefficients A of shape ``(C, P)``, in tendency units, with
            their prior N(0, (sigma_c sigma_d)²) on the leaf.
        temporal: Temporal modes χ, a gate with C atoms.
        spatial: Spatial modes Φ of shape ``(N, P)`` and their prior std sigma_d.
        temporal_std: Prior std sigma_c of the temporal modes, shape ``(C,)``.
        grid_shape: Field shape the flat synthesis is reshaped to.

    Examples:
        A bias of 0.5 on a two-cell field, constant in time:

        >>> import jax.numpy as jnp
        >>> error = ModelError(
        ...     coeffs=jnp.full((1, 1), 0.5),
        ...     temporal=ConstantInTime(m=1),
        ...     spatial=SpatialBasis.from_array(jnp.ones((2, 1))),
        ...     temporal_std=jnp.ones(1),
        ...     grid_shape=(2,),
        ... )
        >>> error(3.0).tolist()
        [0.5, 0.5]
        >>> print(f"{float(error.regularization()):.3f}")
        0.125

        The prior is on the coefficients, where ``priors`` finds it:

        >>> from sesmax_param import priors
        >>> {path: prior.std.tolist() for path, prior in priors(error).items()}
        {'coeffs': [[1.0]]}
    """

    coeffs: WithPrior | Float[Array, "C P"]
    temporal: TemporalBasis
    spatial: SpatialBasis
    temporal_std: Float[Array, " C"]
    grid_shape: tuple[int, ...] = eqx.field(static=True)

    def __post_init__(self) -> None:
        # sigma_c sigma_d, the Kronecker prior std of A
        std = jnp.outer(self.temporal_std, self.spatial.prior_std())
        if not isinstance(self.coeffs, WithPrior):
            self.coeffs = with_prior(
                self.coeffs, Gaussian(mean=jnp.zeros_like(std), std=std)
            )
            return
        prior = self.coeffs.prior
        # A prior built inside a trace has no values to check.
        if isinstance(prior.std, jax.core.Tracer) or isinstance(std, jax.core.Tracer):
            return
        if not np.allclose(np.broadcast_to(prior.std, std.shape), std):
            raise ValueError(
                "ModelError: the prior std on coeffs must be the outer product "
                "of temporal_std and spatial.prior_std(), which to_vardax hands "
                f"to vardax; got {prior.std!r}, expected {std!r}."
            )

    def _prior(self) -> Gaussian:
        if isinstance(self.coeffs, WithPrior):
            return self.coeffs.prior
        std = jnp.outer(self.temporal_std, self.spatial.prior_std())
        return Gaussian(mean=jnp.zeros_like(std), std=std)

    def __call__(self, t: float, grid: eqx.Module | None = None) -> Array:
        """Evaluate η(·, t), shaped to ``grid_shape``."""
        # χ(t)
        chi = self.temporal.weights(t)
        # η = Φ Aᵀ χ(t)
        coeffs = paramax.unwrap(self.coeffs)
        flat = self.spatial.synthesize(coeffs.T @ chi)
        return flat.reshape(self.grid_shape)

    def prior_std(self) -> Float[Array, "C P"]:
        """Return the prior std sigma_c sigma_d of each A_cd, read from the leaf."""
        std = self._prior().std
        return jnp.broadcast_to(std, jnp.shape(paramax.unwrap(self.coeffs)))

    def whiten(self, u: Float[Array, "C P"]) -> ModelError:
        """Return a copy with ``coeffs = mu + Σ_time^½ u Σ_space^½``, from the leaf."""
        value = self._prior().decode(u)
        if isinstance(self.coeffs, WithPrior):
            return eqx.tree_at(lambda e: e.coeffs.stored, self, value)
        return eqx.tree_at(lambda e: e.coeffs, self, value)

    def regularization(self) -> Float[Array, ""]:
        """Prior penalty ½ ∑_cd ((A_cd - mu_cd) / (sigma_c sigma_d))², from the leaf."""
        prior = self._prior()
        return prior.penalty(prior.whiten(paramax.unwrap(self.coeffs)))


def bias(spatial: SpatialBasis, *, grid_shape: tuple[int, ...]) -> ModelError:
    """A bias: one temporal mode, constant over the window, and zero coefficients.

        η(s, t) = ∑_d A_d φ_d(s),   A_d ~ N(0, sigma_d²)

    Args:
        spatial: Spatial modes and their prior std sigma_d, in tendency units.
        grid_shape: Field shape the flat synthesis is reshaped to.

    Returns:
        A :class:`ModelError` with C = 1, χ = 1 and sigma_c = 1.

    Examples:
        >>> import jax.numpy as jnp
        >>> error = bias(
        ...     SpatialBasis.from_array(jnp.eye(4, 2), std=jnp.full(2, 1e-7)),
        ...     grid_shape=(2, 2),
        ... )
        >>> error.coeffs.stored.shape, error(0.0).shape
        ((1, 2), (2, 2))
    """
    n_modes = spatial.Phi.shape[1]
    return ModelError(
        coeffs=jnp.zeros((1, n_modes), dtype=spatial.Phi.dtype),
        temporal=ConstantInTime(m=1),
        spatial=spatial,
        temporal_std=jnp.ones(1, dtype=spatial.Phi.dtype),
        grid_shape=grid_shape,
    )
