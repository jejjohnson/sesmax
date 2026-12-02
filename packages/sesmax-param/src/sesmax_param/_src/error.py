"""Model error as a forcing in tendency units, with a separable prior.

The error of a model is a forcing we do not know. It is written in a separable
space-time basis, as vardax's ``ModelErrorBasis`` writes it,

    η(s, t) = ∑_c ∑_d χ_c(t) A_cd φ_d(s),   A_cd ~ N(0, sigma_c² sigma_d²)

but stated as a tendency: η is added to the right-hand side, inside the step,
so its prior means the same at any time step (SP-1 of the param design).
``sesmax_param.da.to_vardax`` folds the step into the temporal modes when vardax
needs increments after each step.
"""

from __future__ import annotations

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float

from sesmax_core.forcing import ForcingProtocol
from sesmax_param._src.basis import ConstantInTime, SpatialBasis, TemporalBasis


class ModelError(ForcingProtocol):
    """Model error η(s, t) = ∑_c ∑_d χ_c(t) A_cd φ_d(s), in tendency units.

        A = Σ_time^½ ω Σ_space^½,   ω ~ N(0, I)
        Σ_time = diag(sigma_c²),   Σ_space = diag(sigma_d²)

    A forcing like any other: ``ForcingTerm(error, place=add_to("x"))`` adds it
    to a tendency. ``coeffs`` is the only control (``control_filter`` selects
    it); the modes and their priors are fixed. The prior of A_cd has standard
    deviation sigma_c sigma_d, so only that product has a scale: the constructors put
    the units of the tendency on the spatial sigma_d and keep sigma_c dimensionless.

    Attributes:
        coeffs: Coefficients A of shape ``(C, P)``, in tendency units.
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
    """

    coeffs: Float[Array, "C P"]
    temporal: TemporalBasis
    spatial: SpatialBasis
    temporal_std: Float[Array, " C"]
    grid_shape: tuple[int, ...] = eqx.field(static=True)

    def __call__(self, t: float, grid: eqx.Module | None = None) -> Array:
        """Evaluate η(·, t), shaped to ``grid_shape``."""
        # χ(t)
        chi = self.temporal.weights(t)
        # η = Φ Aᵀ χ(t)
        flat = self.spatial.synthesize(self.coeffs.T @ chi)
        return flat.reshape(self.grid_shape)

    def prior_std(self) -> Float[Array, "C P"]:
        """Return the prior std sigma_c sigma_d of each coefficient A_cd."""
        return jnp.outer(self.temporal_std, self.spatial.prior_std())

    def whiten(self, u: Float[Array, "C P"]) -> ModelError:
        """Return a copy with ``coeffs = Σ_time^½ u Σ_space^½``."""
        return eqx.tree_at(lambda e: e.coeffs, self, self.prior_std() * u)

    def regularization(self) -> Float[Array, ""]:
        """Prior penalty ½ ∑_cd (A_cd / (sigma_c sigma_d))²."""
        return 0.5 * jnp.sum((self.coeffs / self.prior_std()) ** 2)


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
        >>> error.coeffs.shape, error(0.0).shape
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
