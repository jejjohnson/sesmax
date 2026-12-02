"""The bridge from a :class:`ModelError` to vardax's ``ModelErrorBasis``.

vardax adds its model error after each step, x_{k+1} = m(x_k) + δ_k, so δ is an
increment; a :class:`ModelError` is a tendency inside the step. To first order
the two meet when the step is folded into the temporal modes,

    δ_k = ∫_{t_k}^{t_k + Δt} η(t) dt = Φ Aᵀ χ̄_k,   χ̄_kc = ∫_{t_k}^{t_k + Δt} χ_c(t) dt

so the coefficients A, and their prior, keep their tendency units and do not
change when Δt is refined. A gate that is constant over cells of its own grid is
integrated exactly from the overlap of each step with its cells, whatever the
step; any other gate by a Gauss-Legendre rule, which needs its knots on the
steps.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import vardax as vdx
from jaxtyping import Array, Float

from sesmax_param._src.basis import (
    HatInTime,
    PiecewiseConstantInTime,
    SpatialBasis,
    TemporalBasis,
)
from sesmax_param._src.error import ModelError


# Gauss-Legendre nodes per step: exact for χ of degree ≤ 7 within a step, so
# for a constant and for a hat or a step whose knots lie on the step grid.
_NODES_PER_STEP = 4

# How far a ratio of times may sit from a whole number and still count as one.
_WHOLE_TOL = 1e-9


def _is_whole(x: float) -> bool:
    return abs(x - round(x)) <= _WHOLE_TOL * max(1.0, abs(x))


def _overlap_integral(
    gate: PiecewiseConstantInTime, edges: np.ndarray
) -> Float[Array, "T C"]:
    """χ̄_kc = ∑_j |[t_k, t_{k+1}] ∩ cell_j| V_jc, exactly.

    Cell j of the gate is [s₀ + j Δs, s₀ + (j + 1) Δs), the first reaching back to
    -∞ and the last on to +∞, since the gate holds its end rows there.
    """
    n_cells = gate.values.shape[0]
    starts = gate.t0 + np.arange(n_cells) * gate.dt
    ends = starts + gate.dt
    starts[0], ends[-1] = -np.inf, np.inf
    # O_kj = max(0, min(t_{k+1}, e_j) - max(t_k, s_j)), shape (T, J)
    overlap = np.clip(
        np.minimum(edges[1:, None], ends[None, :])
        - np.maximum(edges[:-1, None], starts[None, :]),
        0.0,
        None,
    )
    return jnp.asarray(overlap, dtype=gate.values.dtype) @ gate.values


def _check_on_steps(gate: TemporalBasis, *, dt: float, t0: float) -> None:
    """Raise unless the knots of the gate lie on the steps t₀ + k Δt."""
    gate_dt = getattr(gate, "dt", None)
    gate_t0 = getattr(gate, "t0", None)
    if gate_dt is not None:
        ratio = float(gate_dt) / dt
        offset = (t0 - float(gate_t0 if gate_t0 is not None else 0.0)) / dt
        if not (_is_whole(ratio) and round(ratio) >= 1 and _is_whole(offset)):
            raise ValueError(
                f"to_vardax: the {type(gate).__name__} gate has steps of "
                f"{gate_dt} from t0={gate_t0}, which do not lie on the steps of "
                f"{dt} from t0={t0}; its dt must be a whole number of steps "
                "and the two t0s a whole number of steps apart."
            )
    if isinstance(gate, HatInTime):
        knots = (np.asarray(gate.knots) - t0) / dt
        if not all(_is_whole(float(k)) for k in knots):
            raise ValueError(
                "to_vardax: the knots of the HatInTime gate, "
                f"{np.asarray(gate.knots)}, do not lie on the steps of {dt} "
                f"from t0={t0}."
            )


def to_vardax(
    error: ModelError,
    *,
    dt: float,
    n_steps: int,
    t0: float | None = None,
) -> vdx.ModelErrorBasis:
    """Hand a model error to vardax, with the step folded into the temporal modes.

        χ̄_kc = ∫_{t₀ + k Δt}^{t₀ + (k + 1) Δt} χ_c(t) dt,   k = 0, …, T - 1
        Σ_time = diag(sigma_c²),   Σ_space = diag(sigma_d²)

    Row k of χ̄ is the model error vardax adds after step k + 1, so
    ``WeakFourDVar`` returns coefficients W = A in the tendency units of
    ``error`` and nothing is rescaled afterwards.

    A :class:`PiecewiseConstantInTime` gate, which :func:`coloured` builds, is
    integrated exactly from the overlap of each step with its cells, so the
    steps need not line up with the gate's. Any other gate is integrated by a
    Gauss-Legendre rule of four nodes per step, exact for the constant gate of
    :func:`bias` and for a hat gate whose knots lie on the steps; a gate with
    its own ``dt`` and ``t0`` must have its steps on the rollout's.

    Args:
        error: The model error, in tendency units.
        dt: Step Δt of the rollout, in the time units of ``error.temporal``; a
            Python number, since the basis is built eagerly.
        n_steps: Model-error steps T of the window (its length - 1).
        t0: Start t₀ of the window; if None, the gate's own ``t0`` when it has
            one, else 0.

    Returns:
        A ``vardax.ModelErrorBasis`` with χ̄ of shape ``(T, C)``, Φ of shape
        ``(N, P)`` and the variances sigma_c² and sigma_d².

    Raises:
        ValueError: If ``dt`` is not strictly positive, ``n_steps`` < 1, or the
            knots of a gate other than a piecewise constant do not lie on the
            steps t₀ + k Δt.

    Examples:
        A bias: χ̄ is Δt on every step, and the coefficients are unchanged.

        >>> import jax.numpy as jnp
        >>> from sesmax_param import SpatialBasis, bias
        >>> error = bias(SpatialBasis.from_array(jnp.ones((3, 1))), grid_shape=(3,))
        >>> basis = to_vardax(error, dt=0.1, n_steps=4)
        >>> basis.temporal.shape, basis.spatial.shape
        ((4, 1), (3, 1))
        >>> bool(jnp.allclose(basis.temporal, 0.1))
        True
    """
    if not dt > 0.0:
        raise ValueError(f"to_vardax: dt must be strictly positive; got {dt}.")
    if n_steps < 1:
        raise ValueError(f"to_vardax: n_steps must be at least 1; got {n_steps}.")
    gate = error.temporal
    if t0 is None:
        gate_t0 = getattr(gate, "t0", None)
        t0 = 0.0 if gate_t0 is None else float(gate_t0)
    if isinstance(gate, PiecewiseConstantInTime):
        # step edges t_k = t₀ + k Δt, k = 0, …, T
        edges = t0 + np.arange(n_steps + 1) * dt
        integrated = _overlap_integral(gate, edges)
    else:
        _check_on_steps(gate, dt=dt, t0=t0)
        # nodes τ_j on [0, 1] and weights w_j with ∑ w_j = 1
        nodes, weights = np.polynomial.legendre.leggauss(_NODES_PER_STEP)
        nodes, weights = (nodes + 1.0) / 2.0, weights / 2.0
        # t_kj = t₀ + (k + τ_j) Δt
        times = t0 + (np.arange(n_steps)[:, None] + nodes[None, :]) * dt
        # χ_c(t_kj), shape (T, J, C)
        chi = jax.vmap(jax.vmap(gate.weights))(jnp.asarray(times))
        # χ̄_kc = Δt ∑_j w_j χ_c(t_kj)
        integrated = dt * jnp.einsum("j,kjc->kc", jnp.asarray(weights), chi)
    return vdx.ModelErrorBasis(
        temporal=integrated,
        spatial=error.spatial.Phi,
        temporal_variance=error.temporal_std**2,
        spatial_variance=error.spatial.prior_std() ** 2,
    )


def coloured(
    spatial: SpatialBasis,
    *,
    grid_shape: tuple[int, ...],
    dt: float,
    n_steps: int,
    timescale: float,
    t0: float = 0.0,
    n_modes: int | None = None,
) -> ModelError:
    """A coloured model error: an AR(1) correlation in time, held over each step.

        η_k = rho η_{k-1} + ξ_k,   rho = exp(-Δt / τ),   Corr(η_k, η_l) = rho^|k - l|
        χ_c(t) = V_kc for t₀ + k Δt ≤ t < t₀ + (k + 1) Δt,   sigma_c² = λ_c

    The temporal modes and variances are vardax's
    ``ModelErrorBasis.ar1`` with unit variance: V holds the C leading
    eigenvectors of the correlation matrix and λ their eigenvalues. The
    variance of η at point n is (Φ Σ_space Φᵀ)_nn, so the units of the
    tendency are on the spatial sigma_d alone, as for :func:`bias`. The modes are
    held constant over each step of this grid, and :func:`to_vardax` integrates
    them exactly at any step, starting from this t₀ unless told otherwise.

    Args:
        spatial: Spatial modes and their prior std sigma_d, in tendency units.
        grid_shape: Field shape the flat synthesis is reshaped to.
        dt: Step Δt of the AR(1) process, in the units of ``timescale``; a
            Python number.
        n_steps: Steps T of the window.
        timescale: Correlation time τ > 0; ``float("inf")`` gives a bias. A
            Python number.
        t0: Start t₀ of the window.
        n_modes: Temporal modes C to keep, the leading ones; all T if None.

    Returns:
        A :class:`ModelError` with zero coefficients of shape ``(C, P)``.

    Raises:
        vardax.ConfigurationError: If ``n_steps`` or ``n_modes`` is out of
            range, or ``dt`` or ``timescale`` is not strictly positive.

    Examples:
        Ten steps with a correlation time of five steps, kept to three modes:

        >>> import jax.numpy as jnp
        >>> from sesmax_param import SpatialBasis
        >>> error = coloured(
        ...     SpatialBasis.from_array(jnp.ones((4, 1))),
        ...     grid_shape=(4,),
        ...     dt=1.0,
        ...     n_steps=10,
        ...     timescale=5.0,
        ...     n_modes=3,
        ... )
        >>> error.coeffs.stored.shape, error.temporal_std.shape
        ((3, 1), (3,))
    """
    basis = vdx.ModelErrorBasis.ar1(
        n_steps,
        dt=dt,
        timescale=timescale,
        variance=1.0,
        spatial=spatial.Phi,
        spatial_variance=spatial.prior_std() ** 2,
        n_modes=n_modes,
    )
    temporal = PiecewiseConstantInTime(values=basis.temporal, t0=t0, dt=dt)
    std: Float[Array, " C"] = jnp.sqrt(basis.temporal_variance)
    return ModelError(
        coeffs=jnp.zeros(basis.coefficient_shape, dtype=spatial.Phi.dtype),
        temporal=temporal,
        spatial=spatial,
        temporal_std=std.astype(spatial.Phi.dtype),
        grid_shape=grid_shape,
    )
