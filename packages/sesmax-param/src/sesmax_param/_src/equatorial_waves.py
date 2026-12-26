"""The covariance of the long waves that the equator traps, on kernellib's kernels."""

from __future__ import annotations

from collections.abc import Sequence

import equinox as eqx
import jax.numpy as jnp
import kernellib as kl
import numpy as np
from jaxtyping import Array, Float, ScalarLike


__all__ = ["equatorial_wave_covariance"]

#: β = 2.28e-11 1/(m s) at the equator, in 1/(km day).
_BETA = 2.28e-11 * 1e3 * 86400.0


class _AcrossTheEquator(eqx.Module):
    """σ_m φ_m(ξ), with ξ = (y − y_eq) / L_eq: the shape of one wave in latitude."""

    number: int = eqx.field(static=True)
    std: Float[Array, ""]
    equator: Float[Array, ""]
    width: Float[Array, ""]

    def __call__(self, point: Float[Array, " 3"]) -> Float[Array, ""]:
        """The amplitude at one point (t, y, x)."""
        # ξ = (y − y_eq) / L_eq
        xi = (point[1] - self.equator) / self.width
        polynomial = jnp.polyval(_polynomial(self.number), xi)
        return self.std * polynomial * jnp.exp(-0.5 * xi**2)


def _polynomial(number: int) -> Float[np.ndarray, " power"]:
    """The polynomial of φ_m, from its highest power: 1 for Kelvin, 1 + 2ξ² for m = 1.

    The sea level of the long Rossby wave m is H_{m+1} + 2 (m + 1) H_{m−1}, with H the
    polynomials of Hermite, under exp(−ξ²/2).
    """
    if number == 0:
        return np.ones(1)
    series = np.zeros(number + 2)
    series[number + 1] = 1.0
    series[number - 1] = 2.0 * (number + 1)
    # ∫ φ_m² dξ = ∫ φ₁² dξ = 6 √π, with ∫ H_n² exp(−ξ²) dξ = 2ⁿ n! √π
    powers = np.arange(number + 2)
    norms = np.cumprod(np.maximum(2.0 * powers, 1.0))
    scale = np.sqrt(6.0 / np.sum(series**2 * norms))
    return scale * np.polynomial.hermite.herm2poly(series)[::-1]


def equatorial_wave_covariance(
    *,
    wave_speed: ScalarLike,
    equator: ScalarLike,
    std: Sequence[ScalarLike],
    length: Sequence[ScalarLike],
    lifetime: Sequence[ScalarLike],
    waves: Sequence[int] | None = None,
    coriolis_gradient: ScalarLike = _BETA,
) -> kl.Sum:
    """The covariance of the sea level of the long waves along the equator.

    With the speed c of the first baroclinic wave, the width L_eq = √(c/β) and
    ξ = (y − y_eq) / L_eq, the wave m of size ℓ_m and lifetime T_m gives

        k(s, s′) = ∑_m σ_m² φ_m(ξ) φ_m(ξ′)
                   exp(−(δ − c_m τ)² / (2 ℓ_m²) − τ² / (2 T_m²)),

    for a lag δ to the east and τ in time. Each term is a `kernellib.Modulated` product
    of a `kernellib.Advected` Gaussian and one in time, so the sum is a covariance, and
    it adds to any other, such as the scales of eddies or the packets of MIOST.

    | m | Wave | φ_m(ξ) | c_m |
    |---|---|---|---|
    | 0 | Kelvin | exp(−ξ²/2) | c, to the east |
    | 1 | Rossby | (1 + 2ξ²) exp(−ξ²/2) | −c/3, to the west |
    | m | Rossby | ∝ (H_{m+1} + 2(m+1) H_{m−1}) exp(−ξ²/2) | −c/(2m + 1) |

    H are the polynomials of Hermite. σ is the standard deviation on the equator for
    the first two. The Rossby wave 1 is 1.9 times higher at its two peaks, √(3/2) L_eq
    from it. The higher ones have the ∫ φ² dξ of the first, and the even ones are zero
    on the equator.

    The speeds are those of waves without an end and without a mean current. Measured
    ones differ, so fit ``wave_speed`` with a wide prior, such as a factor of two, and
    do not take it for a constant. Waves that a coast reflects or guides are left out.

    A Kelvin wave of 2.6 m/s crosses 4700 km in 21 days, so this suits a band of a whole
    basin, not a patch of 10°, and an `optimal_interpolation` whose ``reach`` is weeks.
    That does not move the origin, since the covariance is not stationary: use double
    precision.

    Args:
        wave_speed: c > 0, in km per day.
        equator: y_eq, the y of the equator on the axis of the points. It has no
            default, because a box that puts its origin in its middle is only right by
            chance.
        std: σ_m, one per wave.
        length: ℓ_m, the size of a wave along the equator (km), one per wave.
        lifetime: T_m, how long a wave keeps its shape (days), one per wave.
        waves: The numbers m of the waves, or ``None`` for 0, 1, … in order.
        coriolis_gradient: β in 1/(km day). Give it, and the speed, in other units if
            the points are in others.

    Returns:
        k, a kernel on points (t, y, x) in days and km, with one part per wave in
        ``k.kernels`` that `optimal_interpolation` can map alone as its
        ``target_kernel``.

    Raises:
        ValueError: If there is no wave, one has a negative number, or the settings are
            not one per wave.

    References:
        Gill, A. E. (1982). Atmosphere-Ocean Dynamics, chapter 11. Academic Press.

    Examples:
        The Kelvin wave is 225 km to the east a day later, and the first Rossby wave
        75 km to the west:

        >>> import jax.numpy as jnp
        >>> import numpy as np
        >>> waves = equatorial_wave_covariance(
        ...     wave_speed=2.6 * 86.4,
        ...     equator=0.0,
        ...     std=(1.0, 1.0),
        ...     length=(100.0, 100.0),
        ...     lifetime=(20.0, 60.0),
        ... )
        >>> here = jnp.zeros((1, 3))
        >>> later = jnp.array([[1.0, 0.0, 224.6], [1.0, 0.0, -74.9]])
        >>> kelvin, rossby = waves.kernels
        >>> print(np.asarray(kelvin(here, later)).round(2))
        [[1.   0.01]]
        >>> print(np.asarray(rossby(here, later)).round(2))
        [[0.01 1.  ]]
    """
    numbers = tuple(range(len(std))) if waves is None else tuple(waves)
    if not numbers:
        raise ValueError("equatorial_wave_covariance: give at least one wave")
    if min(numbers) < 0:
        raise ValueError(
            f"equatorial_wave_covariance: the waves are 0, 1, …, not {numbers}"
        )
    if not len(numbers) == len(std) == len(length) == len(lifetime):
        raise ValueError(
            f"equatorial_wave_covariance: {len(numbers)} waves, with {len(std)} std, "
            f"{len(length)} length and {len(lifetime)} lifetime"
        )
    speed = jnp.asarray(wave_speed, dtype=float)
    centre = jnp.asarray(equator, dtype=float)
    # L_eq = √(c/β)
    width = jnp.sqrt(speed / coriolis_gradient)

    def of_one(
        number: int, size: ScalarLike, along: ScalarLike, lasting: ScalarLike
    ) -> kl.Modulated:
        # c₀ = c, c_m = −c / (2m + 1)
        velocity = speed if number == 0 else -speed / (2 * number + 1)
        # exp(−(δ − c_m τ)² / (2 ℓ_m²)), on the columns x and t
        # ty does not see the fields of a kernel with a private base
        moving = kl.Advected(  # ty: ignore[missing-argument]
            kl.RBF(lengthscale=along), velocity
        ).select((2, 0))
        # exp(−τ² / (2 T_m²))
        fading = kl.RBF(lengthscale=lasting).select((0,))
        shape = _AcrossTheEquator(number, jnp.asarray(size, dtype=float), centre, width)
        return kl.Modulated(moving * fading, shape)

    settings = zip(numbers, std, length, lifetime, strict=True)
    return kl.Sum(*(of_one(*each) for each in settings))
