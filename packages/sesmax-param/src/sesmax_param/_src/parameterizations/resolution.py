"""How much of an eddy closure the grid still needs (sesmax#445).

An eddy closure stands for eddies the grid misses. Their size is the first
baroclinic deformation radius ``1 / k_d``, which shrinks towards the poles, so one
grid can carry its eddies in the tropics and miss them at high latitude. A
`ResolutionFunction` is the factor, from 0 to 1, that multiplies the coefficient of
the closure: 1 where the eddies are unresolved, 0 where the model has its own.
"""

from __future__ import annotations

import abc

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float

from sesmax_core import as_parameter


class ResolutionFunction(eqx.Module):
    """A factor ``R(Δ k_d)`` from 0 to 1: how much of a closure the grid still needs.

    A closure takes one and does not know which form it got.
    """

    @abc.abstractmethod
    def __call__(
        self,
        spacing: float | Float[Array, "*#field"],
        wavenumber: Float[Array, "*#field"],
    ) -> Float[Array, "*field"]:
        """The factor R.

        Args:
            spacing: The grid spacing ``Δ`` [m]; ``√(Δx Δy)`` if the two differ.
            wavenumber: The deformation wavenumber ``k_d`` [1/m], as
                `deformation_wavenumber` gives it.
        """


class SmoothResolution(ResolutionFunction):
    """The smooth factor ``R = Δk_d / (Δk_d + s)``, one half at ``Δk_d = s``.

    With ``s = π`` it is eq. (5) of Jansen et al. (2019), ``[1 + π / (Δk_d)]⁻¹``,
    written so that nothing is divided by zero where ``k_d = 0``.

    Attributes:
        scale: The value ``s`` of ``Δk_d`` where the factor is one half, a leaf.

    Examples:
        A deformation radius of 30 km, on grids of 100 km, 30π km and 5 km:

        >>> import jax.numpy as jnp
        >>> from sesmax_param.parameterizations import SmoothResolution
        >>> spacing = jnp.array([100e3, 30e3 * jnp.pi, 5e3])
        >>> factor = SmoothResolution()(spacing, jnp.asarray(1.0 / 30e3))
        >>> [round(float(r), 2) for r in factor]
        [0.51, 0.5, 0.05]

    References:
        Jansen, Adcroft, Khani and Kong (2019), Toward an energetically consistent,
        resolution aware parameterization of ocean mesoscale eddies, J. Adv. Model.
        Earth Syst. 11, 2844-2860, doi:10.1029/2019MS001750.
    """

    scale: Float[Array, ""] = eqx.field(converter=as_parameter, default=np.pi)

    def __call__(
        self,
        spacing: float | Float[Array, "*#field"],
        wavenumber: Float[Array, "*#field"],
    ) -> Float[Array, "*field"]:
        """``R = Δk_d / (Δk_d + s)``."""
        # Δk_d, the spacing in deformation radii
        coarseness = spacing * wavenumber
        return coarseness / (coarseness + self.scale)


class StepResolution(ResolutionFunction):
    """The step factor: ``R = 1`` where ``Δk_d > s``, else 0.

    The closure is on where the grid misses the deformation radius and off
    elsewhere (Hallberg, 2013, as Jansen et al., 2019, describe it). Its gradient is
    zero, so it is for comparison runs and not for learning ``s``.

    Attributes:
        scale: The threshold ``s`` of ``Δk_d``.

    Examples:
        >>> import jax.numpy as jnp
        >>> from sesmax_param.parameterizations import StepResolution
        >>> StepResolution()(
        ...     jnp.array([100e3, 5e3]), jnp.asarray(1 / 30e3)
        ... ).tolist()
        [1.0, 0.0]
    """

    scale: float = eqx.field(static=True, default=float(np.pi))

    def __call__(
        self,
        spacing: float | Float[Array, "*#field"],
        wavenumber: Float[Array, "*#field"],
    ) -> Float[Array, "*field"]:
        """``R = 1`` where ``Δk_d > s``, else 0."""
        coarseness = jnp.asarray(spacing * wavenumber)
        return jnp.where(
            coarseness > self.scale,
            jnp.ones_like(coarseness),
            jnp.zeros_like(coarseness),
        )


def deformation_wavenumber(
    wave_speed: float | Float[Array, ""],
    coriolis: Float[Array, "*field"],
    *,
    beta: float | Float[Array, "*#field"] = 0.0,
) -> Float[Array, "*field"]:
    """The deformation wavenumber ``k_d = √(f² + 2 |β| c₁) / c₁`` [1/m].

    ``1 / k_d`` is the first baroclinic deformation radius, ``c₁ / |f|`` away from
    the equator. There ``f = 0`` and the second term takes over, with the equatorial
    radius ``√(c₁ / 2β)``. It is the form of Hallberg (2013) and of the ocean model
    MOM6.

    Args:
        wave_speed: The speed ``c₁`` [m/s] of the first internal gravity wave, such as
            the largest internal one of a model's ``modal`` transform.
        coriolis: The Coriolis parameter ``f`` [1/s].
        beta: Its meridional gradient ``β`` [1/(m s)]; 0 leaves the equator with
            ``k_d = 0``.

    Returns:
        ``k_d``, of the shape of ``coriolis``. Its gradient is finite where it is 0.

    Examples:
        The radius at 45° and at the equator, for a wave of 3 m/s:

        >>> import jax.numpy as jnp
        >>> from sesmax_param.parameterizations import deformation_wavenumber
        >>> f = jnp.array([1.03e-4, 0.0])
        >>> k_d = deformation_wavenumber(3.0, f, beta=2.3e-11)
        >>> [round(float(1e-3 / k)) for k in k_d]
        [29, 255]
    """
    # f² + 2 |β| c₁
    square = coriolis**2 + 2.0 * jnp.abs(jnp.asarray(beta)) * wave_speed
    # √· has no finite slope at 0, so it never gets one
    positive = square > 0.0
    root = jnp.where(positive, jnp.sqrt(jnp.where(positive, square, 1.0)), 0.0)
    return root / wave_speed
