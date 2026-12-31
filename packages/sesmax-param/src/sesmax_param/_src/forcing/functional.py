"""Raw functional wind-stress primitives (Layer 0).

Pure, stateless functions that compute the core math of surface wind
stress. They mirror the stencils of :mod:`gridax`: no grid object, no
interpolation, no ghost ring, and no masking. The caller supplies every
field **already at the correct stagger** and is responsible for any
ghost-ring padding and land/ocean masking afterwards. Moved from
``sesmax_core._src.forcing_ops.functional``, whose drag and damping
primitives became the terms of :mod:`sesmax_param.parameterizations`.

Because masking happens afterwards, the inputs must already be finite
everywhere: a zero thickness on dry cells gives ``0 / 0 = NaN``, and
``NaN * 0`` stays ``NaN``. Select a safe denominator first (e.g.
``jnp.where(mask, dz, 1.0)``) and zero dry points with ``jnp.where`` rather
than by multiplication.

Example
-------
>>> import jax.numpy as jnp
>>> from gridax.stencils import interior
>>> from sesmax_param.forcing import wind_stress_tendency
>>> u = jnp.zeros((6, 6))
>>> tau_x_on_u = 0.1 * jnp.ones((6, 6))  # already interpolated to U-points
>>> du_raw = wind_stress_tendency(
...     tau_x_on_u[1:-1, 1:-1], rho0=1025.0, dz_top=50.0
... )
>>> du_wind = interior(du_raw, u)  # pad back to full grid shape [Ny, Nx]

References
----------
.. [1] Veros ocean model, ``veros/core/momentum.py`` (``tend_windstress``).
"""

from __future__ import annotations

from jaxtyping import Array, ArrayLike, Float

from sesmax_param._src._cgrid import safe_speed


def wind_stress_tendency(
    tau_on_face: Float[Array, " ..."],
    rho0: float | Float[Array, " ..."],
    dz_top: float | Float[Array, " ..."],
) -> Float[Array, " ..."]:
    """Momentum tendency from a surface wind stress.

    Converts a dynamic surface stress [N/m^2] (not the kinematic stress
    ``tau / rho0``) into an acceleration of the top layer:

        du_wind = tau / (rho0 * dz_top)

    Parameters
    ----------
    tau_on_face : Float[Array, " ..."]
        Wind-stress component **already interpolated** to the target face
        points (U-points for ``tau_x``, V-points for ``tau_y``) [N/m^2].
    rho0 : float or Float[Array, " ..."]
        Reference density [kg/m^3].
    dz_top : float or Float[Array, " ..."]
        Top-layer thickness at the same face points [m].  Scalar or a
        field broadcastable to ``tau_on_face``.  Must be non-zero
        everywhere — replace dry-cell zeros before calling (e.g.
        ``jnp.where(mask, dz_top, 1.0)``).

    Returns
    -------
    Float[Array, " ..."]
        Wind-stress tendency [m/s^2], same shape as ``tau_on_face``.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from sesmax_param.forcing import wind_stress_tendency
    >>> du = wind_stress_tendency(jnp.array([1025.0]), rho0=1025.0, dz_top=2.0)
    >>> float(du[0])
    0.5
    """
    # du_wind = tau / (rho0 * dz_top)
    return tau_on_face / (rho0 * dz_top)


def bulk_wind_stress(
    wind_x: Float[Array, " ..."],
    wind_y: Float[Array, " ..."],
    drag_coefficient: Float[ArrayLike, " ..."],
    *,
    air_density: float = 1.2,
) -> tuple[Float[Array, " ..."], Float[Array, " ..."]]:
    """The stress of the wind on the water, by the quadratic bulk formula.

        tau = rho_a C |U| U

    Give the wind at 10 m less the surface current for a stress that the
    current feels, which takes energy from the eddies.

    Parameters
    ----------
    wind_x, wind_y : Float[Array, " ..."]
        The components of the wind ``U`` at the same points [m/s].
    drag_coefficient : float or Float[Array, " ..."]
        The dimensionless ``C``, a number or one per point.
    air_density : float
        ``rho_a`` [kg/m^3].

    Returns
    -------
    tuple of Float[Array, " ..."]
        The components of the stress [N/m^2]. Its gradient is finite at rest.

    Examples
    --------
    >>> import jax.numpy as jnp
    >>> from sesmax_param.forcing import bulk_wind_stress
    >>> tau_x, tau_y = bulk_wind_stress(jnp.array(6.0), jnp.array(8.0), 1e-3)
    >>> round(float(tau_x), 4), round(float(tau_y), 4)
    (0.072, 0.096)
    """
    # rho_a C |U|
    rate = air_density * drag_coefficient * safe_speed(wind_x, wind_y)
    return rate * wind_x, rate * wind_y
