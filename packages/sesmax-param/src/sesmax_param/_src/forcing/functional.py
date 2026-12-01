"""Raw functional wind-stress primitive (Layer 0).

A pure, stateless function that computes the core math of surface wind
stress. It mirrors the stencils of :mod:`gridax`: no grid object, no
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

from jaxtyping import Array, Float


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
