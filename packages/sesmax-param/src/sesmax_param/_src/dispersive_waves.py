"""Covariances of waves that each move at the speed the linear equations give them."""

from __future__ import annotations

import einx
import equinox as eqx
import jax.numpy as jnp
import kernellib as kl
import numpy as np
from jax.core import Tracer
from jaxtyping import Array, Float, ScalarLike


__all__ = ["inertia_gravity_covariance", "rossby_wave_covariance"]


def _waves_of_a_box(
    box: float, shortest: float, name: str
) -> tuple[Float[np.ndarray, "wave 2"], Float[np.ndarray, " wave"]]:
    """κ = 2π n / L up to 2π / ``shortest``, one of each pair ±κ, and how many it is."""
    if not 0.0 < shortest <= box:
        raise ValueError(
            f"{name}: the shortest wave, {shortest}, must be positive and fit the box, "
            f"{box}"
        )
    largest = int(np.floor(box / shortest))
    count = np.arange(-largest, largest + 1)
    along_y, along_x = (each.ravel() for each in np.meshgrid(count, count))
    # κ and −κ are one wave, so half of the plane and the origin hold them all
    half = (along_y > 0) | ((along_y == 0) & (along_x >= 0))
    kept = half & (np.hypot(along_y, along_x) <= box / shortest)
    numbers = np.column_stack([along_y[kept], along_x[kept]])
    copies = np.where(np.any(numbers != 0, axis=1), 2.0, 1.0)
    return 2.0 * np.pi / box * numbers, copies


def _sum_of_waves(
    waves: Float[Array, "wave 2"],
    frequency: Float[Array, " wave"],
    decay: ScalarLike,
    share: Float[Array, " wave"],
    variance: ScalarLike,
) -> kl.AbstractKernel:
    """σ² e^(−|τ|/T) ∑_κ S(κ) cos(κᵀδ − ω(κ) τ) / ∑_κ S(κ) on points (t, y, x)."""
    size = variance * share / einx.sum("[wave]", share)
    # kernellib has the time last
    return kl.LinearModelKernel.from_rates(waves, -1j * frequency - decay, size).select(
        (1, 2, 0)
    )


def rossby_wave_covariance(
    in_space: kl.AbstractStationaryKernel,
    in_time: kl.AbstractKernel,
    *,
    deformation_radius: ScalarLike,
    coriolis_gradient: ScalarLike,
    box: float,
    shortest: float,
    velocity: tuple[ScalarLike, ScalarLike] = (0.0, 0.0),
) -> kl.Product:
    """The covariance of Rossby waves, each of which moves at its own speed.

    With the spectrum S of the covariance in space, the deformation radius L_d and a
    mean current u, the waves κ = (κ_lat, κ_lon) of a box give

        k(δ, τ) = k_t(τ) ∑_κ S(κ) cos(κᵀδ − ω(κ) τ),
        ω(κ) = u ⋅ κ − β κ_lon / (‖κ‖² + L_d⁻²).

    Waves much longer than L_d move at β L_d² to the west, and shorter ones are slower.
    `drifting_covariance` moves all of them at one speed instead, which is this for
    long waves only.

    The waves are slow where L_d is small. At 38° of latitude, with L_d = 24.5 km, one
    of 400 km moves by 0.8 km per day, and the term does not help there. At 15°, with
    L_d = 60 km, it moves by 3.6 km per day, and the longest by almost 7.

    **On real tracks it hardly changed the maps** where three or four nadir altimeters
    see the region. The error on a satellite left out went from 3.490 to 3.493 cm in the
    North Pacific gyre, from 2.996 to 2.982 cm in the South Atlantic gyre and from 6.940
    to 6.943 cm in the Gulf Stream (sesmax issue 549). Fewer satellites and forecasts,
    where the motion has to fill longer gaps, were not tried.

    The sum repeats after ``box``, so take a box larger than the region, plus a few of
    the scales of ``in_space``, plus the way that the waves and the current go in the
    longest lag. The cost of a matrix grows with the number of waves, about
    (π/2) (box / shortest)². The variance is that of ``in_space`` whatever is cut off,
    so a ``shortest`` that is too long makes the field too smooth, not too low.

    Args:
        in_space: The covariance on (y, x) at one time, a kernel of kernellib with a
            spectral density and a variance, such as `kernellib.RBF` or a Matérn.
        in_time: k_t, how long a wave lasts, a kernel on a single column in days.
        deformation_radius: L_d in km.
        coriolis_gradient: β in 1/(km day): 2.28e-11 cos(latitude) 1/(m s), times
            8.64e7.
        box: The size of the periodic box in km. It fixes the wavenumbers, so it cannot
            be fitted.
        shortest: The shortest wavelength in km. For an RBF about 1.5 of its scale is
            enough. A Matérn has many short waves and needs a much shorter one, so
            compare the result at one time with ``in_space``. It cannot be fitted.
        velocity: The mean current (north, east) in km per day. It does what
            `drifting_covariance` does, and keeps the kernel stationary.

    Returns:
        k, a stationary kernel on points (t, y, x) in days and km.

    Raises:
        ValueError: If ``shortest`` is not between zero and ``box``.

    References:
        Gill, A. E. (1982). Atmosphere-Ocean Dynamics, chapter 12. Academic Press.

    Examples:
        At 15° with L_d = 60 km, wide eddies are 6.8 km to the west a day later:

        >>> import jax.numpy as jnp
        >>> import kernellib as kl
        >>> waves = rossby_wave_covariance(
        ...     kl.RBF(lengthscale=400.0),
        ...     kl.RBF(lengthscale=1000.0),
        ...     deformation_radius=60.0,
        ...     coriolis_gradient=1.9e-3,
        ...     box=6000.0,
        ...     shortest=800.0,
        ... )
        >>> later = jnp.array([[60.0, 0.0, -400.0], [60.0, 0.0, 400.0]])
        >>> print(waves(jnp.zeros((1, 3)), later).round(1))
        [[1.  0.1]]
    """
    lattice, copies = _waves_of_a_box(box, shortest, "rossby_wave_covariance")
    waves = jnp.asarray(lattice, dtype=float)
    north, east = einx.id("wave d -> d wave", waves)
    # ω = u ⋅ κ − β κ_lon / (‖κ‖² + L_d⁻²)
    frequency = velocity[0] * north + velocity[1] * east
    frequency = frequency - coriolis_gradient * east / (
        north**2 + east**2 + deformation_radius**-2
    )
    # the waves fade by k_t alone
    share = copies * in_space.spectral_density(waves)
    moving = _sum_of_waves(waves, frequency, 0.0, share, in_space.variance)
    return moving * in_time.select((0,))


def inertia_gravity_covariance(
    *,
    wave_speed: ScalarLike,
    coriolis_parameter: ScalarLike,
    period: ScalarLike,
    std: ScalarLike,
    spread: ScalarLike,
    lifetime: ScalarLike,
    box: float,
    shortest: float | None = None,
) -> kl.AbstractKernel:
    """The covariance of the sea level of internal tides, waves of one period.

    Linear shallow water on an f-plane, with the speed c of the first baroclinic wave,
    has a slow balanced flow and, at every wavenumber, two inertia-gravity waves,

        ω(κ) = ± √(f₀² + c² ‖κ‖²).

    A tide of period P has ω = 2π / P, so its wavenumbers lie near a ring of radius
    κ_P = √((2π/P)² − f₀²) / c, and

        k(δ, τ) = σ² e^(−|τ|/T) ∑_κ S(κ) cos(κᵀδ − ω(κ) τ),
        S(κ) ∝ exp(−(‖κ‖ − κ_P)² / (2 (w κ_P)²)),

    with both signs of ω and all directions alike. Add it to any covariance of eddies,
    and map those alone as the ``target_kernel`` of ``optimal_interpolation``. The tide
    then stays out of the map.

    **The times need their hours.** A tide turns almost twice a day, so day numbers put
    every point of a day at one phase.

    **The width of the ring costs memory.** The waves of a ring have slightly different
    frequencies, so together they lose their phase after about 1/(w c² κ_P² / ω) days:
    2 days for the lunar tide at mid-latitudes and w = 0.08, whatever T is. A tide that
    keeps its phase for weeks needs a narrow ring, and that a large box: the crests of
    a ring line up over about 1/(w κ_P), 860 km for w = 0.03.

    **The waves cross a small box.** They repeat after ``box``, and the energy of the
    lunar tide moves at c² κ_P / ω, 173 km per day. So take a box larger than the
    region plus the way it goes while it lasts, and several times 1/(w κ_P). In a test
    with w = 0.03 and lags of up to 21 days, a box of 1536 km gave a covariance that was
    wrong by as much as its own size, and one of 5000 km by 3 % of that.

    **It did not improve maps from corrected nadir tracks.** The tracks of DUACS come
    with a predicted internal tide taken out. The error on a satellite left out stayed
    within 0.003 cm in the North Pacific gyre with Hawaii, in the South Atlantic gyre
    and in the Gulf Stream. With the predicted tide put back near Hawaii, the map got
    worse by 0.022 cm, and this kernel won half of that back (sesmax issue 569). Wide
    swaths were not tried.

    **A satellite may see a tide as a slow signal**, if it returns at almost one phase.
    Then the data cannot tell it from eddies, which shows in the variance of the parts.

    Args:
        wave_speed: c in km per day.
        coriolis_parameter: f₀ in 1/day: that in 1/s, times 86 400. Its sign does not
            matter.
        period: P in days, 12.42 / 24 for the lunar tide.
        std: σ, the standard deviation of the sea level.
        spread: w, the width of the ring over its radius.
        lifetime: T, how long a wave keeps its phase, in days.
        box: The size of the periodic box in km. It fixes the wavenumbers, so it cannot
            be fitted. The cost of a matrix grows with their number, about
            π (box / shortest)² for the two signs of ω.
        shortest: The shortest wavelength in km, or ``None`` for the ring out to four of
            its widths. It cannot be fitted, and has to be given to fit any of
            ``wave_speed``, ``coriolis_parameter``, ``period`` and ``spread``.

    Returns:
        k, a stationary kernel on points (t, y, x) in days and km.

    Raises:
        ValueError: If ``shortest`` is not between zero and ``box``, or is ``None``
            under ``jit`` or ``grad``.
        EquinoxRuntimeError: If the period is longer than 2π / |f₀|. Such a tide does
            not travel as a wave: for the lunar tide that is beyond 74.5° of latitude.

    References:
        Gill, A. E. (1982). Atmosphere-Ocean Dynamics, chapters 7 and 8. Academic Press.

    Examples:
        Two points half a wavelength of 162 km apart, and half a period apart at one
        place, are on opposite sides of a crest:

        >>> import jax.numpy as jnp
        >>> tide = inertia_gravity_covariance(
        ...     wave_speed=2.7 * 86.4,
        ...     coriolis_parameter=9.4e-5 * 86400.0,
        ...     period=12.42 / 24.0,
        ...     std=1.0,
        ...     spread=0.02,
        ...     lifetime=15.0,
        ...     box=1536.0,
        ... )
        >>> half = jnp.array([[0.0, 0.0, 0.0], [12.42 / 48.0, 0.0, 0.0]])
        >>> print(tide(jnp.zeros((1, 3)), half).round(1))
        [[ 1. -1.]]
    """
    name = "inertia_gravity_covariance"
    of_tide = 2.0 * jnp.pi / jnp.asarray(period, dtype=float)
    # κ_P = √(ω² − f₀²) / c
    square = eqx.error_if(
        of_tide**2 - coriolis_parameter**2,
        of_tide <= jnp.abs(coriolis_parameter),
        f"{name}: the period is longer than 2π / |f₀|, and such a tide is no wave",
    )
    ring = jnp.sqrt(square) / wave_speed
    if shortest is None:
        edge = ring * (1.0 + 4.0 * spread)
        if isinstance(edge, Tracer):
            raise ValueError(f"{name}: give the shortest wavelength under a transform")
        shortest = float(2.0 * jnp.pi / edge)
    lattice, copies = _waves_of_a_box(box, shortest, name)
    # a level that is the same everywhere is no tide, and it is the one single wave
    lattice, copies = lattice[copies > 1.0], copies[copies > 1.0]
    waves = jnp.asarray(lattice, dtype=float)
    size = jnp.sqrt(einx.sum("wave [d]", waves**2))
    # S(κ) ∝ exp(−(‖κ‖ − κ_P)² / (2 (w κ_P)²))
    share = copies * jnp.exp(-0.5 * ((size - ring) / (spread * ring)) ** 2)
    # ω = √(f₀² + c² ‖κ‖²)
    frequency = jnp.sqrt(coriolis_parameter**2 + (wave_speed * size) ** 2)
    # the two signs of ω, each with half of the variance
    return _sum_of_waves(
        jnp.concatenate([waves, waves]),
        jnp.concatenate([frequency, -frequency]),
        1.0 / lifetime,
        jnp.concatenate([share, share]),
        jnp.asarray(std, dtype=float) ** 2,
    )
