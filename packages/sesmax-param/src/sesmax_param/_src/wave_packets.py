"""Directional wave packets in space and time, as a forcing with a prior.

The control of the reduced-order 4D-Var of Le Guillou et al.: for each wavelength λ,
plane waves of a few directions under a cos² taper that is zero past a half width of
(cycles/2) λ, on a lattice one half width apart, each gated in time by cos² windows
over a lifetime τ:

    F(x, t) = ∑_λ ∑_k ∑_a W_ka w((t − t_k)/τ_a)/τ_a φ_a(x),   W_ka ~ N(0, σ_a²)

`functax.basis.local.wave_packets` evaluates φ; the lattice, the lifetimes and the
priors are here.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import einx
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from functax.basis.local import raised_cosine, wave_packets
from jaxtyping import Array, ArrayLike, Float

from sesmax_core.domain import Domain
from sesmax_param._src.basis import (
    BasisForcing,
    SpatialBasis,
    SumForcing,
    TemporalBasis,
)
from sesmax_param._src.priors import Gaussian, with_prior


__all__ = [
    "CosineWindowsInTime",
    "packet_centers",
    "spatial_from_wave_packets",
    "wave_packet_forcing",
]


class CosineWindowsInTime(TemporalBasis):
    """Compact windows in time, cos² over a lifetime, each of unit integral.

    b_k(t) = cos²(π (t − t_k) / (2 τ)) / τ for |t − t_k| < τ, and zero elsewhere. With
    windows τ/2 apart, a coefficient is the amount its packet adds in all, spread over
    2τ. With one lifetime the weights are ``(K,)``; with one per atom they are
    ``(K, M)``, and a `BasisForcing` takes coefficients of that shape. The geometry is
    fixed: `control_filter` and `priors` leave it out.

    Attributes:
        centers: t_k, the centre of each window.
        lifetimes: τ > 0, the half width of the windows, one or one per atom.

    Examples:
        >>> import jax.numpy as jnp
        >>> gate = CosineWindowsInTime(jnp.array([0.0, 1.0, 2.0]), 2.0)
        >>> gate.weights(1.0).round(4).tolist()
        [0.25, 0.5, 0.25]

        One lifetime per atom:

        >>> gate = CosineWindowsInTime(jnp.array([0.0, 1.0]), jnp.array([1.0, 2.0]))
        >>> gate.weights(0.0).round(4).tolist()
        [[1.0, 0.5], [0.0, 0.25]]
    """

    centers: Float[Array, " K"] = eqx.field(converter=jnp.asarray)
    lifetimes: Float[Array, ""] | Float[Array, " M"] = eqx.field(converter=jnp.asarray)

    def weights(self, t: float) -> Float[Array, " K"] | Float[Array, "K M"]:
        """The weight of each window at ``t``, for each atom if they differ."""
        since = t - self.centers
        if self.lifetimes.ndim == 1:
            since = since[:, None]
        return raised_cosine(since / self.lifetimes) / self.lifetimes


def packet_centers(domain: Domain, spacing: float) -> Float[np.ndarray, "location dim"]:
    """A square lattice of centres that covers a box and passes its far edges.

    Along each axis the centres are x_min + i s for i = 0, 1, …, up to but not
    including x_max + s, so every point of the box is less than one spacing from a
    centre on both sides.

    Args:
        domain: The box.
        spacing: s > 0, the distance between centres, in the units of the box.

    Returns:
        The P centres, in the axis order of ``domain.coords``.

    Raises:
        ValueError: If the spacing is not positive.

    Examples:
        >>> from sesmax_core.domain import Domain
        >>> box = Domain(xmin=(0.0,), xmax=(10.0,), dx=(1.0,), Nx=(11,), Lx=(10.0,))
        >>> packet_centers(box, 4.0)[:, 0].tolist()
        [0.0, 4.0, 8.0, 12.0]
    """
    if not spacing > 0.0:
        raise ValueError(f"packet_centers: the spacing must be positive, not {spacing}")
    axes = [
        np.arange(low, high + spacing, spacing)
        for low, high in zip(domain.xmin, domain.xmax, strict=True)
    ]
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, len(axes))


def spatial_from_wave_packets(
    domain: Domain,
    centers: Float[ArrayLike, "location 2"],
    *,
    wavelength: float,
    directions: int = 9,
    cycles: float = 3.5,
    std: ArrayLike = 1.0,
) -> SpatialBasis:
    """Wave packets of one wavelength at given centres, in every direction.

    φ(x) = √2 cos(k · (x − c) − ϑ) ∏_d w((x_d − c_d)/h), with w the taper
    `functax.basis.local.raised_cosine`, h = (cycles/2) λ, wavevectors k of length 2π/λ
    at the angles π j / directions, and ϑ ∈ {0, π/2}, the cosine and the sine packet.
    The factor √2 gives a cosine a mean square of one.

    The atoms run over the centres, then the directions, then the two phases, so there
    are M = P × directions × 2.

    Args:
        domain: The 2D model domain, whose ``coords`` are the evaluation points.
        centers: The P centres c, in the axis order of ``domain.coords``.
        wavelength: λ > 0, in the units of the domain.
        directions: How many directions over the half circle.
        cycles: How many wavelengths the whole width of a packet holds.
        std: The prior standard deviation of a coefficient, one or one per centre.

    Returns:
        A `SpatialBasis` of M atoms.

    Raises:
        ValueError: If the domain is not 2D, or the wavelength is not positive.

    Examples:
        >>> from sesmax_core.domain import Domain
        >>> box = Domain(
        ...     xmin=(0.0, 0.0),
        ...     xmax=(4.0, 4.0),
        ...     dx=(1.0, 1.0),
        ...     Nx=(5, 5),
        ...     Lx=(4.0, 4.0),
        ... )
        >>> packets = spatial_from_wave_packets(
        ...     box, packet_centers(box, 3.5), wavelength=2.0, directions=4
        ... )
        >>> packets.Phi.shape  # 25 points; 9 centres, 4 directions, 2 phases
        (25, 72)
    """
    if domain.ndim != 2:
        raise ValueError(
            f"spatial_from_wave_packets needs a 2D domain; got {domain.ndim}D"
        )
    if not wavelength > 0.0:
        raise ValueError(
            f"spatial_from_wave_packets: the wavelength must be positive, not "
            f"{wavelength}"
        )
    points = domain.coords
    centers = jnp.asarray(centers, dtype=points.dtype)
    angles = np.pi * np.arange(directions) / directions
    # k = 2π/λ (sin θ, cos θ), in the (y, x) order of the coordinates
    waves = (2.0 * np.pi / wavelength) * np.stack([np.sin(angles), np.cos(angles)], -1)
    wavevectors = jnp.asarray(np.repeat(waves, 2, axis=0), points.dtype)
    phases = jnp.asarray(np.tile([0.0, 0.5 * np.pi], directions), points.dtype)
    half_widths = jnp.full(phases.shape, 0.5 * cycles * wavelength, points.dtype)

    def at_one(center: Float[Array, " 2"]) -> Float[Array, "Ngrid shape"]:
        here = jnp.broadcast_to(center, wavevectors.shape)
        return wave_packets(points, here, half_widths, wavevectors, phases=phases)

    # one centre at a time, which keeps the memory near that of Φ
    packets = jax.lax.map(at_one, centers)
    Phi = jnp.sqrt(2.0) * einx.rearrange(
        "location point shape -> point (location shape)", packets
    )
    return SpatialBasis(Phi=Phi, std=_per_atom(std, len(centers), phases.size))


def wave_packet_forcing(
    domain: Domain,
    *,
    wavelengths: Sequence[float],
    lifetime: Callable[[float, Float[Array, "location 2"]], ArrayLike],
    std: Callable[[float, Float[Array, "location 2"]], ArrayLike],
    duration: float,
    start: float = 0.0,
    directions: int = 9,
    cycles: float = 3.5,
    centers: Callable[[float], Float[ArrayLike, "location 2"]] | None = None,
) -> SumForcing:
    """A forcing on wave packets of several wavelengths, with its prior.

    One `BasisForcing` per wavelength λ, whose coefficients are an array ``(K, M)`` of
    windows in time and packets in space, zero to start with, under the prior
    N(0, σ²). `priors` finds them as ``forcings.0.coeffs``, ``forcings.1.coeffs`` and
    so on. The windows of a wavelength sit τ/2 apart, from ``start`` − τ/2 up to, but
    not including, τ/2 past the end, with τ the shortest lifetime of that wavelength.

    With a lifetime per centre that spacing suits the shortest one, so a packet that
    lives longer has more windows over it: the standard deviation of its flux is
    √(τ/τ_min) times larger than σ alone would give, and falls off within τ of the two
    ends. That is the layout of Le Guillou et al.; scale ``std`` by √(τ_min/τ) to undo
    the first.

    The gates integrate to one, so a coefficient has the units of the forced field and
    the forcing has those units per unit of time.

    Args:
        domain: The 2D model domain.
        wavelengths: The wavelengths λ, in the units of the domain.
        lifetime: τ(λ, centres), one lifetime for the wavelength or one per centre, in
            the unit of ``duration``.
        std: σ(λ, centres), the prior standard deviation, one or one per centre.
        duration: The length of the window of time.
        start: Its first time.
        directions: How many directions over the half circle.
        cycles: How many wavelengths the whole width of a packet holds.
        centers: The centres for a spacing, such as a lattice in longitude and
            latitude; ``None`` is `packet_centers`. The spacing is the half width of a
            packet, (cycles/2) λ.

    Returns:
        The sum of the forcings, in the order of ``wavelengths``.

    Raises:
        ValueError: If a lifetime is not positive.

    References:
        Le Guillou, F., Chapron, B. and Rio, M.-H. (2025). VarDyn: dynamical joint
        reconstructions of sea surface height and temperature. Journal of Advances in
        Modeling Earth Systems, 17(4).

    Examples:
        A flux of sea level (m/day) on a box of 400 km, over ten days. Short waves live
        less long and are smaller:

        >>> from sesmax_core.domain import Domain
        >>> box = Domain(
        ...     xmin=(0.0, 0.0),
        ...     xmax=(400.0, 400.0),
        ...     dx=(50.0, 50.0),
        ...     Nx=(9, 9),
        ...     Lx=(400.0, 400.0),
        ... )
        >>> flux = wave_packet_forcing(
        ...     box,
        ...     wavelengths=(150.0, 300.0),
        ...     lifetime=lambda wavelength, centers: (
        ...         5.0 * (wavelength / 300.0) ** 0.5
        ...     ),
        ...     std=lambda wavelength, centers: 0.02 * (wavelength / 300.0) ** 2,
        ...     duration=10.0,
        ... )
        >>> [scale.coeffs.stored.shape for scale in flux.forcings]
        [(8, 162), (6, 72)]
        >>> from sesmax_param.priors import priors
        >>> list(priors(flux))
        ['forcings.0.coeffs', 'forcings.1.coeffs']
    """
    lattice = centers if centers is not None else lambda s: packet_centers(domain, s)

    def of_one(wavelength: float) -> BasisForcing:
        places = jnp.asarray(lattice(0.5 * cycles * wavelength))
        spatial = spatial_from_wave_packets(
            domain,
            places,
            wavelength=wavelength,
            directions=directions,
            cycles=cycles,
            std=std(wavelength, places),
        )
        lifetimes = jnp.asarray(lifetime(wavelength, places), dtype=float)
        shortest = float(jnp.min(lifetimes))
        if not shortest > 0.0:
            raise ValueError(
                f"wave_packet_forcing: the lifetime at the wavelength {wavelength} "
                f"must be positive, not {shortest}"
            )
        # t_k from t₀ − τ/2, in steps of τ/2
        step = 0.5 * shortest
        times = start + np.arange(-step, duration + step, step)
        if lifetimes.ndim == 1:
            lifetimes = _per_atom(lifetimes, len(places), 2 * directions)
        zeros = jnp.zeros((times.size, spatial.std.size), spatial.Phi.dtype)
        return BasisForcing(
            coeffs=with_prior(zeros, Gaussian(zeros, zeros + spatial.std)),
            spatial=spatial,
            temporal=CosineWindowsInTime(jnp.asarray(times), lifetimes),
            grid_shape=tuple(domain.Nx),
        )

    return SumForcing(tuple(of_one(float(each)) for each in wavelengths))


def _per_atom(value: ArrayLike, locations: int, shapes: int) -> Float[Array, " M"]:
    """One value, or one per location, repeated over the atoms at each location."""
    return jnp.repeat(jnp.broadcast_to(jnp.asarray(value), (locations,)), shapes)
