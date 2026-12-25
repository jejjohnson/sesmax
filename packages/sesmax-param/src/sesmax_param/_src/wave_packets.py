"""Directional wave packets in space and time, as a forcing or a covariance.

The control of the reduced-order 4D-Var of Le Guillou et al.: for each wavelength λ,
plane waves of a few directions under a cos² taper that is zero past a half width of
(cycles/2) λ, on a lattice one half width apart, each gated in time by cos² windows
over a lifetime τ:

    F(x, t) = ∑_λ ∑_k ∑_a W_ka w((t − t_k)/τ_a)/τ_a φ_a(x),   W_ka ~ N(0, σ_a²)

`functax.basis.local.wave_packets` evaluates φ; the lattice, the lifetimes and the
priors are here. The same packets as a field, not a rate, are the basis of MIOST
(Ubelmann et al.), and `wave_packet_covariance` is the covariance they give the field.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import NamedTuple

import einx
import equinox as eqx
import jax
import jax.numpy as jnp
import kernellib as kl
import numpy as np
from functax.basis.features import rff_forward
from functax.basis.local import raised_cosine, wave_packets
from jaxtyping import Array, ArrayLike, Float
from scipy.optimize import nnls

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
    "PacketStatistics",
    "packet_centers",
    "spatial_from_wave_packets",
    "wave_packet_covariance",
    "wave_packet_forcing",
    "wave_packet_statistics",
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
    waves = _wavevectors(wavelength, directions)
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
        shortest = _shortest(lifetimes, wavelength)
        times = _window_centers(start, duration, shortest)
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


class _Waves(eqx.Module):
    """√2 cos(k_j · x) and √2 sin(k_j · x): features of 2 ∑_j cos(k_j · (x − x′))."""

    wavevectors: Float[Array, "direction 2"]

    def __call__(self, point: Float[Array, " 3"]) -> Float[Array, " wave"]:
        """The waves at one point (t, y, x)."""
        count = len(self.wavevectors)
        # functax divides the features by √count
        scale = jnp.sqrt(2.0 * count)
        return scale * rff_forward(self.wavevectors.T, 1.0, count, point[1:])


class _Envelopes(eqx.Module):
    """ψ_ck(s) = σ_c w((t − t_k)/τ_c) ∏_d w((x_d − c_d)/h), for one wavelength."""

    centers: Float[Array, "location 2"]
    half_width: Float[Array, ""]
    std: Float[Array, " location"]
    lifetimes: Float[Array, " location"]
    times: Float[Array, " window"]

    def __call__(self, point: Float[Array, " 3"]) -> Float[Array, " envelope"]:
        """The envelopes at one point (t, y, x)."""
        apart = (point[1:] - self.centers) / self.half_width
        across = self.std * jnp.prod(raised_cosine(apart), axis=-1)
        since = einx.divide(
            "window, location -> window location", point[0] - self.times, self.lifetimes
        )
        return einx.multiply(
            "location, window location -> (window location)",
            across,
            raised_cosine(since),
        )


class _Tapers(eqx.Module):
    """σ_c ∏_d w((x_d − c_d)/h), for one wavelength."""

    centers: Float[Array, "location 2"]
    half_width: Float[Array, ""]
    std: Float[Array, " location"]

    def __call__(self, point: Float[Array, " 3"]) -> Float[Array, " location"]:
        """The tapers at one point (t, y, x)."""
        apart = (point[1:] - self.centers) / self.half_width
        return self.std * jnp.prod(raised_cosine(apart), axis=-1)


class _Windows(eqx.Module):
    """w((t − t_k)/τ), for one lifetime."""

    lifetime: Float[Array, ""]
    times: Float[Array, " window"]

    def __call__(self, point: Float[Array, " 3"]) -> Float[Array, " window"]:
        """The windows at one point (t, y, x)."""
        return raised_cosine((point[0] - self.times) / self.lifetime)


def wave_packet_covariance(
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
    shortest: Callable[[float], float] | None = None,
) -> kl.AbstractKernel:
    """The covariance of a field made of the packets of `wave_packet_forcing`.

    With independent amplitudes of standard deviation σ_a, the field
    f(x, t) = ∑_λ ∑_k ∑_a W_ka w((t − t_k)/τ_a) φ_a(x) has the covariance

        k(s, s′) = ∑_λ ∑_j 2 cos(k_j · (x − x′)) ∑_c ∑_k ψ_ck(s) ψ_ck(s′),
        ψ_ck(s) = σ_c w((t − t_k)/τ_c) ∏_d w((x_d − c_d)/h),

    because the cosine and the sine packet of a direction j and a centre c make a wave
    that depends on x − x′ alone. For each wavelength it is the product of two
    `kernellib.FeatureKernel`, of the waves and of the envelopes ψ. So an estimate
    from N points solves an N × N system and never holds the amplitudes, which are
    many times more.

    The layout is the same, but the gates in time are the taper itself, one at their
    centre, so σ is the standard deviation of an amplitude in the units of the field.
    Optimal interpolation under this covariance is MIOST: the map is the one that the
    fit of the amplitudes by least squares gives.

    The windows start τ/2 before the first time and stop short of τ/2 past the last, so
    a field near the end has one window less over it and a prior variance about a sixth
    smaller. Give a ``duration`` one lifetime longer where that matters.

    With one lifetime per wavelength the sum over c and k is a product of a sum over
    places and one over windows, so the features are P + K and not P K. The cost of a
    call still grows with the number of windows, so build one covariance per window of
    a long series, with its ``start`` and ``duration``.

    To fit σ and τ by gradient, give ``shortest``: the number of windows depends on
    the shortest lifetime, which has no value inside ``jit`` or ``grad``. The windows
    are then half of ``shortest`` apart whatever τ is, so the variance of the field
    grows as σ² τ / ``shortest``, and σ is no longer that of `wave_packet_statistics`.
    They also reach only half of ``shortest`` past the two ends, where a longer τ has
    too few of them: start one longest τ early, and end one late.

    Args:
        domain: The 2D box that the packets cover.
        wavelengths: The wavelengths λ, in the units of the domain.
        lifetime: τ(λ, centres), one lifetime for the wavelength or one per centre, in
            the unit of ``duration``.
        std: σ(λ, centres), the standard deviation of an amplitude, one or one per
            centre.
        duration: The length of the window of time.
        start: Its first time.
        directions: How many directions over the half circle.
        cycles: How many wavelengths the whole width of a packet holds.
        centers: The centres for a spacing, or ``None`` for `packet_centers`.
        shortest: The shortest lifetime of a wavelength that the windows allow for, a
            plain number, or ``None`` for the smallest of ``lifetime``.

    Returns:
        k, a kernel on points (t, y, x).

    Raises:
        ValueError: If there is no wavelength, or one of them or a lifetime is not
            positive.
        RuntimeError: If a lifetime is below ``shortest``, which would leave
            times that no window covers well.

    References:
        Ubelmann, C., Dibarboure, G., Gaultier, L., Ponte, A., Ardhuin, F., Ballarotta,
        M. and Faugère, Y. (2021). Reconstructing ocean surface current combining
        altimetry and future spaceborne Doppler data. Journal of Geophysical Research:
        Oceans, 126.

    Examples:
        >>> import jax.numpy as jnp
        >>> from sesmax_core.domain import Domain
        >>> box = Domain(
        ...     xmin=(0.0, 0.0),
        ...     xmax=(400.0, 400.0),
        ...     dx=(50.0, 50.0),
        ...     Nx=(9, 9),
        ...     Lx=(400.0, 400.0),
        ... )
        >>> covariance = wave_packet_covariance(
        ...     box,
        ...     wavelengths=(200.0,),
        ...     lifetime=lambda wavelength, centers: 5.0,
        ...     std=lambda wavelength, centers: 0.05,
        ...     duration=10.0,
        ... )
        >>> points = jnp.array([[5.0, 200.0, 200.0], [5.0, 200.0, 300.0]])
        >>> k = covariance(points, points)
        >>> bool(k[0, 1] < 0.0 < k[0, 0])  # half a wavelength apart
        True
    """
    lattice = centers if centers is not None else lambda s: packet_centers(domain, s)

    def of_one(wavelength: float) -> kl.AbstractKernel:
        if not wavelength > 0.0:
            raise ValueError(
                f"wave_packet_covariance: the wavelength must be positive, not "
                f"{wavelength}"
            )
        half_width = 0.5 * cycles * wavelength
        places = jnp.asarray(lattice(half_width), dtype=float)
        given = lifetime(wavelength, places)
        lifetimes = jnp.asarray(given, dtype=float)
        if shortest is None:
            least = _shortest(given, wavelength)
        else:
            least = _shortest(shortest(wavelength), wavelength)
            lifetimes = eqx.error_if(
                lifetimes,
                ~jnp.all(lifetimes >= least),
                "wave_packet_covariance: a lifetime is below `shortest`",
            )
        waves = _Waves(jnp.asarray(_wavevectors(wavelength, directions)))
        sizes = _per_atom(std(wavelength, places), len(places), 1)
        times = jnp.asarray(_window_centers(start, duration, least))
        if lifetimes.ndim == 0:
            tapers = _Tapers(places, jnp.asarray(half_width), sizes)
            return (
                kl.FeatureKernel(waves)
                * kl.FeatureKernel(tapers)
                * kl.FeatureKernel(_Windows(lifetimes, times))
            )
        envelopes = _Envelopes(
            centers=places,
            half_width=jnp.asarray(half_width),
            std=sizes,
            lifetimes=_per_atom(lifetimes, len(places), 1),
            times=times,
        )
        return kl.FeatureKernel(waves) * kl.FeatureKernel(envelopes)

    if not wavelengths:
        raise ValueError("wave_packet_covariance: wavelengths must not be empty")
    return kl.Sum(*(of_one(float(each)) for each in wavelengths))


class PacketStatistics(NamedTuple):
    """What `wave_packet_statistics` finds, one value per wavelength.

    Attributes:
        std: σ, the standard deviation of an amplitude, in the units of the maps.
        lifetimes: τ, in the unit of the interval between the maps.
    """

    std: Float[np.ndarray, " scale"]
    lifetimes: Float[np.ndarray, " scale"]


def wave_packet_statistics(
    domain: Domain,
    maps: Float[ArrayLike, "time y x"],
    interval: float,
    *,
    wavelengths: Sequence[float],
    directions: int = 9,
    cycles: float = 3.5,
) -> PacketStatistics:
    """The σ and τ of the packets of each wavelength that a series of maps shows.

    With c_j(t) = Φ_jᵀ f(t), the maps seen by the packets of the wavelength j,

        mean_t ‖c_j‖² = (3/2) ∑_k ‖Φ_jᵀ Φ_k‖_F² σ_k²

    for a field drawn from `wave_packet_covariance`, because cos⁴ gates τ/2 apart add
    up to 3/2 on average. The σ_k² ≥ 0 are its least-squares solution, on relative
    errors, since the variance of the sea level falls by orders of magnitude from long
    waves to short. The matrix holds what packets of one wavelength see of another and
    what the edges of the box cut off.

    The products at a lag ℓ between two maps mix in the same way, with σ_k² r(ℓ/τ_k) in
    place of σ_k², and r is one half at the lag 0.641 τ for cos² gates of half width τ.
    That lag gives the lifetime.

    The two are the ``std`` and ``lifetime`` of `wave_packet_covariance`. For
    `wave_packet_forcing` give it maps of the rate, such as what a model leaves out
    in a day, and take ``std`` × ``lifetimes``, because its gates are divided by τ.

    The mean of the field is zero, so subtract a mean first if there is one. Waves
    longer than the box look alike in it, so their σ are uncertain one by one.

    Args:
        domain: The 2D box of the maps.
        maps: The field at times one ``interval`` apart, (T, Ny, Nx).
        interval: The time between two maps.
        wavelengths: The wavelengths λ, in the units of the domain.
        directions: How many directions over the half circle.
        cycles: How many wavelengths the whole width of a packet holds.

    Returns:
        σ and τ of each wavelength. One whose variance the others explain has σ = 0,
        and its lifetime is not a number.

    Raises:
        ValueError: If the maps are not on the domain, or a wavelength stays correlated
            above one half over half of the series, which is then too short.

    Examples:
        >>> import numpy as np
        >>> from sesmax_core.domain import Domain
        >>> box = Domain(
        ...     xmin=(0.0, 0.0),
        ...     xmax=(400.0, 400.0),
        ...     dx=(50.0, 50.0),
        ...     Nx=(9, 9),
        ...     Lx=(400.0, 400.0),
        ... )
        >>> maps = np.random.default_rng(0).normal(size=(40, 9, 9))
        >>> found = wave_packet_statistics(
        ...     box, maps, 1.0, wavelengths=(150.0, 300.0)
        ... )
        >>> (
        ...     found.std.shape,
        ...     bool(found.lifetimes.max() < 1.0),
        ... )  # noise forgets at once
        ((2,), True)
    """
    series = np.asarray(maps, dtype=float)
    if series.ndim != 3 or series.shape[1:] != tuple(domain.Nx):
        raise ValueError(
            f"wave_packet_statistics: the maps have the shape {series.shape}, not "
            f"(time, {', '.join(str(size) for size in domain.Nx)})"
        )
    fields = series.reshape(len(series), -1)
    scales = [float(each) for each in wavelengths]
    packets = [
        np.asarray(
            spatial_from_wave_packets(
                domain,
                packet_centers(domain, 0.5 * cycles * each),
                wavelength=each,
                directions=directions,
                cycles=cycles,
            ).Phi
        )
        for each in scales
    ]
    seen = [fields @ each for each in packets]

    def product(lag: int) -> Float[np.ndarray, " scale"]:
        """mean_t c_j(t) · c_j(t + ℓ), for each wavelength j."""
        last = len(series) - lag
        return np.array(
            [np.mean(np.sum(each[:last] * each[lag:], axis=1)) for each in seen]
        )

    power = product(0)
    if not power.all():
        raise ValueError("wave_packet_statistics: the maps are zero")
    mixing = 1.5 * np.array(
        [[np.sum((one.T @ other) ** 2) for other in packets] for one in packets]
    )
    # rows relative to what is seen, and columns of size one, against round-off
    relative = mixing / power[:, None]
    sizes = np.linalg.norm(relative, axis=0)

    def unmixed(lag: int) -> Float[np.ndarray, " scale"]:
        """σ_k² r(ℓ/τ_k), for each wavelength k."""
        return nnls(relative / sizes, product(lag) / power)[0] / sizes

    variances = unmixed(0)
    present = variances > 0.0
    halves = np.full(len(scales), np.nan)
    before = np.ones(len(scales))
    for lag in range(1, len(series) // 2 + 1):
        after = unmixed(lag) / np.where(present, variances, 1.0)
        falls = present & np.isnan(halves) & (after < 0.5)
        halves[falls] = lag - 1 + (before[falls] - 0.5) / (before - after)[falls]
        if not np.isnan(halves[present]).any():
            break
        before = after
    else:
        slow = np.asarray(scales)[present & np.isnan(halves)].tolist()
        raise ValueError(
            f"wave_packet_statistics: the wavelengths {slow} stay correlated over half "
            f"of the {len(series)} maps; give a longer series"
        )
    return PacketStatistics(np.sqrt(variances), interval * halves / _HALF_LAG)


# s with r(s) = 1/2, where r is the autocorrelation of cos²(π t/2) on |t| < 1:
# r(s) = [(2 − s)(2 + cos πs)/8 + 3 sin(πs)/(8π)] / (3/4)
_HALF_LAG = 0.640742


def _wavevectors(
    wavelength: float, directions: int
) -> Float[np.ndarray, "direction 2"]:
    """k = 2π/λ (sin θ, cos θ), in the (y, x) order of the coordinates."""
    angles = np.pi * np.arange(directions) / directions
    return (2.0 * np.pi / wavelength) * np.stack([np.sin(angles), np.cos(angles)], -1)


def _shortest(lifetimes: ArrayLike, wavelength: float) -> float:
    """The shortest lifetime τ of a wavelength.

    Raises:
        ValueError: If it is not positive.
    """
    # numpy, so that plain numbers keep a value inside jit
    shortest = float(np.min(lifetimes))
    if not shortest > 0.0:
        raise ValueError(
            f"the lifetime at the wavelength {wavelength} must be positive, not "
            f"{shortest}"
        )
    return shortest


def _window_centers(
    start: float, duration: float, lifetime: float
) -> Float[np.ndarray, " window"]:
    """t_k from t₀ − τ/2, in steps of τ/2, up to τ/2 past the end."""
    step = 0.5 * lifetime
    return start + np.arange(-step, duration + step, step)


def _per_atom(value: ArrayLike, locations: int, shapes: int) -> Float[Array, " M"]:
    """One value, or one per location, repeated over the atoms at each location."""
    return jnp.repeat(jnp.broadcast_to(jnp.asarray(value), (locations,)), shapes)
