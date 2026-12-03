"""Reduced-order forcing presets named after ocean fields.

Each preset is a forcing g(t) = Φ (c ⊙ w(t)): a spatial basis Φ of M modes on the
grid, coefficients c that start at zero and are the only control, and a temporal
gate w(t), constant in time unless time windows are given. The constructors they
call are in :mod:`sesmax_param.basis`; the presets came from somax 9cb19b3
(``somax/_src/core/forcing_bank.py``).
"""

from __future__ import annotations

import jax.numpy as jnp
from jaxtyping import Array, Float

from sesmax_core.domain import Domain
from sesmax_param import (
    BasisForcing,
    ConstantInTime,
    SpatialBasis,
    TemporalBasis,
    VectorBasisForcing,
    spatial_from_divfree,
    spatial_from_fourier,
    spatial_from_gabor,
    spatial_from_rbf,
    tile_in_time,
)


#: ``(centres, widths)`` of the Gaussian time windows of a temporal gate.
Windows = tuple[Float[Array, " window"], Float[Array, " window"]]


def _gated(
    spatial: SpatialBasis, grid_shape: tuple[int, ...], windows: Windows | None
) -> BasisForcing:
    """Φ (c ⊙ w(t)) with c = 0, constant in time or tiled over the windows."""
    if windows is None:
        num_modes = spatial.Phi.shape[1]
        temporal: TemporalBasis = ConstantInTime(m=num_modes)
    else:
        centres, widths = windows
        spatial, temporal = tile_in_time(spatial, centres, widths)
    num_modes = spatial.Phi.shape[1]
    coefficients = jnp.zeros(num_modes)
    return BasisForcing(
        coeffs=coefficients,
        spatial=spatial,
        temporal=temporal,
        grid_shape=grid_shape,
    )


def ssh_geostrophic(
    domain: Domain,
    *,
    n_scales: int = 6,
    base_scale: float = 20e3,
    slope: float = 4.0,
    amplitude: float = 2e-6,
    oversample: float = 1.0,
    windows: Windows | None = None,
) -> BasisForcing:
    """SSH geostrophic preset: a radial-Gabor frame with a wavenumber-law prior.

    The overcomplete multiscale Gabor frame is the workhorse behind sea-surface
    -height mapping; the prior follows the steep mesoscale wavenumber law
    σₘ² ∝ κₘ^(−s), with κₘ the wavenumber of mode m and the slope s near four.
    By default the forcing is
    constant in time (the static-coefficient case that the existing ``jax.grad``
    parameter path handles); pass ``windows`` to spread it over Gaussian time
    windows for the time-distributed (weak-constraint) case.

    Args:
        domain: The model domain.
        n_scales: Number of dyadic scales in the frame.
        base_scale: Finest envelope scale L₀ (in domain units).
        slope: Spectral slope s of the wavenumber prior law.
        amplitude: Overall prior variance scale.
        oversample: Centre density per scale.
        windows: Optional ``(centers, widths)`` for the temporal gate; ``None``
            keeps the forcing constant in time.

    Returns:
        A :class:`~sesmax_param.BasisForcing` with zero initial
        coefficients, ready to drop into a model RHS via
        :class:`~sesmax_core.ForcingTerm`.

    Examples:
        A static forcing is zero on the grid until its coefficients move:

        >>> from sesmax_core.domain import Domain
        >>> domain = Domain(
        ...     xmin=(0.0, 0.0),
        ...     xmax=(1.0, 1.0),
        ...     dx=(0.25, 1 / 6),
        ...     Nx=(5, 7),
        ...     Lx=(1.0, 1.0),
        ... )
        >>> forcing = ssh_geostrophic(domain, n_scales=2, base_scale=0.25)
        >>> forcing(0.0).shape
        (5, 7)
        >>> float(abs(forcing(0.0)).max())
        0.0

        Two time windows double the coefficients, one block per window:

        >>> import jax.numpy as jnp
        >>> windows = (jnp.array([0.0, 5.0]), jnp.array([1.0, 1.0]))
        >>> windowed = ssh_geostrophic(
        ...     domain, n_scales=2, base_scale=0.25, windows=windows
        ... )
        >>> windowed.coeffs.shape[0] == 2 * forcing.coeffs.shape[0]
        True
    """
    spatial = spatial_from_gabor(
        domain,
        n_scales=n_scales,
        base_scale=base_scale,
        slope=slope,
        amplitude=amplitude,
        oversample=oversample,
    )
    return _gated(spatial, tuple(domain.Nx), windows)


def sss_coastal(
    domain: Domain,
    centers: Float[Array, "atom coordinate"],
    widths: Float[Array, " atom"],
    *,
    kernel: str = "wendland_c2",
    std: Float[Array, " atom"] | float = 1.0,
    windows: Windows | None = None,
) -> BasisForcing:
    """Coastal SSS preset: placeable radial atoms with a prescribed prior.

    Sea-surface-salinity forcing localised where the physics is — radial atoms
    placed at coastlines / river mouths rather than spread over the open ocean.
    Uses a compactly supported Wendland kernel by default so each atom is
    exactly zero past its width. As with :func:`ssh_geostrophic`, ``windows``
    switches from the constant-in-time to the time-distributed regime.

    Args:
        domain: The model domain.
        centers: Atom centres, one row per atom (river mouths, say).
        widths: The width of each atom.
        kernel: Radial kernel name (compact-support Wendland by default).
        std: Prescribed per-centre prior std; a scalar is broadcast.
        windows: Optional ``(centers, widths)`` for the temporal gate.

    Returns:
        A :class:`~sesmax_param.BasisForcing` over the placed atoms.

    Examples:
        Two atoms in opposite corners, each with its own coefficient:

        >>> import jax.numpy as jnp
        >>> from sesmax_core.domain import Domain
        >>> domain = Domain(
        ...     xmin=(0.0, 0.0),
        ...     xmax=(1.0, 1.0),
        ...     dx=(0.25, 1 / 6),
        ...     Nx=(5, 7),
        ...     Lx=(1.0, 1.0),
        ... )
        >>> centers = jnp.array([[0.1, 0.1], [0.9, 0.9]])
        >>> forcing = sss_coastal(domain, centers, jnp.array([0.2, 0.2]), std=2.0)
        >>> forcing.coeffs.shape
        (2,)
        >>> forcing(0.0).shape
        (5, 7)
    """
    spatial = spatial_from_rbf(domain, centers, widths, kernel=kernel, std=std)
    return _gated(spatial, tuple(domain.Nx), windows)


def sst_frontal(
    domain: Domain,
    *,
    num_basis_per_dim: int | tuple[int, ...] = 12,
    length_scale: float = 1.0,
    nu: float = 1.5,
    variance: float = 1.0,
    windows: Windows | None = None,
) -> BasisForcing:
    """SST preset: a smooth Matérn (HSGP) field over the box-Laplacian eigenbasis.

    A principled smooth-field prior for sea-surface temperature: the box
    eigenbasis weighted by the Matérn spectral density. Constant in time by
    default; pass ``windows`` for the time-distributed regime.

    Args:
        domain: The model domain.
        num_basis_per_dim: Per-axis number of 1D modes.
        length_scale: Matérn length scale ℓ.
        nu: Matérn smoothness.
        variance: Marginal variance σ².
        windows: Optional ``(centers, widths)`` Gaussian temporal gate.

    Returns:
        A :class:`~sesmax_param.BasisForcing`.

    Examples:
        Four modes a side give sixteen coefficients, all zero at the start:

        >>> from sesmax_core.domain import Domain
        >>> domain = Domain(
        ...     xmin=(0.0, 0.0),
        ...     xmax=(1.0, 1.0),
        ...     dx=(0.25, 1 / 6),
        ...     Nx=(5, 7),
        ...     Lx=(1.0, 1.0),
        ... )
        >>> forcing = sst_frontal(domain, num_basis_per_dim=4, length_scale=0.3)
        >>> forcing.coeffs.shape
        (16,)
        >>> forcing(0.0).shape
        (5, 7)
    """
    spatial = spatial_from_fourier(
        domain,
        num_basis_per_dim=num_basis_per_dim,
        length_scale=length_scale,
        nu=nu,
        variance=variance,
    )
    return _gated(spatial, tuple(domain.Nx), windows)


def geostrophic_currents(
    domain: Domain,
    *,
    num_basis_per_dim: int | tuple[int, ...] = 8,
    length_scale: float = 1.0,
    nu: float = 1.5,
    variance: float = 1.0,
) -> VectorBasisForcing:
    """Vector preset: incompressible (u, v) current-error forcing, ∇ · g = 0.

    A divergence-free velocity frame (functax ``divfree_basis``) with a Matérn
    kinetic-energy prior, constant in time. Lift it onto a model's velocity
    components with ``ForcingTerm(forcing, place=add_vector_to(velocities))``, where
    ``velocities = ("zonal_velocity", "meridional_velocity")``.

    Args:
        domain: A 2D model domain.
        num_basis_per_dim: Per-axis number of 1D stream-function modes.
        length_scale: Matérn length scale ℓ of the prior.
        nu: Matérn smoothness of the prior.
        variance: Marginal variance σ² of the prior.

    Returns:
        A :class:`~sesmax_param.VectorBasisForcing` with zero initial
        coefficients.

    Examples:
        One coefficient per stream-function mode, and a field per component:

        >>> from sesmax_core.domain import Domain
        >>> domain = Domain(
        ...     xmin=(0.0, 0.0),
        ...     xmax=(1.0, 1.0),
        ...     dx=(0.25, 1 / 6),
        ...     Nx=(5, 7),
        ...     Lx=(1.0, 1.0),
        ... )
        >>> forcing = geostrophic_currents(domain, num_basis_per_dim=3)
        >>> forcing.coeffs.shape
        (9,)
        >>> type(forcing).__name__
        'VectorBasisForcing'
    """
    spatial = spatial_from_divfree(
        domain,
        num_basis_per_dim=num_basis_per_dim,
        length_scale=length_scale,
        nu=nu,
        variance=variance,
    )
    num_modes = spatial.Phi.shape[1]
    coefficients = jnp.zeros(num_modes)
    temporal = ConstantInTime(m=num_modes)
    return VectorBasisForcing(
        coeffs=coefficients,
        spatial=spatial,
        temporal=temporal,
        grid_shape=tuple(domain.Nx),
    )
