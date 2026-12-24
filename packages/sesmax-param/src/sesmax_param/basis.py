"""Reduced-order forcing: a few coefficients times fixed spatial and temporal modes.

A :class:`BasisForcing` is ``u(s, t) = sum_a w_a b_a(t) phi_a(s)``: the
coefficients ``w`` are the control, each with a prior standard deviation
carried by its :class:`SpatialBasis`, and the spatial dictionary ``phi`` and
the temporal gate ``b`` are fixed. The ``spatial_from_*`` constructors build
the dictionary from functax bases on a :class:`~sesmax_core.domain.Domain`.
The core's :class:`~sesmax_core.forcing.ForcingTerm` lifts any of these
fields into a model's tendency.

All names are also importable from the top-level ``sesmax_param``.
"""

from __future__ import annotations

from sesmax_param._src.basis import (
    BasisForcing,
    ConstantInTime,
    FourierInTime,
    HatInTime,
    PiecewiseConstantInTime,
    SpatialBasis,
    SumForcing,
    TemporalBasis,
    TransformedForcing,
    VectorBasisForcing,
    VectorSpatialBasis,
    control_filter,
)
from sesmax_param._src.forcing_bank import (
    GaussianWindowsInTime,
    matern_spectral_density,
    spatial_from_divfree,
    spatial_from_eof,
    spatial_from_fourier,
    spatial_from_gabor,
    spatial_from_graph_laplacian,
    spatial_from_rbf,
    spatial_from_spherical_rbf,
    spatial_from_wavelet,
    tile_in_time,
)
from sesmax_param._src.wave_packets import (
    CosineWindowsInTime,
    PacketStatistics,
    WavePacketCovariance,
    packet_centers,
    spatial_from_wave_packets,
    wave_packet_covariance,
    wave_packet_forcing,
    wave_packet_statistics,
)


__all__ = [
    "BasisForcing",
    "ConstantInTime",
    "CosineWindowsInTime",
    "FourierInTime",
    "GaussianWindowsInTime",
    "HatInTime",
    "PacketStatistics",
    "PiecewiseConstantInTime",
    "SpatialBasis",
    "SumForcing",
    "TemporalBasis",
    "TransformedForcing",
    "VectorBasisForcing",
    "VectorSpatialBasis",
    "WavePacketCovariance",
    "control_filter",
    "matern_spectral_density",
    "packet_centers",
    "spatial_from_divfree",
    "spatial_from_eof",
    "spatial_from_fourier",
    "spatial_from_gabor",
    "spatial_from_graph_laplacian",
    "spatial_from_rbf",
    "spatial_from_spherical_rbf",
    "spatial_from_wave_packets",
    "spatial_from_wavelet",
    "tile_in_time",
    "wave_packet_covariance",
    "wave_packet_forcing",
    "wave_packet_statistics",
]
