"""sesmax-param: the terms of a right-hand side whose form is ours to choose.

A model is a sum of terms: the resolved dynamics, which a component writes,
and the parametric rest, which lives here. It holds the forcing that moved
out of ``sesmax_core`` (sesmax#261) and the parameterizations:

- :mod:`sesmax_param.basis`: :class:`BasisForcing` and its vector version,
  the spatial and temporal bases with their per-mode priors, and the
  ``spatial_from_*`` constructors over functax's bases.
- :mod:`sesmax_param.covariance`: :func:`blended_covariance`, whose settings change
  by region, and :func:`drifting_covariance`, on kernellib's kernels (sesmax#559);
  :func:`equatorial_wave_covariance`, the waves that the equator traps (sesmax#561);
  :func:`rossby_wave_covariance`, the slow waves away from it (sesmax#549); and
  :func:`inertia_gravity_covariance`, the internal tides (sesmax#569).
- :mod:`sesmax_param.error`: :class:`ModelError`, model error as a forcing in
  tendency units with a separable prior, and :func:`bias` (sesmax#264).
- :mod:`sesmax_param.da`: :func:`to_vardax`, which hands a model error to
  vardax with the step folded into the temporal modes, and :func:`coloured`,
  an AR(1) model error; behind vardax, so not imported here.
- :mod:`sesmax_param.forcing`: the wind-stress and wind-curl operators and
  :class:`SeasonalWindForcing`.
- :mod:`sesmax_param.multiscale`: :func:`residual`, the subgrid tendency
  of a coarse model against a fine one, the target of a closure (sesmax#267).
- :mod:`sesmax_param.parameterizations`: the terms that read the state, as
  :class:`Parameterization` subclasses: linear and quadratic drag, Rayleigh
  relaxation, harmonic and biharmonic diffusion (sesmax#262), and
  hyperviscosity of any order (sesmax#106), the Smagorinsky and learned
  eddy viscosities of momentum (sesmax#265), the thickness diffusion of a layered
  model with its resolution functions (sesmax#445, sesmax#446), and the budget of
  eddy energy that sets it (sesmax#447).
- :mod:`sesmax_param.priors`: priors on leaves (:func:`with_prior`,
  :func:`lognormal`) and :func:`priors`, which reads them by path
  (sesmax#263).

The slot they plug into stays in the core: ``Term`` and its algebra,
``ForcingProtocol``, ``ForcingTerm``, ``add_to`` and ``add_vector_to``.
"""

from __future__ import annotations

from sesmax_param.basis import (
    BasisForcing,
    ConstantInTime,
    CosineWindowsInTime,
    FourierInTime,
    GaussianWindowsInTime,
    HatInTime,
    PacketStatistics,
    PiecewiseConstantInTime,
    SpatialBasis,
    SumForcing,
    TemporalBasis,
    TransformedForcing,
    VectorBasisForcing,
    VectorSpatialBasis,
    control_filter,
    flux_series,
    matern_spectral_density,
    packet_centers,
    spatial_from_divfree,
    spatial_from_eof,
    spatial_from_fourier,
    spatial_from_gabor,
    spatial_from_graph_laplacian,
    spatial_from_rbf,
    spatial_from_spherical_rbf,
    spatial_from_wave_packets,
    spatial_from_wavelet,
    tile_in_time,
    wave_packet_covariance,
    wave_packet_forcing,
    wave_packet_statistics,
)
from sesmax_param.covariance import (
    blended_covariance,
    drifting_covariance,
    equatorial_wave_covariance,
    inertia_gravity_covariance,
    rossby_wave_covariance,
)
from sesmax_param.error import ModelError, bias
from sesmax_param.forcing import (
    SeasonalWindForcing,
    WindCurl2D,
    WindStress2D,
    WindStress3D,
    bulk_wind_stress,
    wind_stress_tendency,
)
from sesmax_param.multiscale import residual
from sesmax_param.parameterizations import (
    BiharmonicDiffusion,
    EddyEnergy,
    HarmonicDiffusion,
    Hyperviscosity,
    LearnedViscosity,
    LinearDrag,
    NeuralTendency,
    OxidantLoss,
    Parameterization,
    QuadraticDrag,
    RayleighRelaxation,
    ResolutionFunction,
    Smagorinsky,
    SmoothResolution,
    StepResolution,
    ThicknessDiffusion,
    deformation_wavenumber,
)
from sesmax_param.priors import (
    Gaussian,
    MaskedGaussian,
    OperatorGaussian,
    WithPrior,
    lognormal,
    path_name,
    priors,
    with_prior,
)


__version__ = "0.1.1"  # x-release-please-version

__all__ = [
    "BasisForcing",
    "BiharmonicDiffusion",
    "ConstantInTime",
    "CosineWindowsInTime",
    "EddyEnergy",
    "FourierInTime",
    "Gaussian",
    "GaussianWindowsInTime",
    "HarmonicDiffusion",
    "HatInTime",
    "Hyperviscosity",
    "LearnedViscosity",
    "LinearDrag",
    "MaskedGaussian",
    "ModelError",
    "NeuralTendency",
    "OperatorGaussian",
    "OxidantLoss",
    "PacketStatistics",
    "Parameterization",
    "PiecewiseConstantInTime",
    "QuadraticDrag",
    "RayleighRelaxation",
    "ResolutionFunction",
    "SeasonalWindForcing",
    "Smagorinsky",
    "SmoothResolution",
    "SpatialBasis",
    "StepResolution",
    "SumForcing",
    "TemporalBasis",
    "ThicknessDiffusion",
    "TransformedForcing",
    "VectorBasisForcing",
    "VectorSpatialBasis",
    "WindCurl2D",
    "WindStress2D",
    "WindStress3D",
    "WithPrior",
    "__version__",
    "bias",
    "blended_covariance",
    "bulk_wind_stress",
    "control_filter",
    "deformation_wavenumber",
    "drifting_covariance",
    "equatorial_wave_covariance",
    "flux_series",
    "inertia_gravity_covariance",
    "lognormal",
    "matern_spectral_density",
    "packet_centers",
    "path_name",
    "priors",
    "residual",
    "rossby_wave_covariance",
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
    "wind_stress_tendency",
    "with_prior",
]
