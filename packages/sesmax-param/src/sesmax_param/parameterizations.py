"""Parameterizations: the terms of a right-hand side that read the state.

Drag, Rayleigh relaxation, diffusion, hyperviscosity, the eddy viscosities
of momentum (Smagorinsky and a learned one), the thickness diffusion of a layered
model, the budget of eddy energy that sets it, the loss of a gas to an oxidant,
and a network's tendency, each a
`Term` of the core whose coefficient is a leaf, so a model is a sum such as
``dynamics + wind + drag + diffusion`` and a law is replaced in one line.
They replace the ``AbstractForcing`` operators of sesmax-core (sesmax#262):
on a C-grid they give the same numbers as ``LinearDrag2D``,
``QuadraticDrag2D``, ``RayleighDamping2D`` and their 3-D versions, and
without a grid the same as the pointwise functions.

All names are also importable from the top-level ``sesmax_param``.
"""

from __future__ import annotations

from sesmax_param._src.parameterizations._base import Parameterization
from sesmax_param._src.parameterizations.chemistry import OxidantLoss
from sesmax_param._src.parameterizations.damping import (
    BiharmonicDiffusion,
    HarmonicDiffusion,
    Hyperviscosity,
    RayleighRelaxation,
)
from sesmax_param._src.parameterizations.drag import LinearDrag, QuadraticDrag
from sesmax_param._src.parameterizations.eddy_energy import EddyEnergy
from sesmax_param._src.parameterizations.learned import NeuralTendency
from sesmax_param._src.parameterizations.resolution import (
    ResolutionFunction,
    SmoothResolution,
    StepResolution,
    deformation_wavenumber,
)
from sesmax_param._src.parameterizations.thickness import ThicknessDiffusion
from sesmax_param._src.parameterizations.viscosity import (
    LearnedViscosity,
    Smagorinsky,
)


__all__ = [
    "BiharmonicDiffusion",
    "EddyEnergy",
    "HarmonicDiffusion",
    "Hyperviscosity",
    "LearnedViscosity",
    "LinearDrag",
    "NeuralTendency",
    "OxidantLoss",
    "Parameterization",
    "QuadraticDrag",
    "RayleighRelaxation",
    "ResolutionFunction",
    "Smagorinsky",
    "SmoothResolution",
    "StepResolution",
    "ThicknessDiffusion",
    "deformation_wavenumber",
]
