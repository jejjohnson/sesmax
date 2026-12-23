"""Public surface for sesmax-ocean's quasi-geostrophic models.

:class:`BarotropicQG` and :class:`BaroclinicQG` step a potential vorticity on
T-points and invert it for the streamfunction, ∇²ψ = q for one layer and mode by
mode for several. :class:`BarotropicMeshQG` and :class:`BaroclinicMeshQG` are the same
models on a triangle mesh, with a value per vertex. :class:`ReparameterizedQG` steps
the thickness and the velocity of :class:`sesmax_ocean.swm.MultilayerShallowWater2D`
and projects them onto geostrophic balance. :func:`spectral_energy_budget` splits the
energy of a layered state by wavenumber and says which terms change it, with what they
leave over.
"""

from __future__ import annotations

from sesmax_ocean._src.qg.baroclinic import (
    BaroclinicQG,
    BaroclinicQGDiagnostics,
    BaroclinicQGParams,
    BaroclinicQGPhysConsts,
    BaroclinicQGState,
)
from sesmax_ocean._src.qg.barotropic import (
    BarotropicQG,
    BarotropicQGDiagnostics,
    BarotropicQGParams,
    BarotropicQGPhysConsts,
    BarotropicQGState,
)
from sesmax_ocean._src.qg.budget import EnergyBudget, spectral_energy_budget
from sesmax_ocean._src.qg.mesh import (
    BaroclinicMeshQG,
    BaroclinicMeshQGDiagnostics,
    BaroclinicMeshQGState,
    BarotropicMeshQG,
    BarotropicMeshQGDiagnostics,
    BarotropicMeshQGState,
)
from sesmax_ocean._src.qg.reparameterized import (
    ReparameterizedQG,
    ReparamQGDiagnostics,
)


__all__ = [
    "BaroclinicMeshQG",
    "BaroclinicMeshQGDiagnostics",
    "BaroclinicMeshQGState",
    "BaroclinicQG",
    "BaroclinicQGDiagnostics",
    "BaroclinicQGParams",
    "BaroclinicQGPhysConsts",
    "BaroclinicQGState",
    "BarotropicMeshQG",
    "BarotropicMeshQGDiagnostics",
    "BarotropicMeshQGState",
    "BarotropicQG",
    "BarotropicQGDiagnostics",
    "BarotropicQGParams",
    "BarotropicQGPhysConsts",
    "BarotropicQGState",
    "EnergyBudget",
    "ReparamQGDiagnostics",
    "ReparameterizedQG",
    "spectral_energy_budget",
]
