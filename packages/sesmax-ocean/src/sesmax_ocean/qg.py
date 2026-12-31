"""Public surface for sesmax-ocean's quasi-geostrophic models.

:class:`BarotropicQG` and :class:`BaroclinicQG` step a potential vorticity on T-points
and invert it for the streamfunction, ∇²ψ = q for one layer and mode by mode for
several. :class:`BarotropicMeshQG` and :class:`BaroclinicMeshQG` are the same models on
a triangle mesh, with a value per vertex. :class:`OpenBaroclinicQG` is the layered model
around an observed flow, which enters and leaves through the edges of the box.
:class:`BackscatterQG` is the one that gives the eddies back the energy that its
numerics take. :class:`MixedLayerQG` is the one under a wind that feels the current and
under air that warms the surface. :class:`PeriodicBaroclinicQG` is the layered model in
a box that wraps around, on a steady sheared current. :class:`SeaLevelQG` steps the sea
level of one layer in blocks, with edges that follow a series of maps and a flux that a
4D-Var estimates, and :func:`following_flux` holds it part of the way to those maps.
:class:`ReparameterizedQG` steps the thickness and the velocity of
:class:`sesmax_ocean.swm.MultilayerShallowWater2D` and projects them onto geostrophic
balance. :func:`spectral_energy_budget` splits the energy of a layered state by
wavenumber and says which terms change it, with what they leave over.
"""

from __future__ import annotations

from sesmax_ocean._src.qg.backscatter import BackscatterQG, BackscatterQGState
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
from sesmax_ocean._src.qg.mixed_layer import MixedLayerQG, MixedLayerQGState
from sesmax_ocean._src.qg.open_edges import OpenBaroclinicQG
from sesmax_ocean._src.qg.periodic import (
    PeriodicBaroclinicQG,
    PeriodicBaroclinicQGParams,
)
from sesmax_ocean._src.qg.reparameterized import (
    ReparameterizedQG,
    ReparamQGDiagnostics,
)
from sesmax_ocean._src.qg.sea_level import (
    SeaLevelQG,
    SeaLevelQGState,
    SeaLevelTemperatureState,
    following_flux,
)


__all__ = [
    "BackscatterQG",
    "BackscatterQGState",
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
    "MixedLayerQG",
    "MixedLayerQGState",
    "OpenBaroclinicQG",
    "PeriodicBaroclinicQG",
    "PeriodicBaroclinicQGParams",
    "ReparamQGDiagnostics",
    "ReparameterizedQG",
    "SeaLevelQG",
    "SeaLevelQGState",
    "SeaLevelTemperatureState",
    "following_flux",
    "spectral_energy_budget",
]
