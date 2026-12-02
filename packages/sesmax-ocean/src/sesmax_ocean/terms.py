"""Public surface for the viscosity and drag terms of the ocean models.

Each model's right-hand side is the sum ``model.terms``: its resolved dynamics,
the wind as a `sesmax_core.forcing.ForcingTerm`, and the terms here.
:class:`LateralViscosity` applies the model's own Laplacian, :class:`BottomDrag`
drags a velocity or a vorticity on every layer or one, and :class:`VorticityDrag`
drags a potential vorticity through the relative vorticity of its inversion.
"""

from __future__ import annotations

from sesmax_ocean._src.terms import BottomDrag, LateralViscosity, VorticityDrag


__all__ = ["BottomDrag", "LateralViscosity", "VorticityDrag"]
