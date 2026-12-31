"""Forcing terms: fields in tendency units that do not read the state.

The wind-stress operators turn a surface stress into the momentum tendency
of the top layer (:class:`WindStress2D`, :class:`WindStress3D`) or into the
vorticity forcing ``curl(tau) / (rho0 H)`` (:class:`WindCurl2D`), with the
raw tendency function :func:`wind_stress_tendency`. :func:`bulk_wind_stress` gives
the stress of a wind.
:class:`SeasonalWindForcing` is a field ``tau0 cos(omega t + phase)`` with a
learnable amplitude, which the core's :class:`~sesmax_core.forcing.ForcingTerm`
lifts into a model's tendency.

All names are also importable from the top-level ``sesmax_param``.
"""

from __future__ import annotations

from sesmax_param._src.forcing.functional import (
    bulk_wind_stress,
    wind_stress_tendency,
)
from sesmax_param._src.forcing.seasonal import SeasonalWindForcing
from sesmax_param._src.forcing.wind import WindCurl2D, WindStress2D, WindStress3D


__all__ = [
    "SeasonalWindForcing",
    "WindCurl2D",
    "WindStress2D",
    "WindStress3D",
    "bulk_wind_stress",
    "wind_stress_tendency",
]
