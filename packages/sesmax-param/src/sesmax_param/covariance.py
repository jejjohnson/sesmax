"""Covariances of a field in space and time, composed from kernellib's kernels.

:func:`blended_covariance` joins the covariances of several regions into one whose
size, scales and drift change by place, and :func:`drifting_covariance` gives any of
them a drift. :func:`equatorial_wave_covariance` is that of the long waves along the
equator, :func:`rossby_wave_covariance` that of the slow waves away from it, and
:func:`inertia_gravity_covariance` that of internal tides. They are kernels on points
(t, y, x), for ``sesmax_experiment.mapping.optimal_interpolation``. The covariance of
wave packets is in :mod:`sesmax_param.basis`, beside the packets.

All names are also importable from the top-level ``sesmax_param``.
"""

from __future__ import annotations

from sesmax_param._src.blended_covariance import blended_covariance, drifting_covariance
from sesmax_param._src.dispersive_waves import (
    inertia_gravity_covariance,
    rossby_wave_covariance,
)
from sesmax_param._src.equatorial_waves import equatorial_wave_covariance


__all__ = [
    "blended_covariance",
    "drifting_covariance",
    "equatorial_wave_covariance",
    "inertia_gravity_covariance",
    "rossby_wave_covariance",
]
