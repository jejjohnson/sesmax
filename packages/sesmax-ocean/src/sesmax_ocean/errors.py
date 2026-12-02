"""Public surface for the errors sesmax-ocean raises.

Each is a :class:`SesmaxOceanError` and also a ``ValueError`` (an unknown name is a
``KeyError`` too), so ``except ValueError`` still catches every one.
"""

from __future__ import annotations

from sesmax_ocean._src.errors import (
    BundleError,
    ConfigurationError,
    GeometryError,
    PriorError,
    SesmaxOceanError,
    UnknownNameError,
)


__all__ = [
    "BundleError",
    "ConfigurationError",
    "GeometryError",
    "PriorError",
    "SesmaxOceanError",
    "UnknownNameError",
]
