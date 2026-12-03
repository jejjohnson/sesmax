"""The errors sesmax-ocean raises, one base class and one subclass per kind of fault.

Each subclass also inherits the closest built-in exception, so code that knows nothing
of sesmax-ocean and catches ``ValueError`` (or ``KeyError`` for an unknown name) still
catches it.
"""

from __future__ import annotations


class SesmaxOceanError(Exception):
    """Base class of every error sesmax-ocean raises.

    Examples:
        Every error of the package is caught by the base:

        >>> try:
        ...     raise GeometryError("the grid has no interior")
        ... except SesmaxOceanError as error:
        ...     print(type(error).__name__)
        GeometryError
    """


class ConfigurationError(SesmaxOceanError, ValueError):
    """A run spec, scenario or model block that cannot build a model.

    Examples:
        It is also a ``ValueError``:

        >>> issubclass(ConfigurationError, ValueError)
        True
    """


class UnknownNameError(SesmaxOceanError, KeyError, ValueError):
    """A model, scenario, basin or scheme name that is not registered.

    It is a ``KeyError`` and a ``ValueError``, as the registries raised one or the
    other before this class existed.

    Examples:
        >>> issubclass(UnknownNameError, KeyError)
        True
        >>> issubclass(UnknownNameError, ValueError)
        True
    """


class GeometryError(SesmaxOceanError, ValueError):
    """A grid, a domain or an array whose shape does not fit the model's geometry.

    Examples:
        >>> issubclass(GeometryError, ValueError)
        True
    """


class PriorError(SesmaxOceanError, ValueError):
    """A prior that cannot be built from the fields and scales it is given.

    Examples:
        >>> issubclass(PriorError, ValueError)
        True
    """


class BundleError(SesmaxOceanError, ValueError):
    """A basin bundle that is missing a field, or a path that is not a Zarr store.

    Examples:
        >>> issubclass(BundleError, ValueError)
        True
    """
