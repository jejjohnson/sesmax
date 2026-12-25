"""The Mercator map of a real basin on a plane: ψ(φ) = asinh(tan φ), and its inverse."""

from __future__ import annotations

import numpy as np
from jaxtyping import Float


#: The axes of the plane, as a bundle and the files of a run describe them.
PLANE_ATTRS = {
    "x": {"long_name": "distance east of the corner", "units": "m"},
    "y": {"long_name": "distance north of the corner", "units": "m"},
}


def northing(
    latitude: Float[np.ndarray, " point"],
) -> Float[np.ndarray, " point"]:
    """ψ = asinh(tan φ) of a latitude in degrees, in radians of the globe.

    Examples:
        >>> import numpy as np
        >>> from sesmax_ocean._src.basins.mercator import latitude_of, northing
        >>> float(northing(np.array([0.0]))[0])
        0.0
        >>> round(float(latitude_of(northing(np.array([35.0])))[0]), 6)
        35.0
    """
    return np.arcsinh(np.tan(np.deg2rad(latitude)))


def latitude_of(psi: Float[np.ndarray, " point"]) -> Float[np.ndarray, " point"]:
    """φ = atan(sinh ψ), in degrees: the inverse of :func:`northing`.

    Examples:
        >>> import numpy as np
        >>> from sesmax_ocean._src.basins.mercator import latitude_of
        >>> float(latitude_of(np.array([0.0]))[0])
        0.0
    """
    return np.rad2deg(np.arctan(np.sinh(psi)))
