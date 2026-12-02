"""Public surface for the initial conditions and test cases of the ocean models.

Height fields (a fluid at rest, a uniform westerly, a zonal jet, a Gaussian blob,
a dam break), a random vorticity for the QG models, bottom topographies (flat, a
Gaussian mountain), the velocity in geostrophic balance with a height, and a
random perturbation. Each takes the model's grid and returns arrays on all of
its points; the scenarios build their starts from them.
"""

from __future__ import annotations

from sesmax_ocean._src.initial_conditions import (
    add_random_noise,
    at_rest,
    flat,
    gaussian_blob,
    gaussian_mountain,
    geostrophic_balance,
    random_vorticity,
    step_function,
    uniform_westerly,
    zonal_jet,
)


__all__ = [
    "add_random_noise",
    "at_rest",
    "flat",
    "gaussian_blob",
    "gaussian_mountain",
    "geostrophic_balance",
    "random_vorticity",
    "step_function",
    "uniform_westerly",
    "zonal_jet",
]
