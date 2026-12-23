"""The cases of the reference gate, and how a result is held to its stored arrays.

The arrays are in ``tests/reference/*.npz``, written by sesmax-ocean itself with
``tests/reference/make_reference.py``. They hold what the models computed when they
were written, so a change that moves a number fails here until the PR that makes it
regenerates the family it moves.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import jax
import numpy as np
import yaml


REFERENCE = Path(__file__).resolve().parents[1] / "reference"
#: The run configs of sesmax-ocean.
CONFIG_DIRECTORY = Path(__file__).resolve().parents[2] / "configs"
#: The relative difference over the interior cells a result may show in float64.
RTOL = 1e-12

#: Interior cells of every case.
SIZE = {"nx": 16, "ny": 12}
#: Steps of the Heun scheme from ``init`` to ``end``.
N_STEPS = 20
#: The band of the models on the sphere (degrees).
LAT_RANGE = (-60.0, 60.0)
#: The names the arrays were stored under before the fields were renamed (#408).
#: The ``eval`` family holds a sesmax-testing state, which keeps its names.
RENAMED_FIELDS = {
    "q": "potential_vorticity",
    "h": "thickness",
    "u": "zonal_velocity",
    "v": "meridional_velocity",
    "psi": "streamfunction",
    "casimir_q3": "cubic_casimir",
    "u_ageostrophic": "ageostrophic_zonal_velocity",
    "v_ageostrophic": "ageostrophic_meridional_velocity",
}
#: ``family -> (arguments of create, time step)``.
CASES: dict[str, tuple[dict[str, Any], float]] = {
    "eval": ({"Lx": 1e6, "Ly": 8e5, "beta": 1e-11, "bc": "wall"}, 0.0),
    "barotropic_qg": (
        {
            "Lx": 1e6,
            "Ly": 8e5,
            "lateral_viscosity": 500.0,
            "bottom_drag": 1e-7,
            "wind_amplitude": 1e-11,
        },
        600.0,
    ),
    "baroclinic_qg": (
        {
            "Lx": 1e6,
            "Ly": 8e5,
            "lateral_viscosity": 500.0,
            "bottom_drag": 1e-7,
            "wind_amplitude": 1e-9,
            "scheme": None,  # Arakawa's Jacobian, which the arrays were made with
        },
        600.0,
    ),
    "nonlinear_sw": (
        {
            "Lx": 1e6,
            "Ly": 8e5,
            "coriolis_gradient": 1e-11,
            "lateral_viscosity": 500.0,
            "bottom_drag": 1e-6,
            "wind_amplitude": 1e-6,
        },
        300.0,
    ),
    "multilayer_sw": (
        {
            "Lx": 1e6,
            "Ly": 8e5,
            "lateral_viscosity": 500.0,
            "bottom_drag": 1e-6,
            "wind_amplitude": 1e-3,
        },
        60.0,
    ),
    "reparameterized_qg": (
        {
            "Lx": 1e6,
            "Ly": 8e5,
            "lateral_viscosity": 500.0,
            "bottom_drag": 1e-6,
            "wind_amplitude": 1e-3,
        },
        60.0,
    ),
    "spherical_sw": (
        {
            "lateral_viscosity": 1e4,
            "bottom_drag": 1e-6,
            "wind_amplitude": 1e-6,
        },
        300.0,
    ),
    "spherical_qg": (
        {
            "lateral_viscosity": 1e4,
            "bottom_drag": 1e-6,
            "wind_amplitude": 1e-12,
            "cg_tol": 1e-12,
        },
        600.0,
    ),
}

#: ``family -> case -> (scheme, island)`` of the models on the sphere.
SPHERICAL: dict[str, dict[str, tuple[str, bool]]] = {
    "spherical_sw": {
        "band-upwind1": ("upwind1", False),
        "band-weno5": ("weno5", False),
        "island-upwind1": ("upwind1", True),
        "island-weno5": ("weno5", True),
    },
    "spherical_qg": {
        "band-upwind1": ("upwind1", False),
        "island-upwind1": ("upwind1", True),
    },
}

#: ``family -> case -> (bc, scheme, island)`` of the shallow-water models; a
#: scheme is a key of ``SCHEMES``.
SHALLOW_WATER: dict[str, dict[str, tuple[str, str, bool]]] = {
    "nonlinear_sw": {
        "periodic-upwind1": ("periodic", "upwind1", False),
        "periodic-weno5": ("periodic", "weno5", False),
        "wall-upwind1": ("wall", "upwind1", False),
        "wall-weno5": ("wall", "weno5", False),
        "island-upwind1": ("wall", "upwind1", True),
        "island-weno5": ("wall", "weno5", True),
    },
    "multilayer_sw": {
        "periodic-upwind1": ("periodic", "upwind1", False),
        "wall-weno5": ("wall", "weno5", False),
        "island-upwind1": ("wall", "upwind1", True),
        "island-weno5": ("wall", "weno5", True),
    },
    "reparameterized_qg": {
        "wall-upwind1": ("wall", "upwind1", False),
        "island-upwind1": ("wall", "upwind1", True),
    },
}


#: The run configs, and the cells a side they are compared on. The dimensionless one
#: refuses a grid on which its Stommel layer is narrower than a cell.
CONFIGS: dict[str, int] = {
    "decaying_turbulence_bt_qg": 16,
    "doublegyre_bc_qg": 16,
    "doublegyre_bc_qg_hires": 16,
    "doublegyre_bc_qg_weno": 16,
    "doublegyre_bt_qg": 16,
    "doublegyre_bt_qg_hires": 16,
    "doublegyre_bt_qg_nondim": 56,
    "doublegyre_swm_hires": 16,
    "spinup_bc_qg": 16,
    "swm_jet": 16,
}
#: The steps of the first chunk.
CHUNK = 20


def config_spec(name: str) -> dict[str, Any]:
    """A run config, on the grid of the reference."""
    spec = yaml.safe_load((CONFIG_DIRECTORY / f"{name}.yaml").read_text("utf-8"))
    spec["discretization"] |= {"nx": CONFIGS[name], "ny": CONFIGS[name]}
    return spec


def load(family: str) -> dict[str, dict[str, dict[str, np.ndarray]]]:
    """``case -> kind -> field -> array`` of one family."""
    tree: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    with np.load(REFERENCE / f"{family}.npz") as arrays:
        for key in arrays.files:
            case, kind, field = key.split("|")
            if family != "eval":
                field = RENAMED_FIELDS.get(field, field)
            tree.setdefault(case, {}).setdefault(kind, {})[field] = arrays[key]
    return tree


def island(shape: tuple[int, int] = (14, 18)) -> np.ndarray:
    """The wet cells of the cases named ``island``, with the ghost ring.

    For ``Mask2D.from_mask``. Not ``from_center``, which
    takes a field with NaN on land: every cell of a Boolean array is wet to it.
    """
    wet = np.zeros(shape, dtype=bool)
    wet[1:-1, 1:-1] = True
    wet[5:8, 7:10] = False
    return wet


def assert_matches_reference(
    got: object, expected: np.ndarray, name: str, *, rtol: float = RTOL
) -> None:
    """``max |got - expected| / max |expected|`` over the interior is below ``rtol``.

    The ghost ring of a horizontal field is left out; a number is compared as
    it is. An expected field of zeros has to be zero.
    """
    actual = np.asarray(got)
    assert actual.dtype == expected.dtype == np.float64, (name, actual.dtype)
    assert actual.shape == expected.shape, (name, actual.shape, expected.shape)
    if expected.ndim >= 2:
        interior = (..., slice(1, -1), slice(1, -1))
        actual, expected = actual[interior], expected[interior]
    scale = np.abs(expected).max()
    difference = np.abs(actual - expected).max()
    assert difference <= rtol * scale, (
        f"{name}: relative difference {difference / scale:.1e} from the reference"
    )


@contextmanager
def float64() -> Iterator[None]:
    """Run a test in double precision, as the reference was."""
    with jax.enable_x64(True):
        yield
