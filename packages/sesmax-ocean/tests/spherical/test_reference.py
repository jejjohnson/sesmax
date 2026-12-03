"""The models on the sphere give their reference numbers, on arrays and located fields.

The reference is in ``tests/reference``. The streamfunction is solved to a
tolerance, so `SphericalQG` is compared at 1e-9.
"""

from __future__ import annotations

import jax.numpy as jnp
import pytest
from equality import (
    CASES,
    SIZE,
    assert_reproduces_reference,
    float64,
    initial_state,
    island_mask,
)
from gridax import CField, StaggerMismatchError
from gridax.schemes import WENO, Upwind
from reference import LAT_RANGE, RTOL, SPHERICAL

from sesmax_ocean.spherical import (
    SphericalQG,
    SphericalQGState,
    SphericalSWM,
    SphericalSWMState,
)


SCHEMES = {"upwind1": Upwind(1), "weno5": WENO(5)}
#: ``family -> (model, state, points, relative difference)``
MODELS = {
    "spherical_sw": (
        SphericalSWM,
        SphericalSWMState,
        {"thickness": "T", "zonal_velocity": "U", "meridional_velocity": "V"},
        RTOL,
    ),
    "spherical_qg": (
        SphericalQG,
        SphericalQGState,
        {"potential_vorticity": "T"},
        1e-9,
    ),
}


@pytest.mark.parametrize("located", [False, True], ids=["arrays", "cfields"])
@pytest.mark.parametrize(
    ("family", "case"),
    [(family, case) for family, cases in SPHERICAL.items() for case in cases],
)
def test_matches_reference(family: str, case: str, located: bool) -> None:
    model_class, state_class, points, rtol = MODELS[family]
    scheme, has_island = SPHERICAL[family][case]
    with float64():
        model = model_class.create(
            **SIZE,
            **CASES[family][0],
            lat_range=LAT_RANGE,
            scheme=SCHEMES[scheme],
            mask=island_mask() if has_island else None,
        )
        given, state = (
            initial_state(
                state_class,
                family,
                case,
                points,
                ("y", "x") if located else None,
                kind=kind,
            )
            for kind in ("given", "init")
        )
        assert_reproduces_reference(
            model,
            given,
            state,
            family,
            case,
            rtol=rtol,
        )


def test_a_vorticity_that_is_not_at_t_is_rejected() -> None:
    model = SphericalQG.create(**SIZE)
    q = CField(jnp.zeros(model.grid.shape), ("y", "x"), loc="X")
    with pytest.raises(StaggerMismatchError):
        model.vector_field(0.0, SphericalQGState(potential_vorticity=q))


def test_a_velocity_at_the_wrong_point_is_rejected() -> None:
    model = SphericalSWM.create(**SIZE)
    zeros = jnp.zeros(model.grid.shape)
    state = SphericalSWMState(
        thickness=CField(zeros + 1.0, ("y", "x"), loc="T"),
        zonal_velocity=CField(zeros, ("y", "x"), loc="V"),
        meridional_velocity=CField(zeros, ("y", "x"), loc="V"),
    )
    with pytest.raises(StaggerMismatchError):
        model.vector_field(0.0, state)
