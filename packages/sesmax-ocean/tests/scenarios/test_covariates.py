"""The known fields of a scenario and of a basin bundle, as covariates.

A scenario's wind and mask reach the models on a plane through
``Scenario.covariates``; a bundle hands the same names through
``bundle_covariates``.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from sesmax_ocean.basins import bundle_covariates, placeholder_bundle
from sesmax_ocean.scenarios import (
    MODELS,
    ForcingFields,
    Scenario,
    build_ocean_run,
    build_scenario,
)


NX, NY = 16, 8
LAYERED = ["multilayer_nonlinear_swm", "multilayer_qg", "reparam_multilayer_qg"]
FACE_WIND = ["multilayer_nonlinear_swm", "nonlinear_swm", "reparam_multilayer_qg"]
CURL_WIND = ["barotropic_qg", "multilayer_qg"]
LAYERS = {"H": [500.0, 4500.0], "g_prime": [9.81, 0.025]}
#: The models whose default ``bc`` is periodic, which a mask needs to be walls.
PERIODIC = ["multilayer_nonlinear_swm", "nonlinear_swm"]


def _base(**forcing: Any) -> Scenario:
    return build_scenario(
        {
            "name": "double_gyre",
            "grid": {"nx": NX, "ny": NY, "Lx": 1.6e6, "Ly": 8.0e5},
            **({"forcing": forcing} if forcing else {}),
        }
    )


def _model(name: str, **params: Any) -> dict[str, Any]:
    if name in PERIODIC:
        params = {"bc": "wall", **params}
    return {
        "name": name,
        **({"stratification": LAYERS} if name in LAYERED else {}),
        **({"params": params} if params else {}),
    }


def _with(scenario: Scenario, **fields: Any) -> Scenario:
    forcing = {k: v for k, v in fields.items() if k in ("tau_x", "tau_y", "heat")}
    geometry = {k: v for k, v in fields.items() if k in ("mask", "bathymetry")}
    return dataclasses.replace(
        scenario,
        forcing=ForcingFields(**forcing),
        geometry=dataclasses.replace(scenario.geometry, **geometry),
    )


def _wind() -> jnp.ndarray:
    y = (jnp.arange(NY) + 0.5) / NY
    return jnp.broadcast_to(-jnp.cos(2.0 * jnp.pi * y)[:, None], (NY, NX))


def _island() -> np.ndarray:
    wet = np.ones((NY, NX))
    wet[3:5, 6:9] = 0.0
    return wet


def _wind_pattern(model: Any) -> tuple[Any, ...]:
    holder = getattr(model, "swm", model)
    if hasattr(holder, "wind_forcing"):
        return (holder.wind_forcing,)
    return holder.wind_stress_x, holder.wind_stress_y


def test_no_field_no_covariate() -> None:
    assert _base().covariates().names == ()


def test_a_scenario_s_fields_are_its_covariates() -> None:
    wind, wet = _wind(), _island()
    covariates = _with(_base(), tau_x=wind, mask=wet).covariates()
    assert set(covariates.names) == {"tau_x", "mask"}
    np.testing.assert_array_equal(covariates("tau_x", 0.0), wind)
    np.testing.assert_array_equal(covariates("mask", 0.0), wet)


@pytest.mark.parametrize("name", [*FACE_WIND, *CURL_WIND])
def test_the_wind_of_a_scenario_replaces_the_profile(name: str) -> None:
    """The interior of the model's pattern is the field, its amplitude one."""
    model, _ = MODELS[name].build(_with(_base(), tau_x=_wind()), _model(name))
    holder = getattr(model, "swm", model)
    assert float(holder.params.wind_amplitude) == 1.0
    pattern = _wind_pattern(model)
    np.testing.assert_array_equal(pattern[0][1:-1, 1:-1], _wind())
    if len(pattern) == 2:
        # The component the scenario has no field of is zero, not the profile's.
        assert float(jnp.abs(pattern[1]).max()) == 0.0


@pytest.mark.parametrize("name", FACE_WIND)
def test_a_given_amplitude_scales_the_wind(name: str) -> None:
    scenario = _with(_base(wind_amplitude=0.5), tau_x=_wind(), tau_y=_wind())
    model, _ = MODELS[name].build(scenario, _model(name))
    holder = getattr(model, "swm", model)
    assert float(holder.params.wind_amplitude) == 0.5


@pytest.mark.parametrize("name", FACE_WIND)
def test_the_wind_is_averaged_onto_the_faces(name: str) -> None:
    """A wind uniform in x is on U as at T, and on V the mean of the T around."""
    scenario = _with(_base(), tau_x=_wind(), tau_y=_wind())
    model, _ = MODELS[name].build(scenario, _model(name))
    holder = getattr(model, "swm", model)
    on_T = np.pad(np.asarray(_wind()), 1, mode="edge")
    np.testing.assert_allclose(holder.wind_stress_x[1:-1, 1:-1], _wind(), rtol=1e-6)
    north = 0.5 * (on_T[1:-1, 1:-1] + on_T[2:, 1:-1])
    np.testing.assert_allclose(holder.wind_stress_y[1:-1, 1:-1], north, rtol=1e-6)


@pytest.mark.parametrize("name", CURL_WIND)
def test_a_curl_model_has_no_use_for_tau_y(name: str) -> None:
    with pytest.raises(ValueError, match="no use for"):
        MODELS[name].build(_with(_base(), tau_y=_wind()), _model(name))


def test_a_field_of_another_shape_is_refused() -> None:
    with pytest.raises(ValueError, match="tau_x has shape"):
        MODELS["nonlinear_swm"].build(
            _with(_base(), tau_x=jnp.ones((NY, NX + 1))), _model("nonlinear_swm")
        )


@pytest.mark.parametrize("name", [*FACE_WIND, *CURL_WIND])
def test_the_mask_of_a_scenario_is_the_model_s(name: str) -> None:
    """The model's wet T-points are the mask inside, land on the ghost ring."""
    model, _ = MODELS[name].build(_with(_base(), mask=_island()), _model(name))
    wet = np.asarray(model.mask.wet(at="T"))
    np.testing.assert_array_equal(wet[1:-1, 1:-1], _island() > 0.5)
    assert not wet[0].any() and not wet[-1].any()


@pytest.mark.parametrize("name", [*FACE_WIND, *CURL_WIND])
def test_the_wind_drives_no_flow_on_land(name: str) -> None:
    """At rest, the tendency on the dry points is zero, and the wind's on water."""
    fields = {"tau_x": _wind()} | ({"tau_y": _wind()} if name in FACE_WIND else {})
    scenario = _with(_base(), mask=_island(), **fields)
    model, state = MODELS[name].build(scenario, _model(name))
    tendency = model.vector_field(0.0, state)
    pairs = (
        [("zonal_velocity", "U"), ("meridional_velocity", "V")]
        if name in FACE_WIND
        else [("potential_vorticity", "T")]
    )
    for field, point in pairs:
        value = np.asarray(getattr(tendency, field))
        wet = np.asarray(model.mask.wet(at=point))
        assert np.all(value[..., ~wet] == 0.0), (field, point)
        assert np.abs(value[..., wet]).max() > 0.0, (field, point)


@pytest.mark.parametrize("name", PERIODIC)
def test_a_mask_with_periodic_faces_is_refused(name: str) -> None:
    """The mask's ring of land would close the faces that wrap."""
    with pytest.raises(ValueError, match="bc='periodic'"):
        MODELS[name].build(
            _with(_base(), mask=np.ones((NY, NX))), _model(name, bc="periodic")
        )


def test_a_dimensionless_run_takes_the_mask_but_no_wind() -> None:
    nondim = {"rossby": 0.01, "beta_hat": 1.0, "munk": 0.2}
    entry = MODELS["barotropic_qg"]
    model, _ = entry.from_nondimensional(_with(_base(), mask=_island()), nondim)
    np.testing.assert_array_equal(
        np.asarray(model.mask.wet(at="T"))[1:-1, 1:-1], _island() > 0.5
    )
    with pytest.raises(NotImplementedError, match="no wind of a scenario"):
        entry.from_nondimensional(_with(_base(), tau_x=_wind()), nondim)


def test_a_scenario_with_no_field_builds_as_before() -> None:
    """The idealised profile stays when the scenario names no product."""
    run = build_ocean_run(
        {
            "scenario": {
                "name": "double_gyre",
                "grid": {"nx": NX, "ny": NY, "Lx": 1.6e6, "Ly": 8.0e5},
                "forcing": {"wind_amplitude": 1.0e-12},
            },
            "model": _model("barotropic_qg"),
        }
    )
    assert run.model.mask is None
    assert float(jnp.abs(run.model.wind_forcing).max()) > 0.0


def test_a_bundle_s_fields_are_covariates() -> None:
    bundle = placeholder_bundle("med_sea", nx=NX, ny=NY)
    covariates = bundle_covariates(bundle)
    assert covariates.names == ("bathymetry", "heat", "mask", "tau_x", "tau_y")
    for name in covariates.names:
        np.testing.assert_array_equal(covariates(name, 0.0), bundle[name].values)


def test_a_bundle_without_a_field_is_refused() -> None:
    bundle = placeholder_bundle("med_sea", nx=NX, ny=NY).drop_vars("heat")
    with pytest.raises(ValueError, match="heat"):
        bundle_covariates(bundle)


def test_a_bundle_s_mask_reaches_a_model() -> None:
    """A bundle on the scenario's grid gives the model its coasts."""
    mask = bundle_covariates(placeholder_bundle("med_sea", nx=NX, ny=NY))("mask", 0.0)
    model, _ = MODELS["nonlinear_swm"].build(
        _with(_base(), mask=mask), _model("nonlinear_swm")
    )
    wet = np.asarray(model.mask.wet(at="T"))[1:-1, 1:-1]
    np.testing.assert_array_equal(wet, np.asarray(mask) > 0.5)
