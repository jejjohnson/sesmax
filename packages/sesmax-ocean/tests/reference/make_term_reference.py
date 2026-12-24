"""Write the tendencies the ocean models had before they became sums of terms.

sesmax#266 rewrote the seven models as their resolved dynamics plus wind, viscosity
and drag terms. The rewrite moves where each piece is computed, not what it
computes, so `tests/core/test_sums_of_terms.py` holds the new tendencies to the
arrays this script wrote from the monolithic ``vector_field`` of each model, at
commit 55cc7bb (before the rewrite), in float64:

    git worktree add /path/to/before 55cc7bb
    cp <this file> /path/to/before/packages/sesmax-ocean/tests/reference/
    PYTHONPATH=<the before tree's package sources> python <copied file>

and copy ``terms.npz`` back beside this file.

A PR that changes a law on purpose recomputes the tendencies of the cases it moves,
on the stored states, with the checkout this file is in:

    uv run python packages/sesmax-ocean/tests/reference/make_term_reference.py \\
        multilayer reparam

which are the cases with one of these words in their name. sesmax#442 did so for the
layered shallow-water models, whose pressure had left out the layers below.

Every case is a model with its viscosity, drag and wind all on, and a random
state with its boundary conditions applied and no vorticity on land: each model
through ``create``, on arrays, between walls and around an island where it takes
them, and each pair of a scenario and a model that runs without data, through
``build_ocean_run``.
The keys of ``terms.npz`` are ``case|kind|field`` with ``kind`` ``state`` or
``tendency``.
"""

from __future__ import annotations

import dataclasses
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "support"))

from gridax import Mask2D, apply_mask
from reference import island

from sesmax_ocean.qg import BaroclinicQG, BarotropicQG, ReparameterizedQG
from sesmax_ocean.scenarios import (
    SCENARIOS,
    build_ocean_run,
    compatible_models,
)
from sesmax_ocean.spherical import SphericalQG, SphericalSWM
from sesmax_ocean.swm import (
    MultilayerShallowWater2D,
    NonlinearShallowWater2D,
)


OUT = Path(__file__).resolve().parent / "terms.npz"
SIZE = {"nx": 16, "ny": 12}
#: Each friction on, at a size that makes it a visible part of the tendency.
CARTESIAN_QG = {
    "lateral_viscosity": 500.0,
    "bottom_drag": 1e-6,
    "wind_amplitude": 1e-11,
}
LAYERED = {"lateral_viscosity": 500.0, "bottom_drag": 1e-6, "wind_amplitude": 1e-5}
SHALLOW = {"lateral_viscosity": 500.0, "bottom_drag": 1e-5, "wind_amplitude": 1e-5}
SPHERE = {"lon_range": (0.0, 360.0), "lat_range": (-60.0, 60.0)}
SPHERE_FRICTION = {
    "lateral_viscosity": 1e4,
    "bottom_drag": 1e-6,
    "wind_amplitude": 1e-5,
}
#: The size of the noise of each field, when the field it is added to is at rest.
NOISE = {
    "potential_vorticity": 1e-5,
    "zonal_velocity": 0.1,
    "meridional_velocity": 0.1,
    "thickness": 1.0,
}


def _mask() -> Mask2D:
    return Mask2D.from_mask(jnp.asarray(island((SIZE["ny"] + 2, SIZE["nx"] + 2))))


def create_cases() -> dict[str, Callable[[], Any]]:
    """Each model through ``create``, by name."""
    cases: dict[str, Callable[[], Any]] = {}
    for name, mask in (("open", None), ("island", "island")):

        def kw(mask: str | None = mask) -> dict[str, Any]:
            return {**SIZE, "mask": _mask() if mask else None}

        cases[f"barotropic_qg-{name}"] = lambda kw=kw: BarotropicQG.create(
            **kw(), **CARTESIAN_QG
        )
        cases[f"baroclinic_qg-{name}"] = lambda kw=kw: BaroclinicQG.create(
            **kw(),
            **LAYERED,
            # Arakawa's Jacobian and ψ = 0 on the walls, which the arrays were made with
            scheme=None,
            keep_volume=False,
        )
        cases[f"reparameterized_qg-{name}"] = lambda kw=kw: ReparameterizedQG.create(
            **kw(), **LAYERED
        )
        cases[f"spherical_qg-{name}"] = lambda kw=kw: SphericalQG.create(
            **kw(), **SPHERE, **SPHERE_FRICTION
        )
        cases[f"spherical_sw-{name}"] = lambda kw=kw: SphericalSWM.create(
            **kw(), **SPHERE, **SPHERE_FRICTION
        )
        for bc in ("wall", "periodic"):
            if mask and bc == "periodic":
                continue
            cases[f"nonlinear_sw-{bc}-{name}"] = lambda kw=kw, bc=bc: (
                NonlinearShallowWater2D.create(
                    **kw(), **SHALLOW, bc=bc, coriolis_gradient=1e-11
                )
            )
            cases[f"multilayer_sw-{bc}-{name}"] = lambda kw=kw, bc=bc: (
                MultilayerShallowWater2D.create(**kw(), **LAYERED, bc=bc)
            )
    cases["barotropic_qg-single"] = lambda: BarotropicQG.create(
        **SIZE, **CARTESIAN_QG, wind_profile="single"
    )
    return cases


def scenario_cases() -> dict[str, Callable[[], Any]]:
    """Each pair of a scenario and a model that runs without data."""
    cases: dict[str, Callable[[], Any]] = {}
    for scenario in SCENARIOS:
        for model in compatible_models(scenario):
            spherical = model.startswith("spherical")
            grid = dict(SIZE)
            params = {"lateral_viscosity": 1e4 if spherical else 500.0}
            if scenario != "decaying_turbulence":
                params["bottom_drag"] = 1e-6
            spec = {
                "scenario": {"name": scenario, "grid": grid},
                "model": {"name": model, "params": params},
            }
            if scenario == "double_gyre":
                spec["scenario"]["forcing"] = {"wind_amplitude": 1e-5}
            if model in (
                "multilayer_nonlinear_swm",
                "multilayer_qg",
                "reparam_multilayer_qg",
            ):
                spec["model"]["stratification"] = {
                    "H": [400.0, 1100.0, 2600.0],
                    "g_prime": [9.81, 0.025, 0.0125],
                }

            if model == "multilayer_qg":
                spec["discretization"] = {"scheme": "arakawa"}
                params["keep_volume"] = False

            def build(spec: dict[str, Any] = spec) -> Any:
                run = build_ocean_run(spec)
                return run.model, run.state0

            cases[f"scenario-{scenario}-{model}"] = build
    return cases


def _random_state(model: Any, state: Any, key: jax.Array) -> Any:
    """``state`` plus noise in every field, with its boundary conditions."""
    fields = {}
    for field in dataclasses.fields(state):
        key, sub = jax.random.split(key)
        value = jnp.asarray(getattr(state, field.name))
        scale = float(jnp.abs(value).max()) or NOISE[field.name]
        noise = jax.random.normal(sub, value.shape, dtype=value.dtype)
        fields[field.name] = value + 0.05 * scale * noise
    if "potential_vorticity" in fields and getattr(model, "mask", None) is not None:
        # a vorticity is zero on land: noise there has no streamfunction, and
        # `SphericalQG`'s inversion (before it masked its right-hand side)
        # diverged on it to a tendency of 1e107 that no two machines agree on
        fields["potential_vorticity"] = apply_mask(
            fields["potential_vorticity"], model.mask, at="T"
        )
    return model.apply_boundary_conditions(type(state)(**fields))


def state_class(model: Any) -> type:
    """The class of the state of a model."""
    from sesmax_ocean.qg import BaroclinicQGState, BarotropicQGState
    from sesmax_ocean.spherical import SphericalQGState, SphericalSWMState
    from sesmax_ocean.swm import MultilayerSW2DState, NonlinearSW2DState

    return {
        BarotropicQG: BarotropicQGState,
        BaroclinicQG: BaroclinicQGState,
        ReparameterizedQG: MultilayerSW2DState,
        SphericalQG: SphericalQGState,
        NonlinearShallowWater2D: NonlinearSW2DState,
        MultilayerShallowWater2D: MultilayerSW2DState,
        SphericalSWM: SphericalSWMState,
    }[type(model)]


def _template(model: Any) -> Any:
    """A state of the model at rest, with the thickness at its depth."""
    cls = state_class(model)
    inner = model.swm if isinstance(model, ReparameterizedQG) else model
    layers = (len(inner.strat.H),) if hasattr(inner, "strat") else ()
    shape = layers + model.grid.shape
    if "potential_vorticity" in cls.__dataclass_fields__:
        return cls(q=jnp.zeros(shape))
    if layers:
        depth = jnp.asarray(inner.strat.H)[:, None, None] * jnp.ones(shape)
    else:
        depth = 100.0 * jnp.ones(shape)
    zeros = jnp.zeros(shape)
    return model.apply_boundary_conditions(cls(h=depth, u=zeros, v=zeros))


def recompute(words: list[str]) -> None:
    """Replace the tendencies of the cases with one of ``words`` in their name."""
    from reference import RENAMED_FIELDS

    jax.config.update("jax_enable_x64", True)
    with np.load(OUT) as stored:
        arrays = {key: stored[key] for key in stored.files}
    names = {key.split("|")[0] for key in arrays}
    for case, build in {**create_cases(), **scenario_cases()}.items():
        if case not in names or not any(word in case for word in words):
            continue
        built = build()
        model = built[0] if isinstance(built, tuple) else built
        # the names the fields were stored under, by the names they have today
        keys = {
            RENAMED_FIELDS.get(field, field): field
            for name, kind, field in (key.split("|") for key in arrays)
            if name == case and kind == "state"
        }
        state = state_class(model)(
            **{
                name: jnp.asarray(arrays[f"{case}|state|{field}"])
                for name, field in keys.items()
            }
        )
        tendency = eqx.filter_jit(lambda m, s: m.vector_field(0.0, s))(model, state)
        for name, field in keys.items():
            arrays[f"{case}|tendency|{field}"] = np.asarray(getattr(tendency, name))
        print(case)
    np.savez_compressed(OUT, **arrays)


def main() -> None:
    # here, not at import: the tests import this module, and a global x64
    # switch would leak into every test that runs after them in the process
    jax.config.update("jax_enable_x64", True)
    arrays: dict[str, np.ndarray] = {}
    key = jax.random.key(266)
    cases = {**create_cases(), **scenario_cases()}
    for case, build in cases.items():
        try:
            built = build()
        except NotImplementedError as error:
            print(case, "skipped:", str(error)[:80])
            continue
        model, state = built if isinstance(built, tuple) else (built, None)
        if state is None:
            state = _template(model)
        key, sub = jax.random.split(key)
        state = _random_state(model, state, sub)
        tendency = eqx.filter_jit(lambda m, s: m.vector_field(0.0, s))(model, state)
        for field in dataclasses.fields(state):
            arrays[f"{case}|state|{field.name}"] = np.asarray(
                getattr(state, field.name)
            )
            arrays[f"{case}|tendency|{field.name}"] = np.asarray(
                getattr(tendency, field.name)
            )
        print(
            case,
            {
                f.name: arrays[f"{case}|tendency|{f.name}"].shape
                for f in dataclasses.fields(state)
            },
        )
    np.savez_compressed(OUT, **arrays)


if __name__ == "__main__":
    if sys.argv[1:]:
        recompute(sys.argv[1:])
    else:
        main()
