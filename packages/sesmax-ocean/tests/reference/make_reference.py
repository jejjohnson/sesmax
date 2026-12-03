"""Write the arrays that the reference tests hold sesmax-ocean to.

The reference is sesmax-ocean itself, in float64, from the checkout this file is in.
A PR that moves a number on purpose runs this for the families it moves and commits
the new arrays, so the change shows up as a reviewed diff of ``*.npz`` files:

    uv run python packages/sesmax-ocean/tests/reference/make_reference.py
    uv run python packages/sesmax-ocean/tests/reference/make_reference.py qg_barotropic

Each family is one ``<family>.npz`` beside this file, whose keys are
``case|kind|field``: the input, and what the model computes from it.
"""

from __future__ import annotations

import dataclasses
import sys
from collections.abc import Callable
from functools import partial
from pathlib import Path

import jax
import numpy as np
from cyclopts import App
from loguru import logger


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "support"))

from equality import compute_chunk, compute_reference, island_mask
from reference import (
    CASES,
    CONFIGS,
    LAT_RANGE,
    REFERENCE,
    SHALLOW_WATER,
    SIZE,
    SPHERICAL,
    config_spec,
)


SHAPE = (SIZE["ny"] + 2, SIZE["nx"] + 2)
Arrays = dict[str, np.ndarray]
app = App(help="Write the reference arrays of sesmax-ocean's models.")


def _schemes() -> dict[str, object]:
    """The advection schemes the cases name."""
    from gridax.schemes import WENO, Upwind

    return {"upwind1": Upwind(1), "weno5": WENO(5)}


def _wet(has_island: bool) -> tuple[object, object, object]:
    """The wet points at T, U and V; a velocity is zero on the dry faces."""
    if not has_island:
        return 1.0, 1.0, 1.0
    mask = island_mask()
    return tuple(np.asarray(mask.wet(at=at)) for at in ("T", "U", "V"))


def _record(out: Arrays, case: str, kind: str, tree: object) -> None:
    """Store every array field of a state or of diagnostics."""
    from sesmax_core.fields import values

    for field in dataclasses.fields(tree):
        array = values(getattr(tree, field.name))
        out[f"{case}|{kind}|{field.name}"] = np.asarray(array)


def _integrate(out: Arrays, case: str, model: object, given: object, dt: float) -> None:
    """The filled state, the tendency, the end state and the diagnostics."""
    state = model.apply_boundary_conditions(given)
    _record(out, case, "given", given)
    for kind, tree in compute_reference(model, given, state, dt).items():
        _record(out, case, kind, tree)


def eval_metrics() -> Arrays:
    """The reference-free metrics, on the linear shallow-water model."""
    import jax.numpy as jnp

    from sesmax_ocean.eval import compute_eval_metrics
    from sesmax_testing import LinearShallowWater2D, LinearSW2DState

    rng = np.random.default_rng(0)
    out: Arrays = {}
    for name in ("nomask", "island"):
        has_island = name == "island"
        mask = island_mask() if has_island else None
        model = LinearShallowWater2D.create(**SIZE, **CASES["eval"][0], mask=mask)
        wet_t, wet_u, wet_v = _wet(has_island)
        state = LinearSW2DState(
            h=jnp.asarray(rng.normal(size=SHAPE) * wet_t),
            u=jnp.asarray(0.1 * rng.normal(size=SHAPE) * wet_u),
            v=jnp.asarray(0.1 * rng.normal(size=SHAPE) * wet_v),
        )
        state = model.apply_boundary_conditions(state)
        _record(out, name, "init", state)
        for metric, value in compute_eval_metrics(model, state).items():
            out[f"{name}|metric|{metric}"] = np.asarray(value)
    return out


def quasi_geostrophic(family: str) -> Arrays:
    """One of the QG models, from random PV."""
    import jax.numpy as jnp

    from sesmax_ocean.qg import (
        BaroclinicQG,
        BaroclinicQGState,
        BarotropicQG,
        BarotropicQGState,
    )

    model_class, state_class, layers = {
        "barotropic_qg": (BarotropicQG, BarotropicQGState, ()),
        "baroclinic_qg": (BaroclinicQG, BaroclinicQGState, (3,)),
    }[family]
    kwargs, dt = CASES[family]
    rng = np.random.default_rng(0)
    out: Arrays = {}
    for name in ("nomask", "island"):
        has_island = name == "island"
        wet_t, _, _ = _wet(has_island)
        q = jnp.asarray(1e-5 * rng.normal(size=(*layers, *SHAPE)) * wet_t)
        mask = island_mask() if has_island else None
        model = model_class.create(**SIZE, **kwargs, mask=mask)
        _integrate(out, name, model, state_class(potential_vorticity=q), dt)
    return out


def shallow_water(family: str) -> Arrays:
    """One of the models with a thickness and a velocity, from random fields."""
    import einx
    import jax.numpy as jnp

    from sesmax_ocean.qg import ReparameterizedQG
    from sesmax_ocean.swm import (
        MultilayerShallowWater2D,
        MultilayerSW2DState,
        NonlinearShallowWater2D,
        NonlinearSW2DState,
    )

    layer_depths = np.array([400.0, 1100.0, 2600.0])
    model_class, state_class, depth = {
        "nonlinear_sw": (
            NonlinearShallowWater2D,
            NonlinearSW2DState,
            np.asarray(100.0),
        ),
        "multilayer_sw": (
            MultilayerShallowWater2D,
            MultilayerSW2DState,
            einx.id("layer -> layer 1 1", layer_depths),
        ),
        "reparameterized_qg": (
            ReparameterizedQG,
            MultilayerSW2DState,
            einx.id("layer -> layer 1 1", layer_depths),
        ),
    }[family]
    kwargs, dt = CASES[family]
    shape = (*depth.shape[:1], *SHAPE)
    out: Arrays = {}
    for case, (bc, scheme, has_island) in SHALLOW_WATER[family].items():
        rng = np.random.default_rng(0)
        _, wet_u, wet_v = _wet(has_island)
        state = state_class(
            # A thickness on land too: the PV divides by it.
            thickness=jnp.asarray(depth + rng.normal(size=shape)),
            zonal_velocity=jnp.asarray(0.1 * rng.normal(size=shape) * wet_u),
            meridional_velocity=jnp.asarray(0.1 * rng.normal(size=shape) * wet_v),
        )
        model = model_class.create(
            **SIZE,
            **kwargs,
            bc=bc,
            scheme=_schemes()[scheme],
            mask=island_mask() if has_island else None,
        )
        _integrate(out, case, model, state, dt)
    return out


def spherical(family: str) -> Arrays:
    """One of the models on the sphere, from random fields."""
    import jax.numpy as jnp

    from sesmax_ocean.spherical import (
        SphericalQG,
        SphericalQGState,
        SphericalSWM,
        SphericalSWMState,
    )

    kwargs, dt = CASES[family]
    out: Arrays = {}
    for case, (scheme, has_island) in SPHERICAL[family].items():
        rng = np.random.default_rng(0)
        wet_t, wet_u, wet_v = _wet(has_island)
        if family == "spherical_qg":
            model_class = SphericalQG
            state = SphericalQGState(
                potential_vorticity=jnp.asarray(1e-5 * rng.normal(size=SHAPE) * wet_t)
            )
        else:
            model_class = SphericalSWM
            state = SphericalSWMState(
                thickness=jnp.asarray(1000.0 + rng.normal(size=SHAPE)),
                zonal_velocity=jnp.asarray(0.1 * rng.normal(size=SHAPE) * wet_u),
                meridional_velocity=jnp.asarray(0.1 * rng.normal(size=SHAPE) * wet_v),
            )
        model = model_class.create(
            **SIZE,
            **kwargs,
            lat_range=LAT_RANGE,
            scheme=_schemes()[scheme],
            mask=island_mask() if has_island else None,
        )
        _integrate(out, case, model, state, dt)
    return out


def configs() -> Arrays:
    """The run configs: where they start, and their first chunk."""
    from sesmax_ocean.scenarios import build_ocean_run

    out: Arrays = {}
    for name in CONFIGS:
        spec = config_spec(name)
        run = build_ocean_run(spec)
        end = compute_chunk(run.model, run.state0, spec["timestepping"]["dt"])
        _record(out, name, "init", run.state0)
        _record(out, name, "end", end)
    return out


FAMILIES: dict[str, Callable[[], Arrays]] = {
    "configs": configs,
    "eval": eval_metrics,
    "barotropic_qg": partial(quasi_geostrophic, "barotropic_qg"),
    "baroclinic_qg": partial(quasi_geostrophic, "baroclinic_qg"),
    "nonlinear_sw": partial(shallow_water, "nonlinear_sw"),
    "multilayer_sw": partial(shallow_water, "multilayer_sw"),
    "reparameterized_qg": partial(shallow_water, "reparameterized_qg"),
    "spherical_sw": partial(spherical, "spherical_sw"),
    "spherical_qg": partial(spherical, "spherical_qg"),
}


@app.default
def main(*families: str) -> None:
    """Write the given families, or all of them.

    Args:
        families: Names of ``FAMILIES``; none writes every family.
    """
    unknown = set(families) - set(FAMILIES)
    if unknown:
        raise SystemExit(f"no such family: {sorted(unknown)}; one of {list(FAMILIES)}")
    with jax.enable_x64(True):
        for family in families or tuple(FAMILIES):
            path = REFERENCE / f"{family}.npz"
            np.savez_compressed(path, **FAMILIES[family]())
            logger.info("wrote {}", path)


if __name__ == "__main__":
    app()
