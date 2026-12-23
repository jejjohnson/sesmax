"""The testing component: models the run loop's own tests run."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from typing import Any

import jax.numpy as jnp
from gridax import CField

from sesmax_core import Model, State
from sesmax_core.component import (
    AssertionFailedError,
    BuiltRun,
    Component,
    Observable,
    on_grid,
)
from sesmax_core.fields import values
from sesmax_testing._src.toys.gfd_testcases import geostrophic_adjustment_2d
from sesmax_testing._src.toys.lorenz96 import L96State, Lorenz96
from sesmax_testing._src.toys.swm.linear_2d import POINTS, LinearShallowWater2D


def lorenz96_run(spec: Mapping[str, Any]) -> BuiltRun:
    """A Lorenz-96 ring, near its equilibrium.

    ``discretization`` takes ``nx``, ``scenario.initial_condition.params``
    ``perturbation`` and ``model.params`` ``F``. A non-empty ``scenario.nondim``
    marks the run as nondimensional; Lorenz-96 has no units to lose.
    """
    spec = on_grid(spec, ["nx"])
    scenario, model = spec["scenario"], spec["model"]
    F = float(model["params"].get("F", 8.0))
    initial = scenario["initial_condition"].get("params", {})
    x = jnp.full(int(scenario["grid"].get("nx", 40)), F)
    x = x.at[0].add(float(initial.get("perturbation", 0.01)))
    return BuiltRun(
        model=Lorenz96.create(F=F),
        state0=L96State(x=x),
        coordinates="nondimensional" if scenario.get("nondim") else "si",
    )


def linear_swm_run(spec: Mapping[str, Any]) -> BuiltRun:
    """The geostrophic adjustment of a step in height, in linear shallow water.

    ``discretization`` takes ``nx`` and ``ny``, ``scenario.grid`` ``Lx`` and ``Ly``,
    ``scenario.consts`` ``f0``, ``scenario.initial_condition.params`` ``amplitude`` and
    ``model.params`` ``H0``.
    """
    spec = on_grid(spec)
    scenario, model = spec["scenario"], spec["model"]
    grid = scenario["grid"]
    initial = scenario["initial_condition"].get("params", {})
    built, state0 = geostrophic_adjustment_2d(
        nx=int(grid.get("nx", 32)),
        ny=int(grid.get("ny", 32)),
        Lx=float(grid.get("Lx", 1e6)),
        Ly=float(grid.get("Ly", 1e6)),
        f0=float(scenario["consts"].get("f0", 1e-4)),
        H0=float(model["params"].get("H0", 100.0)),
        eta_max=float(initial.get("amplitude", 1.0)),
    )
    return BuiltRun(model=built, state0=state0)


def check_gravity_wave_cfl(spec: Any, model: Model, *, limit: float = 1.0) -> None:
    """``c Δt / Δx`` of the fastest wave, below a limit.

    Raises:
        AssertionFailedError: If it is not, or the model has no such wave.
    """
    if not isinstance(model, LinearShallowWater2D):
        raise AssertionFailedError(f"not a shallow-water model: {type(model).__name__}")
    speed = (model.consts.gravity * model.consts.H0) ** 0.5
    spacing = min(float(model.grid.spacing(axis)) for axis in "xy")
    courant = speed * spec.timestepping.dt / spacing
    if not courant < limit:
        raise AssertionFailedError(
            f"the Courant number {courant:.2f} is not below {limit}"
        )


def _evaluate(model: Model, state: State) -> dict[str, float]:
    """The largest value of each field."""
    del model
    return {
        f"largest_{name}": float(jnp.max(jnp.abs(values(getattr(state, name)))))
        for name in (field.name for field in dataclasses.fields(state))
    }


def _describe_numerics(model: Model) -> dict[str, Any]:
    """The class, and the boundary condition if there is one."""
    out = {"model_class": type(model).__name__}
    if hasattr(model, "bc_type"):
        out["bc"] = model.bc_type
    return out


def _located(name: str) -> Any:
    """``o(x)``: the field ``name`` of a state, on its own point."""

    def read(state: State) -> CField:
        return CField(
            values(getattr(state, name)), dims=("y", "x"), loc=getattr(POINTS, name)
        )

    return read


def _observables(model: Model) -> dict[str, Observable]:
    """The sea-surface height and the two velocities of the linear shallow water.

    ``"ssh"`` is the height perturbation at T, ``"u"`` at U and ``"v"`` at V,
    each read with the model's grid and its land; other models show none.
    """
    if not isinstance(model, LinearShallowWater2D):
        return {}
    return {
        name: Observable(read=_located(field), grid=model.grid, mask=model.mask)
        for name, field in (("ssh", "h"), ("u", "u"), ("v", "v"))
    }


#: The test problems, as a component a run spec can name.
COMPONENT = Component(
    name="testing",
    models={"lorenz96": lorenz96_run, "linear_swm": linear_swm_run},
    checks={"gravity_wave_cfl": check_gravity_wave_cfl},
    evaluate=_evaluate,
    field_units={"linear_swm": {"h": "m", "u": "m/s", "v": "m/s"}},
    describe_numerics=_describe_numerics,
    observables=_observables,
)
