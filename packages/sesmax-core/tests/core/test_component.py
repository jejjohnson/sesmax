"""A component registers its models without the package that runs them."""

from __future__ import annotations

import dataclasses

import jax.numpy as jnp
import pytest

from sesmax_core.component import BuiltRun, Component, on_grid
from sesmax_testing import L96State, Lorenz96


def _build(spec) -> BuiltRun:
    model = Lorenz96.create(F=spec["F"])
    return BuiltRun(model=model, state0=L96State(x=jnp.arange(spec["n"], dtype=float)))


COMPONENT = Component(name="toys", models={"lorenz96": _build})


def test_a_builder_gives_a_model_and_its_state() -> None:
    run = COMPONENT.models["lorenz96"]({"F": 8.0, "n": 6})
    assert run.state0.x.shape == (6,)
    assert run.coordinates == "si"
    assert run.model.step(run.state0, 0.01).x.shape == (6,)


def test_the_optional_parts_are_empty() -> None:
    assert dict(COMPONENT.checks) == dict(COMPONENT.scenarios) == {}
    assert dict(COMPONENT.field_units) == {}
    assert COMPONENT.evaluate is None
    assert COMPONENT.describe_numerics is None
    assert COMPONENT.priors is None
    assert COMPONENT.observables is None


def test_a_component_does_not_change() -> None:
    with pytest.raises(dataclasses.FrozenInstanceError):
        COMPONENT.name = "other"  # type: ignore[misc]


def _spec(**discretization) -> dict:
    return {
        "scenario": {"name": "box", "grid": {"Lx": 1.0}},
        "model": {"name": "toy", "params": {"nu": 2.0}},
        "discretization": discretization,
    }


def test_the_grid_goes_where_a_builder_reads_it() -> None:
    spec = _spec(kind="grid", nx=8, ny=4, scheme="weno5")
    blocks = on_grid(spec, ("nx", "ny", "scheme"))
    assert blocks == {
        "scenario": {"name": "box", "grid": {"Lx": 1.0, "nx": 8, "ny": 4}},
        "model": {"name": "toy", "params": {"nu": 2.0, "method": "weno5"}},
    }
    assert spec == _spec(kind="grid", nx=8, ny=4, scheme="weno5")


def test_a_spec_without_a_discretization_is_as_it_was() -> None:
    spec = _spec()
    del spec["discretization"]
    spec["scenario"]["grid"] |= {"nx": 8, "ny": 4}
    assert on_grid(spec) == spec


@pytest.mark.parametrize(
    ("discretization", "message"),
    [
        ({"kind": "mesh"}, "'mesh' is not a grid"),
        ({"nx": 8, "scheme": "weno5"}, r"'toy' reads no \['scheme'\]"),
        ({"nz": 8}, r"reads no \['nz'\]"),
    ],
)
def test_a_discretization_the_model_does_not_read_is_refused(
    discretization: dict, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        on_grid(_spec(**discretization))


def test_a_setting_given_twice_is_refused() -> None:
    spec = _spec(nx=8)
    spec["scenario"]["grid"]["nx"] = 8
    with pytest.raises(ValueError, match=r"discretization\.nx and scenario\.grid\.nx"):
        on_grid(spec)
