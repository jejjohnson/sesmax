"""The metrics give their reference numbers, on arrays and on located fields."""

from __future__ import annotations

import jax.numpy as jnp
import pytest
from equality import CASES, SIZE, float64, island_mask, load
from gridax import CField
from reference import assert_matches_reference

from sesmax_ocean.eval import compute_eval_metrics
from sesmax_testing import LinearShallowWater2D, LinearSW2DState


REFERENCE = load("eval")


@pytest.mark.parametrize("located", [False, True], ids=["arrays", "cfields"])
@pytest.mark.parametrize("case", sorted(REFERENCE))
def test_metrics_match_reference(case: str, located: bool) -> None:
    with float64():
        mask = island_mask() if case == "island" else None
        model = LinearShallowWater2D.create(**SIZE, **CASES["eval"][0], mask=mask)
        fields = {name: jnp.asarray(x) for name, x in REFERENCE[case]["init"].items()}
        if located:
            points = {"h": "T", "u": "U", "v": "V"}
            fields = {
                name: CField(x, ("y", "x"), loc=points[name])
                for name, x in fields.items()
            }
        metrics = compute_eval_metrics(model, LinearSW2DState(**fields))
        expected = REFERENCE[case]["metric"]
        assert set(metrics) == set(expected)
        for name, value in expected.items():
            assert_matches_reference(metrics[name], value, f"{case}/{name}")
