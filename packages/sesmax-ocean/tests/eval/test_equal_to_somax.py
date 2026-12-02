"""The metrics give somax's numbers, on arrays and on located fields.

With land (the ``island`` case), ``rms_divergence`` and
``geostrophic_imbalance`` are diagnostix's, which average over the wet points
only, where somax averaged over every interior point; those two are checked
against somax's formula over the wet points in ``test_balance_scores.py``.
"""

from __future__ import annotations

import jax.numpy as jnp
import pytest
from equality import CASES, SIZE, float64, island_mask, load
from gridax import CField
from somax_reference import assert_equal_to_somax

from sesmax_ocean.eval import compute_eval_metrics
from sesmax_testing import LinearShallowWater2D, LinearSW2DState


REFERENCE = load("eval")

# The scores whose mean is over the wet points (diagnostix.skill), not somax's.
WET_MEANS = {"rms_divergence", "geostrophic_imbalance"}


@pytest.mark.parametrize("located", [False, True], ids=["arrays", "cfields"])
@pytest.mark.parametrize("case", sorted(REFERENCE))
def test_metrics_equal_somax(case: str, located: bool) -> None:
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
            if case == "island" and name in WET_MEANS:
                continue
            assert_equal_to_somax(metrics[name], value, f"{case}/{name}")
