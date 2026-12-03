"""The balance scores of eval are diagnostix.skill's, on the model's C-grid.

Oracle: somax's formulas of ``rms_divergence`` and ``geostrophic_imbalance``,
the version that preceded diagnostix, written out here on the model's own
``ops``. The numeric changes are two. The means are over the wet points only
(diagnostix's mask), where somax's were over every interior point, so with
land the value moves (by 2.4 % for the divergence of the ``island`` case) and
without land it does not. And the ``eps = 1e-30`` of the imbalance's
denominator is gone: a state of rest still gives 0.0, and a state with no flow
but a slope in height gives NaN where it gave about 1e30.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest
from equality import CASES, SIZE, float64, island_mask, load

from sesmax_core.fields import placed
from sesmax_ocean.eval import geostrophic_imbalance, rms_divergence
from sesmax_testing import LinearShallowWater2D, LinearSW2DState


REFERENCE = load("eval")
INTERIOR = (slice(1, -1), slice(1, -1))


def _somax_divergence(u, v, ops, wet):
    """somax's sqrt(<(∇·u)²>) over the interior, here over its wet T points."""
    div = ops.divergence(u, v)[INTERIOR]
    return jnp.sqrt(jnp.mean(div[wet[INTERIOR]] ** 2))


def _somax_imbalance(model, state, wet_u, wet_v):
    """somax's rms(r) / rms(coriolis), here over the wet U and V points."""
    g, ops = model.consts.gravity, model.ops
    cor_u, cor_v = ops.coriolis(state.u, state.v, f=placed(model.f_field, state.u, "T"))
    res_u = -g * ops.difference(state.h, axis="x", src="T", dst="U") + cor_u
    res_v = -g * ops.difference(state.h, axis="y", src="T", dst="V") + cor_v
    u_pts, v_pts = wet_u[INTERIOR], wet_v[INTERIOR]

    def mean_square(field, wet):
        return jnp.mean(field[INTERIOR][wet] ** 2)

    residual = mean_square(res_u, u_pts) + mean_square(res_v, v_pts)
    scale = mean_square(cor_u, u_pts) + mean_square(cor_v, v_pts)
    return jnp.sqrt(residual / scale)


@pytest.mark.parametrize("case", sorted(REFERENCE))
def test_scores_are_somax_formulas_over_the_wet_points(case: str) -> None:
    with float64():
        mask = island_mask() if case == "island" else None
        model = LinearShallowWater2D.create(**SIZE, **CASES["eval"][0], mask=mask)
        fields = {name: jnp.asarray(x) for name, x in REFERENCE[case]["init"].items()}
        state = LinearSW2DState(**fields)
        everywhere = np.ones(state.u.shape, dtype=bool)
        wet = {
            at: everywhere if mask is None else np.asarray(mask.wet(at=at))
            for at in ("T", "U", "V")
        }
        divergence = rms_divergence(state.u, state.v, model.ops)
        imbalance = geostrophic_imbalance(model, state)
        np.testing.assert_allclose(
            float(divergence),
            float(_somax_divergence(state.u, state.v, model.ops, wet["T"])),
            rtol=1e-12,
        )
        np.testing.assert_allclose(
            float(imbalance),
            float(_somax_imbalance(model, state, wet["U"], wet["V"])),
            rtol=1e-12,
        )


def test_land_moves_the_divergence_by_the_share_of_wet_cells() -> None:
    """Land has no divergence, so only the count in the mean changes."""
    with float64():
        mask = island_mask()
        model = LinearShallowWater2D.create(**SIZE, **CASES["eval"][0], mask=mask)
        fields = {
            name: jnp.asarray(x) for name, x in REFERENCE["island"]["init"].items()
        }
        state = LinearSW2DState(**fields)
        wet = np.asarray(mask.wet(at="T"))[INTERIOR]
        everywhere = np.ones_like(wet)
        # somax's mean, over every interior point
        somax = _somax_divergence(state.u, state.v, model.ops, np.pad(everywhere, 1))
        expected = float(somax) * np.sqrt(wet.size / wet.sum())
        new = float(rms_divergence(state.u, state.v, model.ops))
        np.testing.assert_allclose(new, expected, rtol=1e-12)
        np.testing.assert_allclose(new / float(somax), 1.0243, atol=1e-4)


@pytest.fixture
def model() -> LinearShallowWater2D:
    return LinearShallowWater2D.create(nx=16, ny=16, Lx=1e6, Ly=1e6, f0=1e-4, beta=0.0)


def test_rest_is_balanced(model: LinearShallowWater2D) -> None:
    zeros = jnp.zeros((model.grid.Ny, model.grid.Nx))
    state = LinearSW2DState(h=zeros + 1.0, u=zeros, v=zeros)
    assert float(geostrophic_imbalance(model, state)) == 0.0


def test_a_slope_without_flow_has_no_imbalance(model: LinearShallowWater2D) -> None:
    """No Coriolis term to compare with: NaN, where somax's eps gave ~1e30."""
    zeros = jnp.zeros((model.grid.Ny, model.grid.Nx))
    x = jnp.arange(model.grid.Nx, dtype=zeros.dtype) * model.grid.spacing("x")
    state = LinearSW2DState(h=zeros + 1e-3 * x, u=zeros, v=zeros)
    assert np.isnan(float(geostrophic_imbalance(model, state)))
