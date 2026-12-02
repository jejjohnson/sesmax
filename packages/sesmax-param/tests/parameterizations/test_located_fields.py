"""Every parameterization gives the same tendency on located fields as on arrays.

A state's field may be a `gridax.CField`, which has no arithmetic: a term reads
its values and puts its tendency back on the field's point.
"""

from __future__ import annotations

import gridax
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from gridax import CField
from jaxtyping import Array

from sesmax_core import State
from sesmax_core.fields import values
from sesmax_param.parameterizations import (
    BiharmonicDiffusion,
    HarmonicDiffusion,
    Hyperviscosity,
    LearnedViscosity,
    LinearDrag,
    QuadraticDrag,
    RayleighRelaxation,
    Smagorinsky,
)


class Flow(State):
    u: Array
    v: Array
    h: Array


GRID = gridax.CartesianCGrid2D.from_interior(6, 6, 6.0, 6.0)
LOC = {"u": "U", "v": "V", "h": "T"}


def _states() -> tuple[Flow, Flow]:
    keys = jax.random.split(jax.random.key(0), 3)
    u, v, h = (jax.random.normal(k, GRID.shape) for k in keys)
    arrays = Flow(u=u, v=v, h=h + 5.0)
    located = Flow(
        **{n: CField(getattr(arrays, n), ("y", "x"), loc=LOC[n]) for n in LOC}
    )
    return arrays, located


def _network(fields: jnp.ndarray) -> jnp.ndarray:
    return jnp.sum(fields, axis=0)


TERMS = {
    "rayleigh": RayleighRelaxation(0.5, fields=("h",), reference=1.0),
    "rayleigh_grid": RayleighRelaxation(0.5, fields=("h",), grid=GRID),
    "harmonic": HarmonicDiffusion(0.5, fields=("h",), grid=GRID),
    "biharmonic": BiharmonicDiffusion(0.5, fields=("h",), grid=GRID),
    "hyperviscosity": Hyperviscosity(0.5, fields=("h",), grid=GRID, order=3),
    "linear_drag": LinearDrag(0.5),
    "linear_drag_grid": LinearDrag(0.5, grid=GRID),
    "quadratic_drag": QuadraticDrag(1e-3, thickness="h"),
    "quadratic_drag_grid": QuadraticDrag(1e-3, thickness="h", grid=GRID),
    "smagorinsky": Smagorinsky(0.1, grid=GRID),
    "learned_viscosity": LearnedViscosity(_network, grid=GRID),
}


@pytest.mark.parametrize("name", list(TERMS))
def test_a_term_on_located_fields_equals_it_on_arrays(name: str) -> None:
    """Same numbers, and each tendency on its field's point."""
    arrays, located = _states()
    term = TERMS[name]
    expected, tendency = term(0.0, arrays), term(0.0, located)
    assert jax.tree.structure(tendency) == jax.tree.structure(located)
    for field, loc in LOC.items():
        out = getattr(tendency, field)
        assert isinstance(out, CField)
        assert out.loc == loc
        np.testing.assert_array_equal(values(out), getattr(expected, field))
