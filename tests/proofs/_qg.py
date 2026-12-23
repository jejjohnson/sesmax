"""The quasi-geostrophic models in a small basin, with free numbers for leaves.

noether cannot read a Fourier transform, so ψ is given where the models solve for it.
q and ψ are zero on the walls, which are rows and columns 0 and -2: a basin of
4 x 4 cells has 3 x 3 free points, and row and column -1 are ghosts.
"""

from __future__ import annotations

from typing import Any
from unittest import mock

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from gridax.schemes import Centred

from sesmax_ocean.qg import (
    BaroclinicQG,
    BaroclinicQGState,
    BarotropicQG,
    BarotropicQGState,
    ReparameterizedQG,
)

from . import _models


STATES = {BarotropicQG: BarotropicQGState, BaroclinicQG: BaroclinicQGState}


def built(factory: Any, **kwargs: Any) -> Any:
    """A model built with numbers, with NumPy's arrays, which a trace folds."""
    with jax.enable_x64(True):
        model = factory.create(nx=4, ny=4, **kwargs)
    return jax.tree.map(lambda x: np.asarray(x) if eqx.is_array(x) else x, model)


TWO_LAYERS = {"num_layers": 2, "H": (1.0, 1.0), "g_prime": (1.0, 1.0)}

ONE = built(BarotropicQG)
# with the Jacobian, which keeps the energy; the default WENO does not. ψ = 0 on the
# walls: the constant that keeps the volumes needs a solve.
TWO = built(BaroclinicQG, scheme=None, keep_volume=False, **TWO_LAYERS)
PROJECTED = built(ReparameterizedQG, scheme=Centred(2), **TWO_LAYERS)


def with_leaves(model: Any, dx: Any = 1.0, dy: Any = 1.0, **leaves: Any) -> Any:
    """``_models.with_leaves``, where the coefficients that are not given are 0.

    The wind is uniform.
    """
    zero = np.zeros(())
    values = {"beta": zero, "nu": zero, "kappa": zero, "tau": zero} | leaves
    model = eqx.tree_at(lambda m: m.wind_forcing, model, np.ones((6, 6)))
    return _models.with_leaves(model, dx, dy, **values)


def between_walls(field: Any) -> Any:
    """A field of the free points, zero on the walls and on the ghosts."""
    return jnp.pad(field, [(0, 0)] * (field.ndim - 2) + [(1, 2), (1, 2)])


def tendency_of(model: Any, psi: Any, q: Any) -> Any:
    """∂ₜq at the free points, from all the terms, where the solve gives ``psi``."""
    state = STATES[type(model)](potential_vorticity=between_walls(q))
    state = model.apply_boundary_conditions(state)
    with mock.patch.object(type(model), "_invert_pv", lambda *_: between_walls(psi)):
        rate = model.vector_field(0.0, state)
    return rate.potential_vorticity[..., 1:-2, 1:-2]


def reported(model: Any, psi: Any, q: Any) -> Any:
    """What ``diagnose`` reports where the solve gives ``psi``."""
    state = STATES[type(model)](potential_vorticity=between_walls(q))
    with mock.patch.object(type(model), "_invert_pv", lambda *_: between_walls(psi)):
        return model.diagnose(state)
