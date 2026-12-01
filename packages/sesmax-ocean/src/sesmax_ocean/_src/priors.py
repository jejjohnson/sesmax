"""The priors of an ocean model's state, which its component registers."""

from __future__ import annotations

import dataclasses

import jax.numpy as jnp
from jaxtyping import Array, PyTree

from sesmax_core import Model
from sesmax_core.fields import values
from sesmax_ocean._src.qg.baroclinic import BaroclinicQG
from sesmax_ocean._src.qg.barotropic import BarotropicQG
from sesmax_ocean._src.qg.reparameterized import ReparameterizedQG
from sesmax_ocean._src.spherical.qg import SphericalQG
from sesmax_ocean._src.spherical.swm import SphericalSWM
from sesmax_ocean._src.swm.multilayer import MultilayerShallowWater2D
from sesmax_ocean._src.swm.nonlinear_2d import NonlinearShallowWater2D
from sesmax_param import Gaussian


__all__ = ["ocean_priors"]

#: The classes of the ocean's models, the ones it registers priors for.
OCEAN_MODELS = (
    BarotropicQG,
    BaroclinicQG,
    ReparameterizedQG,
    NonlinearShallowWater2D,
    MultilayerShallowWater2D,
    SphericalSWM,
    SphericalQG,
)


def _spread(field: Array) -> Array:
    """The standard deviation of a field over its interior cells, per layer.

    A field with no spread (a state at rest) gets the machine epsilon of its
    dtype, in its own units, so the prior holds it at the background.
    """
    interior = values(field)[..., 1:-1, 1:-1]
    spread = jnp.std(interior, axis=(-2, -1), keepdims=True)
    return jnp.where(spread > 0.0, spread, jnp.finfo(spread.dtype).eps)


def ocean_priors(model: Model, background: PyTree) -> dict[str, Gaussian]:
    r"""The prior of an ocean model's initial state, centred on a background.

    ``x0 ~ N(mu_x, sigma_x^2)`` per field: the mean :math:`\mu_x` is
    ``background`` and :math:`\sigma_x` is the field's own spread, the standard
    deviation of the background field over the interior cells (per layer in the
    layered models), so each scale is in the field's own units. A field with no
    spread (a velocity at rest) says nothing about its scale; it gets the
    machine epsilon of its dtype, which holds it at the background, and an
    entry of ``Problem.unknowns`` gives it a prior of its own.

    The priors of drag, viscosity and wind sit in ``sesmax-param``, on the
    leaves of the terms. The layer depths get none here: they reach the
    dynamics through the modal transform built once by ``create``, so a
    change of ``strat.H`` alone would not move the run.

    Args:
        model: The model. One that is not the ocean's gets no priors.
        background: The background state, the prior's mean.

    Returns:
        ``{"state": Gaussian}``, or an empty dict for a model of another
        component.

    Examples:
        >>> import jax.numpy as jnp
        >>> from sesmax_ocean.priors import ocean_priors
        >>> from sesmax_ocean.qg import BarotropicQG, BarotropicQGState
        >>> model = BarotropicQG.create(nx=8, ny=8)
        >>> q = jnp.zeros((10, 10)).at[3, 4].set(1e-6)
        >>> prior = ocean_priors(model, BarotropicQGState(q=q))["state"]
        >>> prior.mean.q is q, prior.std.q.shape
        (True, (1, 1))
    """
    if not isinstance(model, OCEAN_MODELS):
        return {}
    names = [field.name for field in dataclasses.fields(background)]
    spreads = {name: _spread(getattr(background, name)) for name in names}
    std = dataclasses.replace(background, **spreads)
    return {"state": Gaussian(mean=background, std=std)}
