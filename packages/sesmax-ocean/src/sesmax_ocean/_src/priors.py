"""The priors of an ocean model's state, which its component registers."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from typing import Any

import einx
import jax
import jax.core
import jax.numpy as jnp
import numpy as np
import paramax
from gridax import Mask2D, apply_mask
from jaxtyping import Array, Float, PyTree

from sesmax_core import Model
from sesmax_core.fields import each, is_field, values
from sesmax_ocean._src.errors import PriorError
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

#: The point of each plain-array field of an ocean state; a field carries its own.
_POINT = {
    "potential_vorticity": "T",
    "thickness": "T",
    "zonal_velocity": "U",
    "meridional_velocity": "V",
}


def _spread(
    field: Any, mask: Mask2D | None, point: str | None
) -> Float[Array, "*layer 1 1"]:
    """The standard deviation of a field over its interior cells, per layer.

    σ = √(Σᵢ wᵢ (xᵢ − x̄)² / Σᵢ wᵢ), with x̄ = Σᵢ wᵢ xᵢ / Σᵢ wᵢ over the interior
    cells i, and wᵢ one on the wet cells of the field's point (every cell without
    a mask).
    """
    interior = values(field)[..., 1:-1, 1:-1]
    if mask is None:
        return einx.std("... [y x] -> ... 1 1", interior)
    ones = each(jnp.ones_like, field)
    at = None if is_field(field) else point
    wet = values(apply_mask(ones, mask, at=at))
    weight = wet[..., 1:-1, 1:-1]
    # Σᵢ wᵢ
    count = einx.sum("... [y x] -> ... 1 1", weight)
    # x̄ = Σᵢ wᵢ xᵢ / Σᵢ wᵢ
    weighted = weight * interior
    mean = einx.sum("... [y x] -> ... 1 1", weighted) / count
    # Σᵢ wᵢ (xᵢ − x̄)²
    squared_anomaly = weight * (interior - mean) ** 2
    variance = einx.sum("... [y x] -> ... 1 1", squared_anomaly) / count
    # σ = √(Σᵢ wᵢ (xᵢ − x̄)² / Σᵢ wᵢ)
    return jnp.sqrt(variance)


def _check_spread(name: str, spread: Float[Array, "*layer 1 1"]) -> None:
    """Refuse a field with no spread, when its values are concrete."""
    if isinstance(spread, jax.core.Tracer):
        return
    if np.any(np.asarray(spread) <= 0.0):
        raise PriorError(
            f"The background field {name!r} has no spread (a field at rest), so "
            "it says nothing about its scale: give one with "
            f"ocean_priors(..., scales={{{name!r}: ...}}), in the field's units."
        )


def ocean_priors(
    model: Model, background: PyTree, scales: Mapping[str, Any] | None = None
) -> dict[str, Gaussian]:
    """The prior of an ocean model's initial state, centred on a background.

    x₀ ~ 𝒩(μ_x, σ_x²) per field: the mean μ_x is ``background`` and σ_x is the
    field's own spread, the standard deviation of the background field over the
    interior cells (per layer in the layered models), so each scale is in the
    field's own units. With a mask,
    only the wet cells of the field's point count. Over a seabed the spread of a
    thickness is that of h + b, the surface or the lowest interface. An
    entry of ``scales`` replaces the derived scale of its field.

    A field with no spread (a velocity at rest) says nothing about its scale,
    so it is refused: give its scale in ``scales``. The check runs on concrete
    values, when the priors are built outside a trace (as ``Problem.size``
    builds them before any solve); inside a trace the spread is not known and
    the derived scale is used as it is.

    The priors of drag, viscosity and wind sit in ``sesmax-param``, on the
    leaves of the terms. The layer depths get none here: they reach the
    dynamics through the modal transform built once by ``create``, so a
    change of ``strat.H`` alone would not move the run.

    Args:
        model: The model. One that is not the ocean's, or runs on a mesh, gets no
            priors.
        background: The background state, the prior's mean.
        scales: The scale of a field by its name, in the field's units, in
            place of its spread: a number, or an array that broadcasts to
            one scale per layer.

    Returns:
        ``{"state": Gaussian}``, or an empty dict for a model of another
        component.

    Raises:
        PriorError: If a field without an entry in ``scales`` has no spread
            on a layer, or ``scales`` names a field the state does not have.

    Examples:
        The background is the mean, and its spread the scale:

        >>> import jax.numpy as jnp
        >>> from sesmax_ocean.priors import ocean_priors
        >>> from sesmax_ocean.qg import BarotropicQG, BarotropicQGState
        >>> model = BarotropicQG.create(nx=8, ny=8)
        >>> q = jnp.zeros((10, 10)).at[3, 4].set(1e-6)
        >>> prior = ocean_priors(model, BarotropicQGState(potential_vorticity=q))[
        ...     "state"
        ... ]
        >>> prior.mean.potential_vorticity is q, prior.std.potential_vorticity.shape
        (True, (1, 1))

        A field at rest has no spread, so its scale has to be given:

        >>> rest = BarotropicQGState(potential_vorticity=jnp.zeros((10, 10)))
        >>> ocean_priors(model, rest)  # doctest: +IGNORE_EXCEPTION_DETAIL
        Traceback (most recent call last):
        ...
        PriorError: The background field 'q' has no spread
        >>> prior = ocean_priors(model, rest, scales={"potential_vorticity": 1e-6})[
        ...     "state"
        ... ]
        >>> bool(jnp.allclose(prior.std.potential_vorticity, 1e-6))
        True
    """
    if not isinstance(model, OCEAN_MODELS):
        return {}
    names = [field.name for field in dataclasses.fields(background)]
    scales = dict(scales or {})
    unknown = sorted(set(scales) - set(names))
    if unknown:
        raise PriorError(f"scales names {unknown}, not fields of {names}.")
    mask = model.mask
    # A prior on the seabed wraps it.
    unwrapped = paramax.unwrap(model)
    seabed = getattr(unwrapped, "seabed", None)
    spreads = {}
    for name in names:
        field = getattr(background, name)
        if name in scales:
            per_layer = _spread(field, None, None)
            scale = jnp.asarray(scales[name])
            spread = jnp.broadcast_to(scale, per_layer.shape)
        else:
            if name == "thickness" and seabed is not None:
                # the spread of h + b: that of h alone is the relief of the seabed
                standing = seabed
                if isinstance(unwrapped, MultilayerShallowWater2D):
                    standing = unwrapped.standing_height(values(field))
                field = each(lambda h, b=standing: h + b, field)
            spread = _spread(field, mask, _POINT.get(name))
            _check_spread(name, spread)
        spreads[name] = spread
    std = dataclasses.replace(background, **spreads)
    return {"state": Gaussian(mean=background, std=std)}
