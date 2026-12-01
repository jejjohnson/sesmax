"""What an ocean model shows: sea-surface height and surface velocity."""

from __future__ import annotations

from collections.abc import Callable

import paramax
from geophysix.constants import STANDARD
from gridax import CField
from jaxtyping import Array, PyTree

from sesmax_core import Model
from sesmax_core.component import Observable
from sesmax_core.fields import values
from sesmax_ocean._src.qg.baroclinic import BaroclinicQG
from sesmax_ocean._src.qg.barotropic import BarotropicQG
from sesmax_ocean._src.qg.reparameterized import ReparameterizedQG
from sesmax_ocean._src.spherical.qg import SphericalQG
from sesmax_ocean._src.spherical.swm import SphericalSWM
from sesmax_ocean._src.swm.multilayer import MultilayerShallowWater2D
from sesmax_ocean._src.swm.nonlinear_2d import NonlinearShallowWater2D


__all__ = ["ocean_observables"]

_DIMS = ("y", "x")
_SHALLOW_WATER = (
    NonlinearShallowWater2D,
    MultilayerShallowWater2D,
    ReparameterizedQG,
    SphericalSWM,
)


def _located(read: Callable[[PyTree], Array], loc: str) -> Callable[[PyTree], CField]:
    """``read``, with its result placed on the point ``loc``."""

    def located(state: PyTree) -> CField:
        return CField(read(state), dims=_DIMS, loc=loc)

    return located


def _quasi_geostrophic(model: Model) -> dict[str, Callable[[PyTree], CField]]:
    """``η = f ψ₁ / g`` at T, and ``u = -∂ᵧψ₁``, ``v = ∂ₓψ₁`` where computed."""
    # A prior on a leaf (sesmax_param.with_prior) wraps it, so the constants are
    # read from the unwrapped model.
    unwrapped = paramax.unwrap(model)
    layered = isinstance(model, BaroclinicQG)
    # The barotropic and spherical models are rigid-lid and carry no gravity: the
    # height is the one a free surface at standard gravity would have.
    g = unwrapped.strat.g_prime[0] if layered else STANDARD.standard_gravity
    f = unwrapped.f_field if isinstance(model, SphericalQG) else unwrapped.consts.f0

    def top(field: Array) -> Array:
        return field[0] if layered else field

    if isinstance(model, SphericalQG):

        def psi(state: PyTree) -> Array:
            return unwrapped.invert_pv(values(state.q))

        def ssh(state: PyTree) -> Array:
            return f * psi(state) / g

        def u(state: PyTree) -> Array:
            return unwrapped.velocities(psi(state))[0]

        def v(state: PyTree) -> Array:
            return unwrapped.velocities(psi(state))[1]

        return {"ssh": _located(ssh, "T"), "u": _located(u, "U"), "v": _located(v, "V")}

    def ssh(state: PyTree) -> Array:
        return f * top(unwrapped._invert_pv(values(state.q))) / g

    def u(state: PyTree) -> Array:
        return top(unwrapped.diagnose(state).u)

    def v(state: PyTree) -> Array:
        return top(unwrapped.diagnose(state).v)

    # diagnose takes u = -∂ᵧψ with a y-difference from T to V, and v = ∂ₓψ with an
    # x-difference from T to U, so those are their points.
    return {"ssh": _located(ssh, "T"), "u": _located(u, "V"), "v": _located(v, "U")}


def _shallow_water(model: Model) -> dict[str, Callable[[PyTree], CField]]:
    """``η = Σₖ hₖ - Σₖ Hₖ`` at T, and the top layer's ``u`` at U and ``v`` at V."""
    layered = isinstance(model, MultilayerShallowWater2D | ReparameterizedQG)
    # A prior on a leaf wraps it, so the rest depth is read unwrapped.
    unwrapped = paramax.unwrap(model)
    if layered:
        swm = unwrapped.swm if isinstance(model, ReparameterizedQG) else unwrapped
        rest = swm.strat.H.sum()
    else:
        rest = unwrapped.consts.H0

    def ssh(state: PyTree) -> Array:
        h = values(state.h)
        return (h.sum(axis=0) if layered else h) - rest

    def top(name: str) -> Callable[[PyTree], Array]:
        def read(state: PyTree) -> Array:
            field = values(getattr(state, name))
            return field[0] if layered else field

        return read

    return {
        "ssh": _located(ssh, "T"),
        "u": _located(top("u"), "U"),
        "v": _located(top("v"), "V"),
    }


def ocean_observables(model: Model) -> dict[str, Observable]:
    r"""What an ocean model shows: sea-surface height and surface velocity.

    Each is an ``Observable``: a reading of the state as a located field, with
    the model's grid and mask, so an experiment can read it along a track.

    - ``"ssh"``, the sea-surface height at T: :math:`f \psi_1 / g` after the
      inversion in quasi-geostrophy, :math:`\sum_k h_k - \sum_k H_k` in
      shallow water.
    - ``"u"``, the eastward surface velocity: :math:`-\partial_y \psi_1`, or
      :math:`u_1` at U.
    - ``"v"``, the northward surface velocity: :math:`\partial_x \psi_1`, or
      :math:`v_1` at V.

    The subscript 1 is the top layer. The height is the anomaly about the
    model's rest, as the design recommends for SO-6: an altimeter product's
    mean dynamic topography enters as a covariate, outside the model. In the
    layered QG model ``g`` is the surface's ``strat.g_prime[0]``; the
    barotropic and spherical QG models are rigid-lid and carry no gravity, so
    their height is the one a free surface would have at standard gravity
    (geophysix's ``STANDARD.standard_gravity``). On the sphere ``f`` is the
    field ``2 Omega sin(lat)``. The Cartesian QG velocities sit where
    ``diagnose`` puts them: ``u`` from a y-difference of ψ at V, ``v`` from an
    x-difference at U; the spherical ones at U and V.

    Args:
        model: The model. One that is not the ocean's shows nothing.

    Returns:
        ``{"ssh": ..., "u": ..., "v": ...}``, or an empty dict.

    Examples:
        >>> import jax.numpy as jnp
        >>> from sesmax_ocean.observables import ocean_observables
        >>> from sesmax_ocean.swm import NonlinearShallowWater2D, NonlinearSW2DState
        >>> model = NonlinearShallowWater2D.create(nx=4, ny=4, H0=100.0)
        >>> rest = jnp.zeros((6, 6))
        >>> state = NonlinearSW2DState(h=rest + 101.0, u=rest, v=rest)
        >>> ssh = ocean_observables(model)["ssh"].read(state)
        >>> ssh.loc, float(ssh.data.max())
        ('T', 1.0)
    """
    if isinstance(model, BarotropicQG | BaroclinicQG | SphericalQG):
        reads = _quasi_geostrophic(model)
    elif isinstance(model, _SHALLOW_WATER):
        reads = _shallow_water(model)
    else:
        return {}
    grid_owner = model.swm if isinstance(model, ReparameterizedQG) else model
    return {
        name: Observable(read=read, grid=grid_owner.grid, mask=grid_owner.mask)
        for name, read in reads.items()
    }
