"""A state of one grid read on a finer one, so a coarse spin-up starts a fine run."""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import einx
import jax.numpy as jnp
import numpy as np
import paramax
from functax.geometry import Axis, RectilinearGrid
from functax.interp import Linear
from gridax import CartesianCGrid2D, area_mean
from jaxtyping import Array, Float, PyTree

from sesmax_core import Model
from sesmax_core.fields import placed, values
from sesmax_ocean._src.qg.backscatter import BackscatterQG
from sesmax_ocean._src.qg.baroclinic import BaroclinicQG
from sesmax_ocean._src.qg.barotropic import BarotropicQG
from sesmax_ocean._src.qg.mixed_layer import MixedLayerQG
from sesmax_ocean._src.qg.reparameterized import ReparameterizedQG
from sesmax_ocean._src.swm._shared import points_of
from sesmax_ocean._src.swm.multilayer import MultilayerShallowWater2D
from sesmax_ocean._src.swm.nonlinear_2d import NonlinearShallowWater2D


__all__ = ["regrid_state"]

_QG = (BarotropicQG, BaroclinicQG)
_SHALLOW_WATER = (NonlinearShallowWater2D, MultilayerShallowWater2D, ReparameterizedQG)


def _nodes(cells: int, wanted: int, *, centred: bool) -> tuple[slice, slice, Axis]:
    """The nodes to read from and to write at along an axis, and where the latter are.

    A position is an index of the source, worked out in float64 on the host: in
    float32 the last face may round to beyond the source, where a read is NaN. A point
    on the faces is at j = 0, …, N, the walls included; one in the cells at j − ½, and
    its ghosts at 0 and N + 1 are nodes to read from.
    """
    if centred:
        # j_c = (j_f − ½) N_c / N_f + ½
        index = (np.arange(1, wanted + 1) - 0.5) * cells / wanted + 0.5
        return slice(None), slice(1, -1), Axis(jnp.asarray(index))
    # j_c = j_f N_c / N_f
    index = np.arange(wanted + 1) * cells / wanted
    return slice(0, -1), slice(0, -1), Axis(jnp.asarray(index))


def _refined(
    field: Float[Array, "*layer y x"],
    source: CartesianCGrid2D,
    target: CartesianCGrid2D,
    at: str,
) -> Float[Array, "*layer Y X"]:
    """A field at the points ``at``, read bilinearly at those of a finer grid.

    The ghosts that are not read are zero; the boundary conditions fill them.
    """
    y_from, y_to, y = _nodes(source.Ny - 2, target.Ny - 2, centred=at in "TU")
    x_from, x_to, x = _nodes(source.Nx - 2, target.Nx - 2, centred=at in "TV")
    read = field[..., y_from, x_from]
    nodes = RectilinearGrid(tuple(Axis(jnp.arange(float(n))) for n in read.shape[-2:]))
    plan = Linear().plan(nodes, RectilinearGrid((y, x)))
    fine = plan(einx.id("... y x -> ... (y x)", read)).astype(field.dtype)
    out = jnp.zeros((*field.shape[:-2], target.Ny, target.Nx), dtype=field.dtype)
    return out.at[..., y_to, x_to].set(
        einx.id("... (y x) -> ... y x", fine, x=x.values.size)
    )


def _require_a_finer_box(source: Any, target: Any) -> None:
    """Refuse two models between which a state cannot be read point by point."""
    if type(source) is not type(target):
        raise ValueError(
            f"cannot regrid a state of {type(source).__name__} for "
            f"{type(target).__name__}: the two runs must have one model"
        )
    if not isinstance(source, _QG + _SHALLOW_WATER):
        raise ValueError(f"cannot regrid a state of {type(source).__name__}")
    inner = [getattr(model, "swm", model) for model in (source, target)]
    walls = [getattr(model, "bc_type", None) for model in inner]
    if walls[0] != walls[1]:
        raise ValueError(
            f"cannot regrid a state with bc={walls[0]!r} for a run with bc={walls[1]!r}"
        )
    for model in inner:
        if model.mask is not None or getattr(model, "seabed", None) is not None:
            raise ValueError(
                "cannot regrid a state over a coast or a seabed: a value next to "
                "land would be read from land"
            )
    coarse, fine = source.grid, target.grid
    for side in ("Lx", "Ly"):
        lengths = float(getattr(coarse, side)), float(getattr(fine, side))
        if not math.isclose(*lengths, rel_tol=1e-6):
            raise ValueError(
                f"cannot regrid a state of another domain: {side} is {lengths[0]:g} "
                f"in its run and {lengths[1]:g} in this one"
            )
    if fine.Nx < coarse.Nx or fine.Ny < coarse.Ny:
        raise ValueError(
            f"cannot regrid a state to fewer cells, {coarse.Nx - 2} x "
            f"{coarse.Ny - 2} to {fine.Nx - 2} x {fine.Ny - 2}: reading points "
            "would alias what the coarser grid cannot hold"
        )


def regrid_state(source: Model, state: PyTree, target: Model) -> PyTree:
    """A state of ``source`` on the finer grid of ``target``, to start a run from.

    Each prognostic field is read bilinearly at its own points, which adds no
    extrema: the potential vorticity q of a quasi-geostrophic model, and h, u and v
    of a shallow-water one. The boundary conditions of ``target`` follow.

    - q is read rather than ψ. ψ is the inversion of q, two orders smoother, so it
      is balanced and accurate whatever q is. The other way round,
      q = ∇²ψ differentiates the interpolant twice, and has a spike at every
      coarse node.
    - The volume of each layer of a shallow-water model is kept, by a factor on h,
      which leaves a thin layer positive.
    - h, u and v are no longer in geostrophic balance after they are read, so a
      shallow-water run starts with gravity waves, which friction takes out.
      ``ReparameterizedQG`` projects them out, which sets its volumes too.

    What the coarse grid did not resolve is not made: the fine run still has to
    sharpen its boundary currents and grow its eddies.

    Args:
        source: The model that ``state`` is of.
        state: The state, on the grid of ``source``.
        target: The same model on a grid with as many cells or more each way. Maps of
            f and c must be the same functions of place on both; that is not checked.

    Returns:
        The state on the grid of ``target``, with its boundary conditions.

    Raises:
        ValueError: If the models are not one class, on one domain, with one number
            of layers and one kind of boundary; if only one has eddies or
            maps of f and c; if ``target`` is coarser; or if either has a coast, a
            seabed or spherical coordinates.

    Examples:
        >>> import jax.numpy as jnp
        >>> from sesmax_ocean.qg import BarotropicQG, BarotropicQGState
        >>> from sesmax_ocean.regrid import regrid_state
        >>> coarse, fine = (BarotropicQG.create(nx=n, ny=n) for n in (4, 8))
        >>> state = coarse.apply_boundary_conditions(
        ...     BarotropicQGState(potential_vorticity=jnp.ones(coarse.grid.shape))
        ... )
        >>> refined = regrid_state(coarse, state, fine).potential_vorticity
        >>> refined[4].tolist()
        [0.0, 0.5, 1.0, 1.0, 1.0, 1.0, 1.0, 0.5, 0.0, -0.5]
    """
    source, target = paramax.unwrap((source, target))
    _require_a_finer_box(source, target)
    layers = [
        None if getattr(model, "strat", None) is None else model.strat.H.shape
        for model in (source, target)
    ]
    if layers[0] != layers[1]:
        raise ValueError(
            f"cannot regrid a state of {layers[0]} layers to {layers[1]} layers"
        )
    maps = [getattr(model, "maps", None) is not None for model in (source, target)]
    if maps[0] != maps[1]:
        raise ValueError(
            "cannot regrid between a model with maps of f or c and one without: the "
            "potential vorticity of one flow differs between the two"
        )
    is_qg = isinstance(source, _QG)
    eddies = [getattr(model, "eddies", None) is not None for model in (source, target)]
    if eddies[0] != eddies[1]:
        raise ValueError(
            "cannot regrid between a model with an eddy energy and one without: "
            "give both with_eddies(), or neither"
        )
    points = {"potential_vorticity": "X"} if is_qg else points_of(state)
    if isinstance(source, BackscatterQG):
        points["eddy_energy"] = "X"
    if isinstance(source, MixedLayerQG):
        points["temperature"] = "X"
    # The ghosts alone: the projection of a ReparameterizedQG is the target's.
    filled = getattr(source, "swm", source).apply_boundary_conditions(state)
    fields = {}
    for name, at in points.items():
        field = getattr(filled, name)
        coarse = values(field)
        if name == "temperature":
            # T is zero on the walls, which are not water: the nearest node of water
            coarse = jnp.pad(coarse[1:-2, 1:-2], ((1, 2), (1, 2)), mode="edge")
        fine = _refined(coarse, source.grid, target.grid, at)
        if name == "thickness":
            # h ⟨h_c⟩ / ⟨h⟩, the volume of the layer, with h > 0 where it was
            kept = area_mean(coarse, source.grid) / area_mean(fine, target.grid)
            fine = einx.multiply("... y x, ... -> ... y x", fine, kept)
        fields[name] = placed(fine, field, getattr(field, "loc", at))
    return target.apply_boundary_conditions(dataclasses.replace(state, **fields))
