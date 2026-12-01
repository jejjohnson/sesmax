"""What a model can show: a field of the model on its grid, with its land."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import equinox as eqx
from gridax import CField
from jaxtyping import PyTree


class Observable(eqx.Module):
    """A field of the model on its grid: the map ``o`` of ``h = m ∘ L ∘ o``.

    ``read`` returns a located field, so the point it sits on (``"T"``,
    ``"U"``, ``"V"``) comes with it, and a reading of it takes its corners
    from the coordinates of that point (``grid.coords(axis, at=)``) and its
    land from ``mask.wet(at=)``. A component names its observables by
    ``Component.observables``.

    Attributes:
        read: ``o(x)``, from a state to a `gridax.CField` whose dims are axes
            of ``grid`` (``("y", "x")``).
        grid: The grid, with ``coords(axis, at=)`` (a gridax grid).
        mask: The land, with ``wet(at=)`` (a `gridax.Mask2D`), or ``None``
            for none.

    Examples:
        >>> import gridax
        >>> import jax.numpy as jnp
        >>> from sesmax_core.component import Observable
        >>> grid = gridax.CartesianCGrid2D.from_interior(4, 3, 4.0, 3.0)
        >>> ssh = Observable(
        ...     read=lambda s: gridax.CField(s, dims=("y", "x"), loc="T"), grid=grid
        ... )
        >>> ssh.read(jnp.zeros(grid.shape)).loc
        'T'
    """

    read: Callable[[PyTree], CField]
    grid: Any
    mask: Any | None = None
