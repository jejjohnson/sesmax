"""Known fields from outside a model, by name and in time."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, ArrayLike, Float

from sesmax_core._src.forcing import ForcingProtocol


class Covariates(eqx.Module):
    """Known fields from outside a model, by name; none of them is trainable.

    A covariate is data: it does not depend on the state, it is not a
    tendency, and it is known. A wind product, a bathymetry, a land mask or
    a viewing geometry is one. Each entry is either a record in time, read
    by a `ForcingProtocol` such as `InterpolatedForcing`, or a constant
    field, stored as an array and returned as is. Reading a covariate gives
    ``c_name(t)`` in its own units.

    Every value read is cut from the backward pass with
    ``jax.lax.stop_gradient``, so a gradient never reaches a covariate, and
    `trainable_mask` marks every leaf under a ``Covariates`` ``False``, so
    an optimiser leaves them alone. A covariate that is uncertain is not a
    covariate: promote it to a parameter with a prior. `promote` names the
    entries whose values a gradient reaches; an experiment's problem does
    that for an entry that a path of its unknowns names.

    A term or an observation operator holds the covariates it reads as a
    field of its own, outside its trainable leaves.

    Args:
        fields: A mapping from a name to a `ForcingProtocol` or an array.
        promoted: The names whose values are not cut from the backward pass,
            because they are estimated; empty by default.

    Raises:
        TypeError: If a value is neither a `ForcingProtocol` nor an array.
        KeyError: If a promoted name is not a covariate.

    Examples:
        A wind read between its samples, and a depth that does not change:

        >>> import jax.numpy as jnp
        >>> from sesmax_core import Covariates, InterpolatedForcing
        >>> ts = jnp.array([0.0, 1.0, 2.0])
        >>> wind = InterpolatedForcing.from_data(ts, jnp.array([0.0, 2.0, 4.0]))
        >>> covariates = Covariates({"u": wind, "depth": jnp.array([10.0, 20.0])})
        >>> float(covariates("u", 0.5))
        1.0
        >>> covariates("depth", 0.5).tolist()
        [10.0, 20.0]
        >>> sorted(covariates.names)
        ['depth', 'u']
        >>> covariates.step_ts.tolist()
        [0.0, 1.0, 2.0]
    """

    fields: dict[str, ForcingProtocol | Array]
    promoted: tuple[str, ...] = eqx.field(static=True)

    def __init__(
        self,
        fields: Mapping[str, ForcingProtocol | ArrayLike],
        promoted: tuple[str, ...] = (),
    ) -> None:
        checked: dict[str, ForcingProtocol | Array] = {}
        for name, value in fields.items():
            if isinstance(value, ForcingProtocol):
                checked[name] = value
            elif eqx.is_array_like(value):
                checked[name] = jnp.asarray(value)
            else:
                msg = (
                    f"covariate {name!r} is a {type(value).__name__}; expected "
                    "a ForcingProtocol (a record in time) or an array"
                )
                raise TypeError(msg)
        unknown = sorted(set(promoted) - set(checked))
        if unknown:
            raise KeyError(f"no covariate {unknown}; there are {sorted(checked)}")
        self.fields = checked
        self.promoted = tuple(promoted)

    @property
    def names(self) -> tuple[str, ...]:
        """The names of the covariates."""
        return tuple(self.fields)

    def promote(self, *names: str) -> Covariates:
        """The same covariates with ``names`` estimated: a gradient reaches them.

        Args:
            *names: The entries to promote.

        Returns:
            A copy whose ``promoted`` holds ``names`` as well.

        Raises:
            KeyError: If a name is not a covariate.

        Examples:
            >>> import jax, jax.numpy as jnp
            >>> from sesmax_core import Covariates
            >>> known = Covariates({"gain": jnp.array(2.0)})
            >>> read = lambda c: c("gain", 0.0) ** 2
            >>> float(jax.grad(read)(known).fields["gain"])
            0.0
            >>> float(jax.grad(read)(known.promote("gain")).fields["gain"])
            4.0
        """
        merged = tuple(dict.fromkeys((*self.promoted, *names)))
        return Covariates(self.fields, promoted=merged)

    def __call__(
        self, name: str, t: Float[ArrayLike, ""], grid: Any = None
    ) -> Float[Array, "*field"]:
        """The covariate ``name`` at ``t``, cut from the backward pass unless promoted.

        Args:
            name: Which covariate.
            t: The time.
            grid: Handed to a record's reader; a constant field ignores it.

        Returns:
            The field in its own units.

        Raises:
            KeyError: If ``name`` is not a covariate; the message lists the
                names there are.
        """
        if name not in self.fields:
            msg = f"no covariate {name!r}; there are {sorted(self.fields)}"
            raise KeyError(msg)
        value = self.fields[name]
        if isinstance(value, ForcingProtocol):
            value = value(t, grid)
        if name in self.promoted:
            return value
        return jax.lax.stop_gradient(value)

    @property
    def step_ts(self) -> Float[Array, " n"]:
        """The sorted union of the sample times of every record.

        A reconstruction from samples has a kink at each sample time, and a
        step that straddles one loses order, so pass these to a step
        controller's ``step_ts``. A record whose reader has no ``step_ts``
        and a constant field add none. Call it outside ``jit``.
        """
        times = [
            jnp.ravel(value.step_ts)
            for value in self.fields.values()
            if isinstance(value, ForcingProtocol) and hasattr(value, "step_ts")
        ]
        if not times:
            return jnp.zeros((0,))
        return jnp.unique(jnp.concatenate(times))
