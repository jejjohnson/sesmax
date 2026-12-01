"""A seasonal wind with a learnable amplitude, as a forcing field.

Moved from ``sesmax_core._src.forcing``.
"""

from __future__ import annotations

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array

from sesmax_core.forcing import ForcingProtocol


class SeasonalWindForcing(ForcingProtocol):
    """Sinusoidal wind forcing with learnable amplitude.

    Produces ``tau0 * cos(omega * t + phase)`` where ``tau0`` is a
    differentiable amplitude field visible to ``jax.grad``.

    Args:
        tau0: Learnable amplitude array (visible to ``jax.grad``).
        omega: Angular frequency, e.g. ``2 * pi / T`` (differentiable leaf).
        phase: Phase offset in radians (differentiable leaf).
    """

    tau0: Array
    omega: Array = eqx.field(converter=jnp.asarray)
    phase: Array = eqx.field(converter=jnp.asarray, default=0.0)

    def __call__(self, t: float, grid: eqx.Module) -> Array:
        """Evaluate seasonal forcing at time ``t``."""
        return self.tau0 * jnp.cos(self.omega * t + self.phase)
