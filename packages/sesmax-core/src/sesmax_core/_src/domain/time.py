from typing import NamedTuple

import jax.numpy as jnp


class TimeDomain(NamedTuple):
    tmin: float
    tmax: float
    dt: float
    # the number of times, for a domain that includes its end
    nt: int | None = None

    @classmethod
    def from_numpoints(cls, tmin, tmax, nt):
        dt = (tmax - tmin) / (float(nt) - 1)

        return cls(tmin=tmin, tmax=tmax, dt=dt, nt=int(nt))

    @property
    def coords(self):
        """The times: ``nt`` of them, ends included, or up to ``tmax`` without it."""
        if self.nt is not None:
            return jnp.linspace(self.tmin, self.tmax, self.nt)
        return jnp.arange(self.tmin, self.tmax, self.dt)
