"""The loss of a trace gas to an oxidant, on the rules that systemax shares."""

from __future__ import annotations

from typing import Self

import equinox as eqx
import jax.numpy as jnp
from geophysix.constants import STANDARD
from jaxtyping import Array, Float, PyTree
from systemax.rules import arrhenius, mass_action

from sesmax_core import Covariates, as_parameter
from sesmax_core.fields import tendency_of, values
from sesmax_param._src.parameterizations._base import Parameterization


# OH + CH₄ → CH₃ + H₂O: A in cm³/(molecule s), and E_a/R in K
_METHANE_PREFACTOR = 2.45e-12
_METHANE_BARRIER_KELVIN = 1775.0


class OxidantLoss(Parameterization):
    """The loss of a trace gas to an oxidant ``dq/dt = -k(T) [X] q``.

    ``k = A exp(-E_a / (R T))`` is Arrhenius' law. The term gives the rate of
    each named field, a mixing ratio or an amount per volume of air. It is
    pointwise, so it holds for one box and on any grid, and no gas crosses
    from one cell to the next. ``[X]`` and ``T`` are known fields that
    broadcast against ``q``: constants, or records in time for the seasons.
    The oxidant is prescribed. It is not used up, so the feedback of methane
    on OH, which makes a pulse of methane last longer than its lifetime, is
    left out.

    A cell whose temperature is not above zero (a dry cell or a ghost cell
    filled with zeros, or ``NaN`` over land) holds no air, and its loss is an
    exact zero.

    Attributes:
        surroundings: The covariates ``oxidant``, ``[X]`` in molecules/cm³,
            and ``temperature``, ``T`` in K, never in °C. A gradient reaches
            one of them only if it is promoted.
        prefactor: The constant ``A`` [cm³/(molecule s)], a leaf. Multiplying
            it by a factor is the same as multiplying the oxidant.
        barrier: The activation energy ``E_a`` [J/mol], a leaf. Zero for a
            reaction as fast in cold air as in warm.
        fields: The names of the fields it acts on.

    Examples:
        The lifetime of methane in air at 272 K, with a million molecules of
        OH in each cm³, in years:

        >>> import equinox as eqx
        >>> import jax.numpy as jnp
        >>> from sesmax_core import Covariates
        >>> from sesmax_param.parameterizations import OxidantLoss
        >>> class Air(eqx.Module):
        ...     methane: jnp.ndarray
        >>> air = Covariates({"oxidant": 1e6, "temperature": 272.0})
        >>> loss = OxidantLoss.methane_by_hydroxyl(air)
        >>> change = loss(0.0, Air(methane=jnp.array(1900.0))).methane
        >>> round(float(-1900.0 / change / (365.25 * 86400.0)), 1)
        8.8

    References:
        Burkholder, J. B., et al. (2015). Chemical Kinetics and Photochemical
        Data for Use in Atmospheric Studies, Evaluation No. 18. JPL
        Publication 15-10.
    """

    surroundings: Covariates
    prefactor: Float[Array, "*field"] = eqx.field(converter=as_parameter)
    barrier: Float[Array, "*field"] = eqx.field(converter=as_parameter)
    fields: tuple[str, ...] = eqx.field(static=True)

    def __check_init__(self) -> None:
        missing = {"oxidant", "temperature"} - set(self.surroundings.names)
        if missing:
            raise ValueError(
                "OxidantLoss reads the covariates 'oxidant' and 'temperature'; "
                f"missing {sorted(missing)!r}."
            )

    @classmethod
    def methane_by_hydroxyl(
        cls, surroundings: Covariates, fields: tuple[str, ...] = ("methane",)
    ) -> Self:
        """The loss of methane to OH, with the constants of Burkholder et al. (2015).

        Args:
            surroundings: The covariates ``oxidant``, here OH in
                molecules/cm³, and ``temperature`` in K.
            fields: The names of the methane fields.
        """
        # E_a = R (E_a/R)
        barrier = STANDARD.gas_constant * _METHANE_BARRIER_KELVIN
        return cls(
            surroundings,
            prefactor=_METHANE_PREFACTOR,
            barrier=barrier,
            fields=fields,
        )

    def __call__(self, t: float, state: PyTree, args: PyTree | None = None) -> PyTree:
        """The loss, zero in the fields it does not name."""
        oxidant = values(self.surroundings("oxidant", t))
        temperature = values(self.surroundings("temperature", t))
        # NaN compares false, and arrhenius never sees a cell without air
        air = temperature > 0
        # k = A exp(-E_a / (R T))
        constant = arrhenius(
            jnp.where(air, temperature, 1.0), self.prefactor, self.barrier
        )

        def loss(q: Float[Array, "*field"]) -> Float[Array, "*field"]:
            # dq/dt = -k [X] q
            amounts = jnp.where(air, q, 0.0), jnp.where(air, oxidant, 0.0)
            return -mass_action(*amounts, constant)

        return tendency_of(
            state, {name: loss(values(getattr(state, name))) for name in self.fields}
        )
