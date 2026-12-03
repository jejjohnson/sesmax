"""The viscosity and drag of the ocean models, as terms.

Each ocean model writes its right-hand side as a sum (sesmax#266),
∂ₜx = f(x) + g_wind(t) + g_param(x; θ): its resolved dynamics f (advection,
pressure, Coriolis), the wind g_wind as a `ForcingTerm`, and the drag and
viscosity g_param, `Parameterization`s of sesmax-param. Those here carry the
numerics the models have always had: the viscosity applies the model's own
Laplacian (free slip along the coasts, the metric of the sphere), and the drag
acts on the velocity, on one layer, or on the relative vorticity the model
diagnoses from its potential vorticity. The drags and diffusions of
``sesmax_param.parameterizations`` use other stencils, so they would move the
models' numbers.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import diffrax as dfx
import equinox as eqx
import jax.numpy as jnp
import paramax
from jaxtyping import Array, Float, PyTree

from sesmax_core import Model, as_parameter
from sesmax_core.fields import each, placed, tendency_of, values
from sesmax_core.terms import Term, partition
from sesmax_param import Parameterization


__all__ = ["BottomDrag", "LateralViscosity", "SumOfTerms", "VorticityDrag"]


class SumOfTerms(Model):
    """A model whose ``vector_field`` is its ``terms`` with its boundary holds.

    The base of the seven ocean models. The sum is integrated as one explicit
    ``ODETerm`` around ``vector_field``, which holds the boundaries and shares
    one inversion between the terms, so an ``implicit`` label on a summand
    would be ignored: :meth:`build_terms` refuses it instead.

    Examples:
        Every ocean model is one, and integrates as a single ``ODETerm``:

        >>> from sesmax_ocean.qg import BarotropicQG
        >>> from sesmax_ocean._src.terms import SumOfTerms
        >>> model = BarotropicQG.create(nx=4, ny=4)
        >>> isinstance(model, SumOfTerms)
        True
        >>> type(model.build_terms()).__name__
        'ODETerm'
    """

    @property
    def terms(self) -> Term:
        """The right-hand side as a sum of terms."""
        raise NotImplementedError

    def build_terms(self) -> dfx.AbstractTerm:
        """One explicit ``ODETerm`` around ``vector_field``.

        Raises:
            NotImplementedError: If a summand of :attr:`terms` is implicit.
        """
        if partition(paramax.unwrap(self).terms)[1] is not None:
            msg = (
                f"{type(self).__name__} integrates its terms explicitly, as one "
                "vector field; an implicit summand would be integrated "
                "explicitly. Write an IMEX model as a TermModel."
            )
            raise NotImplementedError(msg)
        return super().build_terms()


def _on_layer(
    tendency: Float[Array, "*tendency_layer y x"],
    like: Float[Array, "*layer y x"],
    layer: int | None,
) -> Float[Array, "*layer y x"]:
    """``tendency`` on every layer, or on ``layer`` of a zero array like ``like``."""
    if layer is None:
        return tendency
    zeros = jnp.zeros_like(like)
    return zeros.at[layer].set(tendency)


class LateralViscosity(Parameterization):
    """Harmonic viscosity with the model's own Laplacian.

    ∂ₜx = ν ∇²x, with ν the viscosity and ∇² the Laplacian of the model.

    ∇² is a method of the model, so the term keeps what each model does at
    its walls and coasts and on the sphere, and a subclass that changes the
    Laplacian changes the viscosity with it.

    Attributes:
        coefficient: The viscosity ν [m²/s], a leaf.
        laplacian: ``∇²(field, at)``, the Laplacian of a field at the point
            ``at``; a bound method of the model, so its leaves are the model's.
        fields: The fields it acts on, each with its point, such as
            ``(("zonal_velocity", "U"), ("meridional_velocity", "V"))``.

    Examples:
        >>> import jax.numpy as jnp
        >>> from sesmax_ocean.qg import BarotropicQG, BarotropicQGState
        >>> model = BarotropicQG.create(nx=4, ny=4, lateral_viscosity=2.0)
        >>> type(model.viscosity).__name__
        'LateralViscosity'
        >>> state = BarotropicQGState(
        ...     potential_vorticity=jnp.zeros(model.grid.shape)
        ... )
        >>> float(jnp.abs(model.viscosity(0.0, state).potential_vorticity).max())
        0.0
    """

    coefficient: Float[Array, ""] = eqx.field(converter=as_parameter)
    laplacian: Callable[[Any, str], Any]
    fields: tuple[tuple[str, str], ...] = eqx.field(static=True)

    def __call__(self, t: float, state: PyTree, args: PyTree | None = None) -> PyTree:
        """ν ∇²x in each named field, zero in the others."""
        viscosity = self.coefficient
        tendencies = {}
        for name, at in self.fields:
            # ∇²x
            laplacian = self.laplacian(getattr(state, name), at)
            # ∂ₜx = ν ∇²x
            tendencies[name] = each(lambda value: viscosity * value, laplacian)
        return tendency_of(state, tendencies)


class BottomDrag(Parameterization):
    """Linear drag on each named field, on every layer or one.

    ∂ₜx = −r x, with r the drag rate.

    The drag of the shallow-water models on their velocity (on the bottom
    layer of a layered model), and of the spherical QG model on its vorticity.
    Unlike ``sesmax_param.LinearDrag``, a zero r still has the gradient −x, so a
    fit can start from no drag.

    Attributes:
        coefficient: The rate r [1/s], a leaf.
        fields: The names of the fields it acts on.
        layer: The layer it acts on, such as ``-1`` for the bottom one, or
            ``None`` for the whole field.

    Examples:
        >>> import jax.numpy as jnp
        >>> from sesmax_ocean.swm import MultilayerSW2DState
        >>> from sesmax_ocean.terms import BottomDrag
        >>> ones = jnp.ones((2, 3, 3))
        >>> state = MultilayerSW2DState(
        ...     thickness=ones, zonal_velocity=ones, meridional_velocity=ones
        ... )
        >>> drag = BottomDrag(
        ...     0.5, fields=("zonal_velocity", "meridional_velocity"), layer=-1
        ... )
        >>> drag(0.0, state).zonal_velocity[:, 1, 1].tolist()
        [0.0, -0.5]
    """

    coefficient: Float[Array, ""] = eqx.field(converter=as_parameter)
    fields: tuple[str, ...] = eqx.field(static=True)
    layer: int | None = eqx.field(static=True, default=None)

    def __call__(self, t: float, state: PyTree, args: PyTree | None = None) -> PyTree:
        """−r x in each named field, zero in the others."""
        drag_rate = self.coefficient

        def drag(field: Float[Array, "*layer y x"]) -> Float[Array, "*layer y x"]:
            dragged = field if self.layer is None else field[self.layer]
            # ∂ₜx = −r x, on one layer or all
            tendency = -drag_rate * dragged
            return _on_layer(tendency, field, self.layer)

        tendencies = {name: each(drag, getattr(state, name)) for name in self.fields}
        return tendency_of(state, tendencies)


class VorticityDrag(Parameterization):
    """Bottom drag on a potential vorticity.

    ∂ₜq = −r ζ, with ζ = ∇²ψ the relative vorticity the model diagnoses from q by
    its inversion, so the term is the curl of a linear drag −r u on the
    geostrophic velocity. On a layered model it acts on the bottom layer, whose ζ
    the model gives.

    Attributes:
        coefficient: The rate r [1/s], a leaf.
        vorticity: ζ(q) from the array of q, at T-points; a bound method of the
            model.
        field: The name of the potential vorticity in the state.
        layer: The layer ζ is of, or ``None`` when it has the shape of q.

    Examples:
        >>> import jax.numpy as jnp
        >>> from sesmax_ocean.qg import BarotropicQG, BarotropicQGState
        >>> model = BarotropicQG.create(nx=4, ny=4, bottom_drag=1e-7)
        >>> state = BarotropicQGState(
        ...     potential_vorticity=jnp.zeros(model.grid.shape)
        ... )
        >>> float(jnp.abs(model.drag(0.0, state).potential_vorticity).max())
        0.0
    """

    coefficient: Float[Array, ""] = eqx.field(converter=as_parameter)
    vorticity: Callable[[Float[Array, "*layer y x"]], Float[Array, "*zeta_layer y x"]]
    field: str = eqx.field(static=True, default="potential_vorticity")
    layer: int | None = eqx.field(static=True, default=None)

    def __call__(self, t: float, state: PyTree, args: PyTree | None = None) -> PyTree:
        """−r ζ in the potential vorticity, zero in the other fields."""
        potential_vorticity = getattr(state, self.field)
        # ζ = ∇²ψ(q)
        relative_vorticity = self.vorticity(values(potential_vorticity))
        # ∂ₜq = −r ζ
        drag = -self.coefficient * relative_vorticity
        # on the bottom layer of a layered model
        tendency = _on_layer(drag, values(potential_vorticity), self.layer)
        located = placed(tendency, potential_vorticity, "T")
        return tendency_of(state, {self.field: located})
