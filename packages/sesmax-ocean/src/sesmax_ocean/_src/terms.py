"""The viscosity and drag of the ocean models, as terms.

Each ocean model writes its right-hand side as a sum (sesmax#266),
``dx/dt = f(x) + u(t; w) + p(x; θ)``: its resolved dynamics ``f`` (advection,
pressure, Coriolis), the wind ``u`` as a `ForcingTerm`, and the drag and
viscosity ``p``, `Parameterization`s of sesmax-param. Those here carry the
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


def _on_layer(tendency: Array, like: Array, layer: int | None) -> Array:
    """``tendency`` on every layer, or on ``layer`` of a zero array like ``like``."""
    if layer is None:
        return tendency
    return jnp.zeros_like(like).at[layer].set(tendency)


class LateralViscosity(Parameterization):
    """Harmonic viscosity ``∂ₜx = nu L(x)`` with the model's own Laplacian ``L``.

    ``L`` is a method of the model, so the term keeps what each model does at
    its walls and coasts and on the sphere, and a subclass that changes the
    Laplacian changes the viscosity with it.

    Attributes:
        coefficient: The viscosity ``nu`` [m²/s], a leaf.
        laplacian: ``L(field, at)``, the Laplacian of a field at the point
            ``at``; a bound method of the model, so its leaves are the model's.
        fields: The fields it acts on, each with its point, such as
            ``(("u", "U"), ("v", "V"))``.

    Examples:
        >>> import jax.numpy as jnp
        >>> from sesmax_ocean.qg import BarotropicQG, BarotropicQGState
        >>> model = BarotropicQG.create(nx=4, ny=4, lateral_viscosity=2.0)
        >>> type(model.viscosity).__name__
        'LateralViscosity'
        >>> state = BarotropicQGState(q=jnp.zeros(model.grid.shape))
        >>> float(jnp.abs(model.viscosity(0.0, state).q).max())
        0.0
    """

    coefficient: Float[Array, ""] = eqx.field(converter=as_parameter)
    laplacian: Callable[[Any, str], Any]
    fields: tuple[tuple[str, str], ...] = eqx.field(static=True)

    def __call__(self, t: float, state: PyTree, args: PyTree | None = None) -> PyTree:
        """``nu L(x)`` in each named field, zero in the others."""
        nu = self.coefficient
        return tendency_of(
            state,
            {
                name: each(
                    lambda lap: nu * lap, self.laplacian(getattr(state, name), at)
                )
                for name, at in self.fields
            },
        )


class BottomDrag(Parameterization):
    """Linear drag ``∂ₜx = -r x`` on each named field, on every layer or one.

    The drag of the shallow-water models on their velocity (on the bottom
    layer of a layered model), and of the spherical QG model on its vorticity.
    Unlike ``sesmax_param.LinearDrag``, a zero ``r`` still has the gradient
    ``-x``, so a fit can start from no drag.

    Attributes:
        coefficient: The rate ``r`` [1/s], a leaf.
        fields: The names of the fields it acts on.
        layer: The layer it acts on, such as ``-1`` for the bottom one, or
            ``None`` for the whole field.

    Examples:
        >>> import jax.numpy as jnp
        >>> from sesmax_ocean.swm import MultilayerSW2DState
        >>> from sesmax_ocean.terms import BottomDrag
        >>> ones = jnp.ones((2, 3, 3))
        >>> state = MultilayerSW2DState(h=ones, u=ones, v=ones)
        >>> drag = BottomDrag(0.5, fields=("u", "v"), layer=-1)
        >>> drag(0.0, state).u[:, 1, 1].tolist()
        [0.0, -0.5]
    """

    coefficient: Float[Array, ""] = eqx.field(converter=as_parameter)
    fields: tuple[str, ...] = eqx.field(static=True)
    layer: int | None = eqx.field(static=True, default=None)

    def __call__(self, t: float, state: PyTree, args: PyTree | None = None) -> PyTree:
        """``-r x`` in each named field, zero in the others."""
        r = self.coefficient

        def drag(x: Array) -> Array:
            # dx/dt = -r x, on one layer or all
            return _on_layer(
                -r * (x if self.layer is None else x[self.layer]), x, self.layer
            )

        return tendency_of(
            state, {name: each(drag, getattr(state, name)) for name in self.fields}
        )


class VorticityDrag(Parameterization):
    """Bottom drag on a potential vorticity, ``∂ₜq = -r ζ``.

    ``ζ = ∇²ψ`` is the relative vorticity the model diagnoses from ``q`` by its
    inversion, so the term is the curl of a linear drag ``-r u`` on the
    geostrophic velocity. On a layered model it acts on the bottom layer, whose
    ``ζ`` the model gives.

    Attributes:
        coefficient: The rate ``r`` [1/s], a leaf.
        vorticity: ``ζ(q)`` from the array of ``q``, at T-points; a bound method
            of the model.
        field: The name of the potential vorticity in the state.
        layer: The layer ``ζ`` is of, or ``None`` when it has the shape of ``q``.

    Examples:
        >>> import jax.numpy as jnp
        >>> from sesmax_ocean.qg import BarotropicQG, BarotropicQGState
        >>> model = BarotropicQG.create(nx=4, ny=4, bottom_drag=1e-7)
        >>> state = BarotropicQGState(q=jnp.zeros(model.grid.shape))
        >>> float(jnp.abs(model.drag(0.0, state).q).max())
        0.0
    """

    coefficient: Float[Array, ""] = eqx.field(converter=as_parameter)
    vorticity: Callable[[Array], Array]
    field: str = eqx.field(static=True, default="q")
    layer: int | None = eqx.field(static=True, default=None)

    def __call__(self, t: float, state: PyTree, args: PyTree | None = None) -> PyTree:
        """``-r ζ`` in the potential vorticity, zero in the other fields."""
        q = getattr(state, self.field)
        zeta = self.vorticity(values(q))
        # dq/dt = -r zeta, on the bottom layer of a layered model
        tendency = _on_layer(-self.coefficient * zeta, values(q), self.layer)
        return tendency_of(state, {self.field: placed(tendency, q, "T")})
