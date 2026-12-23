"""The layered QG model around a reference flow that crosses the edges of its box.

`BaroclinicQG` has ψ = 0 on its walls, so no current enters or leaves. Here
ψ = ψᵣ + ψ′ and q = qᵣ + q′, with ψᵣ a fixed reference flow, such as the ocean of one
day. The state is q′, and ψ′ is zero on the edges and the coasts, so ψ keeps the values
of ψᵣ there: the Gulf Stream enters a regional box and leaves it.
"""

from __future__ import annotations

from dataclasses import fields

import equinox as eqx
import jax.numpy as jnp
from gridax import interior
from jaxtyping import Array, ArrayLike, Float, PyTree

from sesmax_core import Term
from sesmax_core.fields import each
from sesmax_core.forcing import ConstantForcing, ForcingTerm, add_to
from sesmax_ocean._src.errors import ConfigurationError
from sesmax_ocean._src.qg.baroclinic import BaroclinicQG, BaroclinicQGState
from sesmax_param.parameterizations import RayleighRelaxation


__all__ = ["OpenBaroclinicQG"]


class OpenBaroclinicQG(BaroclinicQG):
    """Multilayer QG in a box whose edges are open to a fixed reference flow.

    ∂ₜq′ₖ = −J(ψₖ, qₖ + βy) + Sₖ − r q′ₖ + ν ∇²q′ₖ in each layer k, plus the wind and
    the bottom drag of `BaroclinicQG`, with ψ = ψᵣ + ψ′ and q = qᵣ + q′, where
    qᵣ = (∇² − f₀² A) ψᵣ. The advection and the drag read the whole flow; the
    viscosity acts on q′ alone.

    The potential vorticity of a state is the departure q′, so zeros start the model
    from the reference flow. On the edges and the coasts ψ and q stay those of the
    reference for the whole run, so a current that crosses an edge keeps the place and
    the strength it had there: a run is good for as long as the edges are far away.
    ``diagnose`` gives the ψ and the velocities of the whole flow, and the
    enstrophy of q′.

    Attributes:
        reference_streamfunction: ψᵣ of each layer (m²/s), at the nodes of ψ.
        reference_vorticity: qᵣ = (∇² − f₀² A) ψᵣ (1/s).
        steady_forcing: Sₖ (1/s²), a tendency that does not change in time.
        edge_damping: r (1/s), which is zero away from the edges.

    Examples:
        A uniform eastward current crosses the box and stays as it is:

        >>> import jax.numpy as jnp
        >>> from sesmax_ocean.qg import (
        ...     BaroclinicQG,
        ...     BaroclinicQGState,
        ...     OpenBaroclinicQG,
        ... )
        >>> box = BaroclinicQG.create(nx=8, ny=8, coriolis_gradient=0.0)
        >>> y = jnp.arange(box.grid.Ny) * box.grid.spacing("y")
        >>> psi = jnp.broadcast_to(-0.1 * y[:, None], (3, *box.grid.shape))
        >>> model = OpenBaroclinicQG.around(box, psi)
        >>> start = BaroclinicQGState(
        ...     potential_vorticity=jnp.zeros((3, *box.grid.shape))
        ... )
        >>> u = model.diagnose(start).zonal_velocity
        >>> bool(jnp.allclose(u[:, 2:-2, 2:-2], 0.1, rtol=1e-3))
        True
    """

    reference_streamfunction: Float[Array, "layer y x"] = eqx.field(kw_only=True)
    reference_vorticity: Float[Array, "layer y x"] = eqx.field(kw_only=True)
    steady_forcing: Float[Array, "layer y x"] = eqx.field(kw_only=True)
    edge_damping: Float[Array, "y x"] = eqx.field(kw_only=True)

    @classmethod
    def around(
        cls,
        model: BaroclinicQG,
        streamfunction: Float[ArrayLike, "layer y x"],
        *,
        balanced: Float[ArrayLike, "layer y x"] | None = None,
        edge_rate: float = 0.0,
        edge_cells: int = 8,
    ) -> OpenBaroclinicQG:
        """``model`` with its edges open to the flow of ``streamfunction``.

        Args:
            model: The model in the closed box, with its coast, wind and friction.
            streamfunction: ψᵣ of each layer (m²/s) at the nodes of ψ, the corners
                x = i Δx and y = j Δy, on the whole array and on land too. Only its
                differences matter to the flow within a layer, but the difference
                between two layers is the height of their interface.
            balanced: The ψ of a flow to hold steady, such as a mean of many years. S
                is then minus its tendency under the advection and the drag, which
                stands for what keeps the mean flow in place and the model lacks (the
                eddies, the bottom, the heat flux). ``None`` is no such forcing.
            edge_rate: The rate (1/s) at which q′ is damped on the edges. It falls to
                zero ``edge_cells`` cells inside, as the square of the distance.
            edge_cells: The width of that rim, in cells.

        Raises:
            ConfigurationError: If a streamfunction has another shape than a layered
                field of the model, or ``edge_cells`` is not positive.
        """
        if edge_cells < 1:
            raise ConfigurationError(f"edge_cells must be positive, not {edge_cells}")
        shape = (model.consts.num_layers, *model.grid.shape)
        psi = _layered("streamfunction", streamfunction, shape)
        zeros = jnp.zeros(shape)

        # the distance to the nearest edge, in cells; the edges are the nodes 0 and N
        rows, columns = jnp.arange(shape[1]), jnp.arange(shape[2])
        north = jnp.minimum(rows, shape[1] - 2 - rows)[:, None]
        east = jnp.minimum(columns, shape[2] - 2 - columns)[None, :]
        inside = jnp.clip(jnp.minimum(north, east) / edge_cells, 0.0, 1.0)
        # r = r₀ (1 − d / D)²
        damping = edge_rate * (1.0 - inside) ** 2

        def build(psi: Array, forcing: Array) -> OpenBaroclinicQG:
            return cls(
                **{item.name: getattr(model, item.name) for item in fields(model)},
                reference_streamfunction=psi,
                reference_vorticity=_vorticity(model, psi),
                steady_forcing=forcing,
                edge_damping=damping,
            )

        if balanced is None:
            return build(psi, zeros)
        mean = build(_layered("balanced", balanced, shape), zeros)
        # S = J(ψ̄, q̄ + βy) + κ ∇²ψ̄_K, and no wind, which goes on driving the flow
        at_rest = BaroclinicQGState(potential_vorticity=zeros)
        tendency = (mean.dynamics(0.0, at_rest).potential_vorticity) + (
            mean.drag(0.0, at_rest).potential_vorticity
        )
        return build(psi, -tendency)

    def _invert_pv(self, q: Float[Array, "layer y x"]) -> Float[Array, "layer y x"]:
        """ψ = ψᵣ + ψ′, with ψ′ from q′."""
        return self.reference_streamfunction + super()._invert_pv(q)

    def _total_vorticity(
        self, q: Float[Array, "layer y x"]
    ) -> Float[Array, "layer y x"]:
        """qᵣ + q′ + βy."""
        return super()._total_vorticity(self.reference_vorticity + q)

    @property
    def terms(self) -> Term:
        """The terms of `BaroclinicQG`, the steady forcing and the damped rim."""
        steady = ForcingTerm(
            ConstantForcing(self.steady_forcing), place=add_to("potential_vorticity")
        )
        rim = RayleighRelaxation(self.edge_damping, fields=("potential_vorticity",))
        return super().terms + steady + rim

    def vector_field(
        self, t: float, state: PyTree, args: PyTree | None = None
    ) -> BaroclinicQGState:
        """The tendency of q′, zero on the edges and the coasts."""
        tendency = super().vector_field(t, state, args)
        ny, nx = self.grid.shape
        open_water = jnp.zeros((ny, nx)).at[1:-2, 1:-2].set(1.0)
        if self.coast is not None:
            open_water = open_water * self.coast.wet
        return BaroclinicQGState(
            potential_vorticity=each(
                lambda array: array * open_water.astype(array.dtype),
                tendency.potential_vorticity,
            )
        )


def _layered(
    name: str, field: Float[ArrayLike, "layer y x"], shape: tuple[int, ...]
) -> Float[Array, "layer y x"]:
    array = jnp.asarray(field, dtype=float)
    if array.shape != shape:
        raise ConfigurationError(f"{name} has the shape {array.shape}, not {shape}")
    return array


def _vorticity(
    model: BaroclinicQG, psi: Float[Array, "layer y x"]
) -> Float[Array, "layer y x"]:
    """q = (∇² − f₀² A) ψ, that of the nearest node inside on the edges.

    The Laplacian needs a node on each side, which an edge does not have.
    """
    modal = model.modal
    # f₀² A ψ = f₀² C_ml Λ C_lm ψ
    amplitudes = model.helmholtz_lambdas[:, None, None] * modal.to_modal(psi)
    stretching = modal.to_layer(amplitudes)
    q = model.ops.laplacian(psi, at="T") - stretching
    # the nodes 1 … N − 1
    nodes = interior(q, model.grid)[..., :-1, :-1]
    return jnp.pad(nodes, [(0, 0), (1, 2), (1, 2)], mode="edge")
