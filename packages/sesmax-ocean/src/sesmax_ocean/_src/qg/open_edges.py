"""The layered QG model around a reference flow that crosses the edges of its box.

`BaroclinicQG` has ψ = 0 on its walls, so no current enters or leaves. Here
ψ = ψᵣ + ψ′ and q = qᵣ + q′, with ψᵣ a fixed reference flow, such as the ocean of one
day. The state is q′, and ψ′ is zero on the edges and the coasts, so ψ keeps the values
of ψᵣ there: the Gulf Stream enters a regional box and leaves it.
"""

from __future__ import annotations

from dataclasses import fields

import einx
import equinox as eqx
import jax.numpy as jnp
import paramax
from gridax import interior, make_sponge
from jaxtyping import Array, ArrayLike, Float, PyTree

from sesmax_core import Term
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
    from the reference flow, and `state_of` gives the state of another one. On the edges
    and the coasts ψ and q stay those of the reference for the whole run, so a current
    that crosses an edge keeps the place and the strength it had there: a run is good
    for as long as the edges are far away.
    ``diagnose`` gives the ψ and the velocities of the whole flow, and the
    enstrophy of q′.

    A ``deep_current`` U_b, the same in every layer and place, carries the eddies
    beside ψ and adds −U_b · ∇(qᵣ + q′). It tilts no interface, so it makes no gradient
    of q that would hold them back, as the shear of ψ does. It is steady, and what
    balances its own β V_b is left out with it. Over a sea floor it makes vorticity,
    −U_b · ∇(f₀ b / H_K) in the bottom layer, also in a sea at rest.

    Attributes:
        reference_streamfunction: ψᵣ of each layer (m²/s), at the nodes of ψ.
        steady_forcing: Sₖ (1/s²), a tendency that does not change in time. It is a
            leaf of its own: a gradient in f₀, β or κ does not reach through the flow
            that `around` balanced it for.
        edge_damping: r (1/s), which is zero away from the edges.
        deep_current: U_b, (east, north) in m/s, or ``None``.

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
    steady_forcing: Float[Array, "layer y x"] = eqx.field(kw_only=True)
    edge_damping: Float[Array, "y x"] = eqx.field(kw_only=True)
    deep_current: Float[Array, " 2"] | None = eqx.field(kw_only=True, default=None)

    @classmethod
    def around(
        cls,
        model: BaroclinicQG,
        streamfunction: Float[ArrayLike, "layer y x"],
        *,
        balanced: Float[ArrayLike, "layer y x"] | None = None,
        edge_rate: float = 0.0,
        edge_cells: int = 8,
        deep_current: Float[ArrayLike, " 2"] | None = None,
    ) -> OpenBaroclinicQG:
        """``model`` with its edges open to the flow of ``streamfunction``.

        Args:
            model: The model in the closed box, with its coast, wind and friction. Its
                ``keep_volume`` is left out, because water crosses the edges.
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
            deep_current: U_b, (east, north) in m/s, the same at all depths and in the
                whole box: only what ``streamfunction`` does not hold.

        Raises:
            ConfigurationError: If a streamfunction has another shape than a layered
                field of the model, ``edge_cells`` is not positive, the
                model has a ``slip``, or there is a ``deep_current`` and land, which a
                uniform current would cross.
        """
        if edge_cells < 1:
            raise ConfigurationError(f"edge_cells must be positive, not {edge_cells}")
        current = None if deep_current is None else jnp.asarray(deep_current, float)
        if current is not None and current.shape != (2,):
            raise ConfigurationError(
                f"deep_current is (east, north), not of the shape {current.shape}"
            )
        if current is not None and model.coast is not None:
            raise ConfigurationError("a uniform deep_current would cross the land")
        if model.params.slip is not None:
            raise ConfigurationError(
                "slip is for closed walls, and the edges of this box are open"
            )
        shape = (model.consts.num_layers, *model.grid.shape)
        psi = _layered("streamfunction", streamfunction, shape)
        zeros = jnp.zeros(shape)

        # the nodes 0 … N, from 0 on the edges to 1 inside, and the ghost node
        ramp = make_sponge((shape[1] - 1, shape[2] - 1), edge_cells).astype(float)
        inside = jnp.pad(ramp, (0, 1), mode="edge")
        # r = r₀ (1 − d / D)²
        damping = edge_rate * (1.0 - inside) ** 2

        def build(
            psi: Float[Array, "layer y x"], forcing: Float[Array, "layer y x"]
        ) -> OpenBaroclinicQG:
            closed = {item.name: getattr(model, item.name) for item in fields(model)}
            # water crosses the edges, so no layer keeps its volume
            closed["walls"] = None
            return cls(
                **closed,
                reference_streamfunction=psi,
                steady_forcing=forcing,
                edge_damping=damping,
                deep_current=current,
            )

        if balanced is None:
            return build(psi, zeros)
        # the leaves of a constrained parameter are read unwrapped
        mean = paramax.unwrap(build(_layered("balanced", balanced, shape), zeros))
        # S = J(ψ̄, q̄ + βy) + κ ∇²ψ̄_K, and no wind, which goes on driving the flow
        at_rest = BaroclinicQGState(potential_vorticity=zeros)
        tendency = (mean.dynamics(0.0, at_rest).potential_vorticity) + (
            mean.drag(0.0, at_rest).potential_vorticity
        )
        return build(psi, -tendency)

    @property
    def reference_vorticity(self) -> Float[Array, "layer y x"]:
        """qᵣ = (∇² − f₀² A) ψᵣ (1/s), that of the nearest node inside on the edges."""
        return self._vorticity_of(self.reference_streamfunction)

    def state_of(
        self, streamfunction: Float[ArrayLike, "layer y x"]
    ) -> BaroclinicQGState:
        """The state whose flow is ``streamfunction``, to start from another flow.

        q′ = (∇² − f₀² A) (ψ − ψᵣ), the inverse of the inversion. ψ is that of the
        reference on the edges and the coasts, whatever ``streamfunction`` is there: if
        the two differ one node inside, even by a constant, the flow has a jet there.

        Args:
            streamfunction: ψ of each layer (m²/s), as for `around`.

        Raises:
            ConfigurationError: If it has another shape than a layered field of the
                model.
        """
        shape = self.reference_streamfunction.shape
        psi = _layered("streamfunction", streamfunction, shape)
        departure = self.apply_boundary_conditions(
            BaroclinicQGState(potential_vorticity=psi - self.reference_streamfunction)
        ).potential_vorticity
        return self.apply_boundary_conditions(
            BaroclinicQGState(potential_vorticity=self._vorticity_of(departure))
        )

    def _vorticity_of(
        self, psi: Float[Array, "layer y x"]
    ) -> Float[Array, "layer y x"]:
        """(∇² − f₀² A) ψ, that of the nearest node inside on the edges.

        The inverse of the inversion of `BaroclinicQG`, with its modes and its
        Laplacian. The Laplacian needs a node on each side, which an edge does not have.
        """
        q = self.ops.laplacian(psi, at="T") - self._screened(psi)
        # the nodes 1 … N − 1
        nodes = interior(q, self.grid)[..., :-1, :-1]
        return jnp.pad(nodes, [(0, 0), (1, 2), (1, 2)], mode="edge")

    def _screened(self, psi: Float[Array, "layer y x"]) -> Float[Array, "layer y x"]:
        """f₀² A ψ, what the interfaces take from the vorticity."""
        # f₀² A ψ = f₀² C_ml Λ C_lm ψ
        amplitudes = einx.multiply(
            "mode, mode y x -> mode y x",
            self.helmholtz_lambdas,
            self.modal.to_modal(psi),
        )
        return self.modal.to_layer(amplitudes)

    def _invert_pv(self, q: Float[Array, "layer y x"]) -> Float[Array, "layer y x"]:
        """ψ = ψᵣ + ψ′, with ψ′ from q′."""
        return self.reference_streamfunction + super()._invert_pv(q)

    def _total_vorticity(
        self, q: Float[Array, "layer y x"]
    ) -> Float[Array, "layer y x"]:
        """qᵣ + q′ + βy."""
        return super()._total_vorticity(self.reference_vorticity + q)

    def _advection(
        self,
        streamfunction: Float[Array, "layer y x"],
        total_vorticity: Float[Array, "layer y x"],
    ) -> Float[Array, "layer y x"]:
        """−J(ψ, qᵣ + q′ + βy) − U_b · ∇(qᵣ + q′), as one flux."""
        carried = self._carried(streamfunction, total_vorticity)
        if self.deep_current is None:
            return carried
        _, north = self.deep_current
        # the flux of ψ + ψ_deep has −V_b β too, which a steady current does not feel
        return carried + north * self.consts.coriolis_gradient

    def _carried(
        self,
        streamfunction: Float[Array, "layer y x"],
        tracer: Float[Array, "layer y x"],
    ) -> Float[Array, "layer y x"]:
        """−(u + U_b) · ∇c, the tendency of a field c that the whole flow carries."""
        if self.deep_current is not None:
            east, north = self.deep_current
            eastward = jnp.arange(self.grid.Nx) * self.grid.spacing("x")
            # ψ_deep = V_b x − U_b (y − y₀)
            deep = north * eastward - east * self.y_offset
            streamfunction = einx.add(
                "layer y x, y x -> layer y x", streamfunction, deep
            )
        return super()._advection(streamfunction, tracer)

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
        return self.apply_boundary_conditions(tendency)


def _layered(
    name: str, field: Float[ArrayLike, "layer y x"], shape: tuple[int, ...]
) -> Float[Array, "layer y x"]:
    array = jnp.asarray(field, dtype=float)
    if array.shape != shape:
        raise ConfigurationError(f"{name} has the shape {array.shape}, not {shape}")
    return array
