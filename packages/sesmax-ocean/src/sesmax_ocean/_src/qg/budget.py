"""The spectral energy budget of the layered quasi-geostrophic model."""

from __future__ import annotations

import einx
import equinox as eqx
import jax.numpy as jnp
import paramax
from gridax import arakawa_jacobian
from gridax.solvers import dstn
from jaxtyping import Array, Float, Int, PyTree

from sesmax_core.fields import values
from sesmax_ocean._src.errors import ConfigurationError
from sesmax_ocean._src.qg.backscatter import BackscatterQG
from sesmax_ocean._src.qg.baroclinic import BaroclinicQG
from sesmax_ocean._src.qg.mixed_layer import MixedLayerQG
from sesmax_ocean._src.qg.open_edges import OpenBaroclinicQG


__all__ = ["EnergyBudget", "spectral_energy_budget"]

#: The DST-I unknowns of the inversion: ψ = 0 on the wall nodes 0 and N − 2.
_INTERIOR = (Ellipsis, slice(1, -2), slice(1, -2))


class EnergyBudget(eqx.Module):
    """The energy of a layered QG state and what changes it, per ring of wavenumbers.

    Every entry but ``wavenumber`` is a domain integral of the depth-weighted
    energy, E = −½ Σₖ (Hₖ/H) ∫ ψₖ qₖ dA (m⁴ s⁻²), or its rate (m⁴ s⁻³), summed
    over the modes of each ring, with k the layer.

    Attributes:
        wavenumber: The centres of the rings, |κ| in cycles per metre.
        energy: E(|κ|), kinetic plus available potential energy.
        tendency: ∂ₜE(|κ|) from the model's whole tendency.
        terms: ∂ₜE(|κ|) from each named term of the tendency.
        residual: ``tendency`` minus the sum of ``terms``.

    Examples:
        The budget of a random three-layer state, one value per ring:

        >>> import jax
        >>> import jax.numpy as jnp
        >>> from sesmax_ocean.qg import BaroclinicQG, BaroclinicQGState
        >>> from sesmax_ocean.qg import spectral_energy_budget
        >>> model = BaroclinicQG.create(nx=16, ny=16, wind_amplitude=1e-9)
        >>> key = jax.random.key(0)
        >>> q = 1e-6 * jax.random.normal(key, (3, *model.grid.shape))
        >>> state = model.apply_boundary_conditions(
        ...     BaroclinicQGState(potential_vorticity=q)
        ... )
        >>> budget = spectral_energy_budget(model, state)
        >>> budget.energy.shape == budget.wavenumber.shape
        True
        >>> len(budget.terms), "wind" in budget.terms
        (7, True)
    """

    wavenumber: Float[Array, " ring"]
    energy: Float[Array, " ring"]
    tendency: Float[Array, " ring"]
    terms: dict[str, Float[Array, " ring"]]
    residual: Float[Array, " ring"]

    @property
    def imbalance(self) -> Float[Array, ""]:
        """|Σ ∂ₜE| / Σ |terms| over all rings: zero when the terms balance."""
        # Σ |terms|
        scale = sum(einx.sum("[ring]", jnp.abs(term)) for term in self.terms.values())
        # |Σ ∂ₜE|
        total_rate = jnp.abs(einx.sum("[ring]", self.tendency))
        return total_rate / scale


def spectral_energy_budget(model: BaroclinicQG, state: PyTree) -> EnergyBudget:
    """The spectral energy budget of a layered QG state, with its residual.

    With q = ∇²ψ − f₀² A ψ and diag(H) A symmetric, the energy
    E = −½ Σₖ (Hₖ/H) ∫ ψ′ₖ qₖ dA has the rate ∂ₜE = −Σₖ (Hₖ/H) ∫ ψ′ₖ ∂ₜqₖ dA, with
    k the layer, Hₖ its depth, H the total depth and ψ′ₖ = ψₖ − ψₖ(wall); the value on
    the walls drops out because the volume of each layer is kept. Each term of ∂ₜq is
    projected on the sine modes of the basin, which vanish on the walls as ψ′ does (the
    orthonormal DST-I (``gridax.solvers.dstn``) on the unknowns of the inversion), and
    the products are summed over rings of |κ|. The terms are those of
    ``BaroclinicQG.vector_field``, with its advection split in three by the
    linearity of the Jacobian in its second argument:

    - ``ke_flux_div``: −J(ψ, ∇²ψ), kinetic energy carried across scales (pyqg's
      ``KEflux_div``);
    - ``ape_flux_div``: −J(ψ, q − ∇²ψ), potential energy carried across scales
      (``APEflux_div``);
    - ``beta``: −J(ψ, βy), the Rossby waves;
    - ``wind``: τ₀ F / H₁ on the top layer, which pyqg has no term for;
    - ``bottom_drag``: −κ ∇²ψ on the bottom layer (``KEfrictionspec``);
    - ``lateral_viscosity``: ν ∇²q, the small-scale dissipation (``Dissspec``).

    A model with a ``scheme`` has one more term, ``scheme``: what its advection does
    beyond Arakawa's Jacobian, of which the three advective terms are then the
    parts. It is mostly the damping at the grid scale. A sea floor adds ``seabed``,
    −J(ψ, f₀ b / H_K) in the bottom layer, and a coast with a ``slip`` adds
    ``coast_friction``, the vorticity it makes as the flow carries it. The negative
    viscosity of a `BackscatterQG` is ``backscatter``.

    pyqg's potential energy generation by a mean shear has no counterpart: the
    model has no imposed mean flow. ``residual`` is what the named terms leave
    of the rate from the model's whole tendency. The terms are the tendency's
    own pieces, so it is round-off: measured at 5e-16 of the largest term of a
    ring on a random 16 by 16 two-layer state, forced or not. A tendency that
    gains a piece the budget does not name shows up in it.

    Args:
        model: The layered QG model.
        state: Its state.

    Returns:
        The budget, per ring of wavenumbers.

    Raises:
        ConfigurationError: If the model is an `OpenBaroclinicQG`, whose flow the sine
            transform of a closed basin does not hold, or has maps of f or c.

    Examples:
        The named terms account for the whole rate, to round-off (float32 here):

        >>> import jax
        >>> import jax.numpy as jnp
        >>> from sesmax_ocean.qg import BaroclinicQG, BaroclinicQGState
        >>> from sesmax_ocean.qg import spectral_energy_budget
        >>> model = BaroclinicQG.create(nx=16, ny=16, wind_amplitude=1e-9)
        >>> key = jax.random.key(0)
        >>> q = 1e-6 * jax.random.normal(key, (3, *model.grid.shape))
        >>> state = model.apply_boundary_conditions(
        ...     BaroclinicQGState(potential_vorticity=q)
        ... )
        >>> budget = spectral_energy_budget(model, state)
        >>> largest = max(
        ...     float(jnp.abs(term).max()) for term in budget.terms.values()
        ... )
        >>> bool(jnp.abs(budget.residual).max() < 1e-5 * largest)
        True

        A state at rest has no energy:

        >>> rest = BaroclinicQGState(
        ...     potential_vorticity=jnp.zeros((3, *model.grid.shape))
        ... )
        >>> float(jnp.abs(spectral_energy_budget(model, rest).energy).max())
        0.0
    """
    model = paramax.unwrap(model)
    if isinstance(model, OpenBaroclinicQG):
        raise ConfigurationError(
            "the budget is on the sine modes of a closed basin, and the flow of an "
            "OpenBaroclinicQG crosses its edges"
        )
    if model.maps is not None:
        raise ConfigurationError(
            "the budget has one stratification, and this model has maps of f or c"
        )
    if isinstance(model, MixedLayerQG):
        raise ConfigurationError(
            "the budget has a steady wind, and that of a MixedLayerQG changes"
        )
    params = model.params
    potential_vorticity = values(state.potential_vorticity)
    # ψ from q, by the inversion of the PV
    streamfunction = model._invert_pv(potential_vorticity)
    if model._walls_have_vorticity:
        # with the PV of the walls, as the tendency has it
        potential_vorticity = model._with_walls(potential_vorticity, streamfunction)
    # ζ = ∇²ψ
    relative_vorticity = model.ops.laplacian(streamfunction, at="T")
    planetary_vorticity = jnp.broadcast_to(model.beta_y, potential_vorticity.shape)
    topographic = jnp.broadcast_to(model.seabed_vorticity, potential_vorticity.shape)

    def advection(field: Float[Array, "layer y x"]) -> Float[Array, "layer y x"]:
        # −J(ψ, field)
        return -arakawa_jacobian(streamfunction, field, model.grid)

    zeros = jnp.zeros_like(potential_vorticity)
    # τ₀ F / H₁, on the top layer
    wind = params.wind_amplitude * model.wind_forcing / model.strat.H[0]
    # −κ ∇²ψ, on the bottom layer
    drag = -params.bottom_drag * relative_vorticity[-1]
    # ν ∇²q
    laplacian = model.ops.laplacian(potential_vorticity, at="T")
    viscosity = params.lateral_viscosity * laplacian
    terms = {
        "ke_flux_div": advection(relative_vorticity),
        "ape_flux_div": advection(potential_vorticity - relative_vorticity),
        "beta": advection(planetary_vorticity),
        "wind": zeros.at[0].set(wind),
        "bottom_drag": zeros.at[-1].set(drag),
        "lateral_viscosity": viscosity,
    }
    if model.seabed is not None:
        terms["seabed"] = zeros.at[-1].set(advection(topographic)[-1])
    rubbed = model._slip_vorticity(streamfunction)
    if rubbed is not None:
        # the vorticity of the coast, which q has and ∇²ψ has not
        terms["coast_friction"] = advection(rubbed)
        terms["ape_flux_div"] = advection(
            potential_vorticity - relative_vorticity - rubbed
        )
    if model.scheme is not None:
        advected = values(model.dynamics(0.0, state).potential_vorticity)
        # what the scheme adds to −J(ψ, q + βy)
        terms["scheme"] = advected - advection(
            model._total_vorticity(potential_vorticity)
        )
    if isinstance(model, BackscatterQG):
        store = values(state.eddy_energy)
        terms["backscatter"], _ = model._return(
            store * model._water(store), streamfunction
        )
    tendency = values(model.vector_field(0.0, state).potential_vorticity)

    # Hₖ / H
    weights = model.strat.H / einx.sum("[layer]", model.strat.H)
    # dA = Δx Δy
    area = model.grid.spacing("x") * model.grid.spacing("y")
    # ψ′ = ψ − ψ(wall), zero on the walls
    from_the_wall = streamfunction - model.waters.on_the_shore(streamfunction)
    # ψ̂′, its DST-I on the unknowns of the inversion
    streamfunction_hat = dstn(
        from_the_wall[_INTERIOR], type=1, axes=(-2, -1), norm="ortho"
    )
    wavenumber, ring = _rings(model, streamfunction_hat.shape[-2:])

    def per_ring(
        field: Float[Array, "layer y x"], factor: float
    ) -> Float[Array, " ring"]:
        field_hat = dstn(field[_INTERIOR], type=1, axes=(-2, -1), norm="ortho")
        # (Hₖ/H) ψ̂′ₖ
        weighted = einx.multiply(
            "layer, layer y x -> layer y x", weights, streamfunction_hat
        )
        # Σₖ (Hₖ/H) ψ̂′ₖ f̂ₖ
        product = einx.dot("layer y x, layer y x -> y x", weighted, field_hat)
        density = factor * area * product
        # the sum over the modes of each ring
        return jnp.zeros(wavenumber.shape).at[ring].add(density)

    # ∂ₜE = −Σₖ (Hₖ/H) ∫ ψ′ₖ ∂ₜqₖ dA, term by term
    rates = {name: per_ring(term, -1.0) for name, term in terms.items()}
    rate = per_ring(tendency, -1.0)
    # E = −½ Σₖ (Hₖ/H) ∫ ψ′ₖ qₖ dA
    energy = per_ring(potential_vorticity, -0.5)
    residual = rate - sum(rates.values())
    return EnergyBudget(
        wavenumber=wavenumber,
        energy=energy,
        tendency=rate,
        terms=rates,
        residual=residual,
    )


def _rings(
    model: BaroclinicQG, shape: tuple[int, int]
) -> tuple[Float[Array, " ring"], Int[Array, "y x"]]:
    """The ring of each sine mode, and the centres of the rings.

    Mode m of N unknowns between walls (N + 1) Δ apart has the wavenumber
    κ = m / (2 (N + 1) Δ) cycles per metre; the rings are as wide as the coarser
    of the two steps Δκ.
    """
    num_y, num_x = shape
    # Δκ_y = 1 / (2 (N_y + 1) Δy)
    step_y = 1.0 / (2.0 * (num_y + 1) * model.grid.spacing("y"))
    # Δκ_x = 1 / (2 (N_x + 1) Δx)
    step_x = 1.0 / (2.0 * (num_x + 1) * model.grid.spacing("x"))
    wavenumber_y = step_y * jnp.arange(1, num_y + 1)
    wavenumber_x = step_x * jnp.arange(1, num_x + 1)
    grid_y = einx.id("y -> y x", wavenumber_y, x=num_x)
    grid_x = einx.id("x -> y x", wavenumber_x, y=num_y)
    # |κ| = √(κ_y² + κ_x²)
    magnitude = jnp.hypot(grid_y, grid_x)
    step = max(step_x, step_y)
    ring = jnp.round(magnitude / step).astype(int)
    num_rings = int(ring.max()) + 1
    wavenumber = step * jnp.arange(num_rings)
    return wavenumber, ring
