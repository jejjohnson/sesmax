"""The spectral energy budget of the layered quasi-geostrophic model."""

from __future__ import annotations

import equinox as eqx
import jax.numpy as jnp
import paramax
from gridax import arakawa_jacobian
from gridax.solvers import dstn
from jaxtyping import Array, Float, PyTree

from sesmax_core.fields import values
from sesmax_ocean._src.qg.baroclinic import BaroclinicQG


__all__ = ["EnergyBudget", "spectral_energy_budget"]

#: The DST-I unknowns of the inversion: ψ = 0 on the wall nodes 0 and N - 2.
_INTERIOR = (Ellipsis, slice(1, -2), slice(1, -2))


class EnergyBudget(eqx.Module):
    """The energy of a layered QG state and what changes it, per ring of wavenumbers.

    Every entry but ``wavenumber`` is a domain integral of the depth-weighted
    energy, ``E = -(1/2) Σₖ (Hₖ/H) ∫ ψₖ qₖ dA`` (m⁴ s⁻²), or its rate (m⁴ s⁻³),
    summed over the modes of each ring.

    Attributes:
        wavenumber: The centres of the rings, ``|k|`` in cycles per metre.
        energy: ``E(k)``, kinetic plus available potential energy.
        tendency: ``∂ₜE(k)`` from the model's whole tendency.
        terms: ``∂ₜE(k)`` from each named term of the tendency.
        residual: ``tendency`` minus the sum of ``terms``.
    """

    wavenumber: Float[Array, " k"]
    energy: Float[Array, " k"]
    tendency: Float[Array, " k"]
    terms: dict[str, Float[Array, " k"]]
    residual: Float[Array, " k"]

    @property
    def imbalance(self) -> Array:
        """``|Σ ∂ₜE| / Σ |terms|`` over all rings: zero when the terms balance."""
        scale = sum(jnp.sum(jnp.abs(term)) for term in self.terms.values())
        return jnp.abs(jnp.sum(self.tendency)) / scale


def spectral_energy_budget(model: BaroclinicQG, state: PyTree) -> EnergyBudget:
    r"""The spectral energy budget of a layered QG state, with its residual.

    With ``q = ∇²ψ - f₀² A ψ`` and ``diag(H) A`` symmetric, the energy
    ``E = -(1/2) Σₖ (Hₖ/H) ∫ ψₖ qₖ dA`` has the rate
    ``∂ₜE = -Σₖ (Hₖ/H) ∫ ψₖ ∂ₜqₖ dA``. Each term of ``∂ₜq`` is projected on
    the sine modes of the basin, which vanish on the walls as ψ does (the
    orthonormal DST-I (``gridax.solvers.dstn``) on the unknowns of the inversion), and
    the products are summed over rings of ``|k|``. The terms are those of
    ``BaroclinicQG.vector_field``, with its advection split in three by the
    linearity of the Jacobian in its second argument:

    - ``ke_flux_div``: ``-J(psi, lap psi)``, kinetic energy carried across
      scales (pyqg's ``KEflux_div``);
    - ``ape_flux_div``: ``-J(psi, q - lap psi)``, potential energy carried
      across scales (``APEflux_div``);
    - ``beta``: ``-J(psi, beta y)``, the Rossby waves;
    - ``wind``: ``tau0 F / H0`` on the top layer, which pyqg has no term for;
    - ``bottom_drag``: ``-kappa lap psi`` on the bottom layer
      (``KEfrictionspec``);
    - ``lateral_viscosity``: ``nu lap q``, the small-scale dissipation
      (``Dissspec``).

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
    """
    model = paramax.unwrap(model)
    params = model.params
    q = values(state.q)
    psi = model._invert_pv(q)
    zeta = model.ops.laplacian(psi, at="T")
    beta_y = jnp.broadcast_to(model.beta_y, q.shape)

    def jacobian(field: Array) -> Array:
        return -arakawa_jacobian(psi, field, model.grid)

    zeros = jnp.zeros_like(q)
    terms = {
        "ke_flux_div": jacobian(zeta),
        "ape_flux_div": jacobian(q - zeta),
        "beta": jacobian(beta_y),
        "wind": zeros.at[0].set(
            params.wind_amplitude * model.wind_forcing / model.strat.H[0]
        ),
        "bottom_drag": zeros.at[-1].set(-params.bottom_drag * zeta[-1]),
        "lateral_viscosity": params.lateral_viscosity * model.ops.laplacian(q, at="T"),
    }
    tendency = values(model.vector_field(0.0, state).q)

    weights = model.strat.H / jnp.sum(model.strat.H)
    area = model.grid.spacing("x") * model.grid.spacing("y")
    psi_hat = dstn(psi[_INTERIOR], type=1, axes=(-2, -1), norm="ortho")
    wavenumber, ring = _rings(model, psi_hat.shape[-2:])

    def per_ring(field: Array, factor: float) -> Array:
        hat = dstn(field[_INTERIOR], type=1, axes=(-2, -1), norm="ortho")
        density = factor * area * jnp.einsum("k,kyx,kyx->yx", weights, psi_hat, hat)
        return jnp.zeros(wavenumber.shape).at[ring].add(density)

    rates = {name: per_ring(term, -1.0) for name, term in terms.items()}
    rate = per_ring(tendency, -1.0)
    return EnergyBudget(
        wavenumber=wavenumber,
        energy=per_ring(q, -0.5),
        tendency=rate,
        terms=rates,
        residual=rate - sum(rates.values()),
    )


def _rings(model: BaroclinicQG, shape: tuple[int, int]) -> tuple[Array, Array]:
    """The ring of each sine mode, and the centres of the rings.

    Mode ``m`` of ``N`` unknowns between walls ``(N + 1) Δ`` apart has the
    wavenumber ``m / (2 (N + 1) Δ)`` cycles per metre; the rings are as wide as
    the coarser of the two steps in ``k``.
    """
    ny, nx = shape
    dk_y = 1.0 / (2.0 * (ny + 1) * model.grid.spacing("y"))
    dk_x = 1.0 / (2.0 * (nx + 1) * model.grid.spacing("x"))
    ky = dk_y * jnp.arange(1, ny + 1)
    kx = dk_x * jnp.arange(1, nx + 1)
    k = jnp.hypot(ky[:, None], kx[None, :])
    dk = max(dk_x, dk_y)
    ring = jnp.round(k / dk).astype(int)
    wavenumber = dk * jnp.arange(int(ring.max()) + 1)
    return wavenumber, ring
