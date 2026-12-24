"""Reference-free evaluation metrics for ocean model states.

These are *field-level diagnostics* computed on a model's own Cartesian
grid — distinct from ``model.diagnose()`` (per-model conserved invariants)
and from the per-field min/mean/max stats the runner already logs. They
give a run a quantitative evaluation surface for free-running simulations:
how divergent the flow is, how much enstrophy / kinetic energy it carries,
and how far it sits from geostrophic balance.

All metrics are **reference-free** — they need only the state itself, not a
ground-truth field. Reference-based skill scores (RMSE, PSD score, …) need
observations / a truth trajectory and belong with the data-assimilation
work in a later phase.

How they are built:

- The generic metrics (:func:`rms_divergence`, :func:`total_enstrophy`,
  :func:`kinetic_energy`) take raw velocity fields plus the
  ``gridax.GridOps`` / grid the model already holds, so they apply to any
  Arakawa C-grid fluid model (SWM, QG, Navier-Stokes).
- :func:`geostrophic_imbalance` is model-aware: it reads the model's grid,
  mask, Coriolis field and gravity, so it measures departure from exactly the
  balance the model is built around.
- The three balance scores, :func:`rms_divergence`,
  :func:`geostrophic_imbalance` and :func:`qg_balance_residual`, are
  ``diagnostix.skill``'s, called on the model's C-grid; they average over the
  wet points only, weighted by area.
- :func:`compute_eval_metrics` is a defensive dispatcher: it returns the
  applicable metrics for fluid models and an empty dict for everything else
  (Lorenz, diffusion, …), so the runner can call it unconditionally.

Reductions use the grid interior (dropping the one-cell ghost halo) to match
the convention in the models' ``diagnose`` methods and avoid contaminating
the metric with boundary / ghost-point artifacts.

Moved from somax 9cb19b3: ``somax/_src/eval/metrics.py``.
"""

from __future__ import annotations

import contextlib
from typing import Any

import einx
import jax.numpy as jnp
import paramax
from diagnostix import skill
from gridax import CartesianCGrid2D, CField, GridOps, Mask2D, SphericalCGrid2D
from jaxtyping import Array, Bool, Float

from sesmax_core import State
from sesmax_core.fields import values
from sesmax_ocean._src.swm._shared import above_seabed


#: The one-cell ghost halo dropped from every reduction (matches ``diagnose``).
_INTERIOR = (..., slice(1, -1), slice(1, -1))
#: A field's name in sesmax-ocean's states, then its short name in the toy states
#: of sesmax-testing, which the metrics also serve.
_FIELD_NAMES = {
    "thickness": ("thickness", "h"),
    "zonal_velocity": ("zonal_velocity", "u"),
    "meridional_velocity": ("meridional_velocity", "v"),
    "potential_vorticity": ("potential_vorticity", "q"),
}


def _field(state: State, name: str) -> Any:
    """The field ``name`` of ``state`` under either of its names, or ``None``."""
    for candidate in _FIELD_NAMES[name]:
        if hasattr(state, candidate):
            return getattr(state, candidate)
    return None


def _interior(
    field: Float[Array, "*batch y x"] | CField, *, interior: bool
) -> Float[Array, "*batch inner_y inner_x"]:
    """Optionally trim the one-cell ghost halo before reducing."""
    array = values(field)
    return array[_INTERIOR] if interior else array


def rms_divergence(
    u: Float[Array, "y x"] | CField,
    v: Float[Array, "y x"] | CField,
    ops: GridOps,
) -> Float[Array, ""]:
    """The root-mean-square horizontal divergence √⟨(∇·u)²⟩.

    A diagnostic of how non-divergent the flow is. For incompressible /
    geostrophic flow it should stay near zero; a growing value flags
    spurious compressibility or numerical noise.

    It is :func:`diagnostix.skill.rms_divergence` on ``ops``'s grid and mask:
    ∇·u at the T points inside the ghost ring, averaged over the wet ones,
    weighted by cell area.

    Args:
        u: The velocity u along x, at U-points.
        v: The velocity v along y, at V-points.
        ops: The model's ``gridax.GridOps``, whose grid (a
            ``CartesianCGrid2D`` or ``SphericalCGrid2D``) and mask are used.

    Returns:
        Scalar RMS divergence (same units as ∇·u, i.e. 1/s for m/s
        velocities on a metre grid).

    Examples:
        A uniform flow has no divergence:

        >>> import jax.numpy as jnp
        >>> from sesmax_ocean.eval import rms_divergence
        >>> from sesmax_ocean.swm import NonlinearShallowWater2D
        >>> model = NonlinearShallowWater2D.create(nx=8, ny=8)
        >>> flow = jnp.ones(model.grid.shape)
        >>> float(rms_divergence(flow, 0.0 * flow, model.ops))
        0.0
    """
    return skill.rms_divergence(values(u), values(v), ops.grid, mask=ops.mask)


def total_enstrophy(
    u: Float[Array, "y x"] | CField,
    v: Float[Array, "y x"] | CField,
    ops: GridOps,
    grid: CartesianCGrid2D,
    *,
    interior: bool = True,
) -> Float[Array, ""]:
    """The enstrophy ½ ∫ ζ² dA of the domain, with ζ = ∂ₓv − ∂ᵧu.

    Enstrophy is a robust health metric for 2D / quasi-2D turbulence: in the
    inviscid limit it is bounded, so runaway growth signals instability.

    Args:
        u: The velocity u along x, at U-points.
        v: The velocity v along y, at V-points.
        ops: The model's ``gridax.GridOps``; its :meth:`curl` returns ζ.
        grid: The model's ``CartesianCGrid2D`` (for the cell area Δx Δy).
        interior: Drop the one-cell ghost halo before reducing (default).

    Returns:
        Scalar total enstrophy.

    Examples:
        A uniform flow has no vorticity:

        >>> import jax.numpy as jnp
        >>> from sesmax_ocean.eval import total_enstrophy
        >>> from sesmax_ocean.swm import NonlinearShallowWater2D
        >>> model = NonlinearShallowWater2D.create(nx=8, ny=8)
        >>> flow = jnp.ones(model.grid.shape)
        >>> float(total_enstrophy(flow, 0.0 * flow, model.ops, model.grid))
        0.0
    """
    # ζ = ∂ₓv − ∂ᵧu
    vorticity = _interior(ops.curl(u, v), interior=interior)
    # dA = Δx Δy
    cell_area = grid.spacing("x") * grid.spacing("y")
    # ½ ∫ ζ² dA
    return 0.5 * einx.sum("[y x]", vorticity**2) * cell_area


def kinetic_energy(
    u: Float[Array, "*batch y x"] | CField,
    v: Float[Array, "*batch y x"] | CField,
    grid: CartesianCGrid2D,
    *,
    interior: bool = True,
) -> Float[Array, "*batch"]:
    """The kinetic energy ½ ∫ (u² + v²) dA of the domain.

    Mirrors the velocity term of the models' ``diagnose`` energy (summing the
    staggered components directly), so it tracks consistently alongside the
    model's own energy diagnostic.

    Args:
        u: The velocity u along x, at U-points.
        v: The velocity v along y, at V-points.
        grid: The model's ``CartesianCGrid2D`` (for the cell area Δx Δy).
        interior: Drop the one-cell ghost halo before reducing (default).

    Returns:
        The kinetic energy (per unit depth), one value per leading index.

    Examples:
        A unit flow over a 1 m by 1 m basin of 2 by 2 cells:

        >>> import jax.numpy as jnp
        >>> from gridax import CartesianCGrid2D
        >>> from sesmax_ocean.eval import kinetic_energy
        >>> grid = CartesianCGrid2D.from_interior(2, 2, 1.0, 1.0)
        >>> flow = jnp.ones(grid.shape)
        >>> float(kinetic_energy(flow, 0.0 * flow, grid))
        0.5
    """
    zonal = _interior(u, interior=interior)
    meridional = _interior(v, interior=interior)
    # dA = Δx Δy
    cell_area = grid.spacing("x") * grid.spacing("y")
    # ½ ∫ (u² + v²) dA
    return 0.5 * einx.sum("... [y x] -> ...", zonal**2 + meridional**2) * cell_area


def geostrophic_imbalance(model: Any, state: State) -> Float[Array, ""]:
    r"""Dimensionless ageostrophic fraction of a shallow-water-type state.

    Geostrophic balance is f × u = −g ∇η: the pressure-gradient and Coriolis
    accelerations cancel. This metric forms that residual with the model's
    *own* operators,

    - r_u = −g ∂ₓη + f v, at U-points,
    - r_v = −g ∂ᵧη − f u, at V-points,

    and returns rms(r) / rms(f × u): 0 for a perfectly geostrophic flow, O(1)
    when ageostrophic accelerations rival the Coriolis term.

    It is :func:`diagnostix.skill.geostrophic_imbalance` on the model's
    ``CartesianCGrid2D``, with the model's mask, ``f_field`` (at T) and
    gravity: each residual stays on its own face, ``gridax.coriolis`` and
    ``gridax.gradient`` are the operators the model's ``ops`` call, and the
    means are over the wet U and V points inside the ghost ring, weighted by
    area. So the residual is consistent with the balance the model integrates
    around (staggering, masks and the β-plane ``f`` field all included).

    Args:
        model: A shallow-water-type model on a ``CartesianCGrid2D``, exposing
            ``grid``, ``ops`` (for its mask), ``f_field`` and
            ``consts.gravity``, and ``seabed`` if it has one.
        state: A state with ``h`` (height perturbation η, or the thickness, to
            which a seabed of the model is added), ``u`` and ``v``.

    Returns:
        Scalar ageostrophic fraction in [0, ∞). A state of rest (no flow
        and a flat height) gives 0.0; a state with no flow but a slope in
        height has no Coriolis term to compare with and gives NaN.

    Examples:
        A state of rest is in balance:

        >>> import jax.numpy as jnp
        >>> from sesmax_ocean.eval import geostrophic_imbalance
        >>> from sesmax_ocean.swm import NonlinearShallowWater2D, NonlinearSW2DState
        >>> model = NonlinearShallowWater2D.create(nx=8, ny=8)
        >>> h = jnp.full(model.grid.shape, 100.0)
        >>> rest = NonlinearSW2DState(
        ...     thickness=h,
        ...     zonal_velocity=jnp.zeros_like(h),
        ...     meridional_velocity=jnp.zeros_like(h),
        ... )
        >>> float(geostrophic_imbalance(model, rest))
        0.0
    """
    thickness, zonal, meridional = (
        values(_field(state, "thickness")),
        values(_field(state, "zonal_velocity")),
        values(_field(state, "meridional_velocity")),
    )
    seabed = getattr(model, "seabed", None)
    # η = h + b, up to a constant
    surface = above_seabed(thickness, seabed)
    imbalance = skill.geostrophic_imbalance(
        zonal,
        meridional,
        surface,
        model.grid,
        f=values(model.f_field),
        gravity=model.consts.gravity,
        mask=model.ops.mask,
    )
    # A state of rest is in balance; the score is 0 / 0 there.
    still = jnp.all(zonal == 0) & jnp.all(meridional == 0)
    # h + b of a flat surface is constant to the rounding of the sum
    rounding = 0.0 if seabed is None else 4.0 * jnp.finfo(surface.dtype).eps
    level = surface[0, 0]
    flat = jnp.all(jnp.abs(surface - level) <= rounding * jnp.abs(level))
    return jnp.where(still & flat, 0.0, imbalance)


def qg_balance_residual(model: Any, state: State) -> Float[Array, ""]:
    """Dimensionless PV-inversion residual for a **barotropic** QG model.

    The QG balance analog of :func:`geostrophic_imbalance` for vorticity /
    streamfunction models: instead of a velocity-divergence residual (which QG
    models do not define), it measures how well the state's PV closes its own
    inversion. For barotropic QG the PV *is* the relative vorticity, q = ∇²ψ,
    so with ψ = ∇⁻² q and q̂ = ∇²ψ it returns

    ⟨(q̂ − q)²⟩^(1/2) / ⟨q²⟩^(1/2),

    which is :func:`diagnostix.skill.qg_balance_residual` with ``f0 = 1`` and
    a mask on the cells the inversion solves for (see :func:`pv_unknowns`). For
    a freshly inverted state this is ~machine-eps; a large value flags a state
    inconsistent with the model's elliptic operator.

    Restricted to barotropic QG (a 2-D PV field). Baroclinic / reparameterized
    QG invert a *modal Helmholtz* operator q = ∇²ψ − f₀² A ψ;
    the bare Laplacian omits the stretching term, so this residual would be
    O(1) even for a perfectly balanced state. Reconstructing the full
    stretching operator here would duplicate model internals, so the check is
    intentionally scoped to the barotropic case (use :meth:`model.diagnose`
    invariants for the layered models). Returns ``0.0`` for a trivially zero
    PV field.

    Args:
        model: The constructed barotropic QG model.
        state: A state carrying a 2-D PV field ``q``.

    Returns:
        Scalar dimensionless residual.

    Examples:
        A state of rest closes its own inversion:

        >>> import jax.numpy as jnp
        >>> from sesmax_ocean.eval import qg_balance_residual
        >>> from sesmax_ocean.qg import BarotropicQG, BarotropicQGState
        >>> model = BarotropicQG.create(nx=8, ny=8)
        >>> rest = BarotropicQGState(
        ...     potential_vorticity=jnp.zeros(model.grid.shape)
        ... )
        >>> float(qg_balance_residual(model, rest))
        0.0
    """
    vorticity = values(_field(state, "potential_vorticity"))
    # ψ = ∇⁻² q
    streamfunction = model._invert_pv(vorticity)
    solved = pv_unknowns(model)
    # 1 on the unknowns of the inversion, NaN (dry) elsewhere
    blank = jnp.full(vorticity.shape, jnp.nan, dtype=vorticity.dtype)
    unknowns = blank.at[solved].set(1.0)
    residual = skill.qg_balance_residual(
        vorticity,
        streamfunction,
        model.grid,
        f0=1.0,
        mask=Mask2D.from_center(unknowns),
    )
    # A state of rest closes its own inversion; the score is 0 / 0 there.
    at_rest = jnp.all(jnp.where(jnp.isnan(unknowns), 0.0, vorticity) == 0)
    return jnp.where(at_rest, 0.0, residual)


def pv_unknowns(model: Any) -> tuple[slice, slice] | Bool[Array, "y x"]:
    """The points the inversion of a barotropic QG model solves for.

    The spectral inversions put ψ on X points: ``"dst"`` / ``"dct"`` solve on
    ``[1:-2, 1:-2]`` with the wall on node N − 2. ``"fft"``, and the iterative
    one on the sphere, solve on ``[1:-1, 1:-1]``. An inversion with coasts solves on
    the nodes that touch no land. Only there does ∇²(∇⁻² q) = q hold.

    Examples:
        >>> from sesmax_ocean._src.eval import pv_unknowns
        >>> from sesmax_ocean.qg import BarotropicQG
        >>> pv_unknowns(BarotropicQG.create(nx=8, ny=8))
        (slice(1, -2, None), slice(1, -2, None))
    """
    coast = getattr(model, "coast", None)
    if coast is not None:
        return coast.wet > 0.5
    if getattr(model, "poisson_bc", None) in ("dst", "dct"):
        return (slice(1, -2), slice(1, -2))
    return _INTERIOR


def _is_fluid_state(state: State) -> bool:
    """A 2D C-grid velocity state we can compute field metrics for."""
    zonal = _field(state, "zonal_velocity")
    meridional = _field(state, "meridional_velocity")
    if zonal is None or meridional is None:
        return False
    return zonal.ndim == 2 and meridional.ndim == 2


def _supports_qg_balance(model: Any, state: State) -> bool:
    """Whether ``qg_balance_residual`` applies — barotropic QG only.

    A 2-D PV field signals the barotropic q = ∇²ψ relation the
    residual assumes; baroclinic / reparameterized QG (3-D PV, modal-Helmholtz
    inversion with a stretching term) are excluded.
    """
    vorticity = _field(state, "potential_vorticity")
    return (
        vorticity is not None and vorticity.ndim == 2 and hasattr(model, "_invert_pv")
    )


def _supports_geostrophy(model: Any, state: State) -> bool:
    """Whether the model exposes the pieces ``geostrophic_imbalance`` needs."""
    consts = getattr(model, "consts", None)
    return (
        _field(state, "thickness") is not None
        and hasattr(model, "f_field")
        and consts is not None
        and hasattr(consts, "gravity")
    )


def compute_eval_metrics(model: Any, state: State) -> dict[str, float]:
    """Compute every applicable reference-free metric for ``(model, state)``.

    A defensive dispatcher meant to be called unconditionally by the runner:
    it inspects the model / state and returns only the metrics that make
    sense. Non-fluid models (Lorenz, diffusion, …) and multilayer (3D) states
    yield an empty dict rather than an error.

    Scope: this targets **Cartesian velocity-state Arakawa C-grid models** —
    those whose state carries 2D ``u`` / ``v`` (SWM, Burgers). Spherical
    models get their ``invariant_*`` entries, which their own ``diagnose``
    area-weights correctly, but not the field metrics, which assume a
    uniform ``dx * dy`` cell area. **Vorticity / streamfunction
    models** (``barotropic_qg``, the vorticity Navier-Stokes) are intentionally
    *not* covered: they evolve ``q`` / ``omega`` and never define a discrete
    velocity divergence (non-divergence is only an analytic property, so a
    divergence metric would be operator-dependent with no canonical zero —
    misleading rather than diagnostic). Those models already report
    ``kinetic_energy`` and ``enstrophy`` through their own ``diagnose`` output,
    so they are not metric-less.

    Args:
        model: A constructed model.
        state: The state to evaluate (typically the final integrated state).

    Returns:
        Flat ``{metric_name: float}`` dict. For velocity-state models a subset
        of ``rms_divergence`` / ``total_enstrophy`` / ``kinetic_energy`` /
        ``geostrophic_imbalance``; for QG (vorticity/streamfunction) models a
        ``qg_balance_residual``. Plus any conserved quantities the model's
        ``diagnose(state).invariants()`` advertises, prefixed ``invariant_``.
        Empty when no metric applies.

    Examples:
        A shallow-water state gets the field metrics and the invariants:

        >>> import jax.numpy as jnp
        >>> from sesmax_ocean.eval import compute_eval_metrics
        >>> from sesmax_ocean.swm import NonlinearShallowWater2D, NonlinearSW2DState
        >>> model = NonlinearShallowWater2D.create(nx=8, ny=8)
        >>> h = jnp.full(model.grid.shape, 100.0)
        >>> rest = NonlinearSW2DState(
        ...     thickness=h,
        ...     zonal_velocity=jnp.zeros_like(h),
        ...     meridional_velocity=jnp.zeros_like(h),
        ... )
        >>> metrics = compute_eval_metrics(model, rest)
        >>> metrics["rms_divergence"], "invariant_mass" in metrics
        (0.0, True)
    """
    out: dict[str, float] = {}

    # Conserved-invariant snapshot — works for any model that advertises them
    # via diagnose().invariants() (SWM mass/energy/enstrophy/Casimir, QG
    # energy/enstrophy), independent of the velocity-state field metrics below.
    try:
        invariants = paramax.unwrap(model).diagnose(state).invariants()
    except Exception:
        invariants = {}
    for name, value in invariants.items():
        with contextlib.suppress(TypeError, ValueError):
            out[f"invariant_{name}"] = float(jnp.asarray(value))

    if not (hasattr(model, "ops") and hasattr(model, "grid")):
        return out

    # Spherical models stop here. The velocity-state metrics below use
    # one ``dx * dy`` as a uniform cell area, which a spherical
    # grid does not have — its area is latitude-dependent — so they
    # would raise, and the runner would swallow that as a warning and
    # silently report no metrics at all. The invariants above are
    # already area-weighted correctly by the model's own ``diagnose``,
    # so a spherical run still gets the numbers that mean something.
    if isinstance(model.grid, SphericalCGrid2D):
        return out

    # QG (vorticity/streamfunction) models: a PV-inversion balance residual
    # stands in for the velocity-divergence metric they cannot define.
    if _supports_qg_balance(model, state):
        out["qg_balance_residual"] = float(qg_balance_residual(model, state))
        return out

    if not _is_fluid_state(state):
        return out

    zonal = _field(state, "zonal_velocity")
    meridional = _field(state, "meridional_velocity")
    ops, grid = model.ops, model.grid
    out["rms_divergence"] = float(rms_divergence(zonal, meridional, ops))
    out["total_enstrophy"] = float(total_enstrophy(zonal, meridional, ops, grid))
    out["kinetic_energy"] = float(kinetic_energy(zonal, meridional, grid))
    if _supports_geostrophy(model, state):
        out["geostrophic_imbalance"] = float(geostrophic_imbalance(model, state))
    return out
