"""Resolution guards shared by the model factories and the run loop.

A ``from_nondimensional`` factory runs them by default, so they import
nothing a base install lacks. They take ``(spec, model)`` so a run loop can
register them directly as preflight assertions; ``spec`` is unused and may
be ``None``.

Moved from somax 9cb19b3: ``somax/_src/core/resolution.py``, and
``check_equatorial_deformation_radius`` of ``somax/_src/cli/_assertions.py``.
"""

from __future__ import annotations

import math
import warnings
from typing import Any

import jax.numpy as jnp
import numpy as np
import paramax
from gridax import SphericalCGrid2D

from sesmax_core.component import AssertionFailedError


try:  # pragma: no cover - exercised by whichever install is in use
    from loguru import logger as _logger
except ModuleNotFoundError:  # pragma: no cover
    _logger = None


def _warn(template: str, *args: Any) -> None:
    """Emit a non-fatal guard warning.

    Routed through loguru when it is installed, so a run keeps its
    single log stream; through :mod:`warnings` otherwise, so a base
    install still hears about a marginally resolved boundary layer.
    """
    if _logger is not None:
        _logger.warning(template, *args)
    else:
        warnings.warn(template.format(*args), UserWarning, stacklevel=3)


def _require_finite_positive(check: str, name: str, value: float) -> float:
    """Return ``value``, or fail the check if it is not usable.

    Taking ``abs`` would invent a boundary layer for a model that has
    none: a negative viscosity is anti-diffusive and a negative drag is
    anti-damping, and reporting either as "resolved" is worse than
    saying the check does not apply. Plain parameters can be passed
    straight to ``create``, so this is reachable.
    """
    value = float(value)
    if not math.isfinite(value):
        raise AssertionFailedError(
            f"{check}: {name} is {value}; the boundary-layer width is "
            f"undefined for a non-finite coefficient."
        )
    if value < 0.0:
        raise AssertionFailedError(
            f"{check}: {name} is {value:.4g}. A negative coefficient is "
            f"anti-diffusive rather than dissipative, so there is no "
            f"boundary layer to resolve — fix the model rather than the grid."
        )
    return value


def _require_finite_thresholds(check: str, **thresholds: float) -> None:
    """Reject a resolution threshold that would disable its guard.

    These come straight from a config: ``munk_width: {n_cells_min:
    .nan}`` is valid YAML, ``yaml.safe_load`` produces a NaN, and
    ``run_preflight`` forwards it unchanged. Every comparison against
    NaN is false, so the guard would pass a layer resolved by no cells
    at all.

    A negative threshold has the same effect by a different route: a
    width ratio is never negative, so ``ratio < n_cells_min`` is
    always false and an explicitly configured assertion silently stops
    asserting anything. Zero is allowed — it is the warn-only setting.

    Args:
        check: Caller name, for the error message.
        **thresholds: Named threshold values.

    Raises:
        AssertionFailedError: If any threshold is not finite, or is
            negative.
    """
    for name, value in thresholds.items():
        number = float(value)
        if not math.isfinite(number):
            raise AssertionFailedError(
                f"{check}: {name} is {number}. A non-finite threshold "
                f"compares false against every ratio, so the check would "
                f"always pass."
            )
        if number < 0.0:
            raise AssertionFailedError(
                f"{check}: {name} is {number}. A width ratio is never "
                f"negative, so a negative threshold would disable the "
                f"check entirely; use 0 to warn only."
            )


def _boundary_layer_inputs(model: Any, check: str) -> tuple[Any, float, float]:
    """Shared lookup for the western-boundary-layer guards.

    Returns ``(params, beta, dx)`` with constrained parameters already
    reconstituted, so a model carrying ``Reparametrised(...).parameter`` leaves is
    checked on its actual coefficient values.
    """
    model = paramax.unwrap(model)
    consts = getattr(model, "consts", None)
    grid = getattr(model, "grid", None)
    # the mean edge at the coast, for a model on a mesh
    dx = (
        grid.spacing("x") if grid is not None else getattr(model, "coast_spacing", None)
    )
    params = getattr(model, "params", None)
    if consts is None or dx is None or params is None:
        raise AssertionFailedError(
            f"{check}: model {type(model).__name__!r} lacks params/consts/grid; "
            f"this check applies to beta-plane QG models."
        )
    beta = getattr(consts, "coriolis_gradient", None)
    if beta is None:
        raise AssertionFailedError(
            f"{check}: model {type(model).__name__!r} does not expose "
            "consts.coriolis_gradient; the boundary-layer width is undefined "
            "without it."
        )
    maps = getattr(model, "maps", None)
    if maps is not None:
        # the steepest slope of f(y), where the layer is thinnest
        slopes = jnp.diff(maps.planetary_vorticity[:, 0]) / grid.spacing("y")
        beta = jnp.max(jnp.abs(slopes))
    # ``abs`` is right for beta, unlike for the dissipative
    # coefficients: its sign is a hemisphere convention, and the layer
    # width depends only on its magnitude. Finiteness still has to be
    # tested separately — ``abs(nan)`` is NaN, the zero test below does
    # not catch it, and both width ratios then compare false against
    # their thresholds, so every guard would silently pass.
    if not math.isfinite(float(beta)):
        raise AssertionFailedError(
            f"{check}: consts.coriolis_gradient is {float(beta)}; the boundary-layer "
            f"width is undefined for a non-finite planetary gradient."
        )
    beta = abs(float(beta))
    if beta == 0.0:
        raise AssertionFailedError(
            f"{check}: consts.coriolis_gradient is zero. There is no western boundary "
            f"layer on an f-plane, so this check does not apply."
        )
    # The zonal spacing, not the finer of the two. Both layers are
    # normal to the western and eastern walls, so it is ``dx`` that has
    # to span them; on a grid with ``dy < dx`` — ``ny`` much larger
    # than ``nx`` — taking the minimum inflates both ratios and can
    # pass a western boundary current that is unresolved.
    return params, beta, float(dx)


def check_munk_width(
    spec: object | None,
    model: Any,
    *,
    n_cells_min: float = 2.0,
    n_cells_warn: float = 4.0,
) -> None:
    """Pre-flight: the Munk (viscous) western boundary layer is resolved.

    The Munk layer has the width δ_M = (ν/β)^(1/3). It is the thinnest
    feature a viscous wind-driven gyre contains, so if the grid cannot span
    it the western boundary current is wrong no matter what the interior
    looks like. FAIL when δ_M/Δx < ``n_cells_min``; WARN below
    ``n_cells_warn``.

    Works on dimensional and nondimensional models alike, since it
    compares two lengths taken from the same model.

    Args:
        spec: The run's spec (unused; present for registry
            signature symmetry, and ``None`` when called from a
            ``from_nondimensional`` factory).
        model: The constructed model instance.
        n_cells_min: δ_M/Δx below which to FAIL.
        n_cells_warn: δ_M/Δx below which to WARN.

    Raises:
        AssertionFailedError: If the model lacks beta / viscosity, if
            viscosity is zero, or if the layer is unresolved.

    Examples:
        A Munk layer of a fifth of the basin spans 6.4 cells of 32, so it
        passes; asking for ten cells fails:

            >>> from sesmax_ocean.qg import BaroclinicQG
            >>> from sesmax_ocean.resolution import check_munk_width
            >>> model, _ = BaroclinicQG.from_nondimensional(
            ...     nx=32,
            ...     ny=32,
            ...     rossby=0.1,
            ...     beta_hat=1.0,
            ...     burger=(1.0, 0.1),
            ...     thickness_ratio=(0.5, 0.5),
            ...     delta_M=0.2,
            ...     delta_S=0.1,
            ...     check_resolution=False,
            ... )
            >>> check_munk_width(None, model)
            >>> check_munk_width(  # doctest: +IGNORE_EXCEPTION_DETAIL
            ...     None, model, n_cells_min=10.0
            ... )
            Traceback (most recent call last):
            ...
            AssertionFailedError: munk_width check FAILED: delta_M/dx = 6.40 < 10.0
    """
    del spec
    _require_finite_thresholds(
        "munk_width", n_cells_min=n_cells_min, n_cells_warn=n_cells_warn
    )
    params, beta, dx = _boundary_layer_inputs(model, "munk_width")
    nu = getattr(params, "lateral_viscosity", None)
    if nu is None:
        raise AssertionFailedError(
            "munk_width: model does not expose params.lateral_viscosity; "
            "cannot compute the Munk width."
        )
    nu = _require_finite_positive("munk_width", "lateral_viscosity", jnp.asarray(nu))
    if nu == 0.0:
        raise AssertionFailedError(
            "munk_width: lateral_viscosity is zero, so there is no Munk "
            "layer. Drop this check for an inviscid or Stommel-only run."
        )
    delta_m = (nu / beta) ** (1.0 / 3.0)
    ratio = delta_m / dx
    if ratio < n_cells_min:
        raise AssertionFailedError(
            f"munk_width check FAILED: delta_M/dx = {ratio:.2f} < "
            f"{n_cells_min}\n"
            f"  delta_M = {delta_m:.4g} (= (nu/beta)^(1/3), nu={nu:.4g}, "
            f"beta={beta:.4g})\n"
            f"  dx      = {dx:.4g}\n"
            f"  → the western boundary current is unresolved; refine the "
            f"grid or raise the viscosity "
            f"(nu >= {beta * (n_cells_min * dx) ** 3:.4g})."
        )
    if ratio < n_cells_warn:
        _warn(
            "Munk layer marginally resolved: delta_M/dx = {:.2f} "
            "(delta_M={:.4g}, dx={:.4g})",
            ratio,
            delta_m,
            dx,
        )


def check_stommel_width(
    spec: object | None,
    model: Any,
    *,
    n_cells_min: float = 1.0,
    n_cells_warn: float = 2.0,
) -> None:
    """Pre-flight: the Stommel (frictional) western boundary layer is resolved.

    The Stommel layer has the width δ_S = κ/β. The threshold is one cell
    rather than two: a drag-dominated boundary layer is a smoother
    structure than a viscous one, so a coarser representation is still
    meaningful.

    Args:
        spec: The run's spec (unused; see :func:`check_munk_width`).
        model: The constructed model instance.
        n_cells_min: δ_S/Δx below which to FAIL.
        n_cells_warn: δ_S/Δx below which to WARN.

    Raises:
        AssertionFailedError: If the model lacks beta / drag, if drag is
            zero, or if the layer is unresolved.

    Examples:
        A Stommel layer of a tenth of the basin spans 3.2 cells of 32:

            >>> from sesmax_ocean.qg import BaroclinicQG
            >>> from sesmax_ocean.resolution import check_stommel_width
            >>> model, _ = BaroclinicQG.from_nondimensional(
            ...     nx=32,
            ...     ny=32,
            ...     rossby=0.1,
            ...     beta_hat=1.0,
            ...     burger=(1.0, 0.1),
            ...     thickness_ratio=(0.5, 0.5),
            ...     delta_M=0.2,
            ...     delta_S=0.1,
            ...     check_resolution=False,
            ... )
            >>> check_stommel_width(None, model)
            >>> check_stommel_width(  # doctest: +IGNORE_EXCEPTION_DETAIL
            ...     None, model, n_cells_min=5.0
            ... )
            Traceback (most recent call last):
            ...
            AssertionFailedError: stommel_width check FAILED: delta_S/dx = 3.20 < 5.0
    """
    del spec
    _require_finite_thresholds(
        "stommel_width", n_cells_min=n_cells_min, n_cells_warn=n_cells_warn
    )
    params, beta, dx = _boundary_layer_inputs(model, "stommel_width")
    kappa = getattr(params, "bottom_drag", None)
    if kappa is None:
        raise AssertionFailedError(
            "stommel_width: model does not expose params.bottom_drag; "
            "cannot compute the Stommel width."
        )
    kappa = _require_finite_positive("stommel_width", "bottom_drag", jnp.asarray(kappa))
    if kappa == 0.0:
        raise AssertionFailedError(
            "stommel_width: bottom_drag is zero, so there is no Stommel "
            "layer. Drop this check for a Munk-only run."
        )
    delta_s = kappa / beta
    ratio = delta_s / dx
    if ratio < n_cells_min:
        raise AssertionFailedError(
            f"stommel_width check FAILED: delta_S/dx = {ratio:.2f} < "
            f"{n_cells_min}\n"
            f"  delta_S = {delta_s:.4g} (= kappa/beta, kappa={kappa:.4g}, "
            f"beta={beta:.4g})\n"
            f"  dx      = {dx:.4g}\n"
            f"  → the frictional boundary layer is unresolved; refine the "
            f"grid or raise the drag "
            f"(kappa >= {beta * n_cells_min * dx:.4g})."
        )
    if ratio < n_cells_warn:
        _warn(
            "Stommel layer marginally resolved: delta_S/dx = {:.2f} "
            "(delta_S={:.4g}, dx={:.4g})",
            ratio,
            delta_s,
            dx,
        )


def check_deformation_radius(
    spec: object | None,
    model: Any,
    *,
    n_cells_min: float = 2.0,
    n_cells_warn: float = 4.0,
) -> None:
    """Pre-flight: the first baroclinic deformation radius is resolved.

    Resolving the first internal deformation radius L_d = √(g′H)/f₀ with at
    least ``n_cells_min`` grid cells is necessary for baroclinic instability
    and mesoscale eddies (Hallberg 2013). FAIL when L_d/Δx < ``n_cells_min``;
    WARN when ``n_cells_min`` ≤ L_d/Δx < ``n_cells_warn``.

    Δx here is the coarser of the two spacings, since a deformation radius is
    isotropic and must be spanned in both directions.

    Requires a stratified model exposing ``model.strat.g_prime`` /
    ``model.strat.H`` and ``model.consts.coriolis_parameter`` (multilayer SWM,
    baroclinic / reparameterized QG). Raises for models without that structure so
    a typo'd config doesn't silently skip the check.

    Args:
        spec: The run's spec (unused; present for signature symmetry).
        model: The constructed model instance.
        n_cells_min: L_d/Δx below which to FAIL. Defaults to 2.0.
        n_cells_warn: L_d/Δx below which to WARN. Defaults to 4.0.

    Raises:
        AssertionFailedError: If the model lacks stratification/Coriolis, or
            if L_d/Δx < ``n_cells_min``.

    Examples:
        The first internal radius, 0.22 of the basin, spans 7 cells of 32:

            >>> from sesmax_ocean.qg import BaroclinicQG
            >>> from sesmax_ocean.resolution import check_deformation_radius
            >>> model, _ = BaroclinicQG.from_nondimensional(
            ...     nx=32,
            ...     ny=32,
            ...     rossby=0.1,
            ...     beta_hat=1.0,
            ...     burger=(1.0, 0.1),
            ...     thickness_ratio=(0.5, 0.5),
            ...     delta_M=0.2,
            ...     delta_S=0.1,
            ...     check_resolution=False,
            ... )
            >>> check_deformation_radius(None, model)
            >>> check_deformation_radius(  # doctest: +IGNORE_EXCEPTION_DETAIL
            ...     None, model, n_cells_min=10.0
            ... )
            Traceback (most recent call last):
            ...
            AssertionFailedError: deformation_radius check FAILED: L_d/dx = 7.07 < 10.0
    """
    strat = getattr(model, "strat", None)
    consts = getattr(model, "consts", None)
    grid = getattr(model, "grid", None)
    # the longest edge, for a model on a mesh
    dx = (
        max(grid.spacing("x"), grid.spacing("y"))
        if grid is not None
        else getattr(model, "largest_spacing", None)
    )
    if strat is None or dx is None or consts is None:
        raise AssertionFailedError(
            f"deformation_radius: model {type(model).__name__!r} lacks "
            f"strat/consts/grid; this check applies to stratified models "
            f"(multilayer SWM, baroclinic/reparameterized QG)."
        )
    g_prime = getattr(strat, "g_prime", None)
    H = getattr(strat, "H", None)
    f0 = getattr(consts, "coriolis_parameter", None)
    if g_prime is None or H is None or f0 is None:
        raise AssertionFailedError(
            f"deformation_radius: model {type(model).__name__!r} does not "
            "expose strat.g_prime / strat.H / consts.coriolis_parameter; "
            "cannot compute L_d."
        )
    f0_abs = abs(float(f0))
    if f0_abs == 0.0:
        raise AssertionFailedError(
            "deformation_radius: consts.coriolis_parameter is zero; L_d is "
            "undefined on an f-plane with no rotation."
        )
    maps = getattr(model, "maps", None)
    # Prefer the model's vertical-mode deformation radii when available: the
    # first internal radius comes from the vertical-mode eigenproblem, not
    # just one interface's sqrt(g'_k H_k)/f0 (which can substantially
    # overestimate the baroclinic radius for a thin upper layer). Fall back to
    # the per-interface estimate only when the modal transform is absent.
    modal = getattr(model, "modal", None)
    modal_radii = getattr(modal, "rossby_radii", None) if modal is not None else None
    if maps is not None:
        # the smallest radius of any mode and place
        Ld = float(jnp.max(maps.screening)) ** -0.5
        source = "the maps of f and c"
    elif modal_radii is not None:
        radii = np.asarray(jnp.asarray(modal_radii))
        # Take the smallest mode. With a free surface the barotropic radius
        # is finite too (sqrt(gH)/f0, basin-scale), and only a rigid lid
        # makes it infinite, so filter non-finite entries and then min().
        finite = radii[np.isfinite(radii)]
        if finite.size == 0:
            raise AssertionFailedError(
                "deformation_radius: model exposes no finite internal "
                "deformation radius (modal.rossby_radii are all non-finite)."
            )
        Ld = float(np.min(finite))
        source = "modal.rossby_radii"
    else:
        # Per-interface estimate sqrt(g'_k H_k)/f0; smallest internal mode.
        g_prime_arr = np.asarray(jnp.asarray(g_prime))
        H_arr = np.asarray(jnp.asarray(H))
        radii = np.sqrt(g_prime_arr * H_arr) / f0_abs
        internal = radii[1:] if radii.shape[0] > 1 else radii
        Ld = float(np.min(internal))
        source = "sqrt(g'H)/f0 estimate"
    # The *coarser* spacing: a deformation radius is an isotropic
    # length, so it has to be resolved in both directions, and taking
    # the finer one would pass an anisotropic grid that resolves it
    # along only one axis. (The Munk and Stommel guards take dx
    # instead — those layers are normal to the western wall.)
    dx_min = float(dx)
    ratio = Ld / dx_min
    if ratio < n_cells_min:
        raise AssertionFailedError(
            f"deformation_radius check FAILED: L_d/dx = {ratio:.2f} < "
            f"{n_cells_min}\n"
            f"  L_d   = {Ld:.4g} (smallest internal deformation radius, "
            f"from {source})\n"
            f"  dx    = {dx_min:.4g}\n"
            f"  → eddies will be suppressed; refine the grid or pick an "
            f"eddy-permitting configuration."
        )
    if ratio < n_cells_warn:
        _warn(
            "deformation radius marginally resolved: L_d/dx = {:.2f} "
            "(L_d={:.4g}, dx={:.4g})",
            ratio,
            Ld,
            dx_min,
        )


def check_equatorial_deformation_radius(
    spec: object | None,
    model: Any,
    *,
    n_cells_min: float = 2.0,
    n_cells_warn: float = 4.0,
) -> None:
    """Pre-flight: the equatorial deformation radius is resolved.

    On a sphere the Coriolis parameter vanishes at the equator, so the
    mid-latitude radius √(gH)/f₀ diverges there and says nothing useful. The
    finite scale that replaces it is the *equatorial* deformation radius

    L_eq = √(c/β_eq), with c = √(gH) and β_eq = 2Ω/a,

    which is the trapping width of the equatorial waveguide — Kelvin,
    Yanai and equatorial Rossby waves all live inside it. A grid that
    cannot span it does not have an equatorial waveguide at all.

    In terms of the Burger number Bu = gH/(2Ωa)² this is just
    L_eq/a = Bu^(1/4), so the check is scale-free and reads the same on a
    nondimensional sphere as on Earth.

    The comparison uses the *widest* interior cell rather than the
    narrowest. Zonal cells are widest at the equator, which is exactly
    where the waveguide sits, so the coarsest cell is the one that has
    to resolve it.

    Requires a spherical shallow-water-shaped model exposing
    ``consts.gravity``, ``consts.mean_depth``, ``consts.rotation_rate``,
    ``consts.planet_radius`` and a spherical ``grid``. Raises for models
    without that structure so a typo'd config doesn't silently skip the
    check. Barotropic spherical QG is rigid-lid and has no gravity
    wave, so it is rejected rather than checked.

    Args:
        spec: The run's spec (unused; present for registry
            signature symmetry, and ``None`` when called from a
            ``from_nondimensional`` factory).
        model: The constructed model instance.
        n_cells_min: L_eq/Δx below which to FAIL.
        n_cells_warn: L_eq/Δx below which to WARN.

    Raises:
        AssertionFailedError: If the model is not a spherical
            shallow-water model, if a required constant is
            non-positive, or if the waveguide is unresolved.

    Examples:
        An ocean 4 km deep on a grid of 128 by 64 resolves the waveguide; a
        1 km one on 32 by 16 does not:

        >>> from sesmax_ocean.resolution import check_equatorial_deformation_radius
        >>> from sesmax_ocean.spherical import SphericalSWM
        >>> fine = SphericalSWM.create(nx=128, ny=64, mean_depth=4000.0)
        >>> check_equatorial_deformation_radius(None, fine)
        >>> coarse = SphericalSWM.create(nx=32, ny=16)
        >>> check = check_equatorial_deformation_radius
        >>> check(None, coarse)  # doctest: +IGNORE_EXCEPTION_DETAIL
        Traceback (most recent call last):
        ...
        AssertionFailedError: equatorial_deformation_radius check FAILED
    """
    del spec
    consts = getattr(model, "consts", None)
    grid = getattr(model, "grid", None)
    if consts is None or grid is None:
        raise AssertionFailedError(
            f"equatorial_deformation_radius: model {type(model).__name__!r} "
            f"lacks consts/grid; this check applies to spherical "
            f"shallow-water models."
        )
    missing = [
        name
        for name in ("gravity", "mean_depth", "rotation_rate", "planet_radius")
        if getattr(consts, name, None) is None
    ]
    if missing or not isinstance(grid, SphericalCGrid2D):
        raise AssertionFailedError(
            f"equatorial_deformation_radius: model {type(model).__name__!r} "
            "does not expose consts.gravity / mean_depth / rotation_rate / "
            "planet_radius on a spherical grid "
            f"(missing {missing or ['a spherical grid']}); "
            f"cannot compute L_eq. Barotropic QG is rigid-lid and has no "
            f"gravity-wave deformation radius — drop this check for it."
        )
    g = float(consts.gravity)
    depth = float(consts.mean_depth)
    omega = abs(float(consts.rotation_rate))
    radius = float(consts.planet_radius)
    for name, value in (
        ("gravity", g),
        ("mean_depth", depth),
        ("rotation_rate", omega),
    ):
        if value <= 0.0:
            raise AssertionFailedError(
                f"equatorial_deformation_radius: consts.{name} is "
                f"{value:.4g}; L_eq is undefined without a gravity wave and "
                f"a rotating planet."
            )
    wave_speed = np.sqrt(g * depth)
    beta_eq = 2.0 * omega / radius
    Leq = float(np.sqrt(wave_speed / beta_eq))

    dx_max = _max_spherical_cell_width(grid)
    ratio = Leq / dx_max
    if ratio < n_cells_min:
        raise AssertionFailedError(
            f"equatorial_deformation_radius check FAILED: L_eq/dx = "
            f"{ratio:.2f} < {n_cells_min}\n"
            f"  L_eq = {Leq:.4g} (= sqrt(c/beta_eq), c={wave_speed:.4g}, "
            f"beta_eq={beta_eq:.4g})\n"
            f"  dx   = {dx_max:.4g} (widest interior cell)\n"
            f"  → the equatorial waveguide is unresolved; refine the grid "
            f"or raise the equivalent depth."
        )
    if ratio < n_cells_warn:
        _warn(
            "equatorial deformation radius marginally resolved: "
            "L_eq/dx = {:.2f} (L_eq={:.4g}, dx={:.4g})",
            ratio,
            Leq,
            dx_max,
        )


def _max_spherical_cell_width(grid: SphericalCGrid2D) -> float:
    """Widest interior cell of a spherical grid, in metres."""
    interior = (slice(1, -1), slice(1, -1))
    dx = float(np.max(np.asarray(grid.spacing("x"))[interior]))
    return max(dx, float(grid.spacing("y")))
