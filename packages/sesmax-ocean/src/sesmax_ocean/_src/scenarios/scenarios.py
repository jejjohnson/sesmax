"""The scenarios: what we simulate.

Moved from somax 9cb19b3: ``somax/_src/cli/scenarios/``.
"""

from __future__ import annotations

import contextlib
from collections.abc import Mapping
from functools import partial
from typing import Any, get_args

import numpy as np
from jaxtyping import Float

from sesmax_ocean._src.errors import ConfigurationError, UnknownNameError
from sesmax_ocean._src.meshes import ellipse
from sesmax_ocean._src.scenarios.basins import real_basin
from sesmax_ocean._src.scenarios.blocks import known, read
from sesmax_ocean._src.scenarios.types import (
    Constants,
    Geometry,
    GeometryKind,
    InitialCondition,
    InitialConditionKind,
    Scenario,
    ScenarioEntry,
)


def _box(where: str, block: Mapping[str, Any]) -> Geometry:
    """A box, or a basin inside a coastline, from a ``scenario.grid`` block.

    Raises:
        ConfigurationError: If a key or the coastline is unknown, one of ``nx`` and
            ``ny`` is given without the other, or a coastline of corners comes with
            lengths.
    """
    grid = read(
        f"{where}.grid",
        block,
        {"nx": int, "ny": int, "Lx": float, "Ly": float, "coastline": _coastline},
    )
    missing = sorted({"nx", "ny"} - set(grid))
    if len(missing) == 1:
        raise ConfigurationError(
            f"{where}: missing the cells {missing}, which discretization gives"
        )
    line = grid.pop("coastline", "box")
    if not isinstance(line, str):
        if given := sorted({"Lx", "Ly"} & set(grid)):
            raise ConfigurationError(
                f"{where}.grid: the corners of the coastline give the size of the "
                f"basin, so leave out {given}"
            )
        Lx, Ly = np.ptp(line[:, 0]).item(), np.ptp(line[:, 1]).item()
        return Geometry("rectangular", **grid, Lx=Lx, Ly=Ly, coastline=line)
    grid = {"Lx": 1.0e6, "Ly": 1.0e6} | grid
    corners = ellipse(grid["Lx"], grid["Ly"]) if line == "ellipse" else None
    return Geometry("rectangular", **grid, coastline=corners)


def _coastline(value: Any) -> str | Float[np.ndarray, "corner 2"]:
    """``"box"``, ``"ellipse"``, or corners as an array.

    Raises:
        ConfigurationError: If it is something else.
    """
    if isinstance(value, str) and value in ("box", "ellipse"):
        return value
    corners = np.empty((0, 2))
    if not isinstance(value, str):
        # corners of unequal length make no array
        with contextlib.suppress(TypeError, ValueError):
            corners = np.asarray(value, dtype=float)
    if corners.ndim != 2 or corners.shape[0] < 3 or corners.shape[1] != 2:
        raise ConfigurationError(
            "scenario.grid.coastline is 'box', 'ellipse' or a list of three corners "
            f"[x, y] or more, got {value!r}"
        )
    return corners


def double_gyre(params: Mapping[str, Any]) -> Scenario:
    """A rectangular basin, driven by the curl of an idealised wind.

    Args:
        params: The ``scenario`` block of a run spec: ``grid`` with ``Lx`` and
            ``Ly`` (10⁶ m each unless given), and ``nx`` and ``ny`` for a run on a
            grid or, for a run on a mesh, a ``coastline`` (``"box"`` unless given,
            ``"ellipse"``, or a list of corners ``[x, y]`` in metres, which takes
            the place of ``Lx`` and ``Ly``); ``consts``
            with any of ``coriolis_parameter``, ``coriolis_gradient``,
            ``reference_density`` and ``gravity``; ``forcing`` with any
            of ``wind_amplitude`` and ``wind_profile``; and ``initial_condition``
            with a ``type`` (``"at_rest"``, ``"jet"``, ``"gaussian_eddy"`` or
            ``"random_vorticity"``) and its ``params``.

    Returns:
        The scenario.

    Raises:
        ConfigurationError: If a key, the coastline or the initial condition is
            unknown, or one of ``nx`` and ``ny`` is missing.

    Examples:
        >>> from sesmax_ocean._src.scenarios.scenarios import double_gyre
        >>> scenario = double_gyre({"grid": {"nx": 32, "ny": 16, "Lx": 2e6}})
        >>> (
        ...     scenario.geometry.Lx,
        ...     scenario.geometry.Ly,
        ...     scenario.initial_condition.kind,
        ... )
        (2000000.0, 1000000.0, 'at_rest')
        >>> double_gyre({"grid": {"nx": 32}})  # doctest: +IGNORE_EXCEPTION_DETAIL
        Traceback (most recent call last):
        ...
        ConfigurationError: double_gyre: scenario: missing the cells ['ny']
    """
    where = "double_gyre: scenario"
    geometry = _box(where, params.get("grid", {}))
    consts = read(
        f"{where}.consts",
        params.get("consts", {}),
        dict.fromkeys(
            (
                "coriolis_parameter",
                "coriolis_gradient",
                "reference_density",
                "gravity",
            ),
            float,
        ),
    )
    forcing = read(
        f"{where}.forcing",
        params.get("forcing", {}),
        {"wind_amplitude": float, "wind_profile": str},
    )
    initial = params.get("initial_condition", {})
    known(f"{where}.initial_condition", initial, ("type", "params"))
    kind = initial.get("type", "at_rest")
    if kind not in get_args(InitialConditionKind):
        raise ConfigurationError(
            f"{where}: unknown initial_condition.type {kind!r}; supported: "
            f"{sorted(get_args(InitialConditionKind))}"
        )
    return Scenario(
        name="double_gyre",
        geometry=geometry,
        constants=Constants(**consts),
        initial_condition=InitialCondition(kind, dict(initial.get("params", {}))),
        forcing_params=forcing,
    )


def decaying_turbulence(params: Mapping[str, Any]) -> Scenario:
    """A rectangular box of free-slip walls, with no planetary gradient and no wind.

    On ``BarotropicQG`` with ``coriolis_gradient = 0`` and no drag this is the
    two-dimensional incompressible Navier-Stokes equation for the vorticity,
    ``∂q/∂t + J(ψ, q) = nu ∇²q`` with ``∇²ψ = q``: a field of random vorticity
    cascades and, with ``nu > 0``, decays. ``BarotropicQG.from_nondimensional``
    needs ``beta_hat > 0``, so the scenario has no ``nondim`` form, and the
    Munk and Stommel checks do not apply to it.

    Args:
        params: The ``scenario`` block of a run spec: ``grid`` with ``nx`` and
            ``ny``, and ``Lx`` and ``Ly`` (10⁶ m each unless given); ``consts``
            with any of ``coriolis_parameter``, ``reference_density`` and
            ``gravity``, and ``coriolis_gradient`` only as zero; and
            ``initial_condition`` with a ``type`` (``"random_vorticity"`` unless
            given) and its ``params`` (``amplitude``, ``k_peak``, ``k_width``,
            ``seed``).

    Returns:
        The scenario, with β = 0 and no forcing.

    Raises:
        ValueError: If a key or the initial condition is unknown, ``nx`` or
            ``ny`` is missing, ``coriolis_gradient`` is not zero, or the block has a
            ``forcing`` or a ``nondim`` that is not empty.

    Examples:
        >>> from sesmax_ocean.scenarios import build_scenario
        >>> scenario = build_scenario(
        ...     {"name": "decaying_turbulence", "grid": {"nx": 32, "ny": 32}}
        ... )
        >>> scenario.constants.coriolis_gradient, scenario.initial_condition.kind
        (0.0, 'random_vorticity')
    """
    where = "decaying_turbulence: scenario"
    if params.get("forcing"):
        raise ConfigurationError(f"{where}: decaying turbulence has no forcing block")
    if params.get("nondim"):
        raise ConfigurationError(
            f"{where}: there is no dimensionless form, since "
            "BarotropicQG.from_nondimensional needs beta_hat > 0; use consts"
        )
    grid = read(
        f"{where}.grid",
        params.get("grid", {}),
        {"nx": int, "ny": int, "Lx": float, "Ly": float},
    )
    if missing := sorted({"nx", "ny"} - set(grid)):
        raise ConfigurationError(
            f"{where}: missing the cells {missing}, which discretization gives"
        )
    consts = read(
        f"{where}.consts",
        params.get("consts", {}),
        dict.fromkeys(
            (
                "coriolis_parameter",
                "coriolis_gradient",
                "reference_density",
                "gravity",
            ),
            float,
        ),
    )
    gradient = consts.setdefault("coriolis_gradient", 0.0)
    if gradient != 0.0:
        raise ConfigurationError(
            f"{where}.consts.coriolis_gradient={gradient!r}; this scenario has no "
            "planetary gradient, so β is zero (use double_gyre for a β-plane)"
        )
    initial = params.get("initial_condition", {})
    known(f"{where}.initial_condition", initial, ("type", "params"))
    kind = initial.get("type", "random_vorticity")
    if kind not in get_args(InitialConditionKind):
        raise ConfigurationError(
            f"{where}: unknown initial_condition.type {kind!r}; supported: "
            f"{sorted(get_args(InitialConditionKind))}"
        )
    return Scenario(
        name="decaying_turbulence",
        geometry=Geometry(kind="rectangular", **{"Lx": 1.0e6, "Ly": 1.0e6} | grid),
        constants=Constants(**consts),
        initial_condition=InitialCondition(kind, dict(initial.get("params", {}))),
    )


def _basin(name: str, kind: GeometryKind) -> ScenarioEntry:
    return ScenarioEntry(name, kind, partial(real_basin, name))


#: The scenarios, by name.
SCENARIOS: dict[str, ScenarioEntry] = {
    entry.name: entry
    for entry in (
        ScenarioEntry("decaying_turbulence", "rectangular", decaying_turbulence),
        ScenarioEntry("double_gyre", "rectangular", double_gyre),
        ScenarioEntry(
            "global_ocean",
            "spherical_cap",
            needs="a model that reaches the poles, and data (sesmax#222)",
        ),
        _basin("gulf_stream", "real_basin"),
        _basin("med_sea", "real_basin"),
        _basin("north_atlantic", "real_basin"),
        _basin("southern_ocean", "spherical_cap"),
    )
}


def get_scenario(name: str) -> ScenarioEntry:
    """The scenario of a name.

    Raises:
        UnknownNameError: If there is none.

    Examples:
        >>> from sesmax_ocean.scenarios import get_scenario
        >>> get_scenario("global_ocean").build is None
        True
        >>> get_scenario("nope")  # doctest: +IGNORE_EXCEPTION_DETAIL
        Traceback (most recent call last):
        ...
        UnknownNameError: unknown scenario 'nope'
    """
    if name not in SCENARIOS:
        raise UnknownNameError(
            f"unknown scenario {name!r}; available: {sorted(SCENARIOS)}"
        )
    return SCENARIOS[name]


def build_scenario(params: Mapping[str, Any]) -> Scenario:
    """Build the scenario a ``scenario`` block names.

    Raises:
        UnknownNameError: If there is no such scenario.
        NotImplementedError: If it waits for data.
        FileNotFoundError: If it is a real basin and its bundle is not there.
        ConfigurationError: If the block has a key or a value it does not take.

    Examples:
        >>> from sesmax_ocean.scenarios import build_scenario
        >>> build_scenario({"name": "double_gyre", "grid": {"nx": 8, "ny": 8}}).name
        'double_gyre'
        >>> build_scenario(
        ...     {"name": "global_ocean"}
        ... )  # doctest: +IGNORE_EXCEPTION_DETAIL
        Traceback (most recent call last):
        ...
        NotImplementedError: the scenario 'global_ocean' needs data
    """
    entry = get_scenario(params["name"])
    if entry.build is None:
        raise NotImplementedError(f"the scenario {entry.name!r} needs {entry.needs}")
    return entry.build(params)
