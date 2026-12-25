"""Which scenario, model and discretization go together, and the run they make.

Moved from somax 9cb19b3: ``somax/_src/cli/_compatibility.py`` and
``_factories.py``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from sesmax_core.component import BuiltRun, on_grid
from sesmax_ocean._src.errors import ConfigurationError, UnknownNameError
from sesmax_ocean._src.scenarios.cartesian import CARTESIAN
from sesmax_ocean._src.scenarios.layouts import ocean_layout
from sesmax_ocean._src.scenarios.scenarios import (
    build_scenario,
    get_scenario,
)
from sesmax_ocean._src.scenarios.sphere import SPHERICAL
from sesmax_ocean._src.scenarios.types import ModelEntry, Scenario, ScenarioEntry


#: The models, by name.
MODELS: dict[str, ModelEntry] = {
    entry.name: entry
    for entry in sorted((*CARTESIAN, *SPHERICAL), key=lambda m: m.name)
}

#: Pairs the rules let through and the models refuse. A model on the sphere closes
#: its band with walls, so it cannot reach a pole, as the whole ocean does.
INCOMPATIBLE: frozenset[tuple[str, str]] = frozenset(
    {("global_ocean", "spherical_swm"), ("global_ocean", "spherical_qg")}
)


#: Scenarios that run on some models only, and those models. Decaying turbulence is
#: the barotropic vorticity equation with beta = 0; the other models on a plane have
#: no random-vorticity start.
ONLY: dict[str, frozenset[str]] = {
    "decaying_turbulence": frozenset({"barotropic_qg"}),
}


class IncompatiblePairError(ConfigurationError):
    """A scenario, a model and a discretization that do not go together.

    It is a ``ConfigurationError``, and so a ``ValueError`` as well.

    Examples:
        >>> from sesmax_ocean.scenarios import (
        ...     IncompatiblePairError,
        ...     check_compatible,
        ... )
        >>> try:
        ...     check_compatible("southern_ocean", "barotropic_qg")
        ... except IncompatiblePairError as error:
        ...     isinstance(error, ValueError)
        True
    """


def get_model(name: str) -> ModelEntry:
    """The model of a name.

    Raises:
        UnknownNameError: If there is none.

    Examples:
        >>> from sesmax_ocean.scenarios import get_model
        >>> get_model("spherical_swm").coordinates
        'spherical'
        >>> get_model("nope")  # doctest: +IGNORE_EXCEPTION_DETAIL
        Traceback (most recent call last):
        ...
        UnknownNameError: unknown model 'nope'
    """
    if name not in MODELS:
        raise UnknownNameError(f"unknown model {name!r}; available: {sorted(MODELS)}")
    return MODELS[name]


def why_not(
    scenario: ScenarioEntry, model: ModelEntry, discretization: str = "grid"
) -> str | None:
    """Why the three parts of a run do not go together, or ``None`` if they do.

    A box and a basin with coasts need Cartesian coordinates, a band of the sphere
    spherical ones, and whatever has coasts a model that takes a mask. The model has
    to run on the kind of discretization.

    Examples:
        >>> from sesmax_ocean._src.scenarios.pairs import why_not
        >>> from sesmax_ocean.scenarios import get_model, get_scenario
        >>> box = get_scenario("double_gyre")
        >>> why_not(box, get_model("barotropic_qg")) is None
        True
        >>> reason = why_not(box, get_model("spherical_swm"))
        >>> "needs cartesian coordinates" in reason
        True
    """
    if discretization not in model.discretizations:
        return f"the model runs on {sorted(model.discretizations)} only"
    if discretization == "mesh" and scenario.name == "decaying_turbulence":
        return "its random start is a sine series on the cells of a box"
    if (scenario.name, model.name) in INCOMPATIBLE:
        return "the domain reaches a pole, where the model has a wall"
    if scenario.name in ONLY and model.name not in ONLY[scenario.name]:
        return f"the scenario runs on {sorted(ONLY[scenario.name])} only"
    needed = "spherical" if scenario.geometry_kind == "spherical_cap" else "cartesian"
    if model.coordinates != needed:
        return (
            f"the geometry {scenario.geometry_kind!r} needs {needed} coordinates, and "
            f"the model has {model.coordinates} ones"
        )
    if scenario.geometry_kind != "rectangular" and not model.masks:
        return "the scenario has land, and the model takes no mask"
    return None


def check_compatible(scenario: str, model: str, discretization: str = "grid") -> None:
    """A scenario, a model and a discretization go together.

    Args:
        scenario: The name of the scenario.
        model: The name of the model.
        discretization: The kind of the discretization.

    Raises:
        UnknownNameError: If there is no such scenario, model or discretization.
        IncompatiblePairError: If they do not go together.

    Examples:
        >>> from sesmax_ocean.scenarios import check_compatible
        >>> check_compatible("double_gyre", "barotropic_qg")
        >>> check_compatible(  # doctest: +IGNORE_EXCEPTION_DETAIL
        ...     "global_ocean", "spherical_swm"
        ... )
        Traceback (most recent call last):
        ...
        IncompatiblePairError: the domain reaches a pole, where the model has a wall
    """
    entries = get_scenario(scenario), get_model(model)
    kinds = {kind for entry in MODELS.values() for kind in entry.discretizations}
    if discretization not in kinds:
        raise UnknownNameError(
            f"unknown discretization {discretization!r}; available: {sorted(kinds)}"
        )
    reason = why_not(*entries, discretization)
    if reason is not None:
        raise IncompatiblePairError(
            f"the scenario {scenario!r} does not go with the model {model!r} on a "
            f"{discretization}: {reason}"
        )


def compatible_models(scenario: str) -> tuple[str, ...]:
    """The models a scenario goes with, by name.

    Raises:
        UnknownNameError: If there is no such scenario.

    Examples:
        >>> from sesmax_ocean.scenarios import compatible_models
        >>> compatible_models("southern_ocean")
        ('spherical_qg', 'spherical_swm')
    """
    entry = get_scenario(scenario)
    return tuple(
        name for name, model in MODELS.items() if why_not(entry, model) is None
    )


def build_ocean_run(spec: Mapping[str, Any]) -> BuiltRun:
    """Build the model and the initial state of a run.

    Args:
        spec: The ``scenario``, ``model`` and ``discretization`` blocks of a run
            spec. A ``scenario`` block with a ``nondim`` block makes a dimensionless
            run. The ``discretization`` has a ``kind``, which is ``"grid"`` unless
            given, ``nx`` and ``ny``, and for a model that takes one a ``scheme``. A
            spec may leave it out and give ``nx`` and ``ny`` in ``scenario.grid``
            and the scheme in ``model.params.method``. The cells of a real basin are
            those of its bundle. A ``kind`` of ``"mesh"`` has ``coast``, the length
            of a triangle's edge near the coast (m), and may have ``offshore``, a
            longer one, with ``band``, how far from the coast the finer one reaches.

    Returns:
        The model and its initial state, with its boundary conditions.

    Raises:
        UnknownNameError: If there is no such scenario, model or discretization.
        IncompatiblePairError: If they do not go together.
        NotImplementedError: If the scenario waits for data, or the model has no such
            initial condition.
        ConfigurationError: If a block has a key or a value that is not known, two
            blocks give the same setting, or the model is not built from
            dimensionless numbers.

    Examples:
        >>> from sesmax_ocean.scenarios import build_ocean_run
        >>> run = build_ocean_run(
        ...     {
        ...         "scenario": {
        ...             "name": "double_gyre",
        ...             "grid": {"Lx": 1.0e6, "Ly": 1.0e6},
        ...             "forcing": {"wind_amplitude": 1.0e-12},
        ...         },
        ...         "model": {
        ...             "name": "barotropic_qg",
        ...             "params": {"lateral_viscosity": 500.0},
        ...         },
        ...         "discretization": {"kind": "grid", "nx": 16, "ny": 16},
        ...     }
        ... )
        >>> type(run.model).__name__, run.state0.potential_vorticity.shape
        ('BarotropicQG', (18, 18))
    """
    discretization = dict(spec.get("discretization") or {})
    entry = get_model(spec["model"]["name"])
    kind = discretization.pop("kind", "grid")
    check_compatible(spec["scenario"]["name"], entry.name, kind)
    if kind == "mesh":
        return _on_mesh(spec, entry, discretization)
    try:
        blocks = on_grid(spec, entry.discretizations["grid"])
    except ValueError as error:
        raise ConfigurationError(str(error)) from error
    block, model = blocks["scenario"], blocks["model"]
    scenario = build_scenario(block)
    if nondim := block.get("nondim"):
        if entry.from_nondimensional is None:
            raise ConfigurationError(
                f"the model {entry.name!r} is not built from dimensionless numbers; "
                "replace scenario.nondim by scenario.consts"
            )
        _refuse_dimensional(spec, scenario)
        built, state = entry.from_nondimensional(scenario, nondim)
    else:
        built, state = entry.build(scenario, model)
    state0 = built.apply_boundary_conditions(state)
    coordinates = "nondimensional" if nondim else "si"
    return BuiltRun(
        model=built,
        state0=state0,
        coordinates=coordinates,
        layout=ocean_layout(built, state0, scenario.geometry, coordinates),
    )


def _on_mesh(
    spec: Mapping[str, Any], entry: ModelEntry, options: Mapping[str, Any]
) -> BuiltRun:
    """The run of a model that :func:`why_not` lets through on a mesh.

    Raises:
        ConfigurationError: If the scenario is given in dimensionless numbers.
    """
    if spec["scenario"].get("nondim"):
        raise ConfigurationError(
            f"the model {entry.name!r} is built from dimensionless numbers on a grid "
            "only; replace scenario.nondim by scenario.consts"
        )
    assert entry.build_on_mesh is not None
    scenario = build_scenario(spec["scenario"])
    model, state = entry.build_on_mesh(scenario, spec["model"], options)
    state0 = model.apply_boundary_conditions(state)
    return BuiltRun(
        model=model,
        state0=state0,
        coordinates="si",
        layout=ocean_layout(model, state0, scenario.geometry, "si"),
    )


def _refuse_dimensional(spec: Mapping[str, Any], scenario: Scenario) -> None:
    """A spec with dimensionless numbers gives nothing else a model is built from.

    Raises:
        ConfigurationError: If it does.
    """
    model = spec["model"]
    given = [
        f"model.{block}.{key}"
        for block in ("params", "stratification")
        for key in model.get(block, {})
    ]
    if "wind_amplitude" in scenario.forcing_params:
        given.append("scenario.forcing.wind_amplitude")
    if "scheme" in (spec.get("discretization") or {}):
        given.append("discretization.scheme")
    if given:
        raise ConfigurationError(
            f"{model['name']}: {given} cannot be combined with scenario.nondim, whose "
            "numbers determine the model"
        )
