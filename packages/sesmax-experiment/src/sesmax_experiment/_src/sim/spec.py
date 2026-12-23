"""The specification of a run, and its YAML.

A :class:`RunSpec` describes one run: ``scenario`` is what we simulate (geometry,
forcing, initial condition), ``model`` the equations and their parameters,
``discretization`` how the domain is cut up, and ``timestepping`` when. The run loop
leaves the first three opaque: it hands them to the builder a component registered
under the model's name.

Moved from somax 9cb19b3: ``somax/_src/cli/spec.py``, whose specs are still read; the
``discretization`` is sesmax's own.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any

import diffrax as dfx


#: The solvers a spec may name, diffrax's explicit Runge-Kutta methods.
_SOLVERS: dict[str, type[dfx.AbstractSolver]] = {
    "bosh3": dfx.Bosh3,
    "dopri5": dfx.Dopri5,
    "dopri8": dfx.Dopri8,
    "euler": dfx.Euler,
    "heun": dfx.Heun,
    "midpoint": dfx.Midpoint,
    "ralston": dfx.Ralston,
    "tsit5": dfx.Tsit5,
}
#: The step-size controllers a spec may name, with the keys each needs.
_CONTROLLERS = {"pid": ("rtol", "atol")}


@dataclass
class ScenarioSpec:
    """YAML ``scenario:`` block — what we simulate.

    Args:
        name: The scenario, a name the model's component knows.
        grid: The extent of the domain — ``Lx`` and ``Ly`` for a box, or the
            ``bundle`` of a real basin. A spec without a ``discretization`` has
            ``nx`` and ``ny`` here too.
        consts: Frozen basin constants, with the keys the component reads
            (sesmax-ocean's are ``coriolis_parameter``, ``coriolis_gradient``,
            ``reference_density`` and ``gravity``).
        forcing: Scenario-level forcing knobs (e.g. ``wind_amplitude``
            that the scenario uses to build ``ForcingFields``).
        initial_condition: ``{"type": "...", "params": {...}}`` — IC
            shape and its parameters.
        nondim: Dimensionless numbers routed to the model's
            ``from_nondimensional`` factory (``rossby``, ``beta_hat``,
            ``munk``, ``stommel``, ...). Mutually exclusive with
            ``consts``: the two describe the same physics in different
            units, and accepting both would let a config state a pair
            that disagrees. Empty means a dimensional run.
    """

    name: str
    grid: dict[str, Any] = field(default_factory=dict)
    consts: dict[str, Any] = field(default_factory=dict)
    forcing: dict[str, Any] = field(default_factory=dict)
    initial_condition: dict[str, Any] = field(default_factory=dict)
    nondim: dict[str, Any] = field(default_factory=dict)


@dataclass
class ModelSpec:
    """YAML ``model:`` block — the equations we simulate it with.

    Args:
        name: The model, a name a component registered.
        stratification: Vertical structure — layer thicknesses ``H``
            and reduced gravities ``g_prime``. Empty for single-layer
            models.
        params: Differentiable parameters — viscosity, drag, etc.
    """

    name: str
    stratification: dict[str, Any] = field(default_factory=dict)
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class TimesteppingSpec:
    """Time integration window and snapshot cadence.

    All times are in seconds. ``save_interval`` controls the spacing of
    diffrax ``saveat`` snapshots written to ``snapshots.zarr``.

    In YAML the block may also name the stepper, which changes the numbers of a
    run and is recorded in the ``numerics`` of its manifest:

    ```yaml
    timestepping:
      t0: 0.0
      t1: 4.0
      dt: 0.01
      save_interval: 1.0
      solver: tsit5
      controller: {kind: pid, rtol: 1.0e-6, atol: 1.0e-9}
    ```

    Without a controller each chunk takes equal steps of ``dt``. With one, ``dt``
    is the requested first step of each chunk, not the actual step: a chunk starts
    its controller afresh from the state, so where the chunks fall is part of the
    numerics.

    Args:
        t0: Integration start time (typically ``0.0``).
        t1: Integration end time.
        dt: Initial time step. With a constant stepper this is the actual
            step.
        save_interval: Spacing between saved snapshots in seconds. If
            equal to ``t1 - t0``, only the endpoints are saved.
        solver: The name of a diffrax explicit Runge-Kutta solver (``bosh3``,
            ``dopri5``, ``dopri8``, ``euler``, ``heun``, ``midpoint``,
            ``ralston``, ``tsit5``), or ``None`` for the model's own.
        controller: A step-size controller, ``{"kind": "pid", "rtol": ...,
            "atol": ...}`` for diffrax's ``PIDController``, or ``None`` for a
            fixed step.
    """

    t0: float
    t1: float
    dt: float
    save_interval: float
    solver: str | None = None
    controller: dict[str, Any] | None = None

    def stepper(self) -> dict[str, Any]:
        """The solver and the controller as they are recorded in a manifest.

        Returns:
            ``{"solver": ..., "controller": ...}`` with the keys that are set, so
            a spec without them records nothing.
        """
        out: dict[str, Any] = {}
        if self.solver is not None:
            out["solver"] = self.solver
        if self.controller is not None:
            out["controller"] = dict(self.controller)
        return out


@dataclass
class OutputSpec:
    """Output-side configuration.

    Args:
        write_snapshots: If ``False``, skip writing ``snapshots.zarr``.
            Useful for spinup runs that only care about the final state.
        write_metrics: If ``False``, skip writing ``metrics.json``.
            Spinup runs typically set this to ``False`` since they have
            no analysis-side metrics worth tracking.
        means: Quantities whose mean over each interval between two
            snapshots is written to ``means.zarr`` at the snapshot's time,
            carried by the solve (``sesmax_core.Accumulated``). A name is a
            field of the state or a field of the model's ``Diagnostics``. A
            spin-up writes none.
        fields: Fields of the state to write to ``output.zarr``, by name, on
            the cadence ``every``.
        observables: Observables to write to ``output.zarr`` beside them, by
            name, each ``o(x)`` of an ``Observable`` that the model's component
            offers (``Component.observables``), computed on the host from the
            state at each write.
        every: The time between two writes of ``output.zarr``, in seconds of
            model time from ``timestepping.t0``; the end of the run is always
            one. ``None`` takes ``save_interval``. It need not divide
            ``save_interval``: the run's chunks are cut where either falls, so
            with an adaptive controller it is part of the numerics.

    A twin experiment that needs the surface height daily and the full state
    monthly:

    ```yaml
    timestepping: {t0: 0.0, t1: 31536000.0, dt: 600.0, save_interval: 2592000.0}
    output: {fields: [h], observables: [ssh, u], every: 86400.0}
    ```

    ``output.zarr`` holds exactly the named fields and observables, with the
    attributes of ``snapshots.zarr`` and read by the same ``sesmax_core.io``.
    A spin-up writes none.
    """

    write_snapshots: bool = True
    write_metrics: bool = True
    means: list[str] = field(default_factory=list)
    fields: list[str] = field(default_factory=list)
    observables: list[str] = field(default_factory=list)
    every: float | None = None

    def writes_output(self) -> bool:
        """Whether a run writes ``output.zarr``: it names a field or an observable."""
        return bool(self.fields or self.observables)


@dataclass
class DebugSpec:
    """Debug-mode override values.

    These are merged on top of the rest of the spec when ``--debug`` is
    passed. The merge is a *deep* dict merge — only the keys present
    here override the corresponding keys in the main spec, leaving
    everything else untouched.

    Use case: each scenario/model pair picks its own "small but
    interesting" debug parameters in the config, and
    ``sesmax-experiment simulate --debug`` activates them.

    Args:
        scenario: Subset of :class:`ScenarioSpec` fields to override
            (keys: ``grid``, ``consts``, ``forcing``,
            ``initial_condition``). Each top-level key is itself a dict
            that gets shallow-merged into the corresponding block.
        model: Subset of :class:`ModelSpec` fields to override (keys:
            ``stratification``, ``params``). Same shallow-per-block
            semantics as ``scenario``.
        timestepping: Subset of :class:`TimesteppingSpec` fields to
            override.
        discretization: Keys of ``RunSpec.discretization`` to override.
    """

    scenario: dict[str, Any] = field(default_factory=dict)
    model: dict[str, Any] = field(default_factory=dict)
    timestepping: dict[str, Any] = field(default_factory=dict)
    discretization: dict[str, Any] = field(default_factory=dict)


@dataclass
class RunSpec:
    """Canonical specification for a single simulation run.

    A ``RunSpec`` is built either by loading a YAML config (via
    :func:`from_yaml`) or by direct construction in code. The cyclopts
    CLI subcommands all build a ``RunSpec`` and dispatch to
    :func:`sesmax_experiment.sim.simulate`.

    Args:
        scenario: Which scenario to run and its parameters.
        model: Which model to run on that scenario and its parameters.
        timestepping: Integration window and snapshot cadence.
        output: Output-side toggles.
        debug: Debug-mode overrides (only applied if ``--debug`` is set).
        assertions: Optional opt-in preflight + postflight assertions.
            Each entry is ``{name: params_dict}`` where ``name`` is a
            registered check and ``params_dict`` is its kwargs. Empty by default — runs
            without any opt-in assertions still get the unconditional
            non-finite-state safety check from the runner.
        discretization: How the domain is cut up: a ``kind``, ``"grid"`` unless
            given, and its options: ``nx`` and ``ny`` and, for a model that takes
            one, a ``scheme``. Empty for a spec that gives ``nx`` and ``ny``
            in ``scenario.grid`` and the scheme in ``model.params.method``, which
            runs, and hashes, as before.
    """

    scenario: ScenarioSpec
    model: ModelSpec
    timestepping: TimesteppingSpec
    output: OutputSpec = field(default_factory=OutputSpec)
    debug: DebugSpec = field(default_factory=DebugSpec)
    assertions: dict[str, dict[str, Any]] = field(default_factory=dict)
    discretization: dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def validate(self) -> None:
        """Run sanity checks. Raises :class:`ValueError` on failure.

        Validates the time integration window and the scenario / model
        names. Defers parameter validation to the underlying ``build``
        callables.
        """
        ts = self.timestepping
        if ts.t1 <= ts.t0:
            raise ValueError(
                f"timestepping.t1 ({ts.t1}) must be > timestepping.t0 ({ts.t0})"
            )
        if ts.dt <= 0:
            raise ValueError(f"timestepping.dt ({ts.dt}) must be > 0")
        if ts.save_interval <= 0:
            raise ValueError(
                f"timestepping.save_interval ({ts.save_interval}) must be > 0"
            )
        if ts.save_interval > (ts.t1 - ts.t0):
            raise ValueError(
                f"timestepping.save_interval ({ts.save_interval}) cannot exceed "
                f"the integration window ({ts.t1 - ts.t0})"
            )
        _validate_stepper(ts)
        means = self.output.means
        if not all(isinstance(name, str) and name for name in means):
            raise ValueError(f"output.means must be names, got {means!r}")
        if len(set(means)) != len(means):
            raise ValueError(f"output.means names a quantity twice: {means!r}")
        _validate_output(self.output, ts)

        # Existence in the registries is checked at dispatch time
        # (importing either registry here would create a circular import).
        if not isinstance(self.scenario.name, str) or not self.scenario.name:
            raise ValueError("scenario.name must be a non-empty string")
        if not isinstance(self.model.name, str) or not self.model.name:
            raise ValueError("model.name must be a non-empty string")
        kind = self.discretization.get("kind", "grid")
        if not isinstance(kind, str) or not kind:
            raise ValueError(
                f"discretization.kind must be a non-empty string, got {kind!r}"
            )

        if self.scenario.nondim and self.scenario.consts:
            raise ValueError(
                "scenario.nondim and scenario.consts are mutually exclusive: "
                f"nondim sets {sorted(self.scenario.nondim)} while consts sets "
                f"{sorted(self.scenario.consts)}. They describe the same "
                "physics in different units, so give one or the other."
            )

    # ------------------------------------------------------------------
    # Debug merge
    # ------------------------------------------------------------------

    def with_debug_applied(self) -> RunSpec:
        """Return a new ``RunSpec`` with ``debug`` overrides merged in.

        The original instance is left untouched. The merge is a *deep*
        dict merge for the ``scenario``, ``model`` and ``discretization``
        blocks (so e.g. ``debug.discretization = {"nx": 32}`` overrides only
        ``nx`` and leaves the other keys alone) and a shallow merge for
        ``timestepping``.

        Returns:
            A new :class:`RunSpec` with debug applied. Identity-equal
            to ``self`` if there are no debug entries.
        """
        if self.debug == DebugSpec():
            return self

        new_scenario = ScenarioSpec(
            name=self.scenario.name,
            grid=copy.deepcopy(self.scenario.grid),
            consts=copy.deepcopy(self.scenario.consts),
            forcing=copy.deepcopy(self.scenario.forcing),
            initial_condition=copy.deepcopy(self.scenario.initial_condition),
            # Carried across like every other block: dropping it sent a
            # ``--debug`` run of a nondimensional config down the
            # dimensional path with default SI constants, silently
            # running different physics.
            nondim=copy.deepcopy(self.scenario.nondim),
        )
        _merge_block_dict(new_scenario, self.debug.scenario, owner="scenario")

        new_model = ModelSpec(
            name=self.model.name,
            stratification=copy.deepcopy(self.model.stratification),
            params=copy.deepcopy(self.model.params),
        )
        _merge_block_dict(new_model, self.debug.model, owner="model")

        new_timestepping = TimesteppingSpec(
            t0=self.debug.timestepping.get("t0", self.timestepping.t0),
            t1=self.debug.timestepping.get("t1", self.timestepping.t1),
            dt=self.debug.timestepping.get("dt", self.timestepping.dt),
            save_interval=self.debug.timestepping.get(
                "save_interval", self.timestepping.save_interval
            ),
            solver=self.debug.timestepping.get("solver", self.timestepping.solver),
            controller=copy.deepcopy(
                self.debug.timestepping.get("controller", self.timestepping.controller)
            ),
        )

        new_discretization = copy.deepcopy(self.discretization)
        _deep_update_dict(new_discretization, copy.deepcopy(self.debug.discretization))

        return RunSpec(
            scenario=new_scenario,
            model=new_model,
            timestepping=new_timestepping,
            output=self.output,
            debug=DebugSpec(),  # debug is consumed
            assertions=copy.deepcopy(self.assertions),
            discretization=new_discretization,
        )

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Render as a plain nested dict (suitable for ``yaml.safe_dump``)."""
        return {
            "scenario": {
                "name": self.scenario.name,
                "grid": copy.deepcopy(self.scenario.grid),
                "consts": copy.deepcopy(self.scenario.consts),
                "forcing": copy.deepcopy(self.scenario.forcing),
                "initial_condition": copy.deepcopy(self.scenario.initial_condition),
                # Without this, ``dump-yaml`` and ``show-config`` drop
                # the dimensionless inputs and reloading the result
                # switches to the dimensional factory. ``_build_manifest``
                # hashes this dict too, so two runs at different Rossby
                # numbers would otherwise share a config hash.
                "nondim": copy.deepcopy(self.scenario.nondim),
            },
            "model": {
                "name": self.model.name,
                "stratification": copy.deepcopy(self.model.stratification),
                "params": copy.deepcopy(self.model.params),
            },
            # Only when set, so the hash of a spec without it is as before.
            **_discretization_dict(self.discretization),
            "timestepping": {
                "t0": self.timestepping.t0,
                "t1": self.timestepping.t1,
                "dt": self.timestepping.dt,
                "save_interval": self.timestepping.save_interval,
                # Only when set, so the hash of a spec without them is as before.
                **copy.deepcopy(self.timestepping.stepper()),
            },
            "output": {
                "write_snapshots": self.output.write_snapshots,
                "write_metrics": self.output.write_metrics,
                # Only when set, so the hash of a spec without them is as before.
                **({"means": list(self.output.means)} if self.output.means else {}),
                **_output_dict(self.output),
            },
            "debug": {
                "scenario": copy.deepcopy(self.debug.scenario),
                "model": copy.deepcopy(self.debug.model),
                "timestepping": copy.deepcopy(self.debug.timestepping),
                **_discretization_dict(self.debug.discretization),
            },
            "assertions": copy.deepcopy(self.assertions),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RunSpec:
        """Construct from a plain nested dict (loaded YAML).

        Missing optional blocks (``output``, ``debug``) get defaults.
        Extra unknown keys are silently ignored at this layer; the
        validator catches problems with required fields. The spelling
        ``discretisation`` is refused, because ignoring it runs another grid.
        """
        for where in (data, data.get("debug") or {}):
            if "discretisation" in where:
                raise ValueError("the block is spelt 'discretization', with a z")
        try:
            scenario_data = data["scenario"]
            model_data = data["model"]
            ts_data = data["timestepping"]
        except KeyError as exc:
            raise ValueError(
                f"RunSpec config missing required block: {exc.args[0]}"
            ) from exc

        scenario = ScenarioSpec(
            name=scenario_data["name"],
            grid=dict(scenario_data.get("grid", {})),
            consts=dict(scenario_data.get("consts", {})),
            forcing=dict(scenario_data.get("forcing", {})),
            initial_condition=dict(scenario_data.get("initial_condition", {})),
            nondim=dict(scenario_data.get("nondim", {})),
        )
        model = ModelSpec(
            name=model_data["name"],
            stratification=dict(model_data.get("stratification", {})),
            params=dict(model_data.get("params", {})),
        )
        timestepping = TimesteppingSpec(
            t0=float(ts_data["t0"]),
            t1=float(ts_data["t1"]),
            dt=float(ts_data["dt"]),
            save_interval=float(ts_data["save_interval"]),
            solver=ts_data.get("solver"),
            controller=(
                None
                if ts_data.get("controller") is None
                else dict(ts_data["controller"])
            ),
        )
        out_data = data.get("output", {})
        output = OutputSpec(
            write_snapshots=bool(out_data.get("write_snapshots", True)),
            write_metrics=bool(out_data.get("write_metrics", True)),
            means=list(out_data.get("means") or []),
            fields=list(out_data.get("fields") or []),
            observables=list(out_data.get("observables") or []),
            every=None if out_data.get("every") is None else float(out_data["every"]),
        )
        dbg_data = data.get("debug", {})
        debug = DebugSpec(
            scenario=dict(dbg_data.get("scenario", {})),
            model=dict(dbg_data.get("model", {})),
            timestepping=dict(dbg_data.get("timestepping", {})),
            discretization=dict(dbg_data.get("discretization") or {}),
        )
        assertions_data = data.get("assertions", {}) or {}
        # Each entry: name -> params (dict) | None.
        assertions: dict[str, dict[str, Any]] = {
            str(name): dict(params or {}) for name, params in assertions_data.items()
        }
        return cls(
            scenario=scenario,
            model=model,
            timestepping=timestepping,
            output=output,
            debug=debug,
            assertions=assertions,
            discretization=dict(data.get("discretization") or {}),
        )


def _discretization_dict(discretization: dict[str, Any]) -> dict[str, Any]:
    """The ``discretization`` block, if there is one."""
    if not discretization:
        return {}
    return {"discretization": copy.deepcopy(discretization)}


def _output_dict(output: OutputSpec) -> dict[str, Any]:
    """The keys of ``output.zarr`` that are set, so a spec without them hashes alike."""
    out: dict[str, Any] = {}
    if output.fields:
        out["fields"] = list(output.fields)
    if output.observables:
        out["observables"] = list(output.observables)
    if output.every is not None:
        out["every"] = output.every
    return out


def _validate_output(output: OutputSpec, ts: TimesteppingSpec) -> None:
    """Refuse an ``output.zarr`` block whose names or cadence make no sense."""
    for key in ("fields", "observables"):
        names = getattr(output, key)
        if not all(isinstance(name, str) and name for name in names):
            raise ValueError(f"output.{key} must be names, got {names!r}")
        if len(set(names)) != len(names):
            raise ValueError(f"output.{key} names one twice: {names!r}")
    if both := set(output.fields) & set(output.observables):
        raise ValueError(
            f"output.fields and output.observables both name {sorted(both)}; one "
            "name is one variable of output.zarr, so rename or drop one"
        )
    if output.every is None:
        return
    if not output.writes_output():
        raise ValueError(
            "output.every is the cadence of output.fields and output.observables, "
            "and neither names anything; name what to write, or drop every"
        )
    every = output.every
    if isinstance(every, bool) or not isinstance(every, int | float) or every <= 0:
        raise ValueError(f"output.every must be a positive number, got {every!r}")
    if every > ts.t1 - ts.t0:
        raise ValueError(
            f"output.every ({every}) cannot exceed the integration window "
            f"({ts.t1 - ts.t0})"
        )


def _validate_stepper(ts: TimesteppingSpec) -> None:
    """Refuse a solver or a controller the run could not build."""
    if ts.solver is not None and ts.solver not in _SOLVERS:
        raise ValueError(
            f"timestepping.solver {ts.solver!r} is not one of {sorted(_SOLVERS)}"
        )
    if ts.controller is None:
        return
    if not isinstance(ts.controller, dict):
        raise ValueError(
            "timestepping.controller must be a mapping, got "
            f"{type(ts.controller).__name__}"
        )
    kind = ts.controller.get("kind")
    if kind not in _CONTROLLERS:
        raise ValueError(
            f"timestepping.controller.kind {kind!r} is not one of "
            f"{sorted(_CONTROLLERS)}"
        )
    wanted = {"kind", *_CONTROLLERS[kind]}
    if set(ts.controller) != wanted:
        raise ValueError(
            f"timestepping.controller of kind {kind!r} takes the keys "
            f"{sorted(wanted)}, got {sorted(ts.controller)}"
        )
    for key in _CONTROLLERS[kind]:
        value = ts.controller[key]
        if isinstance(value, bool) or not isinstance(value, int | float) or value <= 0:
            raise ValueError(
                f"timestepping.controller.{key} must be a positive number, got "
                f"{value!r}"
            )


def stepper_kwargs(ts: TimesteppingSpec) -> dict[str, Any]:
    """The keywords of ``Model.integrate`` that a timestepping block names.

    Args:
        ts: A validated block.

    Returns:
        ``solver`` and ``stepsize_controller`` as diffrax objects, each only if
        the block names it.
    """
    out: dict[str, Any] = {}
    if ts.solver is not None:
        out["solver"] = _SOLVERS[ts.solver]()
    if ts.controller is not None:
        settings = {k: float(v) for k, v in ts.controller.items() if k != "kind"}
        out["stepsize_controller"] = dfx.PIDController(**settings)
    return out


def _merge_block_dict(
    target: ScenarioSpec | ModelSpec,
    override: dict[str, Any],
    *,
    owner: str,
) -> None:
    """Apply a ``debug.<owner>`` block-shaped override dict onto ``target``.

    Each top-level key in ``override`` must name a dict-valued field on
    ``target``; its value must itself be a dict. The merge recurses one
    level deeper so a debug override like
    ``debug.scenario.initial_condition = {"params": {"perturbation": 0.5}}``
    only touches ``perturbation`` and leaves the sibling ``type`` and
    other ``params`` keys intact. Without the recursion, the default
    ``dict.update`` would replace whole sub-dicts, which in practice
    silently drops base-config parameters like ``jet_speed`` and
    changes the physics of a debug run.
    """
    spec_cls = type(target).__name__
    for block_name, block_override in override.items():
        if not hasattr(target, block_name):
            raise ValueError(
                f"debug.{owner}.{block_name!r} does not match any {spec_cls} field"
            )
        existing = getattr(target, block_name)
        if not isinstance(existing, dict) or not isinstance(block_override, dict):
            raise ValueError(
                f"debug.{owner}.{block_name!r} merge requires both sides "
                f"to be dicts; got {type(existing).__name__} and "
                f"{type(block_override).__name__}"
            )
        _deep_update_dict(existing, block_override)


def _deep_update_dict(base: dict[str, Any], override: dict[str, Any]) -> None:
    """Recursively merge ``override`` into ``base`` in place.

    Dict-valued keys in both sides are merged recursively; any other
    key is replaced outright. This preserves sibling entries when the
    caller only wants to override a single leaf value.
    """
    for key, value in override.items():
        existing = base.get(key)
        if isinstance(existing, dict) and isinstance(value, dict):
            _deep_update_dict(existing, value)
        else:
            base[key] = value


def load_yaml(path: str) -> RunSpec:
    """Load a YAML config file into a :class:`RunSpec`.

    Args:
        path: Path to a YAML file produced by the config authoring layer
            (or handwritten).

    Returns:
        Validated :class:`RunSpec`.
    """
    import yaml

    with open(path) as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(
            f"Config file {path!r} did not parse as a top-level mapping; "
            f"got {type(data).__name__}"
        )
    spec = RunSpec.from_dict(data)
    spec.validate()
    return spec


def dump_yaml(spec: RunSpec, path: str) -> None:
    """Persist a :class:`RunSpec` as YAML."""
    import yaml

    with open(path, "w") as f:
        yaml.safe_dump(spec.to_dict(), f, sort_keys=False, default_flow_style=False)
