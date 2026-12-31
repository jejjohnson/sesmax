---
paths:
  - "packages/*/src/**"
  - "scripts/**"
---

# Code

## What it is built on

Each foundation brings a rule. Breaking one runs fine on your example and fails in someone else's pipeline or in CI.

| Foundation | Used for | The rule it brings |
|---|---|---|
| **uv workspace** | one lock file and one environment for every package | `uv run poe install` (`uv sync --all-packages --all-groups`); a new package is a directory under `packages/`, a `[tool.uv.sources]` entry and a `dev` group entry in the root `pyproject.toml`, and a release-please entry. |
| **JAX and Equinox** | every model, term and step | A step is a pure function of state, parameters and forcing that `jit`, `grad` and `vmap` go through; models and states are `eqx.Module`s; shapes and flags are static fields, physical parameters are leaves. |
| **The stack** (gridax, spectraldiffx, diffrax, integrix, lineax, gaussx, vardax, filterax) | stencils, spectral solves, time stepping, linear algebra, bases, assimilation | Compose them; never re-implement a stencil, a solver or a basis here. |
| **pytest + `--doctest-modules`** | the suites and every docstring `Examples:` block | An example's expected output is what the code prints; a stale example is a failing test. |

## Reuse before you write

| You are about to write… | Use instead |
|---|---|
| A finite-difference stencil, a C-grid interpolation, a vorticity, divergence or kinetic-energy formula | gridax |
| A spectral derivative, a Helmholtz or Poisson solve | spectraldiffx |
| A time-stepping loop or a Runge–Kutta scheme | diffrax through `Model.integrate` and `Model.step`; `rollout` for a trajectory; `imex_solver` for a stiff term and `stable_step` for an explicit step bound (`sesmax_core.solvers`, re-exported from `integrix.march`) |
| `jnp.linalg.inv`, `solve` or a Cholesky on a covariance | lineax, gaussx |
| A covariance function, or a product, a sum or a modulation of some | a kernel of kernellib (`RBF`, `Matern`, `Modulated`, `FeatureKernel`, …), on points $(t, y, x)$ |
| A covariance whose size, scales or drift change by place, or wave packets that drift | `blended_covariance`, `drifting_covariance` (`sesmax_param.covariance`) |
| The covariance of Kelvin and long Rossby waves along the equator | `equatorial_wave_covariance` (`sesmax_param.covariance`) |
| The covariance of Rossby waves away from the equator, or of internal tides | `rossby_wave_covariance`, `inertia_gravity_covariance` (`sesmax_param.covariance`) |
| The mean of a Gaussian given points or a linear observation | `build_prediction_cache` and `predict_mean`, `linear_gaussian_update` (`gaussx_infer`); `fit_covariance` (`sesmax_experiment.mapping`) to fit the scales of a kernel to the points of several windows, pyrox-gp to sample them |
| An RBF, Fourier, wavelet or EOF basis | the `spatial_from_*` constructors (`sesmax_param.basis`), on `functax.basis` |
| A control on directional waves of several scales, each with a lifetime | `wave_packet_forcing`, and `SumForcing` for any sum of forcings; `flux_series` for the fields of a forcing at many known times; `wave_packet_statistics` for their sizes and lifetimes from maps (`sesmax_param.basis`) |
| A map of scattered points under a covariance, overlapping windows joined, a nudging run back and forth, one map that a model carries to the points, or all the maps of a period at once | `optimal_interpolation`, `blend_windows`, `back_and_forth` (with `gridded_pulls`, or a `CovariancePull` and `pass_pulls`; `back_and_forth_ensemble` for error bars), `dynamic_interpolation`, `flow_smoother` (on `box_sines`), `blend_places` (`sesmax_experiment.mapping`); the covariance of a model's error around one time is `unresolved_covariance` or `drift_covariance` |
| The part of the sea level that is wider than a region, from the points of a whole ocean | `broad_map` on `broad_shapes`, with `average_points` and an `EddyError` (`sesmax_experiment.mapping`) |
| The process that a model lacks, from the corrections of a 4D-Var or a nudging run | `mean_correction`, `explained_by` (`sesmax_experiment.mapping`) |
| Flattening a state pytree into a vector | `state_to_vector`, `make_ensemble` (`sesmax_core.da`), or `jax.flatten_util.ravel_pytree` where the DA stack is not installed |
| Summing physics contributions by hand in a `vector_field` | `Term`, its `+` and `*` algebra, `TermModel` |
| Lifting a forcing field onto a tendency component | `ForcingTerm`, `add_to`, `add_vector_to` |
| A drag, a relaxation toward a reference, a harmonic or biharmonic diffusion, or a hyperviscosity in a tendency | `LinearDrag`, `QuadraticDrag`, `RayleighRelaxation`, `HarmonicDiffusion`, `BiharmonicDiffusion`, `Hyperviscosity` (`sesmax_param.parameterizations`), added to a `TermModel`'s terms |
| The loss of a gas to an oxidant, such as methane to OH | `OxidantLoss` (`sesmax_param.parameterizations`); its rate laws are `systemax.rules.arrhenius` and `mass_action` |
| A network in a tendency (a learned law of some fields from others) | `NeuralTendency` (`sesmax_param.parameterizations`); a learned drag rate per cell is `LinearDrag` with a field of coefficients |
| An eddy viscosity of momentum (Smagorinsky, or a learned one) | `Smagorinsky`, `LearnedViscosity` (`sesmax_param.parameterizations`), over `gridax.stress_divergence` |
| A thickness diffusion (Gent–McWilliams) of a layered model, an eddy energy, or a factor that fades a closure on a fine grid | `ThicknessDiffusion`, `EddyEnergy`, `SmoothResolution`, `StepResolution` (`sesmax_param.parameterizations`); `MultilayerShallowWater2D.with_eddies` builds the energy budget of a model |
| A known field from outside the model (a wind product, a bathymetry, a mask) read by a term or an observation operator | `Covariates`, with `InterpolatedForcing` for a record in time |
| A softplus or sigmoid on a parameter, or `stop_gradient` to freeze one | `Reparametrised("softplus").parameter`, `Reparametrised("sigmoid", lower=a, upper=b).parameter` (`gauss_flows_maps.reparam`); `frozen`, `trainable_mask` |
| A prior on a parameter, or a list of a model's unknowns and their priors | `with_prior`, `lognormal`, `priors` (`sesmax_param.priors`) |
| Non-dimensionalising or standardising a state | `Scales`, `StateAffine`, `ScaledModel` |
| A vertical-mode transform | `ModalTransform` |
| Element-wise maths on a state whose fields may be `CField`s | `each`, `map_fields`, `placed`, `values` (`sesmax_core.fields`) |
| A check on a factory's arguments, or a Burger number from a Froude number | `sesmax_core.validation`; `resolve_burger`, `burger_to_g_prime` (`sesmax_core.gfd`) |
| A blow-up check inside a tendency, or between chunks | `guard_finite`, `guard_positive`, `guard_ceiling`; `sesmax_experiment.monitor` |
| A loop over chunks of a run, a cadence, a retry around a write | `run_chunks`, `Timeline`, `every_chunks` and the other schedules (`sesmax_experiment.run`); pipekit's `Branch`, `Sink`, `Retry`, `Try` |
| An estimate of a state, a parameter or both from observations over a window, with its priors | `Problem`, `estimate`, `simulate`, `twin` and the methods `Minimise`, `LeastSquares`, `Ensemble`, `VariationalMethod` (`sesmax_experiment.problem`); a fit watched with `CostMonitor`, `ExpectedCostMonitor`, `InnovationMonitor` and `FitCheckpointing`, and ended early with `HeldOutMonitor`; the priors by path from `sesmax_param.priors` and `Component.priors` |
| Altimeter tracks as observations of a window | `track_observations` (`sesmax_experiment.problem`) |
| A one-layer QG of the sea level, between maps, for a 4D-Var | `SeaLevelQG`, held part of the way to its maps by `following_flux`, its eddies carried by a `deep_current`, its Coriolis parameter and wave speed as maps, and a temperature that its flow carries with a `temperature_background`, passive or, with a `steric_height`, acting on the flow (thermal QG) (`sesmax_ocean.qg`) |
| A layered QG whose eddies are too weak on a coarse grid | `BackscatterQG.around` (`sesmax_ocean.qg`), which gives back the energy that the scheme and the viscosity take |
| The stress of a wind on the water, `ρₐ C ‖U‖ U` | `bulk_wind_stress` (`sesmax_param.forcing`) |
| A layered QG driven by the wind, the air temperature and the heat flux of a reanalysis | `MixedLayerQG.around` (`sesmax_ocean.qg`), whose wind feels the current and the temperature of the surface |
| A layered QG over many latitudes, with an f and a deformation radius of each place | `BaroclinicQG.with_maps` (`sesmax_ocean.qg`) |
| A layered QG in a box that wraps around, on a sheared current, for turbulence or a twin experiment | `PeriodicBaroclinicQG` (`sesmax_ocean.qg`) |
| A run described by a file, with its snapshots, metrics and manifest | `RunSpec`, `simulate`, `spinup`, `restart` (`sesmax_experiment.sim`); `sesmax-experiment simulate` |
| What a package of models offers to a run | `Component`, `BuiltRun` (`sesmax_core.component`) |
| A named ocean set-up (geometry, wind, initial condition) to run a model on | `sesmax_ocean.scenarios`; the run configs in `packages/sesmax-ocean/configs/` |
| A triangle mesh of a basin, or a finite-volume operator on one | `basin_mesh`, and `coastlines` for the coast of a depth (`sesmax_ocean.meshes`), meshax |
| A Lorenz system, a 1D or 2D PDE or a linear shallow-water toy for a test or example | `sesmax_testing` |
| A check that the grid resolves a boundary layer or a deformation radius, or a metric of an ocean state | `sesmax_ocean.resolution`, `sesmax_ocean.eval` |

## The contracts

Everything composes because it keeps these contracts; the tests in "What enforces them" check most of them.

### Models

- A model subclasses `Model` and implements `vector_field(t, state, args=None)`, which returns a tendency pytree with the state's structure, and `apply_boundary_conditions(state)`, which returns a state. `diagnose(state)` is optional and returns a `Diagnostics`.
- `Model` wraps those three methods so they run on the unwrapped model, so a parameter built with `Reparametrised(...).parameter` behaves like a plain array inside them. Anything else reads a constrained parameter through the `diagnostics` method or `paramax.unwrap`, because arithmetic on a wrapper is a type error.
- `integrate(state0, t0, t1, dt, **kw)` returns a diffrax `Solution` whose saved states have their boundary conditions applied, and `step(state, dt, *, t0=0.0, **kw)` returns a bare state with the same structure as `state`. The DA adapters and `rollout` call `step`, so a model changes how it integrates by overriding `build_terms` (SDE or IMEX), never `step`.
- The contract is systemax's: `Model`, `TermModel` and `State` extend the classes of `systemax.core` (with `as_forward_model` and `scale_kinds`), and `Params`, `frozen` and `as_parameter` are its objects. What holds for a system without a grid is changed there.
- `as_forward_model(dt=, dt0=, **settings)` returns an `integrix.march.DiffraxForwardModel`, which holds the solver, step controller, adjoint and step budget and satisfies `pipekit_cycle.ForwardModel`. It holds one vector field, so a model whose `build_terms` gives anything but one `ODETerm` (IMEX, SDE, or a `ScaledModel` around either) raises `ValueError`. pipekit-jax is imported inside the method, so `import sesmax_core` does not load it (pipekit-ops and pipekit-array come with gridax, as its array backend).
- Boundary conditions usually live in `apply_boundary_conditions`, which fills the ghosts once per state. A term may fill its own instead, because advection and diffusion need different Dirichlet ghost values: the first reads the exterior value, the second a reflection about the face. The model's method is then a pass-through.
- A model whose right-hand side is an assembled term tree subclasses `TermModel`, which owns `vector_field` and `build_terms`; it overrides `apply_boundary_conditions` when it has boundaries.
- States subclass `State`, parameters `Params`, fixed constants `PhysConsts` and diagnostics `Diagnostics`. Physical parameters are leaves; shapes and flags are `eqx.field(static=True)`. A state sets `scale_kinds` where a field's name does not determine its meaning (`StateAffine` reads it). A field is an array or a `gridax.CField`, which knows its point: write element-wise maths with `each` of `sesmax_core._src.fields`, so that one formula serves both and fields on different points raise, and fill ghosts with `gridax.fill_ghosts` and a `BC` per field.

### Terms

- A term subclasses `Term` and implements `__call__(t, state, args=None)`, which returns a tendency with the state's structure, zero in the fields it does not touch.
- Terms compose with `+`, `-`, `*` and `@` (`Sum`, `Scaled`, `Compose`). The algebra is systemax's (`systemax.core`), and `_src/terms.py` registers how two `CField`s add. A `Sum` adds field by field, and located fields on different points raise `StaggerMismatchError` when it is traced. A coefficient is a JAX leaf, so `jax.grad` flows through it.
- A term is explicit unless wrapped with `implicit`. `partition` flattens a `Sum` by kind, and `build_diffrax_terms` returns one `ODETerm` when all summands share a kind, or a `MultiTerm` of (explicit, implicit) for an IMEX solver.
- Use `TermFn` to wrap a plain callable and `OperatorTerm` to lift a pipekit operator. `OperatorTerm` is a lazy top-level export, so `import sesmax_core` does not load pipekit-jax.

### Forcing

- A forcing subclasses `ForcingProtocol` and implements `__call__(t, grid)`, which returns a field. `ForcingTerm(forcing, place=add_to("q"), grid=grid)` lifts it into the term algebra; a forcing never edits a tendency itself.
- `BasisForcing` (`sesmax_param.basis`) is `SpatialBasis.Phi @ (coeffs * TemporalBasis.weights(t))`. `coeffs` is the only control: `control_filter` selects it for an optimiser, and the dictionary, the temporal gate and the per-mode prior `std` stay fixed. A prior with a scale operator goes on the leaf, as every prior does: `coeffs=with_prior(c, OperatorGaussian(L, mean=...))`, which `priors` finds as `coeffs`. Coefficients of shape `(K, M)` form a separable frame, `Phi @ (coeffs.T @ TemporalBasis.weights(t))`. A gate whose weights are `(K, M)` gives each spatial mode its own windows.
- Each `SpatialBasis` carries its per-mode prior standard deviation, from a spectral density for a spectral basis and prescribed for a frame. `whiten` and `regularization` read it.

### Data-assimilation adapters

- filterax and vardax work on flat vectors and sesmax on pytrees. An adapter stores a `template` state and calls `ravel_pytree` per call rather than holding an `unravel` closure, so it stays a clean pytree under `jit` and `filter_vmap`. It drives the model only through `step`.
- A `transform` given to `state_to_vector` or `make_ensemble` must also be given to the adapter, or the model receives standardised values as if they were physical ones.
- `VardaxForwardModel` passes the same `t0` on every substep, so it is exact only for autonomous models.
- `WindowOperator` is the route for a time-varying forcing: it maps a control through a whole model run to the stacked observations, for `vardax.ThreeDVar`, and the model integrates the window with its own clock. It inverts for a forcing or a parameter, not an initial state.
- Adapters import their library, so `sesmax_core.da` sits behind `[da]`, stays out of the top-level `__init__` and raises an `ImportError` naming the extra.

### Monitors

- A monitor subclasses `BaseMonitor`, sets `name` and overrides what it needs of `on_run_start(model, state0, *, spec)`, `on_chunk_end(model, state, info)` and `on_run_end(model, final_state, *, ok)`.
- Monitors run host-side between jitted chunks, so they may hold Python state and never run inside a trace. A halt that must happen at the offending step is a `guard_finite`, `guard_positive` or `guard_ceiling` in the tendency instead.
- `on_chunk_end` returns a `MonitorVerdict`; `terminate=True` needs a `reason`.
- They live in `sesmax_experiment.monitor`, and `sesmax_experiment.run.run_chunks` calls them.

### Components and runs

- A package of models holds one `sesmax_core.component.Component` and names it under the entry-point group `sesmax.components`. A builder gets the `scenario` and `model` mappings of a run spec, and its `discretization` if it has one, and returns a `BuiltRun`; a builder on a grid reads them through `on_grid`, which refuses a kind or a key the model does not take; the run loop reads nothing else of them.
- A model's name belongs to one component. Two components with one name, or one model name in two, raise.
- `sesmax_experiment.sim` needs `[sim]`, stays out of the top-level `__init__` and raises an `ImportError` naming the extra. A run that fails leaves no `snapshots.zarr`, `final_state.zarr`, `metrics.json` or `manifest.json`.
- A checkpoint is written under a partial name and renamed to a new one; nothing is renamed onto a store, because the data mount refuses it. A chunk starts its stepper afresh from the state, so a checkpoint is the state and its time.
- A check raises `AssertionFailedError` (`sesmax_core.component`). Those of any component, `cfl` before a run and `bounded_metric` after it, are in `sesmax_experiment.sim`; a component's own run before and may not take their names.
- A verdict with `terminate=True` and `resumable=True` stops a run whose state is good. The runner writes a checkpoint and a manifest with `status: "stopped"`, and no final state.
- Attributes of a store are written as `sesmax_*`, and those of somax (`somax_*`) are read.

### Migrated code

- Code copied from somax keeps its behaviour. A copy changes only its imports and the renames listed in the design doc (`SomaxModel` → `Model`, `SomaxModelOp` → `ModelOp`, `SomaxDynamics` → `FilteraxDynamics`, `SomaxForwardModel` → `VardaxForwardModel`), and names the somax commit it came from in the commit message.
- The somax tests that cover a moved module move with it and pass with only the same import and rename changes.

### Moving code from somax

Code moves from somax at commit `9cb19b3` (phase C1 moved the core, and phase C2 moves the ocean). Every moved core file is checked against its source with the import rewriter (`terms.py`, `model.py` and `types.py` have since moved on to systemax):

```bash
diff <(git -C ../somax show 9cb19b3:somax/_src/core/forcing.py | sed -f scripts/somax_imports.sed) \
     packages/sesmax-core/src/sesmax_core/_src/forcing.py
```

The diff may show only the changes allowed above (imports, the four renames, docstrings that say "somax", behaviour-neutral lint or type fixes). The somax tests for the module are copied to the same relative path under `packages/sesmax-core/tests/`. The commit message names the source: `Moved from somax 9cb19b3: somax/_src/core/types.py`.

The ocean models (phase C2, [`docs/design/sesmax_ocean.md`](../../docs/design/sesmax_ocean.md)) moved from finitevolX to gridax, so a diff could not check them; they were held to somax's numbers until the port was done. sesmax is now the standard, and somax is only history.

### The ocean reference gate

`packages/sesmax-ocean/tests/reference/make_reference.py` runs sesmax-ocean and writes reference arrays, and the `test_reference.py` files compare tendencies, end states and diagnostics with them to a relative 1e-12 in float64, on arrays and on located fields. A refactor (a restyle, a rename) must leave them passing untouched. A change that moves a number on purpose regenerates the families it moves (`uv run python packages/sesmax-ocean/tests/reference/make_reference.py <family>`), commits the `.npz` files, and says in its PR which numbers moved and why.

### The public API

- Export a public name from its module's `__all__` and from the package's `__init__.py` (import and `__all__`); both stay sorted (ruff's `RUF022` and `test_all_is_sorted_and_unique` agree on the order).
- A new public module declares a sorted `__all__`, joins `SUBMODULES` in its package's `tests/test_public_api.py`, and gets its own page in `docs/api/` (a `::: sesmax_core.<module>` block), a `nav` entry in `mkdocs.yml` and a row in `docs/api/index.md`.
- Run `uv run poe capabilities` after any public API change.
- Link prose to the API by the **top-level** name (``[`Name`](xref:api#sesmax_core.Name)``), see "Documentation".

## Python

Python 3.12+, `from __future__ import annotations` in every module,
type hints on every public function, `X | None` over `Optional`, specific
exceptions with `raise … from …`, Google-style docstrings, pure functions
with side effects isolated and explicit.
