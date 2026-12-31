# API Reference

Each workspace package is imported by its own name. Everything listed in a package's `__all__` is importable from its top level:

```python
import sesmax_core
import sesmax_experiment
import sesmax_ocean
import sesmax_param
import sesmax_testing
```

The [capability index](capabilities.md) lists every public name on one page, with a one-line summary each.

## Modules

| Page | Contents |
|---|---|
| [Types and models](core.md) | `State`, `Params`, `PhysConsts`, `Diagnostics`; `frozen`, `as_parameter`, `trainable_mask`; `Model`, `TermModel`; `Accumulated`, `AccumulatedState` |
| [Terms](terms.md) | `Term`, `TermFn`, `Sum`, `Scaled`, `Compose`, `explicit`, `implicit`, `partition`, `build_diffrax_terms`, `OperatorTerm` |
| [Forcing](forcing.md) | `ForcingProtocol` and the constant and interpolated forcings; `ForcingTerm`, `add_to`, `add_vector_to`; `Covariates` |
| [Scales](scales.md) | `Scales`, `StateAffine`, `ScaledModel`, `TransformedModel` |
| [Layered fluids](gfd.md) | `StratificationProfile`, `ModalTransform`, `streamfunction_from_vorticity`, `pressure_from_divergence`, `pv_inversion`; `resolve_burger`, `burger_to_g_prime`, `resolve_burger_spherical` |
| [Vertical modes](vertical.md) | `build_coupling_matrix`, `decompose_vertical_modes`, `layer_to_mode`, `mode_to_layer`, `multilayer`, `barotropic_filter` |
| [Domains](domain.md) | `Domain`, `TimeDomain` |
| [Solvers](solvers.md) | `imex_solver`, `imex_stepsize_controller`, `stable_step` |
| [Training rollouts](train.md) | `rollout`, `rollout_loss`, `state_mse`, `ModelStep` |
| [Operators](operators.md) | `ModelOp`, `OperatorTerm` |
| [Data assimilation](da.md) (`[da]`) | `FilteraxDynamics`, `VardaxForwardModel`, `WindowOperator`, `state_to_vector`, `make_ensemble` |
| [Flows](flows.md) (`[flows]`) | `StateAffineBijection`, `to_flowjax`, `learned_prior` |
| [I/O](io.md) (`[xarray]`) | `state_to_dataset`, `dataset_to_state`, `snapshots_to_dataset`, `append_to_dataset`, `save_dataset`, `load_dataset`, `scales_attrs`, `transform_attrs`, `apply_scale_metadata`, `apply_layout`, `match_layout` |
| [Guards](guards.md) | `guard_finite`, `guard_positive`, `guard_ceiling` |
| [Fields](fields.md) | `each`, `map_fields`, `placed`, `values`, `is_field`, `tendency_of` |
| [Validation](validation.md) | `require_positive`, `require_non_negative`, `reject_derived_kwargs` |
| [Components](component.md) | `Component`, `BuiltRun`, `Layout`, `Labelled`, `Builder`, `Check` |

### sesmax-experiment

| Page | Contents |
|---|---|
| [Runs in chunks](experiment_run.md) | `run_chunks`, `Timeline`, `ChunkedRun`, `ChunkFrame`, `RunStopped`; the schedules `every_chunks`, `every_sim_seconds`, `every_wall_seconds`, `at_snapshots`; the stages `AdvanceChunk`, `RunMonitors` |
| [Monitors](experiment_monitor.md) | `Monitor`, `BaseMonitor`, `MonitorVerdict`, `ChunkInfo`, the built-in monitors, those of a fit with them (`HeldOutMonitor` ends one early), `default_monitors` |
| [Checkpointing](experiment_checkpoint.md) (`[checkpoint]`) | `SimulationCheckpointer` |
| [Run specs](experiment_sim.md) (`[sim]`) | `RunSpec` and its blocks, `load_yaml`, `dump_yaml`; `simulate`, `spinup`, `restart`, `open_run`, `SimulationResult`, `IntegrationDivergedError`; `build_run`, `timeline_of`; `Checkpointing`, `CheckpointStore`; `MetricWriter`, `TrackerWriter`; `check_cfl`, `check_bounded_metric`; `model_op`; the command `sesmax-experiment` |
| [Components](experiment_components.md) | `components`, `find_model` |
| [Maps from tracks](experiment_mapping.md) | `optimal_interpolation`, `fit_covariance`, `log_evidence`, `blend_windows`; `gridded_pulls`, `back_and_forth`, `back_and_forth_ensemble`, `Nudgeable`, `CovariancePull`, `pass_pulls`, `mean_correction`, `explained_by`, `correction_pattern`; `dynamic_interpolation`, `unresolved_covariance`, `drift_covariance`, `blend_places`; `broad_map`, `broad_system`, `broad_shapes`, `average_points`, `EddyError` |
| [Problems](experiment_problem.md) | `Window`, `Observations`, `Problem`, `Result`, `Method`, `Minimise`, `simulate`, `estimate`, `priors`, `Gaussian`, `OperatorGaussian`; `bilevel`, `BilevelResult`, `with_prior_std`, `misfit` |

### sesmax-param

| Page | Contents |
|---|---|
| [Bases](param_basis.md) | `SpatialBasis`, `TemporalBasis`, `BasisForcing`, `TransformedForcing`, `control_filter`, the vector versions; `ConstantInTime`, `FourierInTime`, `HatInTime`, `PiecewiseConstantInTime`, `GaussianWindowsInTime`, `CosineWindowsInTime`; `SumForcing`, `flux_series`, `wave_packet_forcing`, `wave_packet_covariance`, `wave_packet_statistics`, `packet_centers`; the `spatial_from_*` constructors, `tile_in_time`, `matern_spectral_density` |
| [Covariances](param_covariance.md) | `blended_covariance`, `drifting_covariance`, `equatorial_wave_covariance`, `inertia_gravity_covariance`, `rossby_wave_covariance` |
| [Forcing](param_forcing.md) | `WindStress2D`, `WindStress3D`, `WindCurl2D`, `bulk_wind_stress`, `wind_stress_tendency`, `SeasonalWindForcing` |
| [Model error](param_error.md) | `ModelError`, `bias` |
| [Model error in vardax](param_da.md) | `to_vardax`, `coloured` (needs vardax) |
| [Multiscale](param_multiscale.md) | `residual` |
| [Parameterizations](param_parameterizations.md) | `Parameterization`, `LinearDrag`, `QuadraticDrag`, `RayleighRelaxation`, `HarmonicDiffusion`, `BiharmonicDiffusion`, `Hyperviscosity`, `NeuralTendency`, `Smagorinsky`, `LearnedViscosity`, `OxidantLoss` |
| [Priors](param_priors.md) | `Gaussian`, `OperatorGaussian`, `WithPrior`, `with_prior`, `lognormal`, `priors`, `path_name` |

### sesmax-ocean

| Page | Contents |
|---|---|
| [QG models](ocean_qg.md) | `BarotropicQG`, `BarotropicMeshQG`, `BaroclinicQG`, `BaroclinicMeshQG`, with their state, parameter, constant and diagnostic classes; `BaroclinicQG.with_maps`, for a Coriolis parameter and a deformation radius of each place; `BackscatterQG`, which gives the eddies back the energy that the numerics take; `MixedLayerQG`, under a wind that feels the current and air that warms the surface; `OpenBaroclinicQG`, around a flow that crosses the edges; `PeriodicBaroclinicQG`, in a box that wraps around, on a sheared current; `SeaLevelQG`, which steps the sea level in blocks between maps, with one deformation radius or a map of it; `ReparameterizedQG` and its diagnostics |
| [Shallow-water models](ocean_swm.md) | `NonlinearShallowWater2D`, `MultilayerShallowWater2D`, with their state, parameter, constant and diagnostic classes |
| [Models on the sphere](ocean_spherical.md) | `SphericalSWM`, `SphericalQG`, with their state, parameter, constant and diagnostic classes |
| [Models as sums of terms](ocean_terms.md) | `LateralViscosity`, `BottomDrag`, `VorticityDrag` |
| [Scenarios](ocean_scenarios.md) | `SCENARIOS`, `MODELS`, `build_ocean_run`, `check_compatible` |
| [Meshes](ocean_meshes.md) | `basin_mesh`, `coastlines` |
| [Initial conditions](ocean_initial_conditions.md) | `at_rest`, `uniform_westerly`, `zonal_jet`, `gaussian_blob`, `step_function`, `random_vorticity`, `flat`, `gaussian_mountain`, `geostrophic_balance`, `add_random_noise` |
| [Basin data](ocean_basins.md) | `BASINS`, `placeholder_bundle`, `read_bundle`, `write_bundle` |
| [Model checks](ocean_checks.md) | `check_pv_inversion`, `check_static_stability` |
| [Errors](ocean_errors.md) | `SesmaxOceanError`, `ConfigurationError`, `UnknownNameError`, `GeometryError`, `PriorError`, `BundleError` |
| [Resolution checks](ocean_resolution.md) | `check_munk_width`, `check_stommel_width`, `check_deformation_radius`, `check_equatorial_deformation_radius`, `AssertionFailedError` |
| [Metrics](ocean_eval.md) | `rms_divergence`, `total_enstrophy`, `kinetic_energy`, `geostrophic_imbalance`, `qg_balance_residual`, `compute_eval_metrics` |
| [Observables](ocean_observables.md) | `ocean_observables` |
| [Regrid](ocean_regrid.md) | `regrid_state` |
| [Priors](ocean_priors.md) | `ocean_priors` |
| [Forcing presets](ocean_forcing.md) | `ssh_geostrophic`, `sss_coastal`, `sst_frontal`, `geostrophic_currents` |

### sesmax-testing

| Page | Contents |
|---|---|
| [Test problems](testing.md) | `Lorenz63`, `Lorenz96`, `Lorenz96t`; `LinearConvection1D`, `NonlinearConvection1D`, `Diffusion1D`, `Burgers1D` and their 2D versions; `Burgers2DTermModel`, `Burgers2DOp`; `IncompressibleNS2D`; `PoissonSolver2D`, `LaplaceSolver2D`, `HelmholtzSolver2D`; `LinearShallowWater1D`, `NonlinearShallowWater1D`, `LinearShallowWater2D`, `LinearSWM2DTermModel` and its terms; `gravity_wave_1d`, `inertial_oscillation_1d`, `geostrophic_adjustment_2d`; and their state, parameter and diagnostic classes |
| [Model checks](testing_checks.md) | `Case`, `Report`; `conservation`, `translation`, `boundary`, `contract`, `reference`, `store_reference`; `check_all`, `checks_for`, `run_id` |

## Package overview

::: sesmax_core
    options:
      members: false
      show_root_heading: false
      show_source: false
