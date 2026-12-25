<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../docs/assets/packages/sesmax-ocean/logo-dark.svg">
  <img alt="sesmax-ocean" src="../../docs/assets/packages/sesmax-ocean/logo-light.svg" width="412">
</picture>

**Simple ocean models for JAX: quasi-geostrophic, shallow-water and spherical models, with their scenarios and checks, on [`sesmax-core`](../sesmax-core/README.md), [`gridax`](https://github.com/jejjohnson/gridax), [`gaussx-linalg`](https://github.com/jejjohnson/gaussx), [`geophysix`](https://github.com/jejjohnson/geophysix) and [`diagnostix`](https://github.com/jejjohnson/diagnostix).**

[![Tests](https://github.com/jejjohnson/sesmax/actions/workflows/ci.yml/badge.svg)](https://github.com/jejjohnson/sesmax/actions/workflows/ci.yml)
[![Lint](https://github.com/jejjohnson/sesmax/actions/workflows/lint.yml/badge.svg)](https://github.com/jejjohnson/sesmax/actions/workflows/lint.yml)
[![Type Check](https://github.com/jejjohnson/sesmax/actions/workflows/typecheck.yml/badge.svg)](https://github.com/jejjohnson/sesmax/actions/workflows/typecheck.yml)
[![Docs](https://github.com/jejjohnson/sesmax/actions/workflows/pages.yml/badge.svg)](https://jejjohnson.github.io/sesmax/)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-brightgreen?logo=pre-commit)](https://pre-commit.com/)

📖 [Documentation](https://jejjohnson.github.io/sesmax/) ·
📓 [Tutorials](https://jejjohnson.github.io/sesmax/step18-barotropic-qg/) ·
📚 [API reference](https://jejjohnson.github.io/sesmax/reference/) ·
🗂️ [Capability index](https://jejjohnson.github.io/sesmax/reference/capabilities/) ·
🧭 [Design](https://jejjohnson.github.io/sesmax/sesmax-ocean/)

</div>

---

A map of the sea surface between altimeter tracks, or a forecast of where a current goes next, needs a model of how the ocean moves, and an assimilation runs that model hundreds of times and differentiates through it. So the model has to be cheap, differentiable, and honest about what it leaves out. sesmax-ocean is a ladder of such models, each one the same fluid with one kind of motion assumed away. The lowest is barotropic quasi-geostrophy, in which one scalar, the potential vorticity $`q`$, carries the whole flow,

```math
\partial_t q + J(\psi, q + \beta y) = \tau_0 F(y) - \kappa \nabla^2 \psi + \nu \nabla^2 q
```

where $`\nabla^2 \psi = q`$ gives the streamfunction $`\psi`$, $`J(a, b) = \partial_x a \partial_y b - \partial_y a \partial_x b`$ is the Jacobian, $`\beta`$ is the planetary gradient of the Coriolis parameter, $`\tau_0 F(y)`$ is the curl of the wind stress, $`\kappa`$ is a linear bottom drag and $`\nu`$ a lateral viscosity, all on an Arakawa C-grid. The other models add layers, gravity waves or the curvature of the sphere to this one, and all of them share one contract, so the same assimilation code runs on any of them.

```python
# Shapes: Ny = Nx = 34 cells with the ghost ring
# (spec as in the quickstart below)

# today (sesmax-ocean)
# the model and q_0 for a named scenario
run = build_ocean_run(spec)
# today (sesmax-core)
# q: → (1, Ny, Nx)
solution = run.model.integrate(run.state0, t0=0.0, t1=28800.0, dt=3600.0)
# today (sesmax-ocean)
# q_T
# q: → (Ny, Nx)
final = BarotropicQGState(potential_vorticity=solution.ys.potential_vorticity[-1])
# today (sesmax-ocean)
# E, Z and ‖∇²ψ − q‖ / ‖q‖
metrics = compute_eval_metrics(run.model, final)
```

Most of the numerics belongs to other libraries, and this package composes them. Every model is a [`sesmax-core`](../sesmax-core/README.md) `Model`, so it integrates with [`diffrax`](https://github.com/patrick-kidger/diffrax) and is an [`equinox`](https://github.com/patrick-kidger/equinox) module, and its right-hand side is a sum of core terms (`model.terms`) with the viscosity and drag as `Parameterization`s of `sesmax-param`. The grids, masks and C-grid operators are [`gridax`](https://github.com/jejjohnson/gridax), the elliptic inversion on the sphere is a [`gaussx-linalg`](https://github.com/jejjohnson/gaussx) solve, the Coriolis parameter and the radius of the Earth are [`geophysix`](https://github.com/jejjohnson/geophysix), and the scores of physical balance are [`diagnostix`](https://github.com/jejjohnson/diagnostix). The models and their run configs come from [somax](https://github.com/jejjohnson/somax) (commit `9cb19b3`), and each one reproduces somax's numbers to round-off, up to the fixes since, which the API pages list.

## 🌟 Highlights

- 🪜 **A ladder of seven models**: `BarotropicQG`, `BaroclinicQG` and `ReparameterizedQG` (quasi-geostrophy), `NonlinearShallowWater2D` and `MultilayerShallowWater2D` (shallow water), `SphericalQG` and `SphericalSWM` (a latitude band of the sphere), so we can take the lowest one that still has the motion a question is about.
- ➕ **Models as sums of terms**: each model's right-hand side is `model.terms`, with the wind, `LateralViscosity`, `BottomDrag` and `VorticityDrag` as separate terms, so a drag law is a term to swap and not a new model.
- 🧭 **Scenarios apart from models**: a scenario is a geometry, constants, forcing and a starting state, `check_compatible` says which models go with it, and `build_ocean_run` builds both from the blocks of a run spec, on the grid or the mesh its `discretization` block gives.
- 🔺 **A coast without steps**: `BarotropicMeshQG` and `BaroclinicMeshQG` run quasi-geostrophy, in one layer or several, on triangles that follow a coastline and its islands, with [meshax](https://github.com/jejjohnson/meshax). `coastlines` draws the lines from a depth and `basin_mesh` makes the triangles.
- 📏 **Does the grid resolve it?**: `check_munk_width`, `check_stommel_width`, `check_deformation_radius` and `check_equatorial_deformation_radius` compare the grid with the boundary layers and the deformation radius, and `check_pv_inversion` and `check_static_stability` test the inversion and the layers.
- 📈 **Metrics with no truth needed**: `compute_eval_metrics` returns the energy, enstrophy, divergence and balance residuals of one state, and the three balance scores are `diagnostix`'s, called on the model's own grid.
- 🌊 **Forcing presets**: `ssh_geostrophic`, `sss_coastal`, `sst_frontal` and `geostrophic_currents` build a `sesmax-param` basis forcing for one ocean field each.
- 🧪 **Runs from a file**: the package registers its models as a component, so [`sesmax-experiment`](../sesmax-experiment/README.md) runs the configs in [`configs/`](configs) with `simulate`, `spinup` and `restart`.

## 📐 Seven models, one contract

Every model is a state, a tendency, boundary conditions and diagnostics, and each step up the ladder adds one piece of physics and a cost.

| Model | State | Keeps | Leaves out |
|---|---|---|---|
| `BarotropicQG` | $`q`$ | Rossby waves, gyres, a western boundary current | eddies from baroclinic instability |
| `BaroclinicQG` | $`q_k`$ per layer | baroclinic instability | gravity waves, fronts |
| `ReparameterizedQG` | $`h, u, v`$ per layer | shallow water projected onto geostrophic balance | gravity waves, by the projection |
| `NonlinearShallowWater2D` | $`h, u, v`$ | gravity and Kelvin waves | vertical structure |
| `MultilayerShallowWater2D` | $`h_k, u_k, v_k`$ | fronts, large changes of thickness | mixing between layers |
| `SphericalQG` | $`q`$ | the full Coriolis parameter on a band | gravity waves |
| `SphericalSWM` | $`h, u, v`$ | the same, with waves | the poles, which are walls |

The layered quasi-geostrophic models couple their layers through the stretching of the interfaces, and the inversion decouples into one Helmholtz problem per vertical mode,

```math
\left( \nabla^2 - f_0^2 \lambda_m \right) \tilde\psi_m = \tilde q_m
```

where $`f_0`$ is the Coriolis parameter, $`\lambda_m \geq 0`$ are the eigenvalues of the matrix that couples the layers, and $`\tilde q_m`$ and $`\tilde\psi_m`$ are the potential vorticity and the streamfunction in mode $`m`$. The shallow-water models carry the thickness instead, with a mass equation per layer,

```math
\partial_t h + \nabla \cdot (h \mathbf{u}) = 0
```

where $`h`$ is the thickness and $`\mathbf{u} = (u, v)`$ the velocity. Gravity waves travel at $`\sqrt{g H}`$, which sets the time step, while quasi-geostrophy has none and pays an elliptic solve per evaluation. The [design page](https://jejjohnson.github.io/sesmax/sesmax-ocean/) derives each model and says which one to use for which question.

## 📥 Install

sesmax-ocean is not on PyPI; it is installed from this repository with [uv](https://docs.astral.sh/uv/). It needs Python 3.12 or newer and brings in `sesmax-core`, `sesmax-param`, JAX, Equinox, paramax, gridax, gaussx-linalg, geophysix and diagnostix.

The libraries of the stack pin each other at different git tags, so a plain `pip install` or `uv pip install` of the git URL stops at a conflict (on gaussx today). In your project, name the sources and copy the `override-dependencies` list of the [workspace `pyproject.toml`](../../pyproject.toml), which holds one tag for each:

```toml
[project]
dependencies = ["sesmax-ocean"]

[tool.uv]
override-dependencies = [
    # copy the list from sesmax's root pyproject.toml
]

[tool.uv.sources]
sesmax-ocean = { git = "https://github.com/jejjohnson/sesmax.git", subdirectory = "packages/sesmax-ocean" }
sesmax-core = { git = "https://github.com/jejjohnson/sesmax.git", subdirectory = "packages/sesmax-core" }
sesmax-param = { git = "https://github.com/jejjohnson/sesmax.git", subdirectory = "packages/sesmax-param" }
```

The extra `mesh` adds meshax, SciPy and contourpy, for `BarotropicMeshQG`, `BaroclinicMeshQG` and `sesmax_ocean.meshes`. The extra `data` adds cyclopts, loguru, xarray and zarr for `sesmax_ocean.basins` and the `sesmax-ocean data` command; write `sesmax-ocean[data,mesh]` in the dependencies above to use both. To work on the package itself, a clone needs no overrides:

```bash
git clone https://github.com/jejjohnson/sesmax.git
cd sesmax
uv sync --package sesmax-ocean
```

## 🌊 Quickstart: a wind-driven double gyre

A square basin of 1000 km is at rest, and a wind whose stress curl is $`\tau_0 F(y)`$ starts to drive it. The state is the potential vorticity $`q`$ on a grid of $`32 \times 32`$ cells with a ghost ring, so $`N_y = N_x = 34`$. The scenario `double_gyre` fixes the geometry and the wind, the model `barotropic_qg` is the equation above with $`\nu = 500`$ m² s⁻¹, and the run is eight hourly steps of a fixed-step solver. We then ask for the reference-free metrics of the last state: the kinetic energy $`E = \frac{1}{2} \int \vert \nabla \psi \vert^2`$ and the enstrophy $`Z = \frac{1}{2} \int q^2`$, which the model reports as invariants, and the relative residual of the inversion, $`\Vert \nabla^2 \psi - q \Vert / \Vert q \Vert`$.

```python
import jax

from sesmax_ocean.eval import compute_eval_metrics
from sesmax_ocean.qg import BarotropicQGState
from sesmax_ocean.scenarios import build_ocean_run

jax.config.update("jax_enable_x64", True)

# Shapes: Ny = Nx = 34 cells with the ghost ring; T = 8 hourly steps

# the double gyre of a 1000 km basin, on the barotropic QG model
spec = {
    "scenario": {
        "name": "double_gyre",
        "grid": {"Lx": 1e6, "Ly": 1e6},
        "forcing": {"wind_amplitude": 1e-11},
    },
    "model": {"name": "barotropic_qg", "params": {"lateral_viscosity": 500.0}},
    "discretization": {"kind": "grid", "nx": 32, "ny": 32},
}
# today (sesmax-ocean)
# the model and q_0 = 0, a basin at rest
run = build_ocean_run(spec)

# today (sesmax-core)
# ∂ₜq + J(ψ, q + βy) = τ₀ F(y) − κ∇²ψ + ν∇²q, with ∇²ψ = q
# the solution keeps the last state only
# q: → (1, Ny, Nx)
solution = run.model.integrate(run.state0, t0=0.0, t1=28800.0, dt=3600.0)
# today (sesmax-ocean)
# q_T
# q: → (Ny, Nx)
final = BarotropicQGState(potential_vorticity=solution.ys.potential_vorticity[-1])

# today (sesmax-ocean)
# E = ½ ∑ |∇ψ|², Z = ½ ∑ q², and ‖∇²ψ − q‖ / ‖q‖
metrics = compute_eval_metrics(run.model, final)
print({name: f"{value:.3g}" for name, value in metrics.items()})
```

This prints `{'invariant_kinetic_energy': '3.58e+08', 'invariant_enstrophy': '0.0201', 'qg_balance_residual': '1.08e-14'}`: after eight hours the wind has put energy and vorticity into the basin, and the streamfunction inverts the vorticity to rounding error, since the residual is of the order of $`10^{-14}`$ in float64. The block runs in about twenty seconds on a CPU, most of it compiling. The run is not tied to this model: another model of the same scenario is another `model` block (`multilayer_nonlinear_swm` also needs a `stratification` block with `H` and `g_prime`, and its state is `thickness`, `zonal_velocity` and `meridional_velocity` rather than `potential_vorticity`), `check_compatible` tells us beforehand whether a pair goes together, and `jax.grad` reaches the viscosity, the drag and the wind amplitude through the run, as the [QG double-gyre notebook](https://jejjohnson.github.io/sesmax/step18-barotropic-qg/) shows.

## 🔬 What else is in the box

Every name below is public in the module named beside it. The [capability index](https://jejjohnson.github.io/sesmax/reference/capabilities/) lists all of them, together with the ones in the libraries underneath.

| Module | Symbols | Notes |
|---|---|---|
| `sesmax_ocean.qg` | `BarotropicQG`, `BaroclinicQG`, `ReparameterizedQG`, `BarotropicMeshQG` and `BaroclinicMeshQG` (`[mesh]`), `EnergyBudget`, `spectral_energy_budget` | Quasi-geostrophic models, one layer or several; the third is shallow water projected onto geostrophic balance; each has `…State`, `…Params`, `…PhysConsts` and `…Diagnostics` classes |
| `sesmax_ocean.swm` | `NonlinearShallowWater2D`, `MultilayerShallowWater2D` | Shallow-water models, one layer or several |
| `sesmax_ocean.spherical` | `SphericalSWM`, `SphericalQG` | Shallow water and QG on a latitude band of the sphere |
| `sesmax_ocean.terms` | `LateralViscosity`, `BottomDrag`, `VorticityDrag` | The viscosity and the drag of the models, as terms |
| `sesmax_ocean.scenarios` | `Scenario`, `Geometry`, `Constants`, `ForcingFields`, `InitialCondition`, `build_scenario`, `get_scenario`, `build_ocean_run`, `check_compatible`, `compatible_models`, `get_model`, `IncompatiblePairError` | What to simulate, and which models go with it; the dicts `SCENARIOS` and `MODELS` hold the entries by name |
| `sesmax_ocean.meshes` (`[mesh]`) | `basin_mesh`, `coastlines` | The sea inside a coastline as triangles, finer near the coast if asked; the coastline and islands of a depth |
| `sesmax_ocean.initial_conditions` | `at_rest`, `zonal_jet`, `gaussian_blob`, `random_vorticity`, `geostrophic_balance`, `add_random_noise` | Starting states and test cases (the module also has `flat`, `gaussian_mountain`, `step_function` and `uniform_westerly`) |
| `sesmax_ocean.resolution` | `check_munk_width`, `check_stommel_width`, `check_deformation_radius`, `check_equatorial_deformation_radius`, `AssertionFailedError` | Does the grid span the boundary layers and the deformation radius? |
| `sesmax_ocean.checks` | `check_pv_inversion`, `check_static_stability` | Is the inversion sound, and are the layers stable? |
| `sesmax_ocean.eval` | `compute_eval_metrics`, `kinetic_energy`, `total_enstrophy`, `rms_divergence`, `geostrophic_imbalance`, `qg_balance_residual` | Numbers about one state, with no truth to compare with |
| `sesmax_ocean.observables`, `sesmax_ocean.priors` | `ocean_observables`; `ocean_priors` | What the component registers for an experiment: sea-surface height and surface velocity as located fields, and a Gaussian prior of the initial state |
| `sesmax_ocean.regrid` | `regrid_state` | A state on a finer grid, so a coarse spin-up starts a fine run (`restart --regrid`) |
| `sesmax_ocean.basins` (`[data]`) | `Basin`, `placeholder_bundle`, `read_bundle`, `write_bundle`, `bundle_covariates` | The mask, depth and wind of a real basin, as a Zarr store |
| `sesmax_ocean.forcing` | `ssh_geostrophic`, `sss_coastal`, `sst_frontal`, `geostrophic_currents` | Reduced-order forcings for one ocean field each |

### 🏃 Run a config

The package registers its models as a component, so [`sesmax-experiment`](../sesmax-experiment/README.md) runs them from a file. Twelve configs are in [`configs/`](configs), each with a `debug` block that makes it small and short:

| Config | Model | Cells | Time |
|---|---|---|---|
| `doublegyre_bt_qg` | `barotropic_qg` | 64² | 1 year |
| `doublegyre_bt_qg_mesh` | `barotropic_qg` on a mesh | edges of 20 and 40 km | 90 days |
| `doublegyre_bt_qg_nondim` | `barotropic_qg`, from dimensionless numbers | 64² | 20 crossings |
| `doublegyre_bt_qg_hires` | `barotropic_qg` | 256² | 5 years |
| `decaying_turbulence_bt_qg` | `barotropic_qg` with $`\beta = 0`$, from a random vorticity | 64² | 100 days |
| `spinup_bc_qg` | `multilayer_qg`, 3 layers, with Arakawa's Jacobian | 128² | 3 years |
| `doublegyre_bc_qg` | `multilayer_qg`, 3 layers, from the spinup, with Arakawa's Jacobian | 128² | 1 year |
| `doublegyre_bc_qg_weno` | the same with WENO advection of the potential vorticity | 128² | 1 year |
| `doublegyre_bc_qg_hires` | `multilayer_qg`, 3 layers | 256² | 5 years |
| `doublegyre_swm_hires` | `multilayer_nonlinear_swm`, 3 layers | 256² | 5 years |
| `swm_jet` | `multilayer_nonlinear_swm`, 2 layers | 64² | 30 days |
| `north_atlantic_bc_qg` | `multilayer_qg`, 3 layers, inside the real coast and under the real mean wind | 256² | 1 year |
| `north_atlantic_bc_qg_mesh` | the same on a mesh, whose coast is the 250 m isobath as a line | edges of 15 and 30 km | 1 year |
| `gulf_stream_bc_qg` | `multilayer_qg`, 3 layers, in a closed box around the real Gulf Stream region | 256 × 128 | 1 year |
| `gulf_stream_bc_qg_mesh` | the same on a mesh | edges of 12 and 24 km | 1 year |
| `med_sea_bc_qg` | `multilayer_qg`, 3 layers, inside the 100 m isobath of the Mediterranean | 128 × 64 | 1 year |
| `med_sea_bc_qg_mesh` | the same on a mesh | edges of 10 and 20 km | 1 year |
| `southern_ocean_swm` | `spherical_swm`, 1 layer over the real bottom, all the way round | 360 × 90 | 90 days |

```bash
uv sync
uv run sesmax-experiment list-scenarios
uv run sesmax-experiment simulate --debug --config packages/sesmax-ocean/configs/swm_jet.yaml --output-dir runs/swm_jet
uv run sesmax-experiment spinup --config packages/sesmax-ocean/configs/spinup_bc_qg.yaml --output-dir runs/spinup
uv run sesmax-experiment restart --config packages/sesmax-ocean/configs/doublegyre_bc_qg.yaml --from runs/spinup/final_state.zarr --output-dir runs/bc_qg
```

### 🗺️ Basin data

`sesmax-ocean data` builds and fetches the bundles of four basins with [DVC](https://dvc.org), from a remote of your own. All four are real: the coast and depths of ETOPO1 and the mean wind stress of ten years of QuikSCAT, which `scripts/real_basin.py` downloads with no account and [geotoolz](https://github.com/jejjohnson/geotoolz) puts on the grid. `sesmax-ocean data write <basin>` puts a placeholder in place of the bundle without the network, with the layout of a real bundle and made-up coasts, depths and wind. `dvc.yaml` has the stages, with those of four reference runs, so the commands run in this directory:

```bash
uv pip install 'dvc[azure]'
sesmax-ocean data status
sesmax-ocean data init azure://<container>/<path>   # or s3://, gs://, gdrive://, with that extra of dvc
sesmax-ocean data build med_sea --push
sesmax-ocean data fetch gulf_stream
dvc repro simulate-bc-qg
```

`dvc.lock` records the results of the stages, so a checkout with access to the remote downloads them instead of running them again. The spinup takes the longest:

```bash
dvc pull spinup-bc-qg
sesmax-experiment restart --config configs/doublegyre_bc_qg.yaml --from data/spinup/bc_qg/final_state.zarr --output-dir runs/bc_qg
```

After `dvc repro` runs a stage again, `dvc push` stores its result, and the commit of `dvc.lock` is what tells others about it. `dvc push` never deletes the older ones.

On Azure, `data init` needs no URL. It reads the container and your folder in it from the environment, and DVC reads the account and the token (`.env.example` lists the four variables; from the root, `set -a; . ./.env; set +a` exports those of `.env`). Nothing about the storage goes into git. Each project has a folder of its own there:

```text
<container>/<your folder>/
├── geobench/        ← another project
└── sesmax/
    ├── README.md    ← what is here
    └── dvc/         ← DVC's store, named by checksum; do not edit
```

### 🌍 Run a real basin

[geotoolz](https://github.com/jejjohnson/geotoolz) makes a real bundle from GEBCO depths and ERA5 wind (`xrops.ocn.build_basin_bundle`), and the scenarios `gulf_stream`, `med_sea`, `north_atlantic` and `southern_ocean` run on it. The bundle fixes the grid, the coast, the seabed and the wind, and $`f_0`$ and $`\beta`$ on a plane:

```yaml
scenario:
  name: gulf_stream
  grid:
    bundle: gulf_stream.zarr  # data/basin/gulf_stream.zarr unless given
model:
  name: nonlinear_swm
  params: {bc: wall, lateral_viscosity: 1000.0, bottom_drag: 1.0e-06}
timestepping: {t0: 0.0, t1: 432000.0, dt: 15.0, save_interval: 86400.0}
output: {write_snapshots: true}
```

The shallow-water models (`nonlinear_swm`, `multilayer_nonlinear_swm`, `spherical_swm`) run over the depths of the bundle, and the deepest water sets their stable step: with 30 s in place of 15 s this run grows a checkerboard of 3 m over the deepest cells, 6 km down, because the default solver slowly amplifies the shortest gravity waves near its limit. The Mediterranean needs 30 s, because 60 s grows 10 cm of it in 20 days. Where the water is no deeper than its upper layers together, `multilayer_nonlinear_swm` lets the layers under them thin out: on a shelf 20 m deep, layers of 400, 1100 and 4900 m become 17, 2 and 1 m. `thin_layers: {thickness: 10.0, contact_depth: 20.0, friction: 0.001}` under `model.params` sets how (`sesmax_ocean.swm.ThinLayers`). The other models have a flat bottom and refuse the depths, unless the run says `bottom: flat` under `grid`: the models of one layer then take the mean depth of the basin, and the layered models the depths of their layers. `multilayer_qg` holds its streamfunction at zero along the coast, so no water crosses it. It has no shelves, so `coast_depth: 250.0` under `grid` moves the coast out to the 250 m isobath. The other quasi-geostrophic models do not see the coast, and warn of that.

## 📓 Tutorials

| # | Tutorial | What it shows |
|---|---|---|
| 1 | [Rotating flows](https://jejjohnson.github.io/sesmax/rotating-flows/) | The guide to the series: balance, and the two families of models |
| 2 | [Step 17: the double gyre, with gravity waves](https://jejjohnson.github.io/sesmax/step17-shallow-water-2d/) | `NonlinearShallowWater2D` spun up under a wind |
| 3 | [Step 18: the double gyre, without them](https://jejjohnson.github.io/sesmax/step18-barotropic-qg/) | `BarotropicQG`, the Munk-width check, the conserved energy, and the gradient of a run |

## 📖 Documentation

- **[Documentation](https://jejjohnson.github.io/sesmax/)**: the home page, the guides and the executed notebooks.
- **[API reference](https://jejjohnson.github.io/sesmax/reference/)**: one page per public module, generated from the docstrings, with the ocean pages from the QG models to the forcing presets.
- **[Capability index](https://jejjohnson.github.io/sesmax/reference/capabilities/)**: every public name once, with a one-line summary.
- **[Ocean design](https://jejjohnson.github.io/sesmax/sesmax-ocean/)**: the family of models from the Navier–Stokes equations down, their numerics on a C-grid, the API, what is available and what is open.

## 🧩 Ecosystem

sesmax-ocean is a component of the [sesmax workspace](https://github.com/jejjohnson/sesmax), in the GeoModels layer of the [GeoStack](https://github.com/jejjohnson/geostack). It owns the ocean models, their scenarios and configs, the resolution checks and the forcing presets, and composes the rest in:

| Concern | Owner |
|---|---|
| State types, the term algebra, forcing, rollouts and the `Model` contract | [`sesmax-core`](../sesmax-core/README.md) |
| Bases and priors of a forcing, and the `Parameterization` of a term | [`sesmax-param`](../sesmax-param/README.md) |
| Modules and filtered transforms | [`equinox`](https://github.com/patrick-kidger/equinox) |
| Time integration | [`diffrax`](https://github.com/patrick-kidger/diffrax) |
| Grids, masks, C-grid operators and the Poisson and Helmholtz solves | [`gridax`](https://github.com/jejjohnson/gridax) |
| The elliptic inversion on the sphere | [`gaussx-linalg`](https://github.com/jejjohnson/gaussx) |
| The Coriolis parameter and the radius of the Earth | [`geophysix`](https://github.com/jejjohnson/geophysix) |
| Scores of physical balance | [`diagnostix`](https://github.com/jejjohnson/diagnostix) |
| Constrained parameters | [`paramax`](https://github.com/danielward27/paramax) |

Imports point down the tiers: sesmax-ocean imports the core and `sesmax-param`, and the core imports no component. [`sesmax-experiment`](../sesmax-experiment/README.md) reaches the ocean only through the `sesmax.components` entry point, so it runs the models without importing them.

## 🌳 Repository layout

```
packages/sesmax-ocean/
├── src/sesmax_ocean/
│   ├── __init__.py    ← the version only
│   ├── qg.py          ← public modules, each re-exporting from _src/
│   ├── swm.py
│   ├── spherical.py
│   ├── scenarios.py
│   ├── …
│   └── _src/          ← the implementation
├── configs/           ← the run configs
├── tests/             ← one file or folder per module
└── dvc.yaml           ← the basin data stages
```

## ⚙️ Development

The commands run from the workspace root:

```bash
git clone https://github.com/jejjohnson/sesmax.git
cd sesmax
uv run poe install    # every package and dependency group, plus the pre-commit hooks
uv run poe test       # every test and doctest
uv run poe lint       # ruff on the whole repository
uv run poe typecheck  # ty on packages/*/src and scripts
```

[`AGENTS.md`](../../AGENTS.md) holds the rules for contributors and coding agents: the tiers, the contracts of a model, a term and a forcing, and the tests that enforce them.

## 🎓 References

- Arakawa (1966). [Computational design for long-term numerical integration of the equations of fluid motion: two-dimensional incompressible flow. Part I](https://doi.org/10.1016/0021-9991%2866%2990015-5). *Journal of Computational Physics* 1, 119–143.
- Holland (1978). [The role of mesoscale eddies in the general circulation of the ocean: numerical experiments using a wind-driven quasi-geostrophic model](https://doi.org/10.1175/1520-0485%281978%29008%3C0363%3ATROMEI%3E2.0.CO%3B2). *Journal of Physical Oceanography* 8, 363–392.
- Munk (1950). [On the wind-driven ocean circulation](https://doi.org/10.1175/1520-0469%281950%29007%3C0080%3AOTWDOC%3E2.0.CO%3B2). *Journal of Meteorology* 7, 80–93.
- Stommel (1948). [The westward intensification of wind-driven ocean currents](https://doi.org/10.1029/TR029i002p00202). *Transactions, American Geophysical Union* 29, 202–206.
- Thiry, Li, Roullet and Mémin (2024). [MQGeometry-1.0: a multi-layer quasi-geostrophic solver on non-rectangular geometries](https://doi.org/10.5194/gmd-17-1749-2024). *Geoscientific Model Development* 17, 1749–1764.
- Thiry et al. (2024). [A unified formulation of quasi-geostrophic and shallow water equations via projection](https://doi.org/10.1029/2024MS004510). *Journal of Advances in Modeling Earth Systems* 16.

## 📄 License

MIT. See [LICENSE](LICENSE).
