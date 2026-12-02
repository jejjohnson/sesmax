<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../docs/assets/packages/sesmax-ocean/logo-dark.svg">
  <img alt="sesmax-ocean" src="../../docs/assets/packages/sesmax-ocean/logo-light.svg" width="412">
</picture>

**Simple ocean models in JAX: quasi-geostrophic, shallow-water and spherical models on [`sesmax-core`](../sesmax-core/README.md) and [`gridax`](https://github.com/jejjohnson/gridax).**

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
📚 [API reference](https://jejjohnson.github.io/sesmax/reference/) ·
🧭 [Design](https://jejjohnson.github.io/sesmax/sesmax-ocean/)

</div>

---

The models and their run configs come from [somax](https://github.com/jejjohnson/somax) (commit `9cb19b3`), and each one reproduces somax's numbers to round-off, up to the fixes since, which the API pages list. The design and the gates of the move are in [the ocean design page](https://jejjohnson.github.io/sesmax/sesmax-ocean/).

## 🧱 What is here

| Module | Names | What it does |
|---|---|---|
| `sesmax_ocean.qg` | `BarotropicQG`, `BaroclinicQG`, `ReparameterizedQG` | Quasi-geostrophic models, one layer or several; the last is shallow water projected onto geostrophic balance |
| `sesmax_ocean.swm` | `NonlinearShallowWater2D`, `MultilayerShallowWater2D` | Shallow-water models, one layer or several |
| `sesmax_ocean.spherical` | `SphericalSWM`, `SphericalQG` | Shallow water and QG on a latitude band of the sphere |
| `sesmax_ocean.scenarios` | `SCENARIOS`, `MODELS`, `build_ocean_run`, `check_compatible` | What to simulate, and which models go with it |
| `sesmax_ocean.resolution` | `check_munk_width`, `check_stommel_width`, `check_deformation_radius`, `check_equatorial_deformation_radius` | Does the grid span the boundary layers and the deformation radius? |
| `sesmax_ocean.checks` | `check_pv_inversion`, `check_static_stability` | Is the inversion sound, and are the layers stable? |
| `sesmax_ocean.eval` | `compute_eval_metrics` and the metrics it picks from | Numbers about one state, with no truth to compare with |
| `sesmax_ocean.basins` (`[data]`) | `BASINS`, `placeholder_bundle`, `write_bundle` | The mask, depth and wind of a real basin, as a Zarr store |
| `sesmax_ocean.forcing` | `ssh_geostrophic`, `sss_coastal`, `sst_frontal`, `geostrophic_currents` | Reduced-order forcings for one ocean field each |

## 📥 Install

The package is not on PyPI. Install it from a clone, with [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/jejjohnson/sesmax.git
cd sesmax
uv sync --package sesmax-ocean
```

## 🚀 Quickstart

```python
import jax.numpy as jnp
from sesmax_ocean.eval import compute_eval_metrics
from sesmax_ocean.qg import BarotropicQG, BarotropicQGState

# a wind-driven double gyre, from rest
model = BarotropicQG.create(
    nx=64, ny=64, lateral_viscosity=500.0, bottom_drag=1e-7, wind_amplitude=1e-11
)
rest = BarotropicQGState(q=jnp.zeros((model.grid.Ny, model.grid.Nx)))

# one day of hourly steps
solution = model.integrate(rest, t0=0.0, t1=86400.0, dt=3600.0)
state = BarotropicQGState(q=solution.ys.q[-1])
metrics = compute_eval_metrics(model, state)
```

## 🏃 Run a config

The package registers its models as a component, so [`sesmax-experiment`](../sesmax-experiment/README.md) runs them from a file. Eight are in [`configs/`](configs), each with a `debug` block that makes it small and short:

| Config | Model | Cells | Time |
|---|---|---|---|
| `doublegyre_bt_qg` | `barotropic_qg` | 64² | 1 year |
| `doublegyre_bt_qg_nondim` | `barotropic_qg`, from dimensionless numbers | 64² | 20 crossings |
| `doublegyre_bt_qg_hires` | `barotropic_qg` | 256² | 5 years |
| `spinup_bc_qg` | `multilayer_qg`, 3 layers | 128² | 3 years |
| `doublegyre_bc_qg` | `multilayer_qg`, 3 layers, from the spinup | 128² | 1 year |
| `doublegyre_bc_qg_hires` | `multilayer_qg`, 3 layers | 256² | 5 years |
| `doublegyre_swm_hires` | `multilayer_nonlinear_swm`, 3 layers | 256² | 5 years |
| `swm_jet` | `multilayer_nonlinear_swm`, 2 layers | 64² | 30 days |

```bash
uv sync
uv run sesmax-experiment list-scenarios
uv run sesmax-experiment simulate --debug --config packages/sesmax-ocean/configs/swm_jet.yaml --output-dir runs/swm_jet
uv run sesmax-experiment spinup --config packages/sesmax-ocean/configs/spinup_bc_qg.yaml --output-dir runs/spinup
uv run sesmax-experiment restart --config packages/sesmax-ocean/configs/doublegyre_bc_qg.yaml --from runs/spinup/final_state.zarr --output-dir runs/bc_qg
```

## 🗺️ Basin data

`sesmax-ocean data` builds and fetches the bundles of four basins with [DVC](https://dvc.org), from a remote of your own. A bundle is a placeholder with the layout of the real one, and no scenario reads it yet ([sesmax#115](https://github.com/jejjohnson/sesmax/issues/115)). `dvc.yaml` has the stages, with those of four reference runs, so the commands run in this directory:

```bash
uv pip install dvc
sesmax-ocean data status
sesmax-ocean data init s3://<bucket>/<key>
sesmax-ocean data build med_sea --push
sesmax-ocean data fetch gulf_stream
dvc repro simulate-bc-qg
```

## 📄 License

MIT. See [LICENSE](LICENSE).
