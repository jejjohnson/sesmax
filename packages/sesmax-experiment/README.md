<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../docs/assets/packages/sesmax-experiment/logo-dark.svg">
  <img alt="sesmax-experiment" src="../../docs/assets/packages/sesmax-experiment/logo-light.svg" width="509">
</picture>

**What is done with a [sesmax](https://github.com/jejjohnson/sesmax) model, for JAX: runs in chunks with monitors and checkpoints, and estimates of its state, parameters and forcing from observations, on optimistix, argminax, filterax, vardax and pipekit.**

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
🗂️ [Capability index](https://jejjohnson.github.io/sesmax/reference/capabilities/) ·
🧭 [Design](https://jejjohnson.github.io/sesmax/sesmax-experiment/) ·
🏃 [Design of the run](https://jejjohnson.github.io/sesmax/sesmax-experiment-run/)

</div>

---

We have a model of the sea surface, a week of observations of it, and a wrong guess of everything else: the state at the start of the week, the wind, the drag. What we do next depends on which of these we believe, and the scripts for each case rarely share anything. sesmax-experiment treats all of them as one problem, written as a cost over the unknowns,

```math
\mathcal{J}(\mathbf{z}) = \frac{1}{2} \Vert \mathbf{z} - \boldsymbol{\mu}_z \Vert^2_{\boldsymbol{\Sigma}_z^{-1}} + \frac{1}{2} \sum_{t \leq T} \Vert \mathbf{y}_t - h_t(\mathbf{x}_t(\mathbf{z})) \Vert^2_{\boldsymbol{\Sigma}_\varepsilon^{-1}}
```

where $`\mathbf{z} \in \mathbb{R}^{D_z}`$ stacks whatever we call unknown (the initial state, parameters, forcing coefficients) with prior $`\mathcal{N}(\boldsymbol{\mu}_z, \boldsymbol{\Sigma}_z)`$, $`\mathbf{x}_t(\mathbf{z}) \in \mathbb{R}^{D_x}`$ is the model state at step $`t`$ of the window, $`h_t`$ is the observation operator, $`\mathbf{y}_t \in \mathbb{R}^{D_y}`$ are the observations and $`\boldsymbol{\Sigma}_\varepsilon \in \mathbb{R}^{D_y \times D_y}`$ is their error covariance. Simulating is the case with no unknowns. The same package runs a model for a long time, in chunks, with monitors that stop it when it goes wrong and checkpoints to restart from.

```python
# Shapes: D_x state; D_z unknowns; T steps in the window; D_y values per step
# (model, truth_model, background, truth_state, window, obs, unknowns and method
# as in the quickstart below)

# today (sesmax-experiment)
# z = (x_0, F), the unknowns and their priors
problem = Problem(
    model=model, state=background, window=window, observations=obs, unknowns=unknowns
)
# today (sesmax-experiment)
# ẑ = argmin 𝒥(z)
result = estimate(problem, method=method)
# today (sesmax-experiment)
# y = h(x(z_true)) + ε, then ẑ, and the error of ẑ against z_true
report = twin(
    truth_model, problem, method=method, key=jax.random.key(0), start=truth_state
)
```

Most of the numerics belongs to other libraries, and this package only composes them. A method is a minimiser from [`optimistix`](https://github.com/patrick-kidger/optimistix), so `Minimise(solver)` takes any of its solvers and `LeastSquares` its least-squares ones. The Gauss-Newton posterior and the degrees of freedom of a result are [`argminax`](https://github.com/jejjohnson/argminax), the outer gradient of a bilevel problem is its `hypergradient`, and the ensemble and variational methods call [`filterax`](https://github.com/jejjohnson/filterax) and [`vardax`](https://github.com/jejjohnson/vardax). The model is stepped with [`diffrax`](https://github.com/patrick-kidger/diffrax) through `sesmax-core`, the chunks of a run and the retries around a write are [`pipekit`](https://github.com/jejjohnson/pipekit) operators, and the scores of a twin are [`diagnostix`](https://github.com/jejjohnson/diagnostix). The package names no component of the Earth system: a component registers its models through `sesmax_core.component.Component`.

## 🌟 Highlights

- 🎯 **One problem, one verb**: a `Problem` names the unknowns by path (`"state"`, `"params.F"`, a leaf of a term) with a prior each, and `estimate` solves it, so the state, a parameter, a forcing or all of them together are one call.
- 🔀 **Methods that swap**: `Minimise` (any optimistix minimiser), `LeastSquares`, `Ensemble` (ensemble Kalman inversion or a latent filter of filterax) and `VariationalMethod` (vardax) take the same `Problem` and return the same `EstimateResult`.
- 📊 **An answer with its uncertainty**: a gradient method returns the Gauss-Newton posterior covariance in whitened coordinates and the degrees of freedom for signal, and `EstimateResult.diagnose` gives the cost ratio, the innovation statistics and the spread.
- 🧪 **Twin experiments**: `twin` makes a truth from another model, draws observations from it, estimates, and reports the error of the estimate and of the prior by unknown.
- 🛰️ **Observations in space and time**: `PointObservations` reads an observable of the model at places and times through `observation_operator`, in place of a matrix of ones and zeros.
- 🔁 **Bilevel problems**: `bilevel` learns the scale of a prior, set with `with_prior_std`, by the gradient of an outer loss such as the held-out `misfit` through the estimate.
- ⏱️ **Runs in chunks, watched**: `run_chunks` runs a model on a `Timeline` with pipekit stages between the chunks, and the monitors (non-finite values, energy growth, conservation drift, a wall-clock ceiling and more) can stop a run, resumably or not. The same monitors watch a fit with `CostMonitor`, `ExpectedCostMonitor` and `InnovationMonitor`.

## 📐 One problem, six jobs

Everything in the package is a way of building, solving or watching the problem of the equation above.

| Job | What is unknown | Names |
|---|---|---|
| Simulate | nothing | `simulate`, `run_chunks` |
| Estimate a state | $`\mathbf{x}_0`$ | `Problem`, `estimate`, `Minimise`, `VariationalMethod` |
| Estimate a parameter or a forcing | $`\boldsymbol{\theta}`$ or $`\mathbf{w}`$ | `Problem`, `estimate`, `Minimise`, `LeastSquares`, `Ensemble` |
| Estimate several at once | any of these together | the same, with more entries in `unknowns` |
| Test a method | any, against a known truth | `twin`, `TwinResult` |
| Tune a prior | the scales $`\boldsymbol{\nu}`$ of the cost | `bilevel`, `with_prior_std`, `misfit` |
| Run and watch | nothing | `run_chunks`, `Timeline`, the monitors, `RunSpec` |

Every method takes the whitened control $`\mathbf{w}`$, with $`\mathbf{z} = \boldsymbol{\mu}_z + \boldsymbol{\Sigma}_z^{1/2} \mathbf{w}`$, so the prior term is $`\frac{1}{2} \Vert \mathbf{w} \Vert^2`$ whatever the unknowns are. At the minimum the Gauss-Newton posterior covariance of $`\mathbf{w}`$ and the degrees of freedom for signal are

```math
\mathbf{P} = \left( \mathbf{I} + \mathbf{J}_r^\top \mathbf{J}_r \right)^{-1}
```

```math
d_s = D_z - \mathrm{tr}(\mathbf{P})
```

where $`\mathbf{J}_r \in \mathbb{R}^{N_y \times D_z}`$ is the Jacobian of the stacked misfits $`\mathbf{r}`$ (each $`\mathbf{y}_t - h_t(\mathbf{x}_t)`$ divided by the observation error) with respect to $`\mathbf{w}`$. An unknown may also be in other coordinates, through a `ControlMap` such as a reduced basis, and the observation operator is a composition $`h = m \circ \mathbf{L} \circ o`$ of what the model can show, a reading at places and times, and the instrument. The [design](https://jejjohnson.github.io/sesmax/sesmax-experiment/) derives all of this.

## 📥 Install

sesmax-experiment is not on PyPI; it is installed from this repository with [uv](https://docs.astral.sh/uv/). It needs Python 3.12 or newer and brings in `sesmax-core` and `sesmax-param`, JAX, Equinox, diffrax, paramax, optimistix, argminax, diagnostix, functax, integrix and pipekit (ops, cycle and experiment).

The libraries of the stack pin each other at different git tags, so a plain `pip install` or `uv pip install` of the git URL stops at a conflict. In your project, name the sources and copy the `override-dependencies` list of the [workspace `pyproject.toml`](../../pyproject.toml), which holds one tag for each:

```toml
[project]
dependencies = ["sesmax-experiment"]

[tool.uv]
override-dependencies = [
    # copy the list from sesmax's root pyproject.toml
]

[tool.uv.sources]
sesmax-experiment = { git = "https://github.com/jejjohnson/sesmax.git", subdirectory = "packages/sesmax-experiment" }
sesmax-core = { git = "https://github.com/jejjohnson/sesmax.git", subdirectory = "packages/sesmax-core" }
sesmax-param = { git = "https://github.com/jejjohnson/sesmax.git", subdirectory = "packages/sesmax-param" }
```

Four extras add the optional parts: `da` (filterax and vardax, for `Ensemble` and `VariationalMethod`), `checkpoint` (orbax, for `SimulationCheckpointer`), `sim` (cyclopts, loguru, PyYAML, xarray and zarr, for `sesmax_experiment.sim` and the command line) and `figures` (matplotlib and Pillow, for `sesmax-experiment draw`). An optional module used without its extra raises an `ImportError` that names it. To work on the package itself, a clone needs no overrides (see Development):

```bash
git clone https://github.com/jejjohnson/sesmax.git
cd sesmax
uv sync --package sesmax-experiment
```

## 🌀 Quickstart: twin experiment on Lorenz-96

Lorenz-96 has $`D_x = 40`$ variables with $`\partial_t x_k = (x_{k+1} - x_{k-2}) x_{k-1} - x_k + F`$. The truth has forcing $`F = 8`$ and we assimilate with a model that has $`F = 7`$, over a window of $`T = 20`$ steps of $`0.05`$. We observe every second variable, $`\mathbf{y}_t = \mathbf{H} \mathbf{x}_t + \boldsymbol{\varepsilon}_t`$ with $`\boldsymbol{\varepsilon}_t \sim \mathcal{N}(\mathbf{0}, \sigma_\varepsilon^2 \mathbf{I})`$ and $`\sigma_\varepsilon = 0.5`$. The unknowns are the initial state $`\mathbf{x}_0`$, with prior $`\mathcal{N}(\mathbf{x}_b, \mathbf{I})`$ around a background one draw from the truth, and the forcing $`F`$, with prior $`\mathcal{N}(7, 1)`$. `twin` draws the observations from the truth, so the values we pass in are placeholders. In the code, $`\mathbf{x}_{\text{true}}`$ is the true initial state, $`\boldsymbol{\eta} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})`$ the draw that gives the background $`\mathbf{x}_b = \mathbf{x}_{\text{true}} + \boldsymbol{\eta}`$, $`\mathbf{z}_{\text{true}}`$ the true unknowns and $`\hat{\mathbf{z}}`$ their estimate.

```python
import jax
import jax.numpy as jnp
import optimistix as optx

from sesmax_core.train import rollout
from sesmax_experiment.problem import (
    Gaussian,
    Minimise,
    Observations,
    Problem,
    TimeWindow,
    twin,
)
from sesmax_testing import L96State, Lorenz96

jax.config.update("jax_enable_x64", True)

# Shapes: D_x = 40 variables; T = 20 steps; D_y = 20 observed variables per step

# today (sesmax-testing)
# ∂ₜx_k = (x_{k+1} − x_{k−2}) x_{k−1} − x_k + F, with F = 8
truth_model = Lorenz96.create(F=8.0)
# today (sesmax-testing)
# the same model with the wrong forcing, F = 7
model = Lorenz96.create(F=7.0)

# today (sesmax-testing)
# x: → (D_x,)
start = L96State(x=8.0 + jnp.sin(jnp.arange(40.0)))
# today (sesmax-core)
# 400 steps of the true model, onto its attractor
# x: → (400, D_x)
spun = rollout(truth_model, start, dt=0.05, n_steps=400)
# today (sesmax-testing)
# x_true, the last state of the spin-up
# x: → (D_x,)
truth_state = L96State(x=spun.x[-1])
# η ~ 𝒩(0, I)
# → (D_x,)
noise = jax.random.normal(jax.random.key(1), (40,))
# today (sesmax-testing)
# x_b = x_true + η
# x: → (D_x,)
background = L96State(x=truth_state.x + noise)

# today (sesmax-experiment)
# t_n = n Δt, n = 1 … T
window = TimeWindow(dt=0.05, n_steps=20)
# today (sesmax-experiment)
# h(x) = every second variable, σ_ε = 0.5; `twin` draws the values
# values: → (T, D_y)
obs = Observations(
    values=jnp.zeros((20, 20)), std=0.5, operator=lambda state: state.x[::2]
)
# today (sesmax-experiment)
# x_0 ~ 𝒩(x_b, I)
state_prior = Gaussian(background, 1.0)
# today (sesmax-experiment)
# F ~ 𝒩(7, 1)
forcing_prior = Gaussian(7.0, 1.0)
# z = (x_0, F), each with its prior
unknowns = {"state": state_prior, "params.F": forcing_prior}
# today (sesmax-experiment)
problem = Problem(
    model=model,
    state=background,
    window=window,
    observations=obs,
    unknowns=unknowns,
)

# today (optimistix, sesmax-experiment)
# ẑ = argmin 𝒥(z), by BFGS
method = Minimise(optx.BFGS(rtol=1e-8, atol=1e-8))
# today (sesmax-experiment)
# y = h(x(z_true)) + ε, then ẑ, and the error of ẑ against z_true
report = twin(
    truth_model, problem, method=method, key=jax.random.key(0), start=truth_state
)

print(
    float(report.truth["params.F"]),
    round(float(report.result.estimate["params.F"]), 2),
    round(float(report.prior_rmse["state"]), 2),
    round(float(report.rmse["state"]), 2),
)
```

This prints `8.0 7.93 1.1 0.29`: the true $`F`$ and its estimate, then the RMS error of the state at the start of the window, for the background and for the estimate. The estimate of $`F`$ is 0.07 from the truth, found from 400 noisy values, and the error of the state at the start of the window fell from 1.1 to 0.29. On a CPU the block takes about half a minute, most of it compiling the window and its gradient. It runs in float64, because 4D-Var on a chaotic model loses digits in float32.

Nothing here is specific to Lorenz-96. A component's model, a forcing from `sesmax_param` as one of the unknowns, or `PointObservations` read through the model's observables change the `Problem` and leave `estimate` and `twin` as they are. Swapping `Minimise` for `LeastSquares` or `Ensemble` (which needs `[da]`) changes the method and leaves the problem. `VariationalMethod` (vardax's 4D-Var, also `[da]`) estimates the initial state only, so with it this problem drops `params.F` from its unknowns. The rest is in the [API reference](https://jejjohnson.github.io/sesmax/reference/) and the [design](https://jejjohnson.github.io/sesmax/sesmax-experiment/).

## ⏱️ A run in chunks

The other half of the package runs a model in chunks, with snapshots at a cadence and monitors between the chunks. Two time units of Lorenz-96 with a snapshot every 0.4 and a monitor that stops a run that blows up:

```python
import jax.numpy as jnp

from sesmax_experiment.monitor import NonFiniteMonitor
from sesmax_experiment.run import Timeline, run_chunks
from sesmax_testing import L96State, Lorenz96

# Shapes: D_x = 40 variables; 20 chunks of 0.1, a snapshot every 0.4

# today (sesmax-testing)
model = Lorenz96.create(F=8.0)
# today (sesmax-testing)
# x: → (D_x,)
state = L96State(x=jnp.linspace(-2.0, 2.0, 40))
# today (sesmax-experiment)
# chunks of 0.1 from t = 0 to 2, a snapshot at every fourth boundary
timeline = Timeline.build(0.0, 2.0, chunk=0.1, snapshot=0.4)
# today (sesmax-experiment)
# stops the run when a state stops being finite
monitor = NonFiniteMonitor()
# today (sesmax-experiment)
# one jitted chunk at a time, the monitors between chunks
run = run_chunks(model, state, timeline, dt=0.01, monitors=[monitor])
print([round(frame.info.t1, 1) for frame in run.snapshots])
```

This prints `[0.0, 0.4, 0.8, 1.2, 1.6, 2.0]`, the times of the snapshots. A stage is any pipekit operator. This one writes a checkpoint every five chunks, tries again once if the write fails, and lets the run go on if it fails twice:

```python
from pipekit_ops import Branch, Identity, Retry, Sink, Try

from sesmax_experiment.run import every_chunks

# (model and state as above)

# today (pipekit-ops)
# a stand-in for a checkpoint write
write = Sink(lambda frame: print("checkpoint at", frame.info.t1))
# today (pipekit-ops)
# two attempts on an OSError, one second apart
retried = Retry(write, attempts=2, base_delay=1.0, on=(OSError,))
# today (pipekit-ops)
# a write that still fails is skipped, and the run goes on
sturdy = Try(retried, Identity(), on=(OSError,))
# today (pipekit-ops, sesmax-experiment)
# the write runs after every fifth chunk
stage = Branch(every_chunks(5), sturdy)
# today (sesmax-experiment)
timeline = Timeline.build(0.0, 2.0, chunk=0.1)
# today (sesmax-experiment)
run = run_chunks(model, state, timeline, dt=0.01, stages=[stage])
```

### From a file

A run can also be described by a file. This one names a model of the testing component that `sesmax-core` registers; the component of a model is found by its name, so nothing here imports it:

```yaml
scenario:
  name: adjustment
  grid: {Lx: 1.0e6, Ly: 1.0e6}
  consts: {f0: 1.0e-4}
  initial_condition: {type: step, params: {amplitude: 1.0}}
model:
  name: linear_swm
  params: {H0: 100.0}
discretization: {kind: grid, nx: 32, ny: 32}
timestepping: {t0: 0.0, t1: 86400.0, dt: 100.0, save_interval: 21600.0}
```

```bash
uv sync --package sesmax-experiment --extra sim
uv run sesmax-experiment list-models
uv run sesmax-experiment list-scenarios
uv run sesmax-experiment simulate --config adjustment.yaml --output-dir runs/adjustment
uv run sesmax-experiment restart --config adjustment.yaml --from runs/adjustment/final_state.zarr --output-dir runs/more
```

A run that succeeds leaves `snapshots.zarr`, `final_state.zarr`, `metrics.json`, `resolved.yaml`, `manifest.json`, `run.log` and `metrics.jsonl`, a line of numbers per chunk. One that fails leaves its two logs and the snapshots it had taken, as `snapshots.partial.zarr`.

`assertions` in the file asks for checks, which fail the run: `cfl: {wave_speed_m_per_s: 31.3, max_cfl: 0.5}` before it starts, `bounded_metric: {name: energy, min: 0.0}` before its metrics are written, and those of the model's component.

A long run writes checkpoints, each a store of its own that is finished by a rename, so a crash leaves the older ones. A run whose wall time is up stops with a checkpoint and exit code 75, and the rest of it takes the steps the whole run would have taken:

```bash
uv run sesmax-experiment simulate --config adjustment.yaml --output-dir runs/long --checkpoint-every-n-chunks 1 --keep-last 2 --max-wall-seconds 3600
uv run sesmax-experiment restart --config adjustment.yaml --from runs/long --output-dir runs/long-2
```

A spin-up on a coarse grid can start a run on a fine one, for a component that can move its states (`Component.regrid`, which the ocean's box models have):

```bash
uv run sesmax-experiment spinup --config gyre_64.yaml --output-dir runs/spinup_64
uv run sesmax-experiment restart --config gyre_128.yaml --from runs/spinup_64/final_state.zarr --regrid --output-dir runs/gyre_128
```

`draw` makes light pictures of a stored run, a PNG and an HTML page with a time slider for each field, so an old run can be looked at again without running it. It needs the `figures` extra as well, and draws grids, not meshes:

```bash
uv run sesmax-experiment draw runs/adjustment
```

## 🔬 What else is in the box

Every name below is public in the module named beside it. The [capability index](https://jejjohnson.github.io/sesmax/reference/capabilities/) lists all of them, together with the ones in the libraries underneath.

| Module | Symbols | Notes |
|---|---|---|
| `sesmax_experiment.problem` | `Problem`, `TimeWindow`, `Observations`, `PointObservations`, `observation_operator`, `simulate`, `estimate`, `EstimateResult` | The problem, its window and observations, and the two verbs |
| `sesmax_experiment.problem` | `Minimise`, `LeastSquares`, `Ensemble`, `VariationalMethod`, `EstimationMethod` | The methods; `Ensemble` and `VariationalMethod` need `[da]` |
| `sesmax_experiment.problem` | `twin`, `TwinResult`, `bilevel`, `BilevelResult`, `misfit`, `with_prior_std` | Twin experiments and the tuning of a prior |
| `sesmax_experiment.problem` | `Gaussian`, `MaskedGaussian`, `OperatorGaussian`, `default_priors`, `ControlMap` | Priors on unknowns, from `sesmax_param`, and unknowns in other coordinates |
| `sesmax_experiment.problem` | `Iterate`, `FitCheckpointing` | A fit stepped from the host, and its checkpoints |
| `sesmax_experiment.run` | `run_chunks`, `Timeline`, `ChunkedRun`, `ChunkFrame`, `every_chunks`, `every_sim_seconds`, `every_wall_seconds`, `at_snapshots`, `RunStopped` | A model run in chunks, with stages between them |
| `sesmax_experiment.monitor` | `BaseMonitor`, `MonitorVerdict`, `default_monitors`, `NonFiniteMonitor`, `EnergyGrowthMonitor`, `ConservationDriftMonitor`, `WatchdogMonitor`, `SteadyStateMonitor`, `SignalMonitor` | Watch a run between its chunks, and stop it |
| `sesmax_experiment.monitor` | `CostMonitor`, `ExpectedCostMonitor`, `InnovationMonitor` | Watch a fit, an iteration at a time |
| `sesmax_experiment.checkpoint` (`[checkpoint]`) | `SimulationCheckpointer` | Periodic checkpoints with orbax |
| `sesmax_experiment.sim` (`[sim]`) | `RunSpec`, `simulate`, `spinup`, `restart`, `build_run`, `check_cfl`, `check_bounded_metric`, `TrackerWriter`, `draw_run` | A run described by a YAML file, its artifacts and its checks |
| `sesmax_experiment.components` | `components`, `find_model` | The installed components and the models they offer |

## 📖 Documentation

- **[Documentation](https://jejjohnson.github.io/sesmax/)**: the home page, the guides and the executed notebooks.
- **[API reference](https://jejjohnson.github.io/sesmax/reference/)**: one page per public module, generated from the docstrings.
- **[Capability index](https://jejjohnson.github.io/sesmax/reference/capabilities/)**: every public name once, with a one-line summary.
- **[Experiment design](https://jejjohnson.github.io/sesmax/sesmax-experiment/)**: the problem, the maths of the methods, the observation operator and the bilevel problem.
- **[Design of the run](https://jejjohnson.github.io/sesmax/sesmax-experiment-run/)**: the chunked run, the monitors, the checkpoints and the run specs, and what moved from somax.

## 🧩 Ecosystem

sesmax-experiment is in tier 2 of the [sesmax workspace](https://github.com/jejjohnson/sesmax), in the GeoModels layer of the [GeoStack](https://github.com/jejjohnson/geostack). It owns the problem, the run loop, the monitors and the run specs, and composes the rest in:

| Concern | Owner |
|---|---|
| States, terms, models, rollouts and components | [`sesmax-core`](../sesmax-core/README.md) |
| Priors on leaves, forcing and parameterizations | [`sesmax-param`](../sesmax-param/README.md) |
| Time stepping of the model | [`diffrax`](https://github.com/patrick-kidger/diffrax) |
| Minimisers and least-squares solvers of `Minimise` and `LeastSquares` | [`optimistix`](https://github.com/patrick-kidger/optimistix) |
| Gauss-Newton posterior, degrees of freedom and the hypergradient | [`argminax`](https://github.com/jejjohnson/argminax) |
| Ensemble methods (the `da` extra) | [`filterax`](https://github.com/jejjohnson/filterax) |
| Variational methods (the `da` extra) | [`vardax`](https://github.com/jejjohnson/vardax) |
| Scores of a twin | [`diagnostix`](https://github.com/jejjohnson/diagnostix) |
| Axes of the observation operator, time stepping of a window | [`functax`](https://github.com/jejjohnson/functax), [`integrix`](https://github.com/jejjohnson/integrix) |
| Constrained parameters | [`paramax`](https://github.com/danielward27/paramax) |
| Stages, retries and the metric writers of a run | [`pipekit`](https://github.com/jejjohnson/pipekit) |
| Checkpoints (the `checkpoint` extra) | [`orbax`](https://github.com/google/orbax) |
| Models to run on, in the tests and tutorials | [`sesmax-testing`](../sesmax-testing/README.md) |

Imports point down the tiers: this package imports the core and `sesmax-param`, and the core imports no component. The umbrella package `sesmax` installs it, and no project outside the workspace imports it yet.

## 🌳 Repository layout

```
packages/sesmax-experiment/
├── src/sesmax_experiment/
│   ├── problem.py     ← public modules, each re-exporting from _src/
│   ├── run.py
│   ├── monitor.py
│   ├── checkpoint.py
│   ├── sim.py
│   ├── components.py
│   └── _src/          ← the implementation
└── tests/             ← one folder per module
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

[`AGENTS.md`](../../AGENTS.md) holds the rules for contributors and coding agents: the tiers, the contracts of a monitor and of a run, and the tests that enforce them.

## 🎓 References

- Desroziers, Berre, Chapnik and Poli (2005). [Diagnosis of observation, background and analysis-error statistics in observation space](https://doi.org/10.1256/qj.05.108). *Quarterly Journal of the Royal Meteorological Society* 131.
- Franceschi et al. (2018). [Bilevel programming for hyperparameter optimization and meta-learning](https://arxiv.org/abs/1806.04910). arXiv:1806.04910.
- Iglesias, Law and Stuart (2013). [Ensemble Kalman methods for inverse problems](https://doi.org/10.1088/0266-5611/29/4/045001). *Inverse Problems* 29.
- Blondel et al. (2021). [Efficient and modular implicit differentiation](https://arxiv.org/abs/2105.15183). arXiv:2105.15183.
- Le Dimet and Talagrand (1986). [Variational algorithms for analysis and assimilation of meteorological observations: theoretical aspects](https://doi.org/10.3402/tellusa.v38i2.11706). *Tellus A* 38.
- Rodgers (2000). [Inverse Methods for Atmospheric Sounding](https://doi.org/10.1142/3171). World Scientific.

## 📄 License

MIT. See [LICENSE](LICENSE).
