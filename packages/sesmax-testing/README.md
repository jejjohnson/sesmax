<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../docs/assets/packages/sesmax-testing/logo-dark.svg">
  <img alt="sesmax-testing" src="../../docs/assets/packages/sesmax-testing/logo-light.svg" width="424">
</picture>

**Toy models and model checks for sesmax: the Lorenz systems, the PDE test problems and the shallow-water toys, on sesmax-core, gridax, spectraldiffx, geophysix and pipekit.**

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
📓 [Tutorials](https://jejjohnson.github.io/sesmax/steps-to-navier-stokes/) ·
📚 [API reference](https://jejjohnson.github.io/sesmax/reference/) ·
🗂️ [Capability index](https://jejjohnson.github.io/sesmax/reference/capabilities/) ·
🧭 [Design](https://jejjohnson.github.io/sesmax/sesmax-testing/)

</div>


---

A method for state or parameter estimation is only as trustworthy as the model it was first tried on, and a new model is only as trustworthy as the checks it has passed. Both need problems that are small, cheap and well understood: a chaotic system whose errors grow at a known rate, a PDE whose answer is known in closed form or from a published table, a shallow-water layer whose waves we can name. sesmax-testing holds those problems, and the checks that say whether a model's code keeps its equations. Every toy is a sesmax model with the same contract as the ocean's, so what works on a toy works on the real thing,

```math
\frac{\mathrm{d}\mathbf{x}}{\mathrm{d}t} = f(\mathbf{x}, t; \boldsymbol{\theta})
```

where $`\mathbf{x} \in \mathbb{R}^{D_x}`$ is the state, $`f: \mathbb{R}^{D_x} \times \mathbb{R} \to \mathbb{R}^{D_x}`$ is the tendency and $`\boldsymbol{\theta} \in \mathbb{R}^{D_\theta}`$ holds the parameters. A toy supplies $`f`$ with a known behaviour, and a check asks whether $`f`$, or the map $`m`$ from the state at the start of a window to the state at its end, has a property that the equations demand.

```python
import jax

from sesmax_testing import Case, L96State, Lorenz96, check_all

# Shapes: D_x = 40 variables on a ring; a random state in every variable

# today (sesmax-testing)
model = Lorenz96.create(F=8.0)
# today (sesmax-testing)
# x: → (D_x,)
state = L96State(x=jax.random.normal(jax.random.key(0), (40,)))
# today (sesmax-testing)
# the model, a state to check it at, and the ring as one periodic axis
case = Case(
    name="lorenz96",
    model=model,
    state=state,
    dt=0.01,
    periodic=("x",),
    axes=("x",),
    ghosts=0,
)
# today (sesmax-testing)
# translation, boundary, contract, adjoint and gradient, each with its tolerance
reports = check_all(case)
```

Most of the numerics belongs to other libraries, and this package only composes them. A toy is a [`sesmax-core`](https://github.com/jejjohnson/sesmax/tree/main/packages/sesmax-core) model, so it integrates with [`diffrax`](https://github.com/patrick-kidger/diffrax) and rolls out with `sesmax_core.train.rollout`. The stencils, masks and diagnostics of the PDE and shallow-water toys are [`gridax`](https://github.com/jejjohnson/gridax), the Helmholtz solve of the Navier–Stokes toy is [`spectraldiffx`](https://github.com/jejjohnson/spectraldiffx), the gravity of the linear shallow-water toys is a [`geophysix`](https://github.com/jejjohnson/geophysix) constant, and each check hands its arguments to the `testing` module of [`pipekit-array`](https://github.com/jejjohnson/pipekit) or [`pipekit-jax`](https://github.com/jejjohnson/pipekit).

## 🌟 Highlights

- 🌀 **Chaos on demand**: `Lorenz63`, `Lorenz96` and the two-tier `Lorenz96t` import in one line, and `lorenz96_two_tier` is a ready case of the two-tier system on its attractor, with the growth rate of its coarse model recorded on it.
- 📐 **The way to Navier–Stokes**: the one- and two-dimensional convection, diffusion and Burgers problems, the `LaplaceSolver2D`, `PoissonSolver2D` and `HelmholtzSolver2D` solvers, and `IncompressibleNS2D` for the cavity and the channel.
- ✅ **Checked against known solutions**: the tests compare the nonlinear convection and Burgers models with the exact solution along characteristics before a wave breaks, the Poisson solver with a sine solution, a periodic Taylor–Green flow with its viscous decay, the Re = 100 cavity with the centreline velocities of Ghia et al. and the channel with Poiseuille flow.
- 🌊 **Shallow water at three sizes**: the linear model in one and two dimensions, the same model as terms (`LinearSWM2DTermModel`, so a forcing can be added to it) and the nonlinear model in one dimension, with the `gravity_wave_1d`, `inertial_oscillation_1d` and `geostrophic_adjustment_2d` cases.
- 🔍 **Checks that return numbers**: `conservation`, `translation`, `boundary`, `contract`, `adjoint`, `gradient`, `convergence` and `reference` each return a `Report` with a value, a tolerance and a verdict, so one function serves a test, a notebook and a run report. `horizon` returns a measurement instead.
- 🧰 **One call for the whole list**: `check_all` runs every check that applies to a `Case`, and `checks_for` says which these are.
- 🔌 **A component for run specs**: the package registers itself as the `testing` component of sesmax, with a Lorenz-96 run, a linear shallow-water run and a gravity-wave CFL check.

## 📐 What the checks ask

Write $`m`$ for the map from the state at the start of a window to the state at its end. Each check is a property that $`f`$ or $`m`$ must have, and each has a name in this package.

| Check | Property | Names |
|---|---|---|
| Conserve it | $`\rho = \frac{\lvert \sum_i g_i f_i \rvert}{\sum_i \lvert g_i f_i \rvert}`$ with $`\mathbf{g} = \nabla \mathcal{C}`$, one invariant $`\mathcal{C}`$ at a time | `conservation` |
| Shift it | $`\max \lvert f(S \mathbf{x}) - S f(\mathbf{x}) \rvert / \max \lvert f(\mathbf{x}) \rvert`$ with $`S`$ a periodic roll | `translation` |
| Take its adjoint | $`\lvert \langle M \mathbf{v}, \mathbf{w} \rangle - \langle \mathbf{v}, M^\top \mathbf{w} \rangle \rvert / \lvert \langle M \mathbf{v}, \mathbf{w} \rangle \rvert`$ through a window | `adjoint` |
| Differentiate it | the slope of $`\log r(\varepsilon)`$, the Taylor remainder of the reverse-mode gradient, over a sweep of $`\varepsilon`$ | `gradient`, `horizon` |
| Refine it | $`p = \log_2 \frac{e(\Delta)}{e(\Delta / 2)}`$ against a fine run or an exact solution | `convergence` |
| Replay it | $`\max \lvert \mathbf{x}_T - \mathbf{x}_\text{ref} \rvert / \max \lvert \mathbf{x}_\text{ref} \rvert`$ against a stored run | `reference`, `store_reference` |

**Cases.** A `Case` holds the model, a state to check it at, the step and the length of a run, and what is known about them: invariants by name, the periodic axes, the ghost ring, a land mask, the order of the scheme in time and, for a chaotic case, the rate $`\lambda`$ at which a small difference grows, $`\lVert \delta \mathbf{x}(t) \rVert \sim e^{\lambda t}`$. The state should be random in every field and every cell, because a smooth state hides a wrong stencil behind a small tendency. `boundary`, `contract`, `adjoint` and `gradient` apply to every case, and `check_all` adds `conservation` when the case has invariants, `translation` when it has a periodic axis and no mask, and `convergence` when it has an order.

**Windows.** In a chaotic system the reverse-mode gradient of a window stops agreeing with a finite difference once the window is long. `horizon` returns the longest window over which it still agrees, for each size of the finite change, and it has no tolerance because it is a measurement of the model and not a verdict on it. The [choosing a window](https://jejjohnson.github.io/sesmax/choosing-a-window/) guide uses it.

## 📥 Install

sesmax-testing is not on PyPI; it is installed from this repository with [uv](https://docs.astral.sh/uv/). It needs Python 3.12 or newer, takes [`sesmax-core`](../sesmax-core/README.md) with it, and brings in JAX, Equinox, einops, spectraldiffx, gridax, geophysix, pipekit-array and pipekit-jax. No package imports it at run time: the others take it as a development dependency, so in your project it belongs in a development group.

The libraries of the stack pin each other at different git tags, so a plain `pip install` or `uv pip install` of the git URL stops at a conflict (on gaussx today). In your project, name the sources and copy the `override-dependencies` list of the [workspace `pyproject.toml`](../../pyproject.toml), which holds one tag for each:

```toml
[dependency-groups]
dev = ["sesmax-testing"]

[tool.uv]
override-dependencies = [
    # copy the list from sesmax's root pyproject.toml
]

[tool.uv.sources]
sesmax-core = { git = "https://github.com/jejjohnson/sesmax.git", subdirectory = "packages/sesmax-core" }
sesmax-testing = { git = "https://github.com/jejjohnson/sesmax.git", subdirectory = "packages/sesmax-testing" }
```

The package has no extras. To work on it, a clone needs no overrides (see Development).

## 🌀 Quickstart: how fast do two nearby states part?

Lorenz-96 is a ring of $`D_x = 40`$ variables with advection, damping and a constant forcing $`F`$. We start two runs from the same state, one variable apart by $`10^{-8}`$, and follow the distance $`\delta_t = \lVert \mathbf{x}_{b,t} - \mathbf{x}_{a,t} \rVert_2`$ between them. For $`F = 8`$ the system is chaotic, so the distance grows at a rate $`\lambda`$ until the trajectories, which are bounded, can part no further.

```python
import einx
import jax
import jax.numpy as jnp

from sesmax_core.train import rollout
from sesmax_testing import L96State, Lorenz96

jax.config.update("jax_enable_x64", True)

# Shapes: D_x = 40 variables on a ring; T = 400 steps of 0.05

# today (sesmax-testing)
# dxᵢ/dt = (xᵢ₊₁ − xᵢ₋₂) xᵢ₋₁ − xᵢ + F, with F = 8
model = Lorenz96.create(F=8.0)

# today (sesmax-testing)
# x_a, a ring at its equilibrium F with one variable moved by 0.01
# x: → (D_x,)
start_a = L96State.init_state(ndim=40, noise=0.01, F=8.0)
# today (sesmax-testing)
# x_b, the same state with variable 20 moved by 10⁻⁸
# x: → (D_x,)
start_b = L96State(x=start_a.x.at[20].add(1e-8))

# today (sesmax-core)
# x_a,t, t = 1 … T, one model step apart
# x: → (T, D_x)
run_a = rollout(model, start_a, dt=0.05, n_steps=400)
# today (sesmax-core)
# x_b,t, t = 1 … T
# x: → (T, D_x)
run_b = rollout(model, start_b, dt=0.05, n_steps=400)

# δ_t = ‖x_b,t − x_a,t‖₂, one value per step
# → (T,)
gap = jnp.sqrt(einx.sum("time [k]", (run_b.x - run_a.x) ** 2))

print(jnp.log10(gap[jnp.array([0, 99, 199, 299, 399])]).round(1))
```

This prints `[-8.  -1.2  1.6  1.5  1.6]`: the base-10 logarithm of the distance after 1, 100, 200, 300 and 400 steps, that is at times 0.05, 5, 10, 15 and 20 in Lorenz's units. A difference of $`10^{-8}`$ grows by about $`10^{6.8}`$ in five time units, which is a rate of about three per unit of time, and by time ten the distance has levelled off near $`10^{1.6}`$. A forecast from the first state is then no use for the second, which is the limit on predictability that the [chaos and predictability](https://jejjohnson.github.io/sesmax/chaos-and-predictability/) tutorials explore. The run takes a few seconds on a CPU.

## 🔬 What else is in the box

Every name below is public in the module named beside it, and `sesmax_testing` also re-exports each name of `sesmax_testing.checks`. The [capability index](https://jejjohnson.github.io/sesmax/reference/capabilities/) lists all of them.

| Module | Symbols | Notes |
|---|---|---|
| `sesmax_testing` | `Lorenz63`, `L63State`, `L63Params`, `L63Diagnostics` | Three variables; each toy has a state, a parameter and a diagnostics type, with the same pattern of names |
| `sesmax_testing` | `Lorenz96`, `L96State`, `L96Params`, `L96Diagnostics` | $`D_x`$ variables on a ring, with `L96State.init_state` |
| `sesmax_testing` | `Lorenz96t`, `L96TState`, `L96TParams` | Slow variables coupled to fast ones |
| `sesmax_testing` | `LinearConvection1D`, `NonlinearConvection1D`, `Diffusion1D`, `Burgers1D` | Steps 1 to 4 on a periodic interval |
| `sesmax_testing` | `LinearConvection2D`, `NonlinearConvection2D`, `Diffusion2D`, `Burgers2D` | Steps 5 to 8 on a C-grid |
| `sesmax_testing` | `Burgers2DTermModel`, `Burgers2DAdvection`, `Burgers2DDiffusion`, `Burgers2DOp` | 2D Burgers as terms, with the diffusion implicit under IMEX, and its serialisable pipekit operator |
| `sesmax_testing` | `LaplaceSolver2D`, `PoissonSolver2D`, `HelmholtzSolver2D` | Steps 9 to 11 |
| `sesmax_testing` | `IncompressibleNS2D`, `NSVorticityState`, `NSParams`, `NSDiagnostics` | Vorticity form, with the cavity and the channel |
| `sesmax_testing` | `LinearShallowWater1D`, `LinearShallowWater2D`, `NonlinearShallowWater1D` | Their states, parameters, constants and diagnostics are exported beside them |
| `sesmax_testing` | `LinearSWM2DTermModel`, `LinearSWMGravityWave`, `LinearSWMCoriolis`, `LinearSWMDiffusion`, `LinearSWMDrag` | The linear 2D model as a sum of terms |
| `sesmax_testing` | `gravity_wave_1d`, `inertial_oscillation_1d`, `geostrophic_adjustment_2d` | Each returns a model and its initial state |
| `sesmax_testing.checks` | `Case`, `Report`, `check_all`, `checks_for`, `run_id` | The case, the report and the recipe; `run_id` names a case in a test id |
| `sesmax_testing.checks` | `conservation`, `translation`, `boundary`, `contract`, `adjoint`, `gradient`, `convergence`, `reference`, `store_reference`, `horizon` | One check each |
| `sesmax_testing.checks` | `lorenz96_two_tier` | The two-tier Lorenz-96 system on its attractor, as a case |

## 📓 Tutorials

| # | Tutorial | What it shows |
|---|---|---|
| 1 | [Steps to Navier–Stokes](https://jejjohnson.github.io/sesmax/steps-to-navier-stokes/) | Thirteen notebooks, from linear convection to channel flow, each against an analytic solution or a benchmark where one exists |
| 2 | [Chaos and predictability](https://jejjohnson.github.io/sesmax/chaos-and-predictability/) | The three Lorenz systems |
| 3 | [Geostrophic adjustment](https://jejjohnson.github.io/sesmax/step16-geostrophic-adjustment/) | Steps 14 to 16 of the rotating-flows series: gravity waves, one-dimensional shallow water and the adjustment of a step in height |
| 4 | [Choosing a window](https://jejjohnson.github.io/sesmax/choosing-a-window/) | The `horizon` of the gradient of a window |

## 📖 Documentation

- **[Documentation](https://jejjohnson.github.io/sesmax/)**: the home page, the guides and the executed notebooks.
- **[API reference](https://jejjohnson.github.io/sesmax/reference/)**: one page per public module, generated from the docstrings.
- **[Capability index](https://jejjohnson.github.io/sesmax/reference/capabilities/)**: every public name once, with a one-line summary.
- **[Testing design](https://jejjohnson.github.io/sesmax/sesmax-testing/)**: why the checks exist, the maths of each one, and what is not in the package.

## 🧩 Ecosystem

sesmax-testing sits beside the other packages of the [sesmax workspace](https://github.com/jejjohnson/sesmax), in the GeoModels layer of the [GeoStack](https://github.com/jejjohnson/geostack). It owns the toys and the model checks, and composes the rest in:

| Concern | Owner |
|---|---|
| The model contract, states, terms and rollouts | [`sesmax-core`](../sesmax-core/README.md) |
| Time integration | [`diffrax`](https://github.com/patrick-kidger/diffrax) |
| Grids, masks, C-grid stencils and diagnostics | [`gridax`](https://github.com/jejjohnson/gridax) |
| Helmholtz solve of the Navier–Stokes toy | [`spectraldiffx`](https://github.com/jejjohnson/spectraldiffx) |
| Gravity of the linear shallow-water toys | [`geophysix`](https://github.com/jejjohnson/geophysix) |
| The array and operator checks that each check calls | [`pipekit`](https://github.com/jejjohnson/pipekit) (`pipekit-array`, `pipekit-jax`) |

No package imports sesmax-testing at run time. The core's own tests, and those of `sesmax-param`, `sesmax-experiment` and `sesmax-ocean`, run on it as a development dependency.

## 🌳 Repository layout

```
packages/sesmax-testing/
├── src/sesmax_testing/
│   ├── __init__.py    ← the toys and the checks, re-exported
│   ├── checks.py      ← the public face of the checks
│   └── _src/
│       ├── toys/      ← Lorenz, pde1d, pde2d, swm, the GFD cases, the component
│       └── checks/    ← one module per check
└── tests/             ← one file per family of toys, and one for the checks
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

[`AGENTS.md`](../../AGENTS.md) holds the rules for contributors and coding agents.

## 🎓 References

- Ghia, U., Ghia, K. N. and Shin, C. T. (1982). [High-Re solutions for incompressible flow using the Navier-Stokes equations and a multigrid method](https://doi.org/10.1016/0021-9991%2882%2990058-4). *Journal of Computational Physics* 48, 387–411.
- Lorenz (1963). [Deterministic nonperiodic flow](https://doi.org/10.1175/1520-0469%281963%29020%3C0130%3ADNF%3E2.0.CO%3B2). *Journal of the Atmospheric Sciences*.
- Lorenz (1996). Predictability: a problem partly solved. *Proceedings of the Seminar on Predictability*, ECMWF.
- Schneider, Lan, Stuart and Teixeira (2017). [Earth System Modeling 2.0: a blueprint for models that learn from observations and targeted high-resolution simulations](https://doi.org/10.1002/2017GL076101). *Geophysical Research Letters* 44, 12396–12417.

## 📄 License

MIT. See [LICENSE](LICENSE).
