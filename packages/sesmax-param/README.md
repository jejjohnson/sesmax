<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../docs/assets/packages/sesmax-param/logo-dark.svg">
  <img alt="sesmax-param" src="../../docs/assets/packages/sesmax-param/logo-light.svg" width="412">
</picture>

**The parameterized parts of a sesmax model: the terms whose form we choose and learn (drag, diffusion, eddy viscosity, learned terms, reduced-order forcing and model error), each with its prior on the leaf, on functax, gridax and gaussx-infer.**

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
📓 [Tutorial](https://jejjohnson.github.io/sesmax/data-assimilation-4dvar/) ·
🗂️ [Capability index](https://jejjohnson.github.io/sesmax/reference/capabilities/) ·
🧭 [Design](https://jejjohnson.github.io/sesmax/sesmax-param/)

</div>

---

An assimilation window is short, and what we know of the model inside it is uneven. The advection and the pressure gradient come from first principles. The drag coefficient, the eddy viscosity, the wind stress and what the unresolved eddies do do not, and they are what we calibrate, learn or estimate from observations. sesmax-param is where those terms live. Each is a `Term` of the sum that `sesmax-core` integrates, and each carries what is unknown in it, with a prior on its own leaf,

```math
\frac{\mathrm{d}\mathbf{x}}{\mathrm{d}t} = f(\mathbf{x}) + p(\mathbf{x}; \boldsymbol{\theta}) + u(t; \mathbf{w}) + \boldsymbol{\eta}(t)
```

where $`\mathbf{x} \in \mathbb{R}^{D_x}`$ is the state, $`f`$ the resolved dynamics that a component writes, $`p`$ a parameterization with parameters $`\boldsymbol{\theta} \in \mathbb{R}^{D_\theta}`$, $`u`$ a forcing with coefficients $`\mathbf{w} \in \mathbb{R}^{D_w}`$ and $`\boldsymbol{\eta}`$ the model error. Two questions place a term. If it reads the state it is a parameterization, and if its form is ours to choose it is here. A forcing and a model error do not read the state.

```python
# Shapes: D_x = 2, a toy state; the quickstart below builds the same model
# (rotation and Oscillator as in the quickstart)

# today (sesmax-param)
# log r ~ 𝒩(log 0.1, 0.5²), on the leaf
rate = lognormal(0.1, 0.5)
# today (sesmax-param)
# p(x; r) = −r (u, v)
drag = LinearDrag(coefficient=rate)
# today (sesmax-core)
# dx/dt = f(x) + p(x; r)
model = Oscillator(terms=rotation + drag)
# today (sesmax-param)
# {path of a leaf: its prior}
paths = list(priors(model))
```

Most of the numerics belongs to other libraries, and this package only composes them. The terms and the integration are [`sesmax-core`](../sesmax-core/README.md), the C-grid stencils of the diffusions, the drags and the wind-stress operators are [`gridax`](https://github.com/jejjohnson/gridax), the spatial dictionaries of a forcing are [`functax`](https://github.com/jejjohnson/functax), the Gaussian priors and their scale operators are [`gaussx-infer`](https://github.com/jejjohnson/gaussx), a leaf that carries a prior is a [`paramax`](https://github.com/danielward27/paramax) wrapper, and the model error is handed to [`vardax`](https://github.com/jejjohnson/vardax) for weak-constraint 4D-Var.

## 🌟 Highlights

- 🔒 **A prior on the leaf**: `with_prior` and `lognormal` wrap a coefficient in a `WithPrior`, which a model unwraps before it computes, and `priors(model)` reads every prior back by the path of its leaf. A leaf without one is fixed.
- 🧱 **Laws you can swap in one line**: drag, Rayleigh relaxation, harmonic, biharmonic and higher-order diffusion, Smagorinsky and a learned viscosity are `Parameterization` terms, so a model is `dynamics + wind + drag + diffusion`, and a coefficient is a leaf that `jax.grad` reaches.
- 🌀 **Closures that cannot add energy**: `Smagorinsky` and `LearnedViscosity` build the stress from a non-negative viscosity, so the closure conserves momentum in a periodic box and never adds kinetic energy, whatever `C_S` or the network weights are (tests check both).
- ⚡ **Eddies that pay their way**: `ThicknessDiffusion` flattens the layers of an ocean model, and `EddyEnergy` books the energy it releases, so the diffusivity follows from a budget that closes to rounding instead of a tuned map.
- 🧠 **A network as a term**: `NeuralTendency` takes any callable, an Equinox module among them, so its weights are leaves of the model and take a prior like a coefficient does.
- 🗺️ **Forcing as a few coefficients**: `BasisForcing` is a fixed space-time dictionary times coefficients, with eight `spatial_from_*` constructors over functax's bases, five temporal gates and a separable frame with a Kronecker prior.
- 📏 **Model error in tendency units**: `ModelError` and `bias` keep their prior in units of the tendency, and `to_vardax` folds the step into the temporal modes, so the coefficients mean the same at any step.
- ⚖️ **Structured priors**: `OperatorGaussian` takes a gaussx scale operator, a Kronecker product of a temporal and a spatial factor among them, and `MaskedGaussian` puts a prior on the active cells of a field only.
- 🔍 **The target of a closure**: `residual` builds the subgrid tendency of a coarse model against a fine one, which is what a learned term is fitted to.

## 📐 Three kinds of unknown

| Part | Reads the state | Unknown | Prior | Names |
|---|---|---|---|---|
| Parameterization $`p`$ | yes | $`\boldsymbol{\theta}`$ | on each leaf | `LinearDrag`, `Smagorinsky`, `NeuralTendency` |
| Forcing $`u`$ | no | $`\mathbf{w}`$ | per mode | `BasisForcing`, `SeasonalWindForcing` |
| Model error $`\boldsymbol{\eta}`$ | no | $`\boldsymbol{\eta}`$ | separable | `ModelError`, `bias` |

**Parameterizations.** A term has a tendency in the fields it names and zero elsewhere. With $`\mathbf{u} = (u, v)`$ the velocity, $`q`$ a field and $`\Delta`$ the grid spacing, the terms are

| Term | Tendency | Coefficient |
|---|---|---|
| `LinearDrag` | $`-r \mathbf{u}`$ | $`r`$ |
| `QuadraticDrag` | $`-C_d \Vert \mathbf{u} \Vert \mathbf{u} / h`$ | $`C_d`$ |
| `RayleighRelaxation` | $`-r (q - q_\text{ref})`$ | $`r`$ |
| `HarmonicDiffusion` | $`\nabla \cdot (\kappa \nabla q)`$ | $`\kappa`$ |
| `BiharmonicDiffusion` | $`-\kappa_4 \nabla^4 q`$ | $`\kappa_4`$ |
| `Hyperviscosity` | $`(-1)^{n+1} \nu_n \nabla^{2n} q`$ | $`\nu_n`$ |
| `Smagorinsky` | $`\nabla \cdot (2 \nu_\text{S} \mathbf{E})`$, $`\nu_\text{S} = (C_\text{S} \Delta)^2 \Vert \mathbf{S} \Vert`$ | $`C_\text{S}`$ |
| `LearnedViscosity` | $`\nabla \cdot (2 \nu \mathbf{E})`$, $`\nu = \mathrm{softplus}(g(u, v; \boldsymbol{\theta}))`$ | weights of $`g`$ |
| `ThicknessDiffusion` | $`\partial_t h_k = \nabla \cdot (\kappa \nabla \eta_k - \kappa \nabla \eta_{k+1})`$, $`\eta_k`$ the interface over layer $`k`$ | $`\kappa`$ |
| `EddyEnergy` | $`\partial_t e`$ of the eddy energy, and the thickness diffusion with $`\kappa = K(e)`$ | $`c`$, $`c_d`$ |
| `OxidantLoss` | $`-k(T) [X] q`$, $`k = A \exp(-E_a / (R T))`$ | $`A`$, $`E_a`$ |
| `NeuralTendency` | $`g(\mathbf{x}; \boldsymbol{\theta})`$ | weights of $`g`$ |

where $`\mathbf{E}`$ is the strain-rate tensor with its trace removed. Without a grid a term is pointwise, and on a C-grid it uses gridax's stencils, with a mask for the coast.

**Forcing.** A `BasisForcing` is a field $`u(\mathbf{s}, t) = \sum_a w_a b_a(t) \phi_a(\mathbf{s})`$, with a fixed spatial atom $`\phi_a`$, a fixed temporal gate $`b_a`$ and a coefficient $`w_a`$ that is the only control. Given as a $`(K, M)`$ array, the coefficients form a separable frame of $`K`$ temporal and $`M`$ spatial modes. The core's `ForcingTerm` lifts the field into a tendency.

**Model error.** The error $`\eta(\mathbf{s}, t) = \sum_c \sum_d \chi_c(t) A_{cd} \phi_d(\mathbf{s})`$ has temporal modes $`\chi_c`$, spatial modes $`\phi_d`$ and coefficients $`A_{cd}`$ with a prior of standard deviation $`\sigma_c \sigma_d`$, the product of a temporal and a spatial factor. It is in tendency units, so over a step $`\Delta t`$ its increment has a covariance of about $`\Delta t^2`$ times that of the tendency.

## 📥 Install

sesmax-param is not on PyPI; it is installed from this repository with [uv](https://docs.astral.sh/uv/). It needs Python 3.12 or newer and brings in `sesmax-core`, JAX, Equinox, paramax, functax, gridax, geophysix, systemax, gaussx-infer and lineax.

The libraries of the stack pin each other at different git tags, so a plain `pip install` or `uv pip install` of the git URL stops at a conflict (on gaussx today). In your project, name the sources and copy the `override-dependencies` list of the [workspace `pyproject.toml`](../../pyproject.toml), which holds one tag for each. The package depends on `sesmax-core`, which is in the same repository, so both are sources:

```toml
[project]
dependencies = ["sesmax-param"]

[tool.uv]
override-dependencies = [
    # copy the list from sesmax's root pyproject.toml
]

[tool.uv.sources]
sesmax-param = { git = "https://github.com/jejjohnson/sesmax.git", subdirectory = "packages/sesmax-param" }
sesmax-core = { git = "https://github.com/jejjohnson/sesmax.git", subdirectory = "packages/sesmax-core" }
```

The package has no extras of its own. `sesmax_param.da` needs vardax, which comes with `sesmax-core[da]`, so write that in place of `sesmax-core` in the dependencies when you want model error in weak-constraint 4D-Var. Without it the import raises an `ImportError` that names the extra, and `import sesmax_param` never needs it.

To work on the package itself, a clone needs no overrides (see Development).

## 🌊 Quickstart: does a gradient reach a coefficient with a prior?

A pair of velocities $`\mathbf{x} = (u, v)`$ rotates at the frequency $`f = 1`$, which is an inertial oscillation, and a linear drag takes $`r \mathbf{x}`$ out of it. We do not know $`r`$, so we say it is positive and near $`0.1`$, as $`\log r \sim \mathcal{N}(\log 0.1, 0.5^2)`$, and put that on the leaf. The "observations" are the velocity $`u_t`$ of a run with $`r = 0.3`$ over $`T = 40`$ steps of $`0.1`$, and the loss is $`\mathcal{L}(r) = \sum_t (u_t(r) - u_t(0.3))^2`$. The leaf is stored as $`\log r`$, so the gradient is with respect to that.

```python
import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float

from sesmax_core import State, TermModel, trainable_mask
from sesmax_core.terms import TermFn
from sesmax_core.train import rollout
from sesmax_param import LinearDrag, lognormal, priors

jax.config.update("jax_enable_x64", True)

# Shapes: D_x = 2, the two velocities; T = 40 steps of 0.1 (an inertial period of 2π)


# user
# x = (u, v)
class Flow(State):
    u: Float[Array, ""]
    v: Float[Array, ""]


# user
class Oscillator(TermModel):
    """A right-hand side that is a sum of terms, and nothing else."""


# today (sesmax-core)
# f(x) = (v, −u), an inertial oscillation with a Coriolis parameter of 1
rotation = TermFn(lambda t, x, args: Flow(u=x.v, v=-x.u))
# today (sesmax-param)
# log r ~ 𝒩(log 0.1, 0.5²), on the leaf
rate = lognormal(0.1, 0.5)
# today (sesmax-param)
# p(x; r) = −r (u, v)
drag = LinearDrag(coefficient=rate)
# today (sesmax-core)
# ∂ₜx = f(x) + p(x; r)
model = Oscillator(terms=rotation + drag)

# today (sesmax-param)
# {path of a leaf: its prior}
paths = list(priors(model))

# today (sesmax-core)
# x_0 = (1, 0)
# → () each
start = Flow(u=jnp.array(1.0), v=jnp.array(0.0))
# today (equinox)
# the same model with r = 0.3, stored as log r
truth = eqx.tree_at(
    lambda m: m.terms.terms[1].coefficient.stored, model, jnp.log(0.3)
)
# today (sesmax-core)
# x_t with r = 0.3, t = 1 … T
# → (T,) each
wanted = rollout(truth, start, dt=0.1, n_steps=40)


# user
# ℒ(r) = ∑ₜ (u_t(r) − u_t(0.3))²
def loss(m: Oscillator) -> Float[Array, ""]:
    # today (sesmax-core)
    # → (T,) each
    seen = rollout(m, start, dt=0.1, n_steps=40)
    return jnp.sum((seen.u - wanted.u) ** 2)


# today (sesmax-core)
# True on the stored leaf only, never on its prior
mask = trainable_mask(model)
# today (equinox)
trainable, fixed = eqx.partition(model, mask)
# today (equinox)
# ∂ℒ/∂(log r), in a tree shaped like the model
grads = eqx.filter_grad(lambda t: loss(eqx.combine(t, fixed)))(trainable)

print(paths, grads.terms.terms[1].coefficient.stored)
```

This prints `['terms.terms.1.coefficient'] -2.3228747798264884`: the prior of the model is on the leaf at `terms.terms.1.coefficient`, which is the drag, and the gradient of the loss with respect to $`\log r`$ is negative. The drag starts at $`0.1`$ and the data want $`0.3`$, so raising $`r`$ lowers the loss, and an optimiser would move it that way. The gradient went through the whole window, and it reached the stored value and not the prior, which `trainable_mask` leaves out. Nothing here is specific to a toy: swap `rotation` for a component's terms and `LinearDrag` for `Smagorinsky`, and the rest stays as it is.

The [4D-Var notebook](https://jejjohnson.github.io/sesmax/data-assimilation-4dvar/) uses the basis forcing of this package as the control of a variational inversion.

## 🔬 What else is in the box

Every name below is public in the module named beside it, and importable from `sesmax_param`, except those of `sesmax_param.da`. The [capability index](https://jejjohnson.github.io/sesmax/reference/capabilities/) lists all of them, together with the ones in the libraries underneath.

| Module | Symbols | Notes |
|---|---|---|
| `sesmax_param.parameterizations` | `Parameterization`, `LinearDrag`, `QuadraticDrag`, `RayleighRelaxation`, `HarmonicDiffusion`, `BiharmonicDiffusion`, `Hyperviscosity`, `Smagorinsky`, `LearnedViscosity`, `ThicknessDiffusion`, `EddyEnergy`, `OxidantLoss`, `NeuralTendency`, `ResolutionFunction`, `SmoothResolution`, `StepResolution`, `deformation_wavenumber` | Terms that read the state; the same numbers as the operators they replaced in `sesmax_core` |
| `sesmax_param.basis` | `BasisForcing`, `VectorBasisForcing`, `TransformedForcing`, `SpatialBasis`, `VectorSpatialBasis`, `TemporalBasis`, `control_filter` | A forcing as coefficients times a fixed frame |
| `sesmax_param.basis` | `ConstantInTime`, `FourierInTime`, `HatInTime`, `PiecewiseConstantInTime`, `GaussianWindowsInTime` | The temporal gates, with fixed frequencies, knots and windows |
| `sesmax_param.basis` | `spatial_from_rbf`, `spatial_from_spherical_rbf`, `spatial_from_fourier`, `spatial_from_gabor`, `spatial_from_wavelet`, `spatial_from_eof`, `spatial_from_graph_laplacian`, `spatial_from_divfree`, `tile_in_time`, `matern_spectral_density` | Spatial dictionaries over functax's bases, a Matérn prior for the spectral ones, and the lift to a space-time frame |
| `sesmax_param.priors` | `with_prior`, `lognormal`, `priors`, `path_name`, `WithPrior`, `Gaussian`, `MaskedGaussian`, `OperatorGaussian` | Priors on leaves, read back by path |
| `sesmax_param.error` | `ModelError`, `bias` | Model error as a forcing in tendency units |
| `sesmax_param.da` | `to_vardax`, `coloured` | Needs vardax; the bridge to weak-constraint 4D-Var, and an AR(1) model error |
| `sesmax_param.forcing` | `WindStress2D`, `WindStress3D`, `WindCurl2D`, `wind_stress_tendency`, `SeasonalWindForcing` | Wind stress as a momentum or vorticity tendency on a C-grid, and a seasonal wind with a learnable amplitude |
| `sesmax_param.multiscale` | `residual` | The subgrid tendency of a coarse model, the target of a closure |

## 📓 Tutorials

| # | Tutorial | What it shows |
|---|---|---|
| 1 | [4D-Var](https://jejjohnson.github.io/sesmax/data-assimilation-4dvar/) | A forcing with `BasisForcing` and `SpatialBasis` inverted with vardax |

## 📖 Documentation

- **[Documentation](https://jejjohnson.github.io/sesmax/)**: the home page, the guides and the executed notebooks.
- **[API reference](https://jejjohnson.github.io/sesmax/reference/)**: one page per public module, generated from the docstrings.
- **[Capability index](https://jejjohnson.github.io/sesmax/reference/capabilities/)**: every public name once, with a one-line summary.
- **[Param design](https://jejjohnson.github.io/sesmax/sesmax-param/)**: the maths, the numerics, the decisions on priors and the open questions.
- **[Multiscale design](https://jejjohnson.github.io/sesmax/sesmax-multiscale/)**: the closure that `residual` is the first step of.

## 🧩 Ecosystem

sesmax-param is tier 1 of the [sesmax workspace](https://github.com/jejjohnson/sesmax), in the GeoModels layer of the [GeoStack](https://github.com/jejjohnson/geostack). It owns the parameterizations, the forcing bases, the priors on leaves and the model error, and imports `sesmax-core` for the term algebra and the slot a forcing enters through. It composes the rest in:

| Concern | Owner |
|---|---|
| Terms, `TermModel`, `ForcingTerm`, rollouts | [`sesmax-core`](../sesmax-core/README.md) |
| Grids, masks, strain rates and the diffusion stencils | [`gridax`](https://github.com/jejjohnson/gridax) |
| Spatial bases of a forcing | [`functax`](https://github.com/jejjohnson/functax) |
| Gaussian priors, scale operators and linear solves | [`gaussx-infer`](https://github.com/jejjohnson/gaussx) |
| Constrained and wrapped leaves | [`paramax`](https://github.com/danielward27/paramax) |
| Rate laws of the loss terms | [`systemax`](https://github.com/jejjohnson/systemax) |
| Reference density of the wind-stress operators, and the gas constant | [`geophysix`](https://github.com/jejjohnson/geophysix) |
| Weak-constraint 4D-Var (the `da` extra of the core) | [`vardax`](https://github.com/jejjohnson/vardax) |

The ocean models of `sesmax-ocean` write their right-hand sides as sums of these terms, and `sesmax-experiment` builds the unknowns of an estimation problem from the same priors (`Gaussian`, `MaskedGaussian` and `OperatorGaussian`). Imports point down the tiers, and the package imports no component.

## 🌳 Repository layout

```
packages/sesmax-param/
├── src/sesmax_param/
│   ├── __init__.py            ← the most-used names
│   ├── parameterizations.py   ← public modules, each re-exporting from _src/
│   ├── basis.py
│   ├── priors.py
│   ├── error.py
│   ├── da.py                  ← needs vardax, so not imported at the top level
│   ├── forcing.py
│   ├── multiscale.py
│   └── _src/                  ← the implementation
└── tests/                     ← one file or folder per module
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

- Gent and McWilliams (1990). [Isopycnal mixing in ocean circulation models](https://hdl.handle.net/10.1175/1520-0485%281990%29020%3C0150:IMIOCM%3E2.0.CO;2). *Journal of Physical Oceanography*.
- Jansen, Adcroft, Khani and Kong (2019). [Toward an energetically consistent, resolution aware parameterization of ocean mesoscale eddies](https://doi.org/10.1029/2019MS001750). *Journal of Advances in Modeling Earth Systems*.
- Smagorinsky (1963). [General circulation experiments with the primitive equations](https://doi.org/10.1175/1520-0493%281963%29091%3C0099%3AGCEWTP%3E2.3.CO%3B2). *Monthly Weather Review*.
- Solin and Särkkä (2020). [Hilbert space methods for reduced-rank Gaussian process regression](https://doi.org/10.1007/s11222-019-09886-w). *Statistics and Computing*.

## 📄 License

MIT. See [LICENSE](LICENSE).
