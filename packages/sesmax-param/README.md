<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../docs/assets/packages/sesmax-param/logo-dark.svg">
  <img alt="sesmax-param" src="../../docs/assets/packages/sesmax-param/logo-light.svg" width="412">
</picture>

**The parameterized parts of a sesmax model: the terms whose form we choose and learn (drag, diffusion, eddy viscosity, learned terms and reduced-order forcing), each with its prior on the leaf.**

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
🧭 [Design](https://jejjohnson.github.io/sesmax/sesmax-param/)

</div>

---

The parametric part of a sesmax model: the terms of a right-hand side whose form is ours to choose. This first release holds the forcing that moved out of `sesmax-core` (sesmax#261): `BasisForcing` and its vector version, the spatial and temporal bases with their per-mode priors, the `spatial_from_*` constructors over functax's bases, the wind-stress and wind-curl operators, and `SeasonalWindForcing`.

```python
from sesmax_core import ForcingTerm, add_to
from sesmax_param import BasisForcing, ConstantInTime, SpatialBasis
```

The slot a forcing enters a model through stays in the core (`ForcingProtocol`, `ForcingTerm`, `add_to`, `add_vector_to`). Drag, Rayleigh relaxation and harmonic and biharmonic diffusion are terms of `sesmax_param.parameterizations` (sesmax#262), so a model is `dynamics + wind + drag + diffusion`. A prior sits on its leaf (`with_prior`, `lognormal`) and `priors(model)` reads them back by path (sesmax#263). Model error (sesmax#264) comes next. The design is [`docs/design/sesmax_param.md`](https://github.com/jejjohnson/sesmax/blob/main/docs/design/sesmax_param.md).
