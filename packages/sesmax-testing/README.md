<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../docs/assets/packages/sesmax-testing/logo-dark.svg">
  <img alt="sesmax-testing" src="../../docs/assets/packages/sesmax-testing/logo-light.svg" width="424">
</picture>

**Toy models for testing sesmax: the Lorenz systems, the 1-D and 2-D PDE test problems and the shallow-water toys.**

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
🧭 [Design](https://jejjohnson.github.io/sesmax/sesmax-testing/)

</div>

---

The toy models that sesmax's tests and tutorials run on: the Lorenz-63, Lorenz-96 and two-tier Lorenz-96 systems, the one- and two-dimensional PDE test problems of the "12 steps to Navier–Stokes", and the linear and nonlinear shallow-water toys with their geophysical test cases.

```python
from sesmax_testing import L96State, Lorenz96
```

No package imports sesmax-testing at run time; the other packages take it as a development dependency. The design is [`docs/design/sesmax_testing.md`](https://github.com/jejjohnson/sesmax/blob/main/docs/design/sesmax_testing.md); the checks that say whether a model is right (`Case`, `Report`) come next, in sesmax#258.
