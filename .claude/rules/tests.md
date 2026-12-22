---
paths:
  - "tests/**"
  - "packages/*/tests/**"
---

# Tests

## What enforces them

Most rules here are tests, so CI tells you when one breaks. Read a test's docstring before changing what it checks.

| Test | Enforces |
|---|---|
| `packages/*/tests/test_public_api.py` | `__all__` sorted, unique and importable; `SUBMODULES` is exactly the set of public modules; every submodule declares a sorted `__all__`; the `py.typed` marker ships; `__version__` is dotted |
| `tests/test_workspace.py` | The tiers (the core imports no component and nothing from somax); no package imports another's `_src`; the umbrella holds no code; each `__version__` matches its `pyproject.toml` |
| `tests/test_capabilities.py` | `docs/api/capabilities.md` is current; no name is bound to two different objects |
| `packages/sesmax-core/tests/test_lazy_exports.py` | `OperatorTerm` is exported lazily, so `import sesmax_core` does not import pipekit-jax |
| `packages/sesmax-core/tests/da/test_missing_extra.py` | Importing `sesmax_core.da` or `sesmax_core.flows` without its extra raises an `ImportError` naming the extra |
| `packages/sesmax-core/tests/core/test_model.py`, `test_paramax_integration.py` | The model contract; a model with wrapped parameters behaves like one with plain arrays, and gradients land on the stored values |
| `packages/sesmax-core/tests/core/test_terms.py` | The term algebra, IMEX partitioning and the diffrax terms it builds |
| `packages/sesmax-core/tests/core/test_forcing.py`, `packages/sesmax-param/tests/test_basis.py` | Forcing fields, the reduced-order bases, and that a one-column `BasisForcing` reproduces a hand-written wind forcing |
| `packages/sesmax-experiment/tests/test_monitor.py` | The monitor protocol and the built-in monitors, without an integration |
| `packages/sesmax-core/tests/da/test_filterax.py`, `da/test_vardax.py` | A twin experiment through each DA adapter improves on the background (skipped without `[da]`) |
| `packages/sesmax-testing/tests/` | The test problems against analytic or published solutions, for example Ghia's cavity and Poiseuille flow in `test_navier_stokes.py` |
| `tests/test_build_docs.py` | The two-tool docs pipeline: inventory parsing, anchor repair, link checking, the inventory port and the absolute nav URL in `docs/myst.yml`, the files copied to the site root (`ROOT_FILES`) |
| The `bare-install` job in `ci.yml` | Each package installs and imports alone, with no workspace around it |
| `--doctest-modules` on each package's sources (`addopts`) | Every docstring `Examples:` block runs and prints what it says |
| `filterwarnings = ["error", …]` | A warning in a test is a failure (deprecation warnings excepted) |
| `[tool.coverage.report] fail_under` | Coverage of the unit tier in CI, of all packages together; deliberately low to start, raised as the moved code gains tests |
| `strict_markers = true` | Only the registered markers (`docs`, `slow`, `integration`, `validation`) exist |
| ruff (`select = E, F, I, UP, B, SIM, RUF`), ty | Lint (the whole repo, notebook code cells included), format, types on `packages/*/src` and `scripts` |

### Test tiers

The tiers, their names and the workflows are the same in every repository of the stack; the rules are in geostack's [testing strategy](https://github.com/jejjohnson/geostack/blob/main/docs/design/testing_strategy.md). The markers are registered in `pyproject.toml` (`strict_markers = true`).

- **Unmarked (unit):** offline, deterministic, at most 5 s. The job summary lists every test over that, and CI fails one that takes over 10 s in a file the pull request changes. The margin is for slow runners and for compilation, which the first test to need a function pays for.
- **`@pytest.mark.docs`:** reads a README, a docs page, a notebook or a skill card. A docs-only pull request runs only these, so CI fails an unmarked test that opens such a file.
- **`@pytest.mark.slow`:** correct but over 5 s (a large sweep, a long fit). Make it smaller first. For a parametrised test, mark only the expensive cases (`pytest.param(..., marks=pytest.mark.slow)`).
- **`@pytest.mark.integration`:** an end-to-end workflow, an optional dependency or external tool, or several stack libraries together.
- **`@pytest.mark.validation`:** compares with a reference outside the repository. None here yet.

Every test whose name starts with `test_grad` is tagged `slow` automatically (`packages/sesmax-core/tests/conftest.py`, as in somax).

| Event | Tiers |
|---|---|
| Pull request | unit and docs, by what changed |
| Pull request with the `ci:full` label | slow and integration too |
| Push to main, or `gh workflow run ci.yml --ref <branch>` | unit, docs, slow, integration |
| Weekly (`full-tests.yml`) | all, on the lowest and the newest Python |

The unit tier runs one lane per package and one for the workspace checks in `tests/`, each in a runner of its own with pytest-xdist (`-n auto --dist loadfile`), and only the packages a change can reach run: a change to the shared config, sesmax-core or sesmax-testing runs every package, a change to sesmax-param runs param, ocean and experiment, and so on up the tiers of the workspace. Coverage of the unit tier is gated by `fail_under` in `pyproject.toml`. `environments.yml` installs each package alone, with no workspace around it. A failure on main files an issue labelled `ci-failure`. `uv run --script .github/scripts/ci.py plan origin/main` shows what a branch would run. What differs from other repositories goes in `[tool.geostack.ci]` in `pyproject.toml`; `ci.yml` and the `ci*.py` scripts are synced from pypackage_template and are never edited here.

To run one package's tests locally:

```bash
uv run --script .github/scripts/ci.py run unit packages/sesmax-param/tests packages/sesmax-param/src/sesmax_param
```

### Tests that assert on random draws

Models, ensembles and DA tests draw random numbers:

- **Incidental randomness** (any draw would do): seed it
  (`random.Random(0)`, `numpy.random.default_rng(0)`, a fixed key) so a
  failure reproduces.
- **Sampling behaviour under test** (a Monte Carlo estimate, a statistical
  property): bound the statistic by its own sampling distribution (a number
  of standard errors, a test's p-value floor), not by a tolerance tuned on
  one draw, and say in a comment where the bound comes from.
