---
paths:
  - "tests/**"
  - "packages/*/tests/**"
  - "lean/**"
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
| `packages/sesmax-core/tests/core/test_shared_core.py` | What the core takes from systemax and adds to it; the term algebra itself is tested there |
| `packages/sesmax-core/tests/core/test_forcing.py`, `packages/sesmax-param/tests/test_basis.py` | Forcing fields, the reduced-order bases, and that a one-column `BasisForcing` reproduces a hand-written wind forcing |
| `packages/sesmax-experiment/tests/test_monitor.py` | The monitor protocol and the built-in monitors, without an integration |
| `packages/sesmax-core/tests/da/test_filterax.py`, `da/test_vardax.py` | A twin experiment through each DA adapter improves on the background (skipped without `[da]`) |
| `packages/sesmax-testing/tests/` | The test problems against analytic or published solutions, for example Ghia's cavity and Poiseuille flow in `test_navier_stokes.py` |
| `tests/test_build_docs.py` | The two-tool docs pipeline: inventory parsing, anchor repair, link checking, the inventory port and the absolute nav URL in `docs/myst.yml`, the files copied to the site root (`ROOT_FILES`) |
| `tests/proofs/` (tier `proof`) | Lean proofs, by [noether](https://github.com/pmocz/noether), about the models. Shallow water, one layer and layered: the pressure and the reported energy agree, and the one-layer dynamics conserve that energy over a seabed; a uniform flow turns with the rotation; a change of units rescales the terms and the energy as their units say; the drag takes kinetic energy out, and the viscosity lowers ∑ (u² + v²). The testing models: the Lorenz systems' energy budgets, contraction and rest states; what the transport models, the linear shallow water and the vorticity model keep and lose; a uniform flow turns, and Poiseuille flow is steady; the units of the tendencies. Quasi-geostrophy: the advection keeps energy and enstrophy, β goes west, friction takes what it should, the modes solve the layers, and the projected thicknesses balance the pressure |
| The `bare-install` job in `ci.yml` | Each package installs and imports alone, with no workspace around it |
| `--doctest-modules` on each package's sources (`addopts`) | Every docstring `Examples:` block runs and prints what it says |
| `filterwarnings = ["error", …]` | A warning in a test is a failure (deprecation warnings excepted) |
| `[tool.coverage.report] fail_under` | Coverage of the unit tier in CI, of all packages together; deliberately low to start, raised as the moved code gains tests |
| `strict_markers = true` | Only the registered markers (`docs`, `slow`, `integration`, `validation`, `proof`) exist |
| ruff (`select = E, F, I, UP, B, SIM, RUF`), ty | Lint (the whole repo, notebook code cells included), format, types on `packages/*/src` and `scripts` |

### Test tiers

The tiers, their names and the workflows are the same in every repository of the stack; the rules are in geostack's [testing strategy](https://github.com/jejjohnson/geostack/blob/main/docs/design/testing_strategy.md). The markers are registered in `pyproject.toml` (`strict_markers = true`).

- **Unmarked (unit):** offline, deterministic, at most 5 s. The job summary lists every test over that, and CI fails one that takes over 10 s in a file the pull request changes. The margin is for slow runners and for compilation, which the first test to need a function pays for.
- **`@pytest.mark.docs`:** reads a README, a docs page, a notebook or a skill card. A docs-only pull request runs only these, so CI fails an unmarked test that opens such a file.
- **`@pytest.mark.slow`:** correct but over 5 s (a large sweep, a long fit). Make it smaller first. For a parametrised test, mark only the expensive cases (`pytest.param(..., marks=pytest.mark.slow)`).
- **`@pytest.mark.integration`:** an end-to-end workflow, an optional dependency or external tool, or several stack libraries together.
- **`@pytest.mark.validation`:** compares with a reference outside the repository. None here yet.
- **`proof`:** a claim in `tests/proofs/`, proved in Lean. The folder's `conftest.py` sets the marker. See "Proofs" below.

Every test whose name starts with `test_grad` is tagged `slow` automatically (`packages/sesmax-core/tests/conftest.py`, as in somax).

| Event | Tiers |
|---|---|
| Pull request | unit and docs, by what changed |
| Pull request with the `ci:full` label | slow and integration too |
| Pull request that changes the source, `tests/proofs/`, `lean/` or the dependencies | the proofs whose statement changed (see "Proofs") |
| Pull request with the `ci:proof` label | every proof |
| Push to main, or `gh workflow run ci.yml --ref <branch>` | unit, docs, slow, integration |
| Weekly (`full-tests.yml`) | all, on the lowest and the newest Python; the proofs on one |

The unit tier runs one lane per package and one for the workspace checks in `tests/`, each in a runner of its own with pytest-xdist (`-n auto --dist loadfile`), and only the packages a change can reach run: a change to the shared config, sesmax-core or sesmax-testing runs every package, a change to sesmax-param runs param, ocean and experiment, and so on up the tiers of the workspace. Coverage of the unit tier is gated by `fail_under` in `pyproject.toml`. `environments.yml` installs each package alone, with no workspace around it. A failure on main files an issue labelled `ci-failure`. `uv run --script .github/scripts/ci.py plan origin/main` shows what a branch would run. What differs from other repositories goes in `[tool.geostack.ci]` in `pyproject.toml`; `ci.yml` and the `ci*.py` scripts are synced from pypackage_template and are never edited here.

To run one package's tests locally:

```bash
uv run --script .github/scripts/ci.py run unit packages/sesmax-param/tests packages/sesmax-param/src/sesmax_param
```

### Proofs

A proof holds for every value of the fields and parameters for which each division in it is defined, where a test holds for the ones it tries. It treats numbers as exact, so it says nothing about rounding, time stepping or stability: keep the numerical test of the same property.

- gridax proves its own operators (the Jacobian, the vortex force, the fluxes). A claim here is about what a model builds from them: that its terms, its energy and its units agree.
- `claim` in `tests/proofs/_scalars.py` proves a claim at the sizes that its `shapes` give. It says nothing about other sizes, so keep them small and say them in the module's docstring. `eqx.error_if` is dropped: assume what it checks.
- `tests/proofs/_models.py` puts free numbers in the leaves of a model that its factory built with ordinary ones, because the factories compute with their arguments. The mass flux is centred, since the default upwind one depends on the sign of the flow, and the boxes are periodic. So the factories (`from_nondimensional` too), the upwind flux and the coasts are not covered. `tests/proofs/_toys.py` does the same for the testing models, and also has the closed basin and the walls.
- noether cannot read a Fourier transform, so a solve is replaced by a free ψ (`test_noether_vorticity.py`, `_qg.py`), and the solvers themselves are left to the numerical tests.
- A box of 2 x 2 cells is too small for a centred difference: both neighbours of a cell are the same one, so the slope is 0 and the claim says nothing. Use 3.
- The units show a lost factor, not a wrong sign or a wrong field of the same unit, such as a thickness in place of an interface height. The energy shows those, but not in the rotation, which does no work. So claim a balance too, such as ∂ₜu = f v for a uniform flow.
- Beside each group of claims, put one that is false and must fail (`false=True`). It passes whenever Lean cannot prove it, so check with numbers that it is false. Leave it one or two free numbers: Lean tries everything before it gives up.
- On a pull request, CI compares each claim's Lean statement before and after the change, which needs no Lean, and proves only the claims that differ. `uv run poe test-proofs --since origin/main` does the same locally.
- `uv run poe test-proofs` needs [elan](https://lean-lang.org/install/) and about 12 GB; the first run downloads Lean's library in about 3 minutes. `uv run poe install` installs noether, so a bare `pytest` then collects the claims too; add `--ignore=tests/proofs` to leave them out.
- When Lean cannot finish a proof alone, noether writes a stub to `lean/Noether/Proofs/`: finish it there and commit it. The `stmt-hash` ties a proof to its statement: when the function changes, the proof fails as stale, so run the proofs again, copy the new statement and hash over, and repair it. Delete the stub of a claim that turned out false.

### Tests that assert on random draws

Models, ensembles and DA tests draw random numbers:

- **Incidental randomness** (any draw would do): seed it
  (`random.Random(0)`, `numpy.random.default_rng(0)`, a fixed key) so a
  failure reproduces.
- **Sampling behaviour under test** (a Monte Carlo estimate, a statistical
  property): bound the statistic by its own sampling distribution (a number
  of standard errors, a test's p-value floor), not by a tolerance tuned on
  one draw, and say in a comment where the bound comes from.
