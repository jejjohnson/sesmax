# AGENTS.md

Standing instructions for **every** coding agent working in this repository
(Claude Code, Copilot, Codex, Gemini, …). This is the single source of truth:
`CLAUDE.md` and `.github/copilot-instructions.md` point here. Rules that matter only for some files are in `.claude/rules/`: see "Rules by path".

## What this repo is

sesmax ("simple Earth-system models in JAX") is a uv workspace of packages whose models are cheap, differentiable forward models to use as priors in short-window data assimilation (a window of hours to weeks). The packages, their tiers and the order of work are in [`docs/design/sesmax_workspace.md`](docs/design/sesmax_workspace.md); read it before changing the layout. What moved here from [somax](https://github.com/jejjohnson/somax), with the renames and the phases, is in [`docs/design/sesmax_core.md`](docs/design/sesmax_core.md).

People build on the core, so **the core is a library of primitives**: new code composes what is here, and anything genuinely new lands where the next person will find and reuse it.

Each distribution lives in `packages/<dist>/` with its own `pyproject.toml`, `src/<import>/`, tests, README and CHANGELOG. The workspace root (`sesmax-workspace`) is never published. Imports only point down the tiers:

| Tier | Distribution | Import | Holds | Status |
|---|---|---|---|---|
| — | `sesmax` | `sesmax` | code-free umbrella that installs the packages | scaffolded |
| 3 | `sesmax-couple` | `sesmax_couple` | flux exchange, regridding, coupled runs | later |
| 2 | `sesmax-ocean` | `sesmax_ocean` | the ocean models, their scenarios and run configs, checks, metrics and forcing presets | moved from somax (#152, #186) |
| 2 | `sesmax-testing` | `sesmax_testing` | the toy models (Lorenz systems, 1D and 2D PDEs, linear shallow water) that the tests and tutorials run on; a development dependency, imported by no package at run time | moved from the core (#257) |
| 2 | `sesmax-experiment` | `sesmax_experiment` | runs of models in chunks or from a run spec, their monitors and checkpoints; names no component | the run loop is moving from somax (#186) |
| 1 | `sesmax-param` | `sesmax_param` | the terms of a right-hand side whose form is ours to choose: forcing and its reduced-order bases, the parameterizations (drag, relaxation, diffusion) and priors on leaves, with model error to follow; imports only the core | started (#261, #262, #263) |
| 0 | `sesmax-core` | `sesmax_core` | state and parameter types, term algebra, steppers, the forcing slot and covariates, scales, DA adapters, I/O | moved from somax; first release 0.1.0 |

The public API of each package is its top-level `__all__`, plus its public submodules.

### Boundaries

- **Tiers.** A package imports only packages in a lower tier; `sesmax_core` imports no component, no `sesmax_testing` and nothing from `somax` (`tests/test_workspace.py` reads the sources and fails otherwise). Only public names cross packages: an import of another package's `_src` fails the same test. Two components never import each other: what they share goes into the core, and what couples them goes into the coupler.
- **Dependencies.** `sesmax-core`'s base install: JAX, jaxtyping, Equinox, diffrax, lineax, optimistix, einops, paramax, systemax (the contract of a model, the term algebra and the parameters, shared with systems that need no grid), gauss-flows-maps (the constrained-parameter maps, which bring flowjax), gridax (which brings spectraldiffx through its `jax` extra), pipekit-ops (with pipekit-cycle and pipekit-jax), functax and integrix; git dependencies are direct references in `packages/sesmax-core/pyproject.toml`, kept in step with the overrides in the root `pyproject.toml`. An optional dependency goes behind an extra (`[da]` for filterax and vardax, `[flows]`, `[xarray]`) and an import that raises an `ImportError` naming the extra.
- **Nobody imports sesmax yet.** When other projects build on it, list them here and keep their imports working: a rename or removal of a public name then goes through a deprecation (the old name keeps working with a `DeprecationWarning` that names the replacement for at least one release).

## Rules by path

Claude Code loads a rule file when it opens a matching file. With any other agent, read the file before you change anything on its paths.

| Before you change… | Read | It holds |
|---|---|---|
| `packages/*/src/**`, `scripts/**` | [`.claude/rules/code.md`](.claude/rules/code.md) | What it is built on, Reuse before you write, The contracts, Python |
| `tests/**`, `packages/*/tests/**`, `lean/**` | [`.claude/rules/tests.md`](.claude/rules/tests.md) | What enforces them, Test tiers, Proofs, Tests that assert on random draws |
| `docs/**`, `README.md`, `mkdocs.yml` | [`.claude/rules/docs.md`](.claude/rules/docs.md) | Documentation |

## Reuse before you write

Before writing a helper, a stencil, a solver, a basis or a model building block,
find out whether it exists:

1. **Search the capability index.**
   [`docs/api/capabilities.md`](docs/api/capabilities.md) lists every
   public name once, at its public home, grouped by the module that defines
   it, with a one-line summary. It is generated (`uv run poe capabilities`) and
   checked by `tests/test_capabilities.py`, so it is current.
2. **Search the stack** in the table of `.claude/rules/code.md`: the upstream libraries already
   own most numerical building blocks.
3. **If it is missing, add it to the module that owns the concept**, at the
   lowest layer every caller can reach, not inline in the one caller you
   have today; a helper two components need goes into `sesmax-core`.
4. **One object, one name.** A name means one thing across the package and
   its submodules (`tests/test_capabilities.py`); a deliberate exception is
   listed with its reason in `ALLOWED_SHARED_NAMES` in
   `scripts/capabilities.py`.

The table of what to use instead of the usual hand-written code is in [`.claude/rules/code.md`](.claude/rules/code.md), under the same heading.

## Recipes

The step-by-step recipes for the common jobs are the skills in `.claude/skills/<name>/SKILL.md`, plain Markdown that any agent can follow; the read-only reviewers are in `.claude/agents/`.

## Working in the repo

Always run Python tools through `uv run` (never the system Python); `git`,
`ls` and other non-Python commands need no `uv run`.

```bash
uv run poe install              # uv sync --all-packages --all-groups + pre-commit hooks
uv run poe test                 # the unit tier: unmarked tests and doctests, no coverage
uv run poe test-docs            # the tests that read a README, a page or a notebook
uv run poe test-extended        # the slow and integration tests (CI runs them after the merge)
uv run poe test-all             # every tier but the proofs
uv run poe test-proofs          # the Lean proofs in tests/proofs (needs elan)
uv run poe test-cov             # every test but the proofs, with coverage and its gate
uv run poe lint                 # ruff check .   (entire repo)
uv run poe format               # ruff format . && ruff check --fix .
uv run poe typecheck            # ty check packages/*/src scripts (what CI runs)
uv run poe capabilities         # regenerate docs/api/capabilities.md
uv run poe docs                 # build both docs halves into public/ and check every link
uv run poe docs-check           # strict validation of both halves, no themed render
uv run poe docs-api             # Zensical API reference only (zensical build --strict)
uv run poe docs-serve           # build, then serve public/ at :8000
uv run poe precommit            # every pre-commit hook on every file
uv run poe build                # a wheel + sdist per package into dist/
```

Coverage runs only in `uv run poe test-cov` and in CI, so run part of the suite with plain pytest:

```bash
uv run pytest tests/test_workspace.py -v
```

### Before every commit

While you work, run the tests of what you changed, once. Before the pull request, run the checks below once, from the repo root, and fix every failure. While you fix one, re-run only what failed; do not repeat a check that passed on the same files. For a bug that is hard to reproduce or a risky change, check as much as you need to.

1. `uv run poe test` and `uv run poe test-docs`: zero failures (doctests included).
2. `uv run --group lint ruff check .`: the **entire** repo, which includes
   `tests/`, `scripts/` and the code cells of `docs/notebooks/*.ipynb`.
   Never lint a subdirectory: `ruff check packages/sesmax-core/` misses errors CI
   catches.
3. `uv run --group lint ruff format --check .`
4. `uv run poe typecheck` (`ty check packages/*/src scripts`, as CI runs it).
5. After changing a public API: `uv run poe capabilities`, and the `docs/api`
   page.
6. After changing docs, docstrings, `mkdocs.yml` or `docs/myst.yml`:
   `uv run poe docs` (or at least `uv run poe docs-api` when only docstrings changed).
7. After changing a dependency: `uv lock`, and commit `uv.lock`.

If a check cannot run where you are, say which one and leave it to CI.

## How to work

- State your assumptions. If a request has several readings, name them; if something is unclear, stop and ask; say so when a simpler approach exists.
- Do what was asked, with the least code that solves it, in the style of the file you are in. If you notice other work worth doing, list it at the end and leave it alone.
- A bug fix or a feature comes with the test that would have caught it.

## Git, commits and pull requests

- **Never** push to or merge into `main` unless explicitly told to ("push
  to main", "merge to main"). Work on a feature branch and commit locally;
  never run `git push` unless asked. "Merge the branch" means push the
  feature branch, not merge into `main`. Confirm before any action that
  affects a shared branch.
- Commit messages and PR titles follow
  [Conventional Commits](https://www.conventionalcommits.org/) with a
  lowercase subject (`feat(core): add …`); CI validates PR titles
  (`conventional-commits.yml`). Types: `feat`, `fix`, `docs`, `style`,
  `refactor`, `perf`, `test`, `build`, `ci`, `chore`, `revert`. Breaking
  changes use `!` and a `BREAKING CHANGE:` footer.
- Releases are cut by release-please (`release-please-config.json`), one
  component per package with tags such as `sesmax-core-v0.1.0`: it bumps
  each package's version and writes its `packages/<dist>/CHANGELOG.md` from
  the `feat`, `fix`, `perf` and `revert` commits; don't bump versions by
  hand. The umbrella `sesmax` joins release-please with `sesmax-ocean` in
  phase C2.
- **Never replace or remove an existing PR title or description.** An agent
  called for a small follow-up tends to write a fresh description scoped to
  its own work and silently discard the rest: read the existing description
  first and only append checklist items or update their status. Change the
  title only to fix a Conventional Commits violation.
- Code review follows [`CODE_REVIEW.md`](CODE_REVIEW.md); issues follow the
  label taxonomy and epic model in [`docs/contributing.md`](docs/contributing.md).
- After you fix a review comment, resolve its thread. Don't resolve threads you didn't address. Where GraphQL is refused (Claude's cloud sessions), use the GitHub tools the session offers for review threads.

## Plans

Plans and scratch design notes go in `.plans/` (gitignored, never
committed); track work in GitHub issues. Draft a whole wave of issues from
`docs/templates/wave-backlog.md` (see `docs/contributing.md`).
