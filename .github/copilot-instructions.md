# Copilot Instructions

Read [`AGENTS.md`](../AGENTS.md) at the repository root first: it is the
single source of truth for every coding agent working here (the module map,
"reuse before you write", the contracts, the tests that enforce them,
commands, the pre-commit checklist, the two-tool docs, git and PR rules).

Rules that matter only for some files are in `.claude/rules/`; `AGENTS.md` has the table of which file to read before you change what.

The essentials, in case you only read this file:

- A uv workspace: one package per directory under `packages/` (`sesmax-core` in tier 0, `sesmax-param` in tier 1, components such as `sesmax-ocean` in tier 2, a coupler in tier 3, and the code-free umbrella `sesmax`). A package imports only packages below its tier (`tests/test_workspace.py`). Search [`docs/api/capabilities.md`](../docs/api/capabilities.md) before writing a helper.
- The packages and their tiers are in [`docs/design/sesmax_workspace.md`](../docs/design/sesmax_workspace.md), and what moved from somax, with the renames, in [`docs/design/sesmax_core.md`](../docs/design/sesmax_core.md); code copied from somax keeps its behaviour and changes only imports and the listed renames.
- Model steps are pure functions of state, parameters and forcing that `jit`, `grad` and `vmap` go through; optional dependencies sit behind an extra and raise an `ImportError` naming it. The contracts for models, terms, forcing, DA adapters and monitors are in `.claude/rules/code.md`.

The rules for every project:

- Every docstring `Examples:` block runs (`--doctest-modules`): the expected
  output must be what the code prints.
- Before committing, from the repo root: `uv run poe test`, `uv run poe test-docs`,
  `uv run --group lint ruff check .`, `uv run --group lint ruff format --check .`,
  `uv run poe typecheck`; `uv run poe capabilities` after a public API change. Lint the
  whole repo, never a subdirectory.
- When you suggest a change, propose the code; when you fix a bug, add the
  test that reproduces it. Don't nitpick what ruff and the formatter handle.
- Never push or merge to `main` unless told to; never replace an existing PR
  description, only append to it.
- Step-by-step recipes (add a guide page, notebook, term, forcing basis,
  monitor or DA adapter; pre-PR check; review) are plain Markdown
  in `.claude/skills/<name>/SKILL.md`, and the two review checklists in
  `.claude/agents/`; follow them as written.
- Path-scoped standards live in `.github/instructions/`; code review follows
  [`CODE_REVIEW.md`](../CODE_REVIEW.md).
