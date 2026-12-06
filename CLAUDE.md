# CLAUDE.md

The rules for every agent live in `AGENTS.md`; this file adds only what is
specific to Claude Code.

@AGENTS.md

## Claude Code specifics

- **Reuse first.** Search `docs/api/capabilities.md` (every public name in
  the package) before writing a helper; the "Reuse before you write" table in
  `AGENTS.md` maps the usual hand-rolled code to what already exists.
- **Skills** in `.claude/skills/` load on their own when a task matches
  their description (or run them as `/<name>`):
  - building: `add-guide-page`, `add-notebook`, and the core's extension
    points `add-term`, `add-forcing-basis`, `add-monitor`, `add-da-adapter`;
  - shipping: `pre-pr-check`, `sesmax-review`, `squash-commit`;
  - GitHub housekeeping: `link-gh-issues`; the maintainer's `report` skill writes an issue body and `gh-issue` files it.
- **Subagents** (`.claude/agents/`), both read-only, both used by
  `sesmax-review`; run them on any diff that adds code, before
  committing:
  - `reuse-reviewer`: does the diff re-implement something in
    `docs/api/capabilities.md` or a library of the stack?
  - `correctness-reviewer`: numerics — jit / grad / vmap safety, leaves
    and static fields, precision, NaN-safe gradients, physics and units,
    doctest accuracy, test tolerances.
- **Partial test runs** need `--no-cov` (`addopts` turns coverage on and its
  gate can fail a subset).
- **GitHub.** When the `gh` CLI is unavailable, use the GitHub MCP tools for
  the same operations (PRs, issues, review threads, check runs).
