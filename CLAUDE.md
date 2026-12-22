# CLAUDE.md

@AGENTS.md

## Claude Code specifics

- **Subagents** (`.claude/agents/`), both read-only, both used by
  `sesmax-review`; run them on any diff that adds code, once, before the pull request:
  - `reuse-reviewer`: does the diff re-implement something in
    `docs/api/capabilities.md` or a library of the stack?
  - `correctness-reviewer`: numerics — jit / grad / vmap safety, leaves
    and static fields, precision, NaN-safe gradients, physics and units,
    doctest accuracy, test tolerances.
- **GitHub.** When the `gh` CLI is unavailable, use the GitHub MCP tools for
  the same operations (PRs, issues, review threads, check runs).
