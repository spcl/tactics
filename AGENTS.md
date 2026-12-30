<!-- Copyright 2021-2026 ETH Zurich and the Tactics authors. -->
<!-- SPDX-License-Identifier: GPL-3.0-or-later -->

# AGENTS.md

This guide is for agents that drive Tactics and for agents that change it. [docs/stages.rst](docs/stages.rst) has the
stage details. Agents reach Tactics through the bench plugin in [plugin/tactics](plugin/tactics).

## Driving Tactics

The [README](README.md#agent-plugin-and-mcp-server) lists the plugin tools. The agent reads the
[prompt texts](plugin/tactics/prompt/), with a skill page for the phases of each packet.

- Never edit SDFG nodes or memlets. Request moves. Tactics checks each move for legality before it applies.
- Name rows by the labels the tree prints. Labels are unique across the program. A row keeps its label while it lives.
  A move retires the labels it took, which then return `not-found`. Only `applied` changed the program. A call that
  fails leaves it as it was.
- When no move fuses two regions that should run as one, `set_scope` makes them one kernel. `unset_scope` undoes it.
- Keep a change when the whole-program time drops and the program stays correct. Wrong and fast loses.

## Changing Tactics

- For setup, tests and pins see the [README](README.md#install-and-test). Bump the pins whenever DaCe extended gains a
  transformation or fix that Tactics needs.
- `pre-commit run --all-files` runs ruff check, ruff format (120 columns) and the header check, as CI does.
- Write Python as if it were statically typed. Annotate everything. One name keeps one type. Use absolute imports and
  no leading-underscore names.
- `mypy && mypy tests` (strict, `[tool.mypy]`) and `pyright` (`[tool.pyright]`) pass with no errors, as CI checks. DaCe
  is untyped except `dace.program` (`typings/dace`).
- No `getattr` or `hasattr`. Declare every attribute with its type, `X | None` when it may be absent.
- Answers are frozen pydantic records (`tactics/records.py`). Outcomes are enums compared with `is`. Every other class
  is slotted. DaCe library nodes are the exception, because their properties need an instance `__dict__`.
- Write small, well-named helpers. Cyclomatic complexity is at most 15.
- Hardcode nothing but the repository root, derived from the package. No magic numbers: every numeric constant is a
  named module-level constant with a one-line comment.
- Iterate a `dict` or `OrderedSet`, never a plain `set`, where order can reach generated code.
- Reuse DaCe (canonicalize, transformations, CPF codegen, analyses) before you write anything new.
- Keep comments short. Only public functions get docstrings with `:param:`. Keep docs brief, one page per concept.
- Every bug fix gets a test. Tests assert structure as well as values. Fix a failing test and never weaken it.
- A bug's test carries `# Reproducer: <what broke, where> (<issue, kernel, job or commit>)` on the line above its `def`
  or its decorators. Test pruning never deletes a tagged test.
- Run tests through pytest only. Test files have no `if __name__ == "__main__":` runners.
