# ProbPipe agent guide

ProbPipe is a probabilistic workflow language for Python. It is designed to connect the tools an analyst already uses into one workflow, from data preparation through fitting, prediction, and decisions, and to state each step in terms of mathematical objects, such as arrays, functions, and probability distributions.

Every agent must read this file before starting a task. It gives the rules for every task, the commands, and the file that holds the rules for each kind of work.

## Rules for every task

1. Follow `contributing/workflow.md`: plan the change, build it, and have it reviewed. When the plan needs the maintainer's approval (`contributing/workflow.md` § Plan), do not start the build until the maintainer approves it.
2. Before writing a helper, search the package for code that already does its job, and use or extend that code (`contributing/rules/code.md` § Use existing operations).
3. Before writing any text that a person will read, read the rule file for that kind of text, listed in the table below.
4. Use the glossary's term for each concept it defines, and never a name that an entry lists under "Elsewhere called" (`docs/glossary.md`).
5. In a docstring or a documentation page, describe the current code for a user. Do not cite design sections, issues, pull requests, or plans, and do not describe how the code came to be (`contributing/rules/docstrings.md` § Refer only to what a user can read, and `contributing/rules/prose.md` § Describe what is, not how it came to be).
6. Give each pull request one purpose. Without the maintainer's `large-pr` label, a pull request must change at most 400 lines outside `tests/` (`contributing/rules/issues-and-pull-requests.md` § Keep each PR small).
7. Open an issue only when the maintainer asks. Add a follow-up to the tracking issue for its area instead: the open issue with the `tracking` label that collects that area's follow-ups (`contributing/rules/issues-and-pull-requests.md` § Open an issue only when the maintainer asks).
8. When the maintainer corrects your work, propose where to record the correction (`contributing/workflow.md` § Corrections).

## Commands

Run each command from the repository root. A git worktree must be created inside the repository, in `.worktrees/<name>`, and never beside the repository.

```bash
uv sync                                    # create or update the environment
uv run pre-commit install                  # install the commit and commit-message hooks
uv run pytest                              # the tests and the doctests
uv run pytest tests/test_tree.py -x        # one file, stopping at the first failure
uv run ruff check .                        # lint
uv run ruff format .                       # format; --check only reports
uv run pyright                             # type check
uv run pre-commit run --all-files          # every pre-commit hook
git worktree add .worktrees/<name> -b <branch>  # a worktree for a new branch
```

## Where the rules are

| Task | File |
|---|---|
| Any change | `contributing/workflow.md` |
| Planning a pull request | `contributing/roles/plan.md` |
| Writing code, tests, docstrings, and error messages | `contributing/roles/build.md` |
| Reviewing a change | `contributing/reviewers/` |
| Names, helpers, layers, and type annotations | `contributing/rules/code.md` |
| Docstrings | `contributing/rules/docstrings.md` |
| Error and warning messages | `contributing/rules/error-messages.md` |
| Issues, pull requests, and commit messages | `contributing/rules/issues-and-pull-requests.md` |
| Any other prose | `contributing/rules/prose.md` |
| The automatic checks | `contributing/checks.md` |
| The name of a concept | `docs/glossary.md` |
| The design of a core concept | `design/`, listed in `design/README.md` |
| The supported Python and JAX versions | `docs/version-support-policy.md` |
