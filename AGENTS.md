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
9. When you work in a conversation with the maintainer and the PR of a worktree's branch is merged or closed, ask the maintainer whether to remove the worktree and its local branch. When you work alone, leave the worktree in place. Before asking, run these checks and tell the maintainer the result of each:
   - `gh pr view <number> --json state` shows the PR as `MERGED` or `CLOSED`.
   - `git -C .worktrees/<name> status --short --ignored` shows no uncommitted changes, and no ignored files other than ones that can be rebuilt, such as `.venv/` and caches. `git worktree remove` deletes ignored files, such as `.env`, even without `--force`.
   - `git rev-parse <branch>` gives the PR's head commit, which `gh pr view <number> --json headRefOid` shows, so every commit of the branch is in the PR. This check works after GitHub deletes the PR's branch.

   Do not pass `--force` to `git worktree remove` without the maintainer's approval, because it also deletes uncommitted changes.
10. When the direct way to your goal fails and only a workaround would get past it, stop and find the cause. Report it to the maintainer with options instead of working around it (`contributing/workflow.md` § Report an obstacle instead of working around it).

## Commands

Run each command from the repository root. A git worktree must be created inside the repository, in `.worktrees/<name>`, and never beside the repository. Install the hooks with `uv run pre-commit install` from the main checkout, which is the repository folder that contains `.worktrees/`, and never from a worktree. The hooks call the `pre-commit` of the environment they were installed from, and all worktrees share one set of hooks, so removing the worktree they were installed from makes every commit fail.

```bash
uv sync                                    # create or update the environment
uv run pre-commit install                  # install the hooks, from the main checkout only
uv run pytest                              # the tests not marked slow, and the doctests
uv run pytest -m slow                      # the tests marked slow
uv run pytest tests/tree/test_walks.py -x  # one file, stopping at the first failure
uv run coverage run -m pytest tests -m '' && uv run coverage report  # the branch coverage of the package by every test in tests/
uv run ruff check .                        # lint
uv run ruff format .                       # format; --check only reports
uv run pyright                             # type check
uv run pre-commit run --all-files          # every pre-commit hook
uv run sphinx-build -W --keep-going -E docs docs/_build/html  # build the documentation site
uv run sphinx-autobuild docs docs/_build/html  # serve the site, and rebuild it on each change
git worktree add .worktrees/<name> -b <branch>  # a worktree for a new branch
git worktree remove .worktrees/<name>      # remove a worktree; see rule 9 above
git branch -D <branch>                     # delete the branch of a merged or closed PR; see rule 9 above
```

## Where the rules are

| Task | File |
|---|---|
| Any change | `contributing/workflow.md` |
| Planning a pull request | `contributing/roles/plan.md` |
| Writing code, tests, docstrings, and error messages | `contributing/roles/build.md` |
| Reviewing a change | `contributing/reviewers/` |
| Names, helpers, layers, the order of the code in a module, type annotations, and string quotes | `contributing/rules/code.md` |
| Docstrings | `contributing/rules/docstrings.md` |
| Error and warning messages | `contributing/rules/error-messages.md` |
| How ProbPipe is tested, and why | `contributing/testing.md` |
| Tests | `contributing/rules/tests.md` |
| Issues, pull requests, and commit messages | `contributing/rules/issues-and-pull-requests.md` |
| Any other prose | `contributing/rules/prose.md` |
| The automatic checks | `contributing/checks.md` |
| The name of a concept | `docs/glossary.md` |
| The design of a core concept | `docs/design/`, listed in `docs/design/README.md` |
| The supported Python and JAX versions | `docs/version-support-policy.md` |
