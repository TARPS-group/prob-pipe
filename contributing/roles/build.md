# Build

Write the code that the plan describes, with its tests, its docstrings, and its error messages, and have the change reviewed.

## Read

- the plan: the draft pull request (PR) description;
- `contributing/rules/code.md`, `contributing/rules/docstrings.md`, `contributing/rules/error-messages.md`, `contributing/rules/prose.md`, `contributing/rules/issues-and-pull-requests.md`, `contributing/rules/tests.md`, and `docs/glossary.md`;
- the modules that the plan changes or calls, and their tests.

## Steps

1. Before writing a test, search the existing tests for one that already checks its contract (`contributing/rules/tests.md` § Search the existing tests before writing one), including the contracts that the plan did not list. Then write the code and its tests. Each contract that the plan or a docstring states must have a test that checks it.
2. Write the docstring of each new or changed function, class, and module, filling in the template of `contributing/rules/docstrings.md` § Fill in the docstring template.
3. Write each error and warning message as `contributing/rules/error-messages.md` requires.
4. When the code needs something the plan does not list, such as a new helper, add it to the plan with its reason before writing it. When the addition makes the plan need approval (`contributing/workflow.md` § Plan), stop, show the addition to the maintainer, and wait for approval.
5. Commit each change separately, with a subject of the form `type(scope): description` (`contributing/rules/issues-and-pull-requests.md` § Make one change per commit).
6. Run `uv run pre-commit run --all-files`, `uv run pyright`, and `uv run pytest`, and fix each failure.
7. Update the PR description so that it describes the code as built.
8. Start the review (`contributing/workflow.md` § Review): start the correctness, design, and prose reviewers, each in a fresh context, and give each one the diff and the draft PR description. Give the prose reviewer the commit subjects as well. Fix each finding, or reply with the reason it is wrong.
9. Mark the PR ready for review. Report the findings that remain open, and the questions for the maintainer, as `contributing/reviewers/reporting.md` requires.
