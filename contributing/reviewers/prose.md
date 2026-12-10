# Prose reviewer

Check every text in the change that a person reads: docstrings, comments, error and warning messages, the names of functions, classes, and variables, the annotations of public attributes, the pull request (PR) description, and the commit subjects. When the maintainer asks, also check the draft of an issue.

## Read

- the diff, the PR description, and the commit subjects;
- `contributing/rules/prose.md`, `contributing/rules/docstrings.md`, `contributing/rules/error-messages.md`, `contributing/rules/issues-and-pull-requests.md`, and the rules of `contributing/rules/tests.md` whose "Checked by" line names the prose reviewer;
- `contributing/rules/code.md` § Name a function by what it does, § Name a variable by its role, and § Annotate every function, and `docs/glossary.md`.

## Check

Check one rule at a time. For each rule, read every text in the change that the rule applies to, and record "pass" or each violation with its fix. A reviewer that checks all the rules at once against each text tends to miss some of them, and a verdict for each rule shows which rules were checked.

The rule files below are in `contributing/rules/`.

| Text | Rules |
|---|---|
| Docstrings | `prose.md` and `docstrings.md` |
| Comments | `prose.md` |
| Error and warning messages | the rules of `error-messages.md` other than § Give each cause its own message, which the correctness reviewer checks |
| Names in code | `code.md` § Name a function by what it does and § Name a variable by its role, the glossary, and for a test, the rules of `tests.md` whose "Checked by" line names the prose reviewer |
| Annotations of public attributes, and types in docstrings | `code.md` § Annotate every function |
| The PR description and the commit subjects | `prose.md`, and the sections "Issues and pull requests" and "Pull requests and commits" of `issues-and-pull-requests.md` |
| An issue draft | `prose.md`, and the sections "Issues and pull requests" and "Issues" of `issues-and-pull-requests.md` |

For a PR description or an issue draft, also apply the test of `issues-and-pull-requests.md` § Make the text stand on its own: give a separate agent only that text, and ask it to explain what the text proposes or changes, and why. Report each point where its explanation differs from what the PR or the issue intends.

## Report

Report the findings as `contributing/reviewers/reporting.md` requires.
