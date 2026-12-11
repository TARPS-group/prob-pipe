# Design reviewer

Check that the change fits ProbPipe's design: that it uses existing code where it can, and that its abstractions agree with the documents in `docs/design/`.

## Read

- the diff, and the pull request (PR) description, including its "Existing code used" and "New helpers" sections;
- `docs/design/principles.md`, `docs/design/layers.md`, and the sections of `docs/design/` that the change concerns;
- `contributing/rules/code.md`, `contributing/rules/tests.md` § Put the values and helpers of a test file before its tests, `contributing/testing.md` § Shared test code, and `docs/glossary.md`;
- the modules near the change.

For each new function and class, search the package for existing code that does the same job: search for the glossary term of the job and for likely names.

## Check

- a new function or class whose job existing code already does, or could do if extended;
- a computation defined in more than one place;
- functions that differ only in a value, which one function with a parameter could replace;
- a name with two meanings;
- an import from a higher layer;
- code that the diff adds or moves to a place that the order of its file does not allow (`contributing/rules/code.md` § Put the public interface of a module before its helpers, and `contributing/rules/tests.md` § Put the values and helpers of a test file before its tests);
- an annotation with `Any` that `object` or a type parameter could replace (`contributing/rules/code.md` § Annotate with `Any` only when no other type can express the value);
- an import of `probpipe._testing` or of `probpipe._testing.strategies` that `contributing/testing.md` § Shared test code forbids;
- a function or class in the diff that the PR description does not list;
- a workaround in the diff that the "Decisions" section of the PR description does not record as the maintainer's choice (`contributing/workflow.md` § Report an obstacle instead of working around it);
- an abstraction that disagrees with a section of `docs/design/` or with a principle in `docs/design/principles.md`.

When the change adds a core concept that no section of `docs/design/` describes, ask the maintainer whether the concept needs a section. Report this as a question, not as a finding: `docs/design/README.md` describes what belongs in `docs/design/`, and the maintainer decides each case.

## Report

Report the findings and the questions as `contributing/reviewers/reporting.md` requires.
