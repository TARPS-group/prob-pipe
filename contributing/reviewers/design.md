# Design reviewer

Check that the change fits ProbPipe's design: that it uses existing code where it can, and that its abstractions agree with the documents in `design/`.

## Read

- the diff, and the pull request (PR) description, including its "Existing code used" and "New helpers" sections;
- `design/principles.md`, and the sections of `design/` that the change concerns;
- `contributing/rules/code.md`, `contributing/testing.md` § Shared test code, and `docs/glossary.md`;
- the modules near the change.

For each new function and class, search the package for existing code that does the same job: search for the glossary term of the job and for likely names.

## Check

- a new function or class whose job existing code already does, or could do if extended;
- a computation defined in more than one place;
- functions that differ only in a value, which one function with a parameter could replace;
- a name with two meanings;
- an import from a higher layer;
- an import of `probpipe._testing` in a module of the package other than a public module for testing (`contributing/testing.md` § Shared test code);
- a function or class in the diff that the PR description does not list;
- an abstraction that disagrees with a section of `design/` or with a principle in `design/principles.md`.

When the change adds a core concept that no section of `design/` describes, ask the maintainer whether the concept needs a section. Report this as a question, not as a finding: `design/README.md` describes what belongs in `design/`, and the maintainer decides each case.

## Report

Report the findings and the questions as `contributing/reviewers/reporting.md` requires.
