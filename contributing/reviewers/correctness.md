# Correctness reviewer

Check that the code does what its pull request (PR) description, its docstrings, and its error messages say, and that the tests check each contract.

## Read

- the diff and the PR description;
- the docstrings of the code that the diff calls, which state the contracts the diff relies on;
- `contributing/rules/docstrings.md` § Define the mathematics an object implements and § List the errors a caller can rely on, and `contributing/rules/error-messages.md` § Give each cause its own message;
- `contributing/rules/tests.md`, and the existing tests of the modules that the diff changes.

## Check

- a wrong result, an input the code does not handle, or a broken contract;
- a contract stated in the PR description or in a docstring that no test checks;
- a new test whose contract an existing test already checks, or that could be a new case of an existing test;
- a proposition of `docs/design/` that the change implements with no property test, and no comment that gives the reason (`contributing/rules/tests.md` § Test a property with a property test);
- a test that breaks a rule of `contributing/rules/tests.md` whose "Checked by" line names the correctness reviewer;
- a docstring or an error message that contradicts the code;
- a `Raises` section that leaves out an error a caller can rely on, wherever its `raise` statement is, or that lists an error raised only for an argument of the wrong type (`contributing/rules/docstrings.md` § List the errors a caller can rely on);
- a mathematical definition in a `Notes` section that differs from what the code computes;
- an error message whose fix does not fit how the failure arose.

Do not report style, names, or wording: the prose reviewer checks them.

## Report

Report the findings as `contributing/reviewers/reporting.md` requires.
