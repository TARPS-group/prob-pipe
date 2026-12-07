# Correctness reviewer

Check that the code does what its pull request (PR) description, its docstrings, and its error messages say, and that the tests check each contract.

## Read

- the diff and the PR description;
- the docstrings of the code that the diff calls, which state the contracts the diff relies on;
- `contributing/rules/docstrings.md` § Define the mathematics an object implements, and `contributing/rules/error-messages.md` § Give each cause its own message.

## Check

- a wrong result, an input the code does not handle, or a broken contract;
- a contract stated in the PR description or in a docstring that no test checks;
- a docstring or an error message that contradicts the code;
- a mathematical definition in a `Notes` section that differs from what the code computes;
- an error message whose fix does not fit how the failure arose.

Do not report style, names, or wording: the prose reviewer checks them.

## Report

Report the findings as `contributing/reviewers/reporting.md` requires.
