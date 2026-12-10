# Plan

Write the plan of one pull request (PR): what it will change, and which existing code it will use. The plan is a draft of the PR description.

## Read

- the task: the issue, or the maintainer's request;
- `contributing/workflow.md` § Plan, which says when a plan needs the maintainer's approval;
- `docs/design/principles.md`, and the sections of `docs/design/` that the task concerns;
- `contributing/rules/code.md`, `contributing/rules/issues-and-pull-requests.md`, `contributing/rules/prose.md`, and `docs/glossary.md`;
- `contributing/testing.md`;
- the modules that the task will change or call, and their tests.

## Steps

1. List what the task needs: each operation, type, and helper. Name each with the glossary's term where the glossary has one.
2. For each need, search the package for code that already meets it. Search for the glossary term and for likely names, and read the modules where such code would belong.
3. For each need, decide whether to use the existing code as it is, extend it, or write new code. Write new code only when no existing code can be used or extended (`contributing/rules/code.md` § Use existing operations).
4. Fill in the PR description template of `contributing/rules/issues-and-pull-requests.md` § Use the PR template. Record the decisions of step 3 under "Existing code used", and list each new private function under "New helpers" with the reason no existing function serves.
5. Check the size against `contributing/rules/issues-and-pull-requests.md` § Keep each PR small. When the task is larger, split it into several PRs, plan only the first, and list the others under "Not in this PR".
6. When the plan needs approval (`contributing/workflow.md` § Plan), show it to the maintainer, in the conversation or as a draft PR, and wait for the approval. Otherwise start the build.

Do not write code in this step.
