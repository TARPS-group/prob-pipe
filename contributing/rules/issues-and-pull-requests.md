# Issue, pull request, and commit rules

An issue or a pull request (PR) must be written for a ProbPipe developer who has not followed the work behind it. Its text must give the context that the reader needs, and it must require nothing that the reader has to look up elsewhere. These rules add to `contributing/rules/prose.md`, and they also cover commit messages.

The rules for both issues and PRs come first, then the rules for issues, then the rules for PRs and commits, and the file ends with the list of labels. Each rule states the requirement and its reason, gives an example, and describes how it is checked.

## Issues and pull requests

### Open with the context

An issue or a PR must begin with what the code does today and why that is a problem, before it proposes or describes any change. A reader cannot judge a change without knowing what it replaces.

Before:

```text
The main change is not simply a new seed API. ProbPipe now explicitly
models a workflow-owned stochastic event: how it is identified, planned,
admitted, coupled to related consumers, and closed at the end of its
owning scope.
```

After:

````text
## Context

Random keys come from two places: a seed stored on each `Function`, and
a global counter for calls such as `sample(dist)` that take no key. As a
result, repeated calls of a `Function` return the same draws, and the
draws of calls without a key depend on the order in which they run.

## Change

Every key is derived from the seed of the enclosing `workflow_run` and
the call's position in the workflow:

```python
with workflow_run(seed=42):
    a = sample(prior, sample_shape=100)
    b = sample(prior, sample_shape=100)  # different draws from a
```

Running the block again gives the same `a` and `b`. The `seed=` argument
of `Function` is removed.
````

Checked by: the prose reviewer.

### Make the text stand on its own

A ProbPipe developer who reads only the issue or the PR description must be able to explain what it proposes or changes, and why. Explain each reference to a design section, an open question, an earlier PR, a decision, or a conversation (`contributing/rules/prose.md` § Explain each reference and acronym). A reader should not have to look anything up to understand a sentence.

Before:

```text
One exception is open as Q8. This holds whatever executor is named, as
V.9 rule 4 states. As discussed, the fix from the earlier thread applies.
```

After:

```text
One question is open: under the process executor, a call that draws
nothing still changes the keys of the draws after it. A function that
JAX can trace always runs on the jax executor, whatever executor the
call names.
```

Checked by: the prose reviewer, which gives a separate agent only the text and asks it to explain what the text proposes or changes.

### Describe the subject, not the process

Describe the code and the problem. Leave out merge scheduling, rebase history, plan labels, and how a problem was found. Put scheduling in a comment. The rest is not needed to understand the issue or review the change.

Before:

```text
Rebuilt directly on `dev/overhaul` at `c6789970`, after #616, #622, and
#621 merged. A second site had the same assumption, found by review.
```

After:

```text
The enumeration code made the same assumption, and this PR fixes it
there too.
```

Checked by: the prose reviewer.

### Give each issue and PR one purpose

An issue must describe one problem or one feature, and a PR must make one change. The title must state that purpose. An issue with several problems stays open until all of them are fixed, and a PR with several purposes cannot be approved in part.

Before, as a PR title:

```text
Add an agent guide and correct the rule documents
```

After, as two PRs:

```text
Add the agent guide
Correct the naming rules
```

Checked by: the prose reviewer.

## Issues

### Use the issue template

An issue must use these sections, in this order. Leave out "Proposal" when no change has been worked out yet.

```markdown
## Context

What the code does today, or what a user is trying to do, with a short
code example.

## Problem

What goes wrong or what is missing. For a bug, a minimal example with
its actual and its expected result.

## Proposal

What should change. When the choice is open, the options and what each
means for the code.

## Done when

The results that show the issue is resolved, each one something a test
could check.
```

The title must state the problem or the feature in plain words. A fixed order lets a reader find each part, and "Done when" tells the person who takes the issue when the work is finished.

Before, as an issue title (values illustrative):

```text
Q8 follow-up
```

After:

```text
`quantile` returns nan for a discrete distribution
```

Checked by: the prose reviewer, when the maintainer asks for an issue draft to be reviewed.

### Open an issue only when the maintainer asks

An agent may open an issue only when the maintainer has asked for that issue. A long list of small issues makes the important ones hard to find. For an issue that the maintainer asked for:

1. Search the open issues first. When one already covers the problem, add to it instead of opening a new issue.
2. Draft the text and show it to the maintainer, who must read it before it is filed.

Record a known follow-up as a checklist item on the open tracking issue for its area, not as a new issue.

Before, four new issues opened at the end of one PR:

```text
Add a naming lint
Add a docstring lint
Add a check of the prose patterns
Add a PR size check
```

After, four checklist items on the tracking issue for the agent infrastructure:

```text
- [ ] a lint for generic names of functions and variables
- [ ] a lint for design references and history words in docstrings
- [ ] a script that flags stock words and em-dashes
- [ ] a check of the PR size
```

Checked by: the maintainer.

## Pull requests and commits

### Keep each PR small

A PR without the `large-pr` label must change at most 400 lines outside `tests/`. Only the maintainer may apply that label. The limit keeps each PR small enough for the maintainer to review with care.

Before, as PR titles:

```text
Add an agent guide and correct the rule documents      (24,729 lines, 102 files)
Record class hierarchy and field access                (17,802 lines, 111 files)
```

After: several PRs for each, such as "Add the Record class" and "Add field access to Record", each under 400 lines.

Checked by: the maintainer.

### Use the PR template

A PR's plan must be written as a draft of its description (`contributing/workflow.md` § Plan), so that a reviewer can compare what was planned with what was built. A PR description, and the plan before it, must use these sections, in this order. Leave out "Existing code used", "New helpers", "Decisions", and "Not in this PR" when they would be empty.

```markdown
## Context

What the code does today, and the problem this PR solves.

## Change

What the PR changes, in a few sentences, with a short code example of
the new behavior. In a plan, the signature of each new public function
and class, with one sentence on what it does.

## Existing code used

Each piece of existing code that the PR uses or extends:

| Need | Existing code | Used |
|---|---|---|
| <what the PR needs> | <the function or class> | as it is / extended: <how> |

## New helpers

Each new private function, with one sentence on what it does and why no
existing function serves.

## Decisions

Each choice about the PR itself that a reviewer might question: the
options, and the reason for the one taken. A choice that the diff
explains, such as a choice in a design section, belongs in the diff.

## Not in this PR

Related work that is left out, with its issue or tracking-issue item.

## Test plan

The contract that each new test checks, the existing tests that the PR
extends, and the commands that were run.
```

The "Existing code used" and "New helpers" sections let a reviewer check that the PR reuses existing code before it adds a helper (`contributing/rules/code.md` § Use existing operations).

Checked by: the prose reviewer, and the design reviewer for "Existing code used" and "New helpers".

### Summarize the change, and leave its details to the diff

A PR description must give a reviewer what they need to start reading the diff: the PR's purpose, and the files, classes, or functions it adds or changes. It must not restate details that the diff shows, such as the definitions in a design section, the conventions of a notation, or the steps of a function. A reviewer checks those details in the diff.

Before, in the "Change" section of a design PR:

```text
`design/notation.md` holds the conventions that the tree section uses:

- $x = y$ means that `x == y` returns `True`, and $x \mathrel{\mathtt{is}} y$ means `x is y`;
- $x = \mathtt{None}$ means `x is None`;
```

After:

```text
It also adds `design/notation.md`, the notation that the tree section uses.
```

Checked by: the prose reviewer.

### Make one change per commit

A commit must make one change. Its subject must have the form `type(scope): description`, where the description starts with an imperative verb and says what the commit changes. A subject that joins several changes cannot be scanned in a log, and a commit with several changes cannot be reverted in part.

Before:

```text
fix(core): re-shipping a chunk is a retry, and a worker's bad output fails its evaluation point alone
```

After:

```text
fix(core): count a re-sent chunk as a retry
fix(core): fail only the evaluation point whose worker output is invalid
```

Checked by: the commit-message hook for the form, and the prose reviewer for one change per commit.

## Labels

A new issue or PR must use only these labels. A new label must be approved by the maintainer.

| Label | Meaning |
|---|---|
| `bug` | The code gives a wrong result, raises an error it should not, or contradicts its documentation. |
| `feature` | A new capability. |
| `task` | Work that changes no behavior, such as documentation or tooling. |
| `tracking` | An issue that collects related follow-ups as a checklist. |
| `large-pr` | A PR that the maintainer allows to change more than 400 lines outside `tests/`. |
| `prototype` | An issue about the prototype implementation of ProbPipe. |

Checked by: the maintainer.
