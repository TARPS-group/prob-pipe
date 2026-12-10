# How a change is made

This document describes how a change to ProbPipe goes from a task to a merged pull request (PR). The steps are the same when the maintainer works with an agent in a conversation and when an agent works on a task alone.

## The steps

An agent must plan the change, build it, and have it reviewed. The maintainer approves each plan that needs approval (§ Plan) and reviews the result.

```text
 Task: an issue, or a request from the maintainer
   │
   ▼
 Plan       a draft of the PR description, written before the code
   │
   ▼
 The maintainer approves the plan, when the plan needs approval
   │
   ▼
 Build      the code, tests, docstrings, error messages
   │
   ▼
 Review     three reviewers, none of which sees the build conversation
   │
   ▼
 The maintainer reviews the PR, and merges it or asks for changes
```

The plan, build, and review steps each have an instructions file. An agent working on one of these steps must read that file and the rule files it names. Before it writes a kind of text that another rule file covers, it must also read that file (`AGENTS.md` § Rules for every task). It should read no other rule file.

## Plan

The plan must state what the PR will change and which existing code it will use. It must be written as a draft of the PR description, with the template of `contributing/rules/issues-and-pull-requests.md` § Use the PR template, so that a reviewer reads what was planned and what was built in one place. The plan must be posted as a draft PR, or shown in the conversation (§ Working in a conversation).

The maintainer must approve a plan before the build starts when the plan:

- adds a public function, class, or module, or changes the signature or the documented behavior of one;
- adds a dependency;
- changes a file in `docs/design/`.

A plan that does none of these, such as a fix that makes code do what its docstring says, needs no approval.

Instructions: `contributing/roles/plan.md`.

## Build

One agent must write the code, its tests, its docstrings, and its error messages. The agent that writes the code knows its contract, so it also writes the text that states the contract.

The pre-commit hooks run at each commit, and the checks that `contributing/checks.md` lists for continuous integration (CI) run on each push to a PR.

Instructions: `contributing/roles/build.md`.

## Review

Three reviewers must check the change. Each must start in a fresh context, without the build agent's conversation, so it reads the change as the maintainer will: from the code and the PR description alone.

| Reviewer | What it checks | Instructions |
|---|---|---|
| Correctness | The code does what the PR description, the docstrings, and the error messages say, and the tests check each contract. | `contributing/reviewers/correctness.md` |
| Design | The change uses existing code where it can, and it agrees with `docs/design/`. | `contributing/reviewers/design.md` |
| Prose | Every text a person reads: docstrings, comments, error and warning messages, names, the annotations of public attributes, the PR description, and the commit subjects. | `contributing/reviewers/prose.md` |

The review must run after `uv run pre-commit run --all-files`, `uv run pyright`, and `uv run pytest` pass locally, and before the PR is marked ready for review. Each reviewer must read the branch's diff and the draft PR description, and the prose reviewer must also read the commit subjects. The three may run at the same time.

Each reviewer must report its findings to the build agent, which must fix each finding or reply with the reason it is wrong, and the same reviewer must then check each fix and each reply. `contributing/reviewers/reporting.md` § Who reads the findings gives how many times this runs and when the open findings go to the maintainer. The rest of that file gives the format of a finding and the limits on what goes to the maintainer.

## Maintainer review

The maintainer reads the PR description, the diff, and the open findings. A change the maintainer asks for goes back to the build step, and the review must run again on what changed.

## Corrections

When the maintainer corrects an agent's work, the agent must propose where to record the correction, so that no other agent repeats the mistake. Another agent cannot see a correction that is kept only in one agent's memory or in one conversation.

| The correction | Where it is recorded |
|---|---|
| A script could detect the mistake. | A new check, listed in `contributing/checks.md`. |
| Detecting the mistake needs judgment. | A before/after example in the rule file for that kind of text. |
| It concerns the name of a concept. | An entry in `docs/glossary.md`. |
| It applies only to the change at hand. | Nowhere. |

The maintainer decides where the correction goes, and the record must be added in its own PR.

## Working in a conversation

When the maintainer and an agent work together in a conversation, the same steps apply. The plan may be shown in the conversation instead of in a draft PR, and the maintainer approves it there. The review must still run before the PR is marked ready for review.
