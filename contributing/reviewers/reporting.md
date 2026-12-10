# Reporting review findings

Every reviewer must report its findings as this document describes. The maintainer must see only the findings that the build agent and the reviewer could not resolve, and the questions that only the maintainer can answer (§ Questions for the maintainer).

## Who reads the findings

1. The reviewer must report its findings to the build agent.
2. The build agent must fix each finding, or reply with the reason it is wrong.
3. The reviewer must check each fix and each reply, and close the finding or keep it open.
4. Steps 2 and 3 run at most twice. When findings remain open after the second check, the build agent must report them, and the questions, to the maintainer.

A finding that was fixed must not be reported to the maintainer.

## The format of a finding

| Field | Content |
|---|---|
| `file` | The path of the file. Leave it out for a finding about the change as a whole. |
| `line` | The line or range of lines the finding is about. |
| `severity` | `blocking` or `minor`. |
| `rule` | The title of the rule the finding is about, with its file, such as `contributing/rules/prose.md` § Claim no more than is true. Leave it out for a finding that no rule covers. |
| `claim` | What is wrong, in one sentence of at most 30 words. |
| `reason` | Why it matters, in one sentence of at most 30 words. |
| `fix` | The replacement code, or one sentence that says what to change. |
| `locations` | The other places with the same problem, if there are any. |

A finding is `blocking` when the pull request (PR) must not be merged until it is fixed: a wrong result, a broken contract, a contract without a test, or a public name or document that misleads a user. Every other finding is `minor`.

## What the maintainer receives

The build agent must merge the open findings and the questions of the three reviewers and of the build agent into one report, and give the verdict. When the maintainer and the agent work in a conversation, the report must go in the conversation. When the agent works alone, the report must go on the PR as one GitHub review of the "Comment" type, so that the maintainer gets one notification. The author of a PR cannot approve it on GitHub, so the verdict is stated in the summary.

The report must keep to these limits:

1. It must open with a summary of at most five lines: the verdict ("changes needed" when a blocking finding is open, and "no blocking findings" otherwise), the number of open findings of each severity, and the questions. The summary must not repeat the findings.
2. It must give every open blocking finding in full.
3. It must give at most five open minor findings in full, the five most important. When more minor findings are open, it must state how many it leaves out. In a conversation, the build agent must give them to the maintainer on request. When the agent works alone, the report must list each of them at its end, in one line that gives the finding's location and its claim. It must not put them in a collapsed section.
4. It must report a problem that occurs in several places once, at its first occurrence, with the other places listed.
5. On GitHub, each finding given in full must be an inline comment on its line, and a fix that replaces code must be a suggestion that the maintainer can apply with one click.

## Questions for the maintainer

A question is separate from a finding. A reviewer must ask one when the change cannot be settled without the maintainer: two rules or design documents conflict, the design leaves a choice open, a public name must be chosen, or a core concept may need a section in `docs/design/`. Each question must state:

1. what must be decided, in one sentence;
2. the options, each with what it means for the code;
3. a recommendation, with its reason.

The maintainer must be able to answer with one word or the number of an option.

## Example

A finding:

```text
probpipe/_batch.py:42, blocking: `batch_size` returns 0 for a batch with a symbolic axis, but its
docstring says it raises ValueError.
A caller that relies on the documented error gets a wrong count instead.

Fix: raise ValueError when `self.batch_shape` contains a symbolic size.
```

A summary:

```text
Changes needed: 1 blocking, 3 minor.

Question: should `with_dim_sizes` accept a size for an axis the batch
does not have?
  1. Raise ValueError (recommended: a misspelled axis name then raises an error).
  2. Ignore it.
```
