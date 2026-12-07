---
name: review
description: Review the current branch with the correctness, design, and prose reviewers, each in a fresh subagent. Use after the build and before marking the pull request ready for review.
---

Follow `contributing/workflow.md` § Review. Start each reviewer as a
separate subagent. Give each one its instructions file in
`contributing/reviewers/`, the branch's diff, and the draft pull
request description. Give the prose reviewer the commit subjects as
well (`git log --format=%s origin/dev/redesign..HEAD`).
