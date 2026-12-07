# Design

This directory holds the design of ProbPipe's core: the concepts that the rest of ProbPipe builds on, the contracts between them, and the principles that every part of ProbPipe follows. The code must implement this design, and the design reviewer must check each change against it.

## What belongs here

A design section describes a concept or a contract that other parts of ProbPipe depend on. Trees, axes, and the interface that every inference backend must implement are examples. A component that only uses these contracts, such as the connection to one particular inference backend, must be described in its docstrings and in the user guide instead.

Whether a concept belongs here is a judgment that the maintainer makes. When a change adds a core concept that no section describes, the design reviewer must ask the maintainer whether the concept needs a section (`contributing/reviewers/design.md`).

## Adding a section

- A section should be added in its own pull request, before the code that implements it. The plan of that code must then cite the section, and the design reviewer must check the code against it.
- A section must be complete and reviewed when it is added.
- A section must stand on its own. It may refer to other sections in this directory, and it must briefly describe any other concept it uses.
- A section must be a Markdown file.
- Mathematics must be written in LaTeX between `$` signs, or between `$$` signs for a displayed equation.
- A section must follow `contributing/rules/prose.md`.

## Sections

| File | What it describes |
|---|---|
| `principles.md` | The principles that every part of ProbPipe follows. |
