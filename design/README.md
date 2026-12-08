# Design

This directory holds the design of ProbPipe's core: the concepts that the rest of ProbPipe builds on, the contracts between them, and the principles that every part of ProbPipe follows. The code must implement this design, and the design reviewer must check each change against it.

## What belongs here

A design section describes a concept or a contract that other parts of ProbPipe depend on. Examples include tree and array primitives,
and the randomness contract. A component that only uses these contracts, such as the connection to one particular inference backend, must be described in its docstrings and in the user guide instead.

Whether a concept belongs here is a judgment that the maintainer makes. When a change adds a core concept that no section describes, the design reviewer must ask the maintainer whether the concept needs a section (`contributing/reviewers/design.md`).

## Adding a section

- A section should be added in its own pull request, before the code that implements it. The plan of that code must then cite the section, and the design reviewer must check the code against it.
- A section must be complete and reviewed when it is added.
- A section must stand on its own. It may refer to other sections in this directory, and it must briefly describe any other concept it uses.
- A section must follow `contributing/rules/prose.md` and the rules of § Writing a section.

## Writing a section

- A section must be a Markdown file.
- Mathematics must be written in LaTeX between `$` signs, or between `$$` signs for a displayed equation.
- Mathematics must use only standard LaTeX commands. A section must not define its own commands, for example with `\newcommand`, so that each file renders on its own, without a shared file of definitions.
- A section must name each operation and class by its name in the code. In running text, the name is written as code, as in `leaf_paths(x)`. In mathematics, it is written with `\mathtt`, with each underscore escaped, as in `$\mathtt{leaf\_paths}(x)$`.
- Each definition, proposition, and example must have its own heading, so that other sections, plans, and reviews can link to it. The heading must name what the definition defines, what the proposition states, or what the example shows.
- A remark that explains a definition, a proposition, or an example must be a paragraph under that item's heading, after the item.

## Sections

Each section must use only the sections above it in this table, so the table also gives an order in which to read them.

| File | What it describes |
|---|---|
| `principles.md` | The principles that every part of ProbPipe follows. |
| `notation.md` | The notation that the other sections use. |
| `trees.md` | ProbPipe's tree abstraction: node classes, tree structures, and the operations that walk, compare, rebuild, and map over a tree. |
