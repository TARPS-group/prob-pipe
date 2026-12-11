# Design Model

The design in this folder is a mathematical formalization of ProbPipe. It is used to ensure that ProbPipe is built up 
in a way that is consistent with an overarching conceptual model. For most users, reading this is overkill; we instead
suggest the user guide and tutorials as learning resources. For contributors or users who really want to understand 
ProbPipe's conceptual design, have at it! 

In addition to helping us reason about ProbPipe's foundations, this design model serves a couple practical purposes:
1. guiding implementation: before a core piece of ProbPipe is implemented, it must first be specified in this model.
2. guiding testing: propositions and requirements in this model are typically turned into property tests in the codebase.

## Contributing

This section provides guidance and rules for contributions to ProbPipe's core design model.

### What belongs here

The design lays out the precise logic and requirements for core abstractions and logic. What "core" means is somewhat
of a judgement call. If you have an idea and are uncertain if it warrants an entry in the design model, open an 
issue and start a conversation with the core development team. Here's one example:
- not core design: adding a new algorithm (e.g., a sampling or optimization method) to an existing registry.
- core design: adding a new registry for a certain class of algorithm. 

### Adding a section

If it is determined that an idea warrants inclusion in the design model, the following steps must be followed:
- A section of the design should be added in its own pull request, before the code implementing the idea.
- The section must be complete and reviewed when it is added.
- The section must be placed in the correct position, so that it only depends on the sections that come before it.
- The section must abide by [`docs/design/principles.md`](principles.md). 
- The section must follow `contributing/rules/prose.md` and the additional rules laid out below.

After a design section is added, a new pull request (or sequence of pull requests) can begin to implement the designed
idea. These pull requests will be reviewed against the design. Naturally, the implementation process may uncover
new issues or errors in the design. The design may thus be modified throughout the implementation process. This should
be done carefully, with proper justification for the design decisions being changed.

### Writing a section

A section of the design is written in a Markdown file that Sphinx builds into a page of the documentation site. It must
be listed, in the proper order, in the numbered list under § Sections and order and in the table of contents at
the end of this file. Each separate Markdown file should 
correspond to a well-scoped abstraction or idea in the design. In some cases, it may make sense to add a sub-section
to an existing file, rather than start a new one. This is again a judgement call that can be discussed with the 
core development team.

#### Mathematics

The design is written as a mathematical formalism of the Python package. Certain mathematical objects in this formalism may 
not have analogs in the codebase. Oftentimes they do though, and we encourage the design to be written to parallel the code
as much as possible. However, keep in mind that this is *not* an implementation spec. The design discusses programmatic concepts
when they are important to the conceptual model, but many implementation details are suppressed and left as questions for the 
implementation phase. 

Please follow the mathematical conventions:
- Mathematics must be written in LaTeX between `$` signs, or between `$$` signs for a displayed equation.
- Mathematics must use only standard LaTeX commands. Do not define custom commands (e.g., with `\newcommand`).
- When mathematical objects in the model have analogs in the code:
    - In running text, write names of these objects in code. For example, "Each path in `leaf_paths(x)` must ...".
    - In mathematical equations, write the operation with `\mathtt`. For example: `$\mathtt{leaf\_paths}(x) := ...$`.
- Be clear when you are defining something:
    - In prose, use "let" or "define". For example, "Let $x$ denote an object with ..." or "Define $x$ such that ...".
    - In mathematical equations, use `:=`. For example, `$k := ...$`.

See [`notation.md`](notation.md) for the specific mathematical notation that should be followed.

#### Definitions, propositions, and examples

Each definition, proposition, and example must be written in a numbered box, with the `prf:definition`, `prf:proposition`, 
or `prf:example` directive of `sphinx-proof`, between `:::` fences:

```markdown
:::{prf:definition} My class
:label: filename-my-class

A class is defined to be *my class* if ...
:::

No other class is as good as my class, because it is mine.
```

- Title: must name the thing the definition defines (or the proposition states, or what the example shows).
- Label: must start with the name of the file (a label must be unique across the whole docs site).
- Text must refer to a box with the `prf:ref` role. This is displayed on the page as the box's number with a link to it.
    - References to the box should cite its file and its label (numbers are subject to change, so don't reference the number).
- Remarks about the definition/proposition/example should be made in a paragraph right after the box. 

The boxes within one page share one counter, meaning they are numbered like: Definition 1, Example 2, Definition 3, Example 4, etc.

### Sections and order

Three sections introduce the design and come before every other section: the design principles, the notation, and the
package layers. The rule on order below applies to the sections after them. The package layers section may link to later
sections, because it only lists them.

Each section must use only the sections that precede it. It should not rely on content in future sections or make forward
references. Notation that is shared across the whole design should be added to [`notation.md`](notation.md). Before writing a new section,
look over the preceding sections to ensure that you follow the general style, avoid duplicating information or introducing
redundant notation, etc. 

The sections, in order:

1. [Design principles](principles.md)
2. [Notation](notation.md)
3. [Package Layers](layers.md)
4. [Trees](trees.md)

```{toctree}
:hidden:

principles
notation
layers
trees
```
