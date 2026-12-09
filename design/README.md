# Design

The design describes the core of ProbPipe: the concepts that the rest of ProbPipe builds on, the contracts between them, and the principles that every part of ProbPipe must follow. It is written for a reader who wants to understand how ProbPipe works, not only how to call it.

The design states each concept as a mathematical object, such as a tree, and gives the name of the class or operation that implements it in the code.

Each section uses only the sections before it, so the sections should be read in the order of the table in § Sections, which is also the order of the site's sidebar.

## Contributing

The code must implement this design, and the design reviewer must check each change against it.

### What belongs here

A design section describes a concept or a contract that other parts of ProbPipe depend on. Examples include tree and array primitives,
and the randomness contract. A component that only uses these contracts, such as the connection to one particular inference backend, must be described in its docstrings and in the user guide instead.

Whether a concept belongs here is a judgment that the maintainer makes. When a change adds a core concept that no section describes, the design reviewer must ask the maintainer whether the concept needs a section (`contributing/reviewers/design.md`).

### Adding a section

- A section should be added in its own pull request, before the code that implements it. The plan of that code must then cite the section, and the design reviewer must check the code against it.
- A section must be complete and reviewed when it is added.
- A section must stand on its own. It may refer to other sections in this directory, and it must briefly describe any other concept it uses.
- A section must follow `contributing/rules/prose.md` and the rules of § Writing a section.

### Writing a section

A section is a Markdown file that Sphinx builds into a page of the documentation site. It must be listed in the table of contents at the end of this file, in the order of § Sections.

#### Mathematics

- Mathematics must be written in LaTeX between `$` signs, or between `$$` signs for a displayed equation.
- Mathematics must use only standard LaTeX commands. A section must not define its own commands, for example with `\newcommand`, so that a reader of the Markdown file needs no list of definitions.
- A section must name each operation and class by its name in the code. In running text, the name must be written as code, as in `leaf_paths(x)`. In mathematics, it must be written with `\mathtt`, with each underscore escaped, as in `$\mathtt{leaf\_paths}(x)$`.
- A sentence that introduces a symbol must mark it as new, for example with "let" or "define", as in "Let $x$ denote an object" or "Define $k := \mathtt{len}(p)$". A sentence such as "$x$ is an object" reads as a claim about an $x$ that the reader should already know, not as the introduction of a new symbol.

#### Definitions, propositions, and examples

Each definition, proposition, and example must be written in a numbered box, with the `prf:definition`, `prf:proposition`, or `prf:example` directive of `sphinx-proof`, between `:::` fences:

```markdown
:::{prf:definition} Node class
:label: trees-node-class

A class is a *node class* when it is decorated with `@tree_node`.
:::

No class may be a subclass of two node classes.
```

- The title of a box must name what the definition defines, what the proposition states, or what the example shows.
- The label of a box must start with the name of its file, as `trees-node-class` does, because a label must be unique across the site.
- Text must refer to a box with the `prf:ref` role, as in `` {prf:ref}`trees-node-class` ``, which the page shows as the box's number with a link to it. A plan or a review must cite a box by its file and its label, because the numbers change when a box is added.
- A remark that explains a box must be a paragraph right after the box, as in the example above, not a box of its own.

The boxes of a page share one counter, so that Definition 3 comes before Example 4 on the page.

### Sections

Each section must use only the sections above it in this table, so the table also gives an order in which to read them.

| File | What it describes |
|---|---|
| `principles.md` | The principles that every part of ProbPipe must follow. |
| `notation.md` | The notation that the other sections use. |
| `trees.md` | ProbPipe's tree abstraction: node classes, tree structures, the operations that walk, compare, rebuild, and map over a tree, and how a tree relates to a JAX pytree. |

```{toctree}
:hidden:

principles
notation
trees
```
