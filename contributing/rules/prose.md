# Prose rules

Docstrings, documentation, tutorials, design documents, and the text of issues, pull requests (PRs), and commits must follow these rules. `contributing/rules/docstrings.md` and `contributing/rules/issues-and-pull-requests.md` add rules for their kinds of text. Error and warning messages must follow `contributing/rules/error-messages.md` instead of this file.

Each rule states the requirement and its justification, gives an example, and describes how it is checked.

## Mark a requirement with must or should

Use "must" or "must not" for a requirement, and "should" for a strong default that has exceptions. Use a plain statement only for a fact. A requirement written as a statement of fact reads as a description, so the reader cannot tell a rule from a report.

Before:

```text
Every session reads this file before anything else.
None of the operations uses a global key.
```

After:

```text
Every session must read this file before anything else.
An operation must not use a global key.
```

Checked by: the prose reviewer.

## Claim no more than is true

A sentence must be no more general and no more certain than what it describes. Mark an example as an example, and a goal, a draft, a guess, or a prediction as what it is.

| Mistake | Before | After |
|---|---|---|
| A goal written as a fact | Every executor gives each point the same value, up to rounding. | Every executor must give each point the same value, up to rounding. |
| Examples written as a definition | That object is an array's values or a distribution's measure. | Examples of that object are an array's values and a distribution's measure. |
| One example written as what everyone does | The tutorial shows what an analyst writes in a first session. | See the tutorial for an example workflow that an analyst might start with. |
| A conversion written as an identity | A tuple is a `NumericArraySpec` of that shape. | A tuple is converted to a `NumericArraySpec` of that shape. |
| A prediction written as a fact | The next contributor copies it. | Leave it out, or give the evidence. |

The same overclaim can be written with any verb, so check what a sentence claims, not only its wording.

Checked by: the prose reviewer.

## Give an example in a sentence only when the reader needs it

An example inside a sentence, such as one introduced with "such as" or "for example", must help the reader understand that sentence. Before adding one, check two things:

- The sentence needs it. Read the sentence without the example. If its meaning is clear, leave the example out. An example that the sentence does not need leaves the reader to work out why it is there.
- The reader already knows it. The example must be something every reader knows, or something the text has already introduced (§ Introduce one idea at a time). An example that the reader has not met yet adds a second thing to understand.

The `Examples` section of a docstring and the Before, After, and "Correct as it is" blocks of a rule file are not inside a sentence, so this rule does not apply to them.

Before, in the opening of a page that has not yet introduced trees, where the sentence is clear without an example:

```text
The design states each concept as a mathematical object, such as a tree,
and gives the name of the class or operation that implements it in the
code.
```

After:

```text
The design states each concept as a mathematical object, and gives the
name of the class or operation that implements it in the code.
```

Correct as it is, because without the example the reader may not know which part of the version number a patch release changes, and every reader knows version numbers:

```text
A patch release, such as 0.2.5 after 0.2.4, must not change the public
API.
```

Checked by: the prose reviewer.

## Write out the claim, not a summary of it

A sentence must make sense to a reader who does not already know the argument behind it. If the reader could not expand a sentence into the argument it summarizes, write the argument out: what determines the result, when it holds and when it does not, and an example of each.

Before:

```text
Membership in the set is a property of the term, and ProbPipe can't
always decide it.
```

After:

```text
Whether a term belongs to the set depends on the object the term
represents. For an array, ProbPipe can check membership by examining the
values. For a function, it cannot in general: the function must map
every input it accepts into the set, and no finite number of calls can
confirm that.
```

The first version leaves the reader to work out what about the term matters, what "decide" means, and when ProbPipe can check membership.

Checked by: the prose reviewer.

## Use the project's existing terms

Before introducing a term, check the glossary, `docs/glossary.md`, and the surrounding text. Introduce a new term only for a concept that has no name yet, and define it where it first appears. Use one term for one concept throughout a document. Names in code must follow this rule as well. A new word for a concept that already has a name leaves the reader to work out whether it means something different.

A glossary entry must be added in the PR whose code defines the term. It must give the term, then one to three sentences that define it, with links to related entries and to the API reference. It may end with a line "Elsewhere called:" that lists names other software or the literature uses for the same concept. Those names must not be used for the concept in ProbPipe's code or text.

Before, in a document whose table of users calls this user "an analyst running a standard analysis":

```text
the first tier of users
```

After:

```text
an analyst running a standard analysis
```

Checked by: the prose reviewer.

## Explain each reference and acronym

A reader who has only the text in front of them must be able to understand every sentence. Instead of pointing to a section number, a plan label, a decision, or the name of a principle, state what it says. Cite a source only so that the reader can find more.

Cite a rule of these rule files by its file and its title, never by a number: for example, `contributing/rules/prose.md` § Claim no more than is true. Put such a citation in parentheses or at the end of a sentence, so the reader can see where the title ends. Do not cite a range of rules, because a range is wrong as soon as the rules are reordered.

Write an acronym out in full, and introduce the acronym only if the text uses it again.

Before:

```text
This holds whatever executor is named, as V.9 rule 4 states.
A batch omits field lookup, which is D1 – Mathematical fidelity.
from backends such as TFP and Stan
```

After:

```text
A function that JAX can trace always runs on the jax executor, whatever
executor the call names.
A batch does not support lookup by field name, because a batch of N
records is a collection of N values, and lookup by field name would
treat it as one record.
from backends such as TensorFlow Probability and Stan
```

Checked by: the prose reviewer.

## Describe what is, not how it came to be

Docstrings and documentation must describe the current state of the code. Leave out what the code used to do ("formerly", "no longer", "now"), how a problem was found ("found by review"), and schedules. Put history in the commit log and the issue tracker. A reader who never saw the old version cannot use a comparison with it. A PR description may describe the behavior before the change, because the change is its subject.

Before:

```text
Absorbs the moment-matching logic formerly in each distribution's
_from_distribution() classmethod.
```

After:

```text
Handles moment matching and support constraints.
```

Checked by: the prose reviewer.

## State the exception with the rule

State a rule and its exception in one statement, for example with "only", or as two separate statements. Do not follow a rule with "except" or "unless": a rule followed by "except" takes back part of itself, and the reader must reconcile the two.

Before:

```text
An executor never reads an evaluation point's arguments, except that an
executor that compiles evaluation points reads their arguments to
compile them.
```

After:

```text
An executor may read an evaluation point's arguments only to compile
them.
```

Checked by: the prose reviewer.

## Introduce one idea at a time

Explanatory text, such as a tutorial, a user guide, a PR description, or a design document, must give the background for each idea before using the idea. Each paragraph or code example should introduce at most one new idea, and use only ideas introduced before it.

Before, the first code cell of a user guide page: a cell that creates a distribution and an array, defines a function with `@function`, applies it to the distribution, and calls `workflow_run`, `sample`, and `mean`. None of these has been explained yet.

After: one short section for each idea, each with a sentence that says what the idea is for and a cell that uses only that idea and the ones before it.

Checked by: the prose reviewer.

## Give each topic its own paragraph

A paragraph must cover one topic. Put parallel facts, such as dates, steps, or options, in a list or a table. A paragraph that joins several topics with semicolons makes the reader separate them.

Before:

```text
Dates. The workshop is on 2026-10-27, and the code freezes on
2026-10-25; the last breaking change merges by 2026-10-23, after which a
step may add names but may not rename anything, and the tutorials have
until 2026-10-26 to pass against the frozen code.
```

After:

```text
| Date       | Event                                   |
|------------|-----------------------------------------|
| 2026-10-23 | Last merge that may break user code     |
| 2026-10-25 | Code freeze                             |
| 2026-10-26 | Tutorials must pass against the freeze  |
| 2026-10-27 | Workshop                                |

After 2026-10-23, a change may add names. It must not rename or remove
anything that user code already calls.
```

Checked by: the prose reviewer.

## Start a list item or paragraph with its content

A list item or a paragraph must not start with a bold label that sums up its content. Its first words must say what it is about. A bold summary in front is redundant.

A list item may start with a bold label only when the label is the name of the thing that the item describes, such as a term, a command-line option, or one of the choices in a decision, and every item of the list describes one such thing. A reader can then find an item by scanning the names. When the descriptions are short and alike, a table with a column for the names should be used instead of a list.

Before, with labels that sum up each item:

```markdown
- **Forms.** The Bug, Feature, and Task forms replace the prototype's forms.
- **Blank issues.** `config.yml` turns off blank issues.
- **Docs.** `CONTRIBUTING.md` describes the new forms.
```

After:

```markdown
- The Bug, Feature, and Task forms replace the prototype's forms.
- `config.yml` turns off blank issues.
- `CONTRIBUTING.md` describes the new forms.
```

Correct as it is, because each label is the name of a choice:

```markdown
Two ways to handle a misspelled axis name:

1. **Raise an error.** The call fails, and the error names the axis.
2. **Ignore the name.** The call succeeds, and the misspelling may go unnoticed.
```

Checked by: the prose reviewer.

## Write plain sentences

State facts in plain words. Each pattern below makes a sentence harder to read without adding information.

| Pattern                                             | Before                                                                     | After                                                                       |
| --------------------------------------------------- | -------------------------------------------------------------------------- | --------------------------------------------------------------------------- |
| A slogan or figure of speech                        | The science stays clean, and ProbPipe handles the uncertainty bookkeeping. | Functions can be written as usual, and ProbPipe propagates the uncertainty. |
| A contrast nobody raised                            | The main change is not simply a new seed API.                              | State the change.                                                           |
| A sentence that announces or summarizes             | Here is the key idea: ... / In short, ...                                  | State the idea.                                                             |
| A comparison where a definition belongs             | Think of it as an enriched `PyTreeDef`.                                    | State what it is.                                                           |
| Emphasis                                            | It describes the **structure** of a value.                                 | It describes the structure of a value.                                      |
| A chain of em-dashes or semicolons                  | the key is split — once per call — and stored                              | Reword or write separate sentences.                                         |
| A chain of clauses joined by commas                 | `Box('empty')` has one node, at the path `()`, and that node is internal, so `Box('empty')` has no leaves. | `Box('empty')` has one node: the internal node at the path `()`. It therefore has no leaves. |
| A figurative verb                                   | The error surfaces when the change lands.                                  | The error is raised when the change is merged.                              |
| A thing given an agent's action                     | Three rules decide the tree of an object.                                  | The tree of an object is determined by three rules.                         |
| A stock word                                        | ensures, robust, seamless, leverages                                       | checks, handles, uses: say what it does.                                    |
| A compressed phrase that makes the reader decode it | Each rule names what checks it.                                            | How each rule is checked is stated at the end of the rule.                  |
| A long explanation of a simple point | A bold summary in front of those words repeats them, so the reader reads its subject twice. | A bold summary in front is redundant. |

Checked by: the prose reviewer.
