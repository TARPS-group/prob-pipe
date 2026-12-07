# Error and warning message rules

Every exception and warning message must follow these rules, including the default message of an error class. A message is read by someone who has just made a mistake and does not know the design. It must say what went wrong in the caller's terms, and how to fix it. Messages must follow these rules instead of `contributing/rules/prose.md`.

Each rule states the requirement and its justification, gives an example, and describes how it is checked. Values in the examples are illustrative.

## Lead with what failed

A message must begin with what failed: the action, or the check that the input did not pass. It must give the offending value, and then the fix when the reason does not make the fix plain. It should be one or two short sentences. A reader looks first for what went wrong.

Before:

```text
* does not merge laws; write lik & prior
```

After:

```text
cannot multiply distributions with *. To combine them, write lik & prior
```

Checked by: the prose reviewer.

## State the problem, not the design

Leave out why the requirement exists, and leave out explanations the caller does not need. The caller needs to know what failed and how to fix it, not how the library is built.

Before:

```text
a Batch holds elements at positions, so its multiplicity is concrete; this
spec leaves the axis size n unbound. A polymorphic BatchSpec is a
declaration — bind it before building the batch it describes.
```

```text
a batch axis is not selected with a step of zero (axis 0); a step is how
far apart the selected positions are, so zero selects nothing
```

After:

```text
cannot build a batch: axis size n is symbolic. Bind it first with with_dim_sizes(n=...)
```

```text
slice step cannot be zero (axis 0)
```

Checked by: the prose reviewer.

## State an input requirement with must or cannot

State an input requirement only when the fix needs it, and state it with "must" or "cannot". A requirement written as a fact, such as "axis sizes are non-negative", does not tell the caller that it is a requirement on their input.

Before:

```text
axis sizes are non-negative; got axis_groups=(3, -1)
```

After:

```text
axis sizes must be non-negative, got axis_groups=(3, -1)
```

Checked by: the prose reviewer.

## Use the caller's words and objects

Name the function, the argument, and the value the caller passed. Use a term only if the public API or the user guide uses it, and describe anything else in plain words. Use "but" to contrast what the caller did with what is required. A fix written in the caller's own objects can be applied without translation.

Before:

```text
'lik' conditions on 'theta', which 'prior' produces to its left;
composition is conditional-first, so put the producer on the right
```

After:

```text
'lik' conditions on 'theta', but 'prior' defines 'theta' to its left in the product. Put 'prior' to the right of 'lik'
```

Checked by: the prose reviewer.

## Show no private names

A message must not name anything with a leading underscore, or any type the caller never sees. The caller cannot look up a private name, and it can change without notice.

Before:

```text
_TFPArrayBackend.cell: index 7 out of range for batch_shape=(5,).
```

After:

```text
index 7 is out of range for batch_shape=(5,)
```

Checked by: the prose reviewer.

## Show the offending value

Print the value, shape, or type that failed whenever it is available. A failed lookup of a name must also list the names that exist. The caller can then see the mistake without rerunning the code.

Before:

```text
not levels of this batch: ['test']
```

After:

```text
unknown level 'test'; available levels: ['quantile']
```

Checked by: the prose reviewer.

## Give each cause its own message

When different causes need different fixes, raise a separate message for each. Give a fix only when it holds for every way the check can fail. One message for several causes leaves the caller to guess which one applies.

Before, for both a base that is not a distribution and a base whose draws are records:

```text
BijectorTransformedDistribution takes a base whose draws are arrays, got Normal
```

After:

```text
base of BijectorTransformedDistribution must be a Distribution, got list
```

```text
BijectorTransformedDistribution needs a base that draws numeric arrays, but 'theta' draws records
```

When the library chose the setting that failed, the message must say so, and its fix must name the argument that sets it:

```text
executor 'jax', chosen automatically because the call names no executor, does not read the option 'max_workers'. Name the executor the option is for, such as executor='thread'
```

Checked by: the correctness reviewer.

## Report one failure per message

Raise one message for each failure, and report no check that passed. A list of every check's result makes the caller search for the one that failed.

Before:

```text
given for 'k': unknown inputs []; missing required inputs ['mu']; available inputs ['mu', 'sigma']
```

After:

```text
given for 'k' leaves the required input 'mu' without a value
```

Checked by: the prose reviewer.

## Follow the message conventions

- Start a message with a lowercase letter or with an identifier.
- End a message of one clause without a period.
- Write "got int", without an article before a type name.
- Use no em-dash and no chain of semicolons.
- Build a message raised from several places in one helper, so that one mistake reads the same everywhere.

Consistent conventions let a reader compare messages, and let a test match them.

Before:

```text
Invalid axis size — got a list.
```

After:

```text
invalid axis size, got list
```

Checked by: the prose reviewer.
