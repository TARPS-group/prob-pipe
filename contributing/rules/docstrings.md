# Docstring rules

The docstring of a public object is read by a user who wants to call a function or use a class correctly, and it must state the object's contract: what the object does, what it accepts, what it returns, and when it raises an error. These rules add to `contributing/rules/prose.md`. Private code must follow them too, and the rule "Document a private helper when its behavior is unclear" states when a private function needs a docstring and what the docstring must contain.

Each rule states the requirement and its justification, gives an example, and describes how it is checked.

## Fill in the docstring template

A docstring must use the NumPy format and fill in the template below for its kind of object: a function or method, a class, or a module. A placeholder in angle brackets stands for text the writer supplies. A section marked "if it applies" must be left out when it would be empty, and the sections that remain must keep the template's order. A fixed set of sections in a fixed order lets a reader find each part without reading the whole docstring, and lets a lint check that each required section is present.

Types come from the type hints in the signature (`contributing/rules/code.md` § Annotate every function), so a docstring must not repeat them. A parameter must be listed by name alone, and the `Returns` section must give a descriptive name for the result, without its type.

### Function or method

```python
def name(first, second=None):
    """<Summary: one sentence, in the imperative, saying what the function
    returns or does.>

    <Description, if it applies: one or two short paragraphs on behavior
    the caller must know, such as when the result is approximate or how an
    edge case is handled.>

    Parameters
    ----------
    first
        <What the argument is. Each requirement on it, with "must".>
    second
        <What the argument is, and what happens when it is left out.>

    Returns
    -------
    <a name for the result>
        <What the caller gets.>

    Raises
    ------
    <ErrorType>
        <The condition that raises it, in terms of the arguments.>

    See Also
    --------
    <related public function> : <One line on when to use it instead.>

    Notes
    -----
    <The mathematical definition of what the function computes, if it
    implements a mathematical concept.>

    Examples
    --------
    >>> <a typical call>
    <its result>
    """
```

| Section | Include |
|---|---|
| Summary | Always. |
| Description | If the summary and the parameters leave something the caller must know. |
| Parameters | If the function takes arguments. |
| Returns | If the function returns a value. A generator must use `Yields` instead. |
| Raises | For each error the function raises, except one for an argument of the wrong type (§ List each error a function raises). |
| See Also | If a related public function could be confused with this one. |
| Notes | If the function implements a mathematical concept. |
| Examples | Always, for a public function. |

A property's docstring must have a summary written as a noun phrase ("The number of elements."). It may also have `Raises`, `Notes`, and `Examples`, and no other section. `numpydoc lint` checks a property as a function, so the `def` line of each property must end with `# numpydoc ignore=RT01,EX01`, which turns off its checks for a `Returns` and an `Examples` section. A property's setter must have no docstring of its own, because the property's docstring documents it, and its `def` line must end with `# numpydoc ignore=GL08`, which turns off the check for a missing docstring. A private function that needs a docstring must contain the summary, and an example when the form of its input or output is not obvious.

### Class

```python
class Name:
    """<Summary: one sentence saying what an instance is or does.>

    <Description: when a user would use the class, and how it relates to
    the classes a user already knows.>

    Parameters
    ----------
    first
        <A constructor argument, as in the function template.>

    Attributes
    ----------
    name
        <A public attribute or property that the constructor does not set
        directly.>

    See Also
    --------
    <related public class> : <One line on when to use it instead.>

    Notes
    -----
    <The mathematical definition of what the class represents, if it
    implements a mathematical concept.>

    Examples
    --------
    >>> <constructing an instance>
    >>> <a typical use of it>
    <its result>
    """
```

| Section | Include |
|---|---|
| Summary | Always. |
| Description | Always, for a public class. |
| Parameters | If the constructor takes arguments. `__init__` must not have a docstring of its own. |
| Attributes | If the class has public attributes or properties beyond the constructor arguments. |
| See Also | If a related public class could be confused with this one. |
| Notes | If the class implements a mathematical concept. |
| Examples | Always, for a public class. |

Each public method other than a property's setter or a special method (§ Document special methods in the class docstring) must have its own docstring, which follows the function template.

### Module

```python
"""<Summary: one sentence saying what the module provides.>

<Description: what a user would import from the module, and when.>

Examples
--------
>>> <a typical use of the module's main objects>
<its result>
"""
```

| Section | Include |
|---|---|
| Summary | Always. |
| Description | Always, for a public module. |
| Examples | Always, for a public module. |

A private module needs only the summary.

### A filled-in function docstring

```python
def quantile(d: Distribution, q: float | Sequence[float]) -> Array:
    r"""Return the quantiles of a distribution at the levels *q*.

    Parameters
    ----------
    d
        The distribution.
    q
        The levels. Each must be between 0 and 1.

    Returns
    -------
    quantiles
        One quantile for each level in *q*.

    Raises
    ------
    ValueError
        If a level in *q* is outside the interval [0, 1].

    Notes
    -----
    The quantile :math:`Q(q)` of *d* at level :math:`q` is the smallest
    value at which the cumulative distribution function :math:`F` of *d*
    reaches :math:`q`:

    .. math::

        Q(q) = \inf \{ x \in \mathbb{R} : F(x) \ge q \}.

    Examples
    --------
    >>> from probpipe import Normal, quantile
    >>> d = Normal('x', loc=0.0, scale=1.0)
    >>> quantile(d, 0.5)
    0.0
    """
```

Checked by: `numpydoc lint` for the required sections, their order, and the form of the summary, `pydoclint` for the documented parameters and return value against the signature and the body, the correctness reviewer for the `Raises` section (§ List each error a function raises), and the prose reviewer for whether a description is present where the template requires one. `contributing/checks.md` describes the configuration of both tools.

## Describe behavior, not implementation

Describe what the caller gets. Mention an internal detail only when it changes the result. The user cannot see or control the internal steps, so describing them does not help a user call the function.

Before:

```text
Fix fields of *d* at the values *given* holds, and return the resulting
law, normalized. The exact stage binds inputs, calls a conditioning
capability, or forms the unnormalized conditional of the produced fields,
and the normalization stage passes an unnormalized result to the
inference-method registry.
```

After:

```text
Return the conditional distribution of *d* given observed values.

If the conditional distribution has no exact form, it is approximated by
an inference method. Pass ``using(exact_only=True)`` to instead raise an error in this case.
```

Checked by: the prose reviewer.

## List each error a function raises

`Raises` must list each error the function raises, in its own body or in a function that it calls. It must not list an error raised because an argument is not of its annotated type, even when the function checks the type itself. This follows the [Google Python Style Guide, § 3.8.3](https://google.github.io/styleguide/pyguide.html#doc-function-raises), which also leaves out an error for a broken input requirement; ProbPipe's rule does not. `Raises` must list an error raised on purpose for a broken input requirement that the docstring states, such as a "must" under `Parameters`.

Before, for a function whose `ValueError` is raised by a private helper and whose `TypeError` is raised for a *path* that is not a tuple:

```text
Return the node of *x* at *path*.

Raises ``ValueError`` when a node on *path* has two equal labels.

Raises
------
TypeError
    If *path* is not a tuple.
LookupError
    If *path* is not a path of *x*.
```

After:

```text
Return the node of *x* at *path*.

Raises
------
ValueError
    If a node on *path* has two equal labels.
LookupError
    If *path* is not a path of *x*.
```

Checked by: the correctness reviewer. `pydoclint` does not check `Raises` (`contributing/checks.md` § pydoclint).

## Refer only to what a user can read

A docstring must not cite design documents, issue or pull request numbers, plan labels, or private modules, and must not give design reasoning. State the fact itself, in the words of the public API. A user reading the docstring has none of these sources, and an issue can be closed or changed after the docstring is written.

Before:

```text
The draw is presented as V.5 presents one draw. The repr follows the repr
convention (II.4). Priority semantics (see issue #189): ...
```

After:

```text
*f* receives one draw of *d* at a time, as a value, whatever its
parameter's annotation is.
```

Checked by: the prose reviewer.

## Describe current behavior and its limitations

A limitation is part of the current contract, so state what happens now. Put plans, migrations, and "until" clauses in the issue tracker.

Mark a deprecated object with `Deprecated:` and its replacement.

Before:

```text
Interim implementation detail: paths into a record input are not read
yet. Select its input name to retain that entire record.
```

After:

```text
Raises
------
NotImplementedError
    If a path leads into a record input. Select the whole input by its
    name instead.
```

Checked by: the prose reviewer.

## Say what a class does and when to use it

A class docstring must say what the class does, when a user would use or change it, and how it relates to the classes a user already knows. A list of what the class holds or contains does not tell the user what the class does or when to use it.

Before:

```text
Priority-based dispatch registry (arity-independent base). Holds all
arity-independent logic: registration, priority management, ...
```

After:

```text
A registry that selects a method for an operation by priority.

Each registered method has a priority. A call tries the methods that
accept its arguments in descending order of priority, and uses the first
that succeeds. Priorities can be changed at runtime, for example to
prefer one sampler over another.
```

Checked by: the prose reviewer.

## Document special methods in the class docstring

A special method, whose name begins and ends with two underscores, must not have a docstring of its own. The description in the class docstring must instead state the behavior that each special method gives the class, such as how instances compare with `==`, how they hash and print, and, for a node class, what the children and auxiliary data of an instance are. Two kinds of special method are exceptions: the arguments of `__init__` go under `Parameters`, and a special method that the class inherits unchanged needs no mention.

A user relies on a special method through an operator, a built-in function such as `hash` or `repr`, or the operations of `probpipe.tree`, and does not call it by name, so the class docstring is where the user looks for its behavior. The API reference lists a class's members with the `:members:` option of Sphinx autodoc, which leaves out special methods, so the docstring of a special method would not appear on the site.

Before:

```python
class Interval:
    """A closed interval of real numbers.

    ...
    """

    def __eq__(self, other: object) -> bool:
        """Return whether *other* is an interval with the same endpoints."""

    def __hash__(self) -> int:
        """Return a hash of the endpoints."""
```

After:

```python
class Interval:
    """A closed interval of real numbers.

    Two intervals are equal when their endpoints are equal, and equal
    intervals have equal hashes, so an interval can be a key of a dictionary.

    ...
    """

    def __eq__(self, other: object) -> bool:
        ...

    def __hash__(self) -> int:
        ...
```

Checked by: the prose reviewer. `numpydoc lint` skips special methods (`contributing/checks.md` § numpydoc lint).

## Document a private helper when its behavior is unclear

A private function must have a docstring when its name and signature do not make its behavior clear. Give one sentence on what it returns, and a short example when the form of its input or output is not obvious. An example shows the behavior faster than a description, and a doctest fails when the example no longer matches the code.

```python
def _split_first(key: str) -> tuple[str, str]:
    """Split a key into its first name and the rest of the key.

    >>> _split_first('model/theta/loc')
    ('model', 'theta/loc')
    """
```

Checked by: the prose reviewer.

## Give each public function, class, and module a runnable example

The docstring of every public function, class, and module must end with an `Examples` section that runs as written. The example should show a typical call and its result, using only public names, and the test suite runs it as a doctest. Show the result as ProbPipe prints it, without converting it to a Python type such as `float`. An example shows a reader how to call the object, so it must show the code a user should write. Because continuous integration (CI) runs the example, a change that breaks it fails a test. A property may leave out the `Examples` section (§ Fill in the docstring template).

Before:

```text
Examples
--------
Use ``quantile(d, q)`` to get the quantiles of a distribution.
```

After:

```text
Examples
--------
>>> from probpipe import Normal, quantile
>>> d = Normal('x', loc=0.0, scale=1.0)
>>> quantile(d, 0.5)
0.0
```

Checked by: `numpydoc lint` for the presence of the section in a function or class other than a property (its check EX01), the prose reviewer for its presence in a module, and the doctest run in CI for whether the example runs.

## Define the mathematics an object implements

A function or class that implements a mathematical concept must define it in its `Notes` section. The definition must be precise and succinct: one sentence that introduces each symbol, followed by the formula in a `.. math::` block. Each symbol must be either the name of a parameter or defined in that sentence. Define the quantity the object computes, not the steps that compute it, as "Describe behavior, not implementation" requires.

A docstring that contains LaTeX must be a raw string (`r"""`), because in a plain string Python reads `\frac` as a form feed and `\nabla` as a newline.

Many quantities have more than one definition in the literature, and a user needs to know which one the code computes. A formula also lets a reviewer check the code against it.

Before:

```text
Kish's effective sample size (ESS).

.. math::

    n_{\mathrm{eff}} = \frac{1}{\sum_i w_i^2}

where :math:`w_i` are the **normalized** weights.  For uniform
weights this equals *n* exactly.

Computed in log-space for numerical stability:

.. math::

    n_{\mathrm{eff}}
    = \exp\!\bigl(-\log \sum_i \exp(2 \log w_i)\bigr)
```

After:

```text
Return the effective sample size of the weights.

Notes
-----
For weights :math:`w_1, \dots, w_n` that are non-negative and sum to
one, Kish's effective sample size is

.. math::

    n_{\mathrm{eff}} = \frac{1}{\sum_{i=1}^{n} w_i^2}.
```

The second formula in the first version describes how the value is computed, and the first version does not say what *n* is.

Checked by: ruff's `D301` rule for the raw string, the correctness reviewer for whether the definition matches the code, and the prose reviewer for whether the definition is present, precise, and succinct.
