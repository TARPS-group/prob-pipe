# Test rules

These rules cover what a test checks, where it goes, how it is named, how long it may take, and the order of the code in a test file. `contributing/testing.md` explains what the tests are for and how they are organized. Test code must also follow `contributing/rules/code.md`.

Each rule states the requirement and its justification, gives an example, and describes how it is checked. The examples use the node classes `Box` and `Other` and the object `x` of `docs/design/trees.md` § Running example. The names of tests and helpers, and the error messages, are illustrative.

## Search the existing tests before writing one

Before writing a test, search the tests of the module that the change touches, the tests of the functions it calls and of the functions that call it, and `probpipe._testing`. Write a new test only when no existing test checks the contract and no new case of an existing test can check it.

When a contract changes, every test of it must change too. When two tests check one contract, a developer can update one and miss the other.

Before, a new file `tests/tree/test_replace_leaves_validation.py` with a test of too few leaves, while `tests/tree/test_replace_leaves.py` already tests the leaves that `replace_leaves` refuses.

After, a new case of the existing parametrized test:

```python
pytest.param((1, 2), 'needs 4 leaves, got 2', id='too-few-leaves'),
```

Checked by: the correctness reviewer.

## Test each contract in `tests/`, even when a doctest shows it

Each contract must have a test in `tests/`. A doctest does not count as that test.

A doctest shows a typical call to a reader of the docstring, and it leaves out the edge cases and the errors.

Before, `leaf_paths` checked only by the doctest of its docstring, which shows the leaf paths of `x`.

After, a test in `tests/tree/test_walks.py` as well, with cases for an object with no node class and for an internal node with no children.

Checked by: the coverage check in CI for code that only a doctest runs, because the check counts only the tests in `tests/`, and the correctness reviewer.

## Write each test as a plain function in the file for its contract

A test must be in the file for its contract (`contributing/testing.md` § Where the tests go). A test must be a plain function, not a method of a test class, and it must have no docstring: its name states what it checks, and a comment explains anything more.

A developer can then find the tests of a function from its module and its name alone. A test class adds a level of nesting that the file already provides, and pytest reports a failing test by its name, not by its docstring.

Before, every test of `probpipe.tree` in one file, `tests/test_tree.py`, as methods of a class `TestTree`.

After, plain functions in `tests/tree/test_node_classes.py`, `tests/tree/test_walks.py`, and `tests/tree/test_structure.py`.

Checked by: the correctness reviewer.

## Put the values and helpers of a test file before its tests

In a test file, the imports must come first, then the module-level values, then the fixtures and the helper functions and classes, and then the tests. Examples of module-level values are constants, Hypothesis strategies, and objects that tests use as inputs. As in a module of the package, a definition may leave this order only as far as code that runs while the file is imported requires: a module-level value that uses a helper class, for example, must come after that class.

This order differs from the order of a module of the package (`contributing/rules/code.md` § Put the public interface of a module before its helpers), for three reasons:

- Python runs the decorators of a test, and the arguments of `pytest.mark.parametrize`, when pytest imports the file. Every value that they use, such as the strategy in `@given(_INSTANCES)` or a helper passed in a `pytest.param`, must therefore be defined above the test. With every value and helper above the tests, every test meets this requirement, and nobody has to check which names each decorator uses.
- A test file has no public interface, so nothing needs to come before its tests. A developer opens the file from the name of a failing test, or to check whether a contract is tested, and finds the tests together after the helpers.
- pytest suites commonly put the fixtures and strategies of a file at its top.

Before, an order that fails when pytest imports the file, because `_INSTANCES` is not yet defined when `@given` runs:

```python
@given(_INSTANCES)
def test_tree_flatten_returns_distinct_child_labels(y):
    labels = _child_labels(y)
    assert len(set(labels)) == len(labels)


def _child_labels(y):
    children, _ = y.__tree_flatten__()
    return tuple(label for label, _ in children)


_INSTANCES = st.one_of(box_trees(), other_trees())
```

After:

```python
_INSTANCES = st.one_of(box_trees(), other_trees())


def _child_labels(y):
    children, _ = y.__tree_flatten__()
    return tuple(label for label, _ in children)


@given(_INSTANCES)
def test_tree_flatten_returns_distinct_child_labels(y):
    labels = _child_labels(y)
    assert len(set(labels)) == len(labels)
```

Checked by: the design reviewer.

## Test one contract in each test, and name the test for it

A test must check one contract. Its name must state that contract as a fact about the function, in the form `test_<function>_<what it does>`. A name such as `test_basic`, `test_flatten2`, or `test_issue_412` must not be used.

When a test fails, its name is the first thing the developer reads. A test that checks several contracts stops at the first failed assertion, so it hides whether the others still hold.

Before:

```python
def test_replace_leaves():
    assert replace_leaves(x, leaves(x)) is x
    z = replace_leaves(x, (1, 2, 3, 4))
    assert leaves(z) == (1, 2, 3, 4)
```

After:

```python
def test_replace_leaves_returns_x_when_no_leaf_changes():
    assert replace_leaves(x, leaves(x)) is x


def test_replace_leaves_puts_the_new_leaves_in_canonical_order():
    z = replace_leaves(x, (1, 2, 3, 4))
    assert leaves(z) == (1, 2, 3, 4)
```

Checked by: the prose reviewer for the name, and the correctness reviewer for one contract in each test.

## Test through the public interface

A test must call only the public functions and classes of the code it tests. A private function must be tested through the public behavior that uses it.

A test of a private function can fail when the function changes, even when no contract changed.

Before, a test that imports `_child_paths` from `probpipe.tree._walks` and checks the child paths it returns.

After:

```python
def test_paths_returns_the_paths_in_canonical_order():
    assert paths(x) == ((), ('u',), ('u', 'a'), ('u', 'b'), ('v',), ('w',))
```

Checked by: the correctness reviewer.

## Assert exactly what the name claims

An assertion must check the claim that the test's name states, no less:

- that a result is a given object, with `is`;
- that two trees are equal, with `equal`;
- that two arrays are equal, with a check of their shapes and dtypes as well as their values.

A weaker assertion passes on wrong code. For example, `==` on two arrays of different dtypes can still return `True` in every element.

Before, a test that passes when `map_leaves` builds every node anew:

```python
def test_map_leaves_with_identity_returns_x_itself():
    assert equal(map_leaves(lambda v: v, x), x)
```

After:

```python
def test_map_leaves_with_identity_returns_x_itself():
    assert map_leaves(lambda v: v, x) is x
```

Checked by: the correctness reviewer.

## Check that each new test fails when the code is wrong

Before committing a new test, run it on wrong code and confirm that it fails. Either write the test first and run it before the code it checks exists, or write it after the code, change the code on purpose so that it breaks the contract, run the test, and then undo the change.

A test that passes on wrong code checks nothing. Running it only on correct code cannot reveal this, because such a test passes there too.

Before, a test that still passes when `leaves` wrongly returns `()`, because the loop body then never runs:

```python
def test_leaves_returns_no_internal_node():
    for leaf in leaves(x):
        assert not isinstance(leaf, Box)
```

After, a test that fails on an empty result as well:

```python
def test_leaves_returns_no_internal_node():
    assert [isinstance(leaf, Box) for leaf in leaves(x)] == [False, False, False, False]
```

Checked by: ruff's `B015` rule for a comparison written without `assert`, and the correctness reviewer for assertions that hold for any result.

## Write the cases of one contract as one parametrized test

When cases differ only in their inputs and expected results, they must be one test with `pytest.mark.parametrize`. Each case must be a `pytest.param` with an `id` that describes its input.

A new case is then one line, a reader sees all the cases together, and pytest reports a failing case by its `id`.

Before:

```python
def test_node_at_path_missing_label():
    with pytest.raises(ValueError, match="no child with the label 'c'"):
        node_at_path(x, ('u', 'c'))


def test_node_at_path_past_leaf():
    with pytest.raises(ValueError, match='past the leaf'):
        node_at_path(x, ('v', 'value'))
```

After:

```python
@pytest.mark.parametrize(
    ('path', 'message'),
    [
        pytest.param(('u', 'c'), "no child with the label 'c'", id='missing-label'),
        pytest.param(('v', 'value'), 'past the leaf', id='past-a-leaf'),
    ],
)
def test_node_at_path_rejects_a_path_not_in_the_tree(path, message):
    with pytest.raises(ValueError, match=message):
        node_at_path(x, path)
```

Checked by: the correctness reviewer.

## Test a property with a property test

A property, a statement that must hold for every input, must be tested by one Hypothesis property test. A proposition of `docs/design/` is a property, and so is a requirement of `docs/design/` on a class of ProbPipe or of its test code (`contributing/testing.md` § Contracts from the design). The test must cite the label of the proposition or the requirement in a comment. An edge case that the test must always check must be listed with `@example`, which Hypothesis runs on every run of the test, as `Box('empty')` is in the test below.

A proposition may go without a property test only when such a test would be impractical, such as a test of every possible node class, or of little use, such as a test of a proposition that only restates a definition. The test file of its module must then cite its label in a comment that gives the reason.

A strategy must build valid inputs directly, with `builds`, `composite`, or `recursive`. It must not generate inputs and then discard the invalid ones with `filter` or `assume`.

One property test replaces the hand-written cases that would each check one input, and Hypothesis reports the smallest failing input it finds. Discarding inputs slows the test, and the inputs that are kept can cover only part of what the property states.

Before, three tests that each check the round trip on one hand-written object: `test_unflatten_round_trip_flat`, `test_unflatten_round_trip_nested`, and `test_unflatten_round_trip_empty`.

After:

```python
# design: trees-unflatten-result
@given(trees())
@example(Box('empty'))  # an internal node with no children
@example(1.0)  # an object with no node class
def test_unflatten_of_flatten_returns_the_same_structure_and_leaves(tree):
    leaves_of_tree, tree_structure = flatten(tree)
    rebuilt = tree_structure.unflatten(leaves_of_tree)
    assert structure(rebuilt) == tree_structure
    assert all(a is b for a, b in zip(leaves(rebuilt), leaves_of_tree, strict=True))
```

Checked by: the correctness reviewer, and Hypothesis's health checks, which fail a test whose strategy discards too many inputs.

## Add a regression test as a case of the contract it checks

When a PR fixes a bug, it must add the input that showed the bug to the existing test of the contract that the bug broke: as a `pytest.param` case, or as an `@example` of a property test. The case's `id` or comment must describe the input, not the bug. A new test function must be added only when no existing test checks that contract.

A bug shows that a test missed an input, so the input belongs in that test. A test named after a bug does not say what it checks.

Before, a new test `test_issue_412` that checks `map_leaves` on `Box('empty')`.

After, a new `@example` on the existing property test:

```python
@given(trees())
@example(Box('empty'))  # an internal node with no children
def test_map_leaves_with_identity_returns_the_tree_itself(tree):
    assert map_leaves(lambda v: v, tree) is tree
```

Checked by: the prose reviewer for the name and the `id`, and the correctness reviewer for the test that the case is added to.

## Check an error by its type and its message

A test of an error must name the exception's class and match its message with `match=`. The `with pytest.raises` block must contain only the call that raises. A test of a warning must do the same with `pytest.warns`.

`pytest.raises(Exception)` also passes when the code fails for another reason, such as a `TypeError` from a mistake in the test. A block of several statements also passes when an earlier statement raises the error.

Before:

```python
with pytest.raises(Exception):
    t = structure(x)
    t.unflatten((0, 0, 0))
```

After:

```python
t = structure(x)
with pytest.raises(ValueError, match='needs 4 leaves, got 3'):
    t.unflatten((0, 0, 0))
```

Checked by: ruff's `PT011` and `PT030` rules for a missing `match=`, its `PT012` and `PT031` rules for a block of several statements, and the correctness reviewer for the exception's class.

## Define shared test code once

Test code that more than one test file uses must be defined once, in the place that `contributing/testing.md` § Shared test code gives.

Copies of test code come to differ when one copy is changed and the others are not, as copies of any code do (`contributing/rules/code.md` § Define each computation once).

Before, `Box` defined again at the top of three test files.

After, `from probpipe._testing import Box` in each of them.

Checked by: the design reviewer.

## Write the expected result in the test

The values that a test's assertions depend on must be written in the test. A shared helper may build a test's input, but not its expected result.

A test whose expected result a helper computes cannot be checked by reading the test, and a mistake in the helper can make the test pass on wrong code.

Before:

```python
def test_leaf_paths_returns_the_leaf_paths_in_canonical_order():
    assert leaf_paths(x) == expected_leaf_paths(x)
```

After:

```python
def test_leaf_paths_returns_the_leaf_paths_in_canonical_order():
    assert leaf_paths(x) == (('u', 'a'), ('u', 'b'), ('v',), ('w',))
```

Checked by: the correctness reviewer.

## Make each test give the same result on every run

The result of a test must not depend on the order in which the tests run, on the time, or on random numbers drawn without a fixed seed or key. A test that fails only on some runs must be fixed, not run again.

A failure of such a test does not show whether the developer's change broke a contract.

Before, a test whose input comes from `np.random.normal(size=3)`, which draws from NumPy's global generator.

After, the same input from `np.random.default_rng(0).normal(size=3)`.

Checked by: the correctness reviewer.

## Keep each test fast

A test's inputs should be the smallest that check its contract. A test that needs longer than the time limit of each test in CI, 2 s, must be marked `slow` (`contributing/testing.md` § How the suite is configured). A comment beside the marker must say why the test cannot be made faster. A test must not set its own Hypothesis settings, such as its number of inputs, or its own time limit.

A slow test costs every developer on every run of the suite. A test marked `slow` without a reason gives the next developer no way to tell whether it could be made faster.

Before, a property test decorated with `@settings(max_examples=2000)`, on trees of up to 10,000 leaves.

After, the same test without `@settings`, on trees of the default size of the strategy.

Before, a test marked `slow` with no reason:

```python
@pytest.mark.slow
def test_nuts_draws_have_the_mean_of_the_target():
```

After:

```python
@pytest.mark.slow  # the check of convergence needs 4 chains of 10,000 steps each
def test_nuts_draws_have_the_mean_of_the_target():
```

Checked by: the time limits in CI, ruff's `TID251` rule for Hypothesis settings or a time limit set in a test, and the correctness reviewer for the size of the inputs and the reason beside each `slow` marker.
