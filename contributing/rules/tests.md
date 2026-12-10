# Test rules

The tests check that the code keeps its contracts: what its docstrings, its error messages, and `design/` say it does. A test is read by a developer whose change made it fail, who must tell from the test alone which contract broke. These rules cover what a test checks, where it goes, how it is named, and how long it may take. Test code must also follow `contributing/rules/code.md`.

Each rule states the requirement and its justification, gives an example, and describes how it is checked. The examples use the node classes `Box` and `Other` and the object `x` of `design/trees.md` § Running example. The names of tests and helpers, and the error messages, are illustrative.

## Search the existing tests before writing one

Before writing a test, list the contracts that the change adds or changes. For each one, search the existing tests:

- the tests of the module that the change touches;
- the tests of the functions that the changed code calls, and of the functions that call it;
- the shared test code (§ Define shared test code once).

Then decide, for each contract, whether an existing test already checks it, whether a new case of an existing test can check it, or whether it needs a new test. A new test must be written only when no existing test can check the contract. The "Test plan" section of the PR description must list the existing tests that the PR extends.

A test written without this search can repeat an existing test, and two tests of one contract can come to disagree. The search also shows the contracts of nearby code that the change relies on, which tests written from the changed function alone would leave out.

Before, a PR that adds a check to `replace_leaves` adds a new file, while `tests/tree/test_replace_leaves.py` already tests the leaves that `replace_leaves` refuses:

```python
# tests/tree/test_replace_leaves_validation.py
def test_replace_leaves_wrong_count():
    with pytest.raises(ValueError):
        replace_leaves(x, (1, 2))
```

After, a new case in the list of cases of the existing parametrized test `test_replace_leaves_rejects_invalid_leaves` (§ Write the cases of one contract as one parametrized test):

```python
pytest.param((1, 2), 'needs 4 leaves, got 2', id='too-few-leaves'),
```

Checked by: the correctness reviewer, which searches the tests for one that already checks the contract of each new test.

## Put each test in the file for its contract

The tests of a public module must be in the directory of `tests/` that matches the module's path, such as `tests/tree/` for `probpipe.tree`. Each file must hold the tests of one public class or of one group of related public functions, and its name must say which, as in `test_walks.py`. A test must be a plain function, not a method of a test class, and it must have no docstring: its name states what it checks, and a comment explains anything more.

A developer can then find the tests of a function from its module and its name alone, and each contract has one place where its test belongs. A test class adds a level of nesting that the file already provides. pytest reports a failing test by its name, so the name, not a docstring, must carry the meaning.

Before:

```text
tests/test_tree.py      every test of probpipe.tree, in one file
tests/test_misc.py
```

After:

```text
tests/tree/test_node_classes.py
tests/tree/test_walks.py
tests/tree/test_structure.py
```

Checked by: the correctness reviewer.

## Test one contract in each test, and name the test for it

A test must check one contract: one statement of a docstring, an error message, or `design/`. Its name must state that contract as a fact about the function, in the form `test_<function>_<what it does>`. A name such as `test_basic`, `test_flatten2`, or `test_issue_412` must not be used.

When a test fails, its name is the first thing the developer reads, and it must say which contract broke. A test that checks several contracts stops at the first failed assertion, so it hides whether the others still hold.

Before:

```python
def test_replace_leaves():
    assert replace_leaves(x, leaves(x)) is x
    z = replace_leaves(x, (0, 0, 0, 0))
    assert leaves(z) == (0, 0, 0, 0)
```

After:

```python
def test_replace_leaves_returns_x_when_no_leaf_changes():
    assert replace_leaves(x, leaves(x)) is x


def test_replace_leaves_returns_the_new_leaves_in_canonical_order():
    z = replace_leaves(x, (0, 0, 0, 0))
    assert leaves(z) == (0, 0, 0, 0)
```

Checked by: the prose reviewer for the name, and the correctness reviewer for one contract in each test.

## Test through the public interface

A test must call only public functions and classes. A private function must be tested through the public behavior that uses it. A private function whose docstring has an example is also checked by that doctest.

A test of a private function fails when the function is changed, even when no contract changed, and it checks behavior that no user relies on.

Before:

```python
from probpipe.tree._walks import _child_paths


def test_child_paths():
    assert _child_paths(x, ()) == (('u',), ('v',), ('w',))
```

After:

```python
from probpipe.tree import paths


def test_paths_puts_each_node_before_its_children():
    assert paths(x) == ((), ('u',), ('u', 'a'), ('u', 'b'), ('v',), ('w',))
```

Checked by: the correctness reviewer.

## Assert exactly what the name claims

An assertion must check the claim that the test's name states, no less:

- that a result is a given object, with `is`;
- that two trees are equal, with `equal`;
- that two arrays are equal, with a check of their shapes and dtypes as well as their values.

A weaker assertion passes on wrong code. For example, `==` on instances of a class that does not define `__eq__` compares them by identity, and `==` on two arrays of different dtypes can still return `True` in every element.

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

Before:

```python
assert (result == expected).all()
```

After:

```python
np.testing.assert_array_equal(result, expected, strict=True)
```

Checked by: the correctness reviewer, ruff's `B015` rule for a comparison without `assert`, and ruff's `PT018` rule for an assertion that joins several conditions with `and`.

## See each new test fail

Each new test must have been seen to fail: before the code it checks was written, or after that code was broken on purpose and before it was restored. A test that passes on wrong code checks nothing, and a test run on correct code alone cannot show this. To find such tests in a whole module, run a mutation tester such as `mutmut`, which changes the code in many small ways and reports each change that no test detects.

Before, a test that passes for any result of `leaves`, because `Box('empty')` has no leaves and the loop body never runs:

```python
def test_leaves_returns_no_internal_node():
    for leaf in leaves(Box('empty')):
        assert not isinstance(leaf, Box)
```

After, on an object with internal nodes, so that the test fails when `leaves` returns one of them:

```python
def test_leaves_returns_no_internal_node():
    assert not any(isinstance(leaf, Box) for leaf in leaves(x))
```

Checked by: the correctness reviewer, which looks for assertions that hold for any result.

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

Checked by: the correctness reviewer, ruff's `PT006` and `PT007` rules for the form of the arguments, ruff's `PT014` rule for duplicate cases, and pytest's `strict_parametrization_ids` for duplicate ids.

## Test a law with a property test

A *law* is a statement that must hold for every input, such as a round trip: rebuilding an object from its flattening gives back its leaves. A law must be tested by one Hypothesis property test, which generates the inputs. The inputs that the test must always check, such as an empty node or an object with no node class, must be pinned with `@example`.

A strategy must build valid inputs directly, with `builds`, `composite`, or `recursive`. It must not generate inputs and then discard the invalid ones with `filter` or `assume`: discarding inputs slows the test, and the inputs that are kept can cover only part of what the law states.

One property test checks a law on many inputs, and it replaces the hand-written cases that would each check one. When the test fails, Hypothesis reports the smallest failing input it finds.

Before, three tests that each check the round trip on one hand-written object: `test_unflatten_round_trip_flat`, `test_unflatten_round_trip_nested`, and `test_unflatten_round_trip_empty`.

After:

```python
@given(trees())
@example(Box('empty'))  # an internal node with no children
@example(1.0)  # an object with no node class
def test_unflatten_of_flatten_returns_the_same_leaves(tree):
    leaves_of_tree, tree_structure = flatten(tree)
    rebuilt = tree_structure.unflatten(leaves_of_tree)
    assert structure(rebuilt) == tree_structure
    assert all(a is b for a, b in zip(leaves(rebuilt), leaves_of_tree, strict=True))
```

Checked by: the correctness reviewer, and Hypothesis's health checks, which fail a test whose strategy discards too many inputs.

## Add a regression test as a case of the contract it checks

When a PR fixes a bug, it must add the input that showed the bug to the existing test of the contract that the bug broke: as a `pytest.param` case of a parametrized test, or as an `@example` of a property test. The case's `id` or comment must describe the input, not the bug. A new test function must be added only when no existing test checks that contract, and its name must state the contract (§ Test one contract in each test, and name the test for it).

A bug shows that a test missed an input, so the input belongs in that test. A test named after a bug, such as `test_issue_412`, does not say what it checks. Such tests accumulate, and each one repeats part of an existing test.

Before:

```python
def test_issue_412():
    # map_leaves failed on a node with no children
    y = Box('empty')
    assert map_leaves(lambda v: v, y) is y
```

After:

```python
@given(trees())
@example(Box('empty'))  # an internal node with no children
def test_map_leaves_with_identity_returns_x_itself(tree):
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

Checked by: ruff's `PT011` rule for a broad exception class without `match=`, ruff's `PT012` and `PT031` rules for a block of several statements, and the correctness reviewer.

## Define shared test code once

Test code that more than one test file uses must be defined once:

- a fixture that the tests of one directory use, in the `conftest.py` of that directory;
- a Hypothesis strategy, an example class such as `Box`, or a helper that builds inputs, in `probpipe._testing`.

No module of the package may import `probpipe._testing`, which holds only test code.

The values that a test's assertions depend on must be written in the test. A shared helper may build a test's input, but the expected result must be visible where the test asserts it.

Copies of test code drift apart, as copies of any code do (`contributing/rules/code.md` § Define each computation once). A test whose expected result is computed by a helper cannot be checked by reading the test, and a mistake in the helper can make the test pass on wrong code.

Before, `Box` defined again at the top of three test files.

After:

```python
from probpipe._testing import Box, trees
```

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

Checked by: the design reviewer for copied test code, and the correctness reviewer for expected results that a helper computes.

## Keep each test fast

Each test must finish within the time limit that `pytest-fail-slow` sets in `pyproject.toml`. A test that needs longer must be marked `slow`, and it then runs only when selected with `uv run pytest -m slow`. A test's inputs should be the smallest that check its contract. A property test must not set its own number of examples: the Hypothesis profiles in `tests/conftest.py` set it for every property test, with fewer examples on a developer's machine than in CI.

Every developer runs the whole suite on every change, so a slow test costs each of them on each run, and a slow suite is run less often.

Before:

```python
@settings(max_examples=2000)
@given(trees(max_leaves=10_000))
def test_map_leaves_with_identity_returns_x_itself(tree): ...
```

After:

```python
@given(trees())
def test_map_leaves_with_identity_returns_x_itself(tree): ...
```

Checked by: `pytest-fail-slow` in CI, the report of the slowest tests that CI prints with `--durations`, and the correctness reviewer for `settings` on a test.

## Cover each branch of new code

Each branch of new code should be run by at least one test. CI measures branch coverage with `coverage`, and it fails when the tests run less than 95% of the package's branches.

Coverage shows which code the tests run, and it finds a branch that no test reaches. It does not show whether a test checks the result of the code it runs, which § Assert exactly what the name claims and § See each new test fail cover.

Before, a branch that no test runs:

```python
if not children:
    return node  # no test builds a node without children
```

After, the edge case pinned in the property test of that contract:

```python
@example(Box('empty'))  # an internal node with no children
```

Checked by: `coverage` in CI.
