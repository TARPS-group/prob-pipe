import sys
import tracemalloc
from collections.abc import Callable, Hashable

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from probpipe._testing import Box, Other
from probpipe._testing.strategies import box_trees, other_trees, trees
from probpipe.tree import (
    items,
    leaf_items,
    leaf_paths,
    leaves,
    node_at_path,
    node_class,
    nodes,
    paths,
    tree_node,
)

type Path = tuple[Hashable, ...]

_TREE_WALK_FUNCTIONS = (paths, nodes, items, leaf_paths, leaves, leaf_items)

# The object x of the running example of docs/design/trees.md.
_INNER = Box('inner', a=1.0, b=None)
_OTHER = Other(3)
_X = Box('outer', u=_INNER, v=_OTHER, w=2)

_EMPTY = Box('empty')
_SHARED = Box('shared', a=1.0)


def _assert_same_items(
    actual: tuple[tuple[Path, object], ...], expected: tuple[tuple[Path, object], ...]
) -> None:
    """Assert that two tuples of items have equal paths and the same nodes."""
    assert [path for path, _ in actual] == [path for path, _ in expected]
    assert all(a is b for (_, a), (_, b) in zip(actual, expected, strict=True)), (
        'a node differs'
    )


def _assert_same_values(
    walk: Callable[[object], tuple[object, ...]],
    actual: tuple[object, ...],
    expected: tuple[object, ...],
) -> None:
    """Assert that a walk gave the expected values: paths by ==, and nodes by identity."""
    if walk in (paths, leaf_paths):
        assert actual == expected
    elif walk in (nodes, leaves):
        assert all(a is b for a, b in zip(actual, expected, strict=True))
    else:
        _assert_same_items(actual, expected)  # pyright: ignore[reportArgumentType]  # a walk of items


def _is_leaf_of(x: object, node: object) -> bool:
    root_class = node_class(x)
    return root_class is None or node_class(node) is not root_class


class _SubBox(Box):
    """A subclass of Box, whose node class is Box."""


def _box_that_contains_itself() -> Box:
    loop = Box('loop')
    loop.children['a'] = loop
    return loop


def _box_that_contains_itself_through_a_child() -> Box:
    outer = Box('outer')
    outer.children['a'] = Box('inner', b=outer)
    return Box('root', c=outer)


def _box_that_contains_itself_after_a_deep_child() -> Box:
    root = Box('root', s=Box('s', t=Box('t', u=1)))
    root.children['z'] = Box('z', back=root)
    return root


@tree_node
class _Flattens:
    def __init__(self, result: object) -> None:
        self.result = result

    def __tree_flatten__(self) -> object:
        return self.result


class _NoFlatten(_Flattens):
    # An instance is an internal node of a tree of _Flattens with no __tree_flatten__.
    __tree_flatten__ = None  # pyright: ignore[reportAssignmentType, reportIncompatibleMethodOverride]  # the method is missing on purpose


def _box_that_is_also_an_other() -> Box:
    # Assigning __bases__ skips the check that refuses a class with two node classes.
    class Both(Box):
        pass

    Both.__bases__ = (Box, Other)
    return Both('both')


def _box_chain(depth: int) -> object:
    tree: object = 0
    for _ in range(depth):
        tree = Box('level', a=tree)
    return tree


def _box_comb(depth: int) -> object:
    tree: object = 0
    for _ in range(depth):
        tree = Box('level', a=tree, b=0, c=0)
    return tree


class _AllEqualMeta(type):
    # Makes the classes it creates equal to each other, with one hash.
    def __eq__(cls, other: object) -> bool:
        return isinstance(other, _AllEqualMeta)

    def __hash__(cls) -> int:
        return 0


class _AllEqual(metaclass=_AllEqualMeta):
    pass


class _AllEqualBox(Box, _AllEqual):
    pass


class _AllEqualLeaf(_AllEqual):
    pass


# design: trees-example-walks, trees-example-canonical-order
@pytest.mark.parametrize(
    ('walk', 'expected'),
    [
        pytest.param(
            paths, ((), ('u',), ('u', 'a'), ('u', 'b'), ('v',), ('w',)), id='paths'
        ),
        pytest.param(nodes, (_X, _INNER, 1.0, None, _OTHER, 2), id='nodes'),
        pytest.param(
            items,
            (
                ((), _X),
                (('u',), _INNER),
                (('u', 'a'), 1.0),
                (('u', 'b'), None),
                (('v',), _OTHER),
                (('w',), 2),
            ),
            id='items',
        ),
        pytest.param(
            leaf_paths, (('u', 'a'), ('u', 'b'), ('v',), ('w',)), id='leaf_paths'
        ),
        pytest.param(leaves, (1.0, None, _OTHER, 2), id='leaves'),
        pytest.param(
            leaf_items,
            ((('u', 'a'), 1.0), (('u', 'b'), None), (('v',), _OTHER), (('w',), 2)),
            id='leaf_items',
        ),
    ],
)
def test_a_walk_of_the_running_example_gives_its_values_in_canonical_order(
    walk: Callable[[object], tuple[object, ...]], expected: tuple[object, ...]
) -> None:
    _assert_same_values(walk, walk(_X), expected)


@pytest.mark.parametrize(
    ('walk', 'expected'),
    [
        pytest.param(paths, lambda x: ((),), id='paths'),
        pytest.param(nodes, lambda x: (x,), id='nodes'),
        pytest.param(items, lambda x: (((), x),), id='items'),
        pytest.param(leaf_paths, lambda x: ((),), id='leaf_paths'),
        pytest.param(leaves, lambda x: (x,), id='leaves'),
        pytest.param(leaf_items, lambda x: (((), x),), id='leaf_items'),
    ],
)
def test_a_walk_of_an_object_with_no_node_class_gives_the_object_as_one_leaf(
    walk: Callable[[object], tuple[object, ...]],
    expected: Callable[[object], tuple[object, ...]],
) -> None:
    x = [1.0]  # a list, so that a copy would not be the same object
    _assert_same_values(walk, walk(x), expected(x))


@pytest.mark.parametrize(
    ('walk', 'expected'),
    [
        pytest.param(paths, ((),), id='paths'),
        pytest.param(nodes, (_EMPTY,), id='nodes'),
        pytest.param(items, (((), _EMPTY),), id='items'),
        pytest.param(leaf_paths, (), id='leaf_paths'),
        pytest.param(leaves, (), id='leaves'),
        pytest.param(leaf_items, (), id='leaf_items'),
    ],
)
def test_a_walk_of_an_internal_node_with_no_children_gives_one_internal_node(
    walk: Callable[[object], tuple[object, ...]], expected: tuple[object, ...]
) -> None:
    _assert_same_values(walk, walk(_EMPTY), expected)


@pytest.mark.parametrize(
    'x',
    [
        pytest.param(Box('outer', u=_SubBox('inner', a=1.0)), id='subclass-below'),
        pytest.param(_SubBox('outer', u=Box('inner', a=1.0)), id='subclass-at-root'),
    ],
)
def test_paths_treats_an_instance_of_a_subclass_of_the_node_class_as_internal(
    x: Box,
) -> None:
    assert paths(x) == ((), ('u',), ('u', 'a'))


@pytest.mark.parametrize(
    'make_tree',
    [
        pytest.param(
            lambda leaf: Box('outer', u=_SubBox('inner', a=leaf)), id='subclass-below'
        ),
        pytest.param(
            lambda leaf: _SubBox('outer', u=Box('inner', a=leaf)), id='subclass-at-root'
        ),
    ],
)
def test_node_at_path_treats_an_instance_of_a_subclass_of_the_node_class_as_internal(
    make_tree: Callable[[object], Box],
) -> None:
    leaf = [1.0]
    assert node_at_path(make_tree(leaf), ('u', 'a')) is leaf


def test_paths_lists_a_shared_node_at_each_of_its_paths() -> None:
    y = Box('y', s=_SHARED, t=_SHARED)
    assert paths(y) == ((), ('s',), ('s', 'a'), ('t',), ('t', 'a'))


def test_paths_lists_a_shared_node_again_after_leaving_two_levels_below_it() -> None:
    shared = Box('shared', a=Box('inner', a=1.0))
    y = Box('y', s=shared, t=Box('w', a=shared))
    assert paths(y) == (
        (),
        ('s',),
        ('s', 'a'),
        ('s', 'a', 'a'),
        ('t',),
        ('t', 'a'),
        ('t', 'a', 'a'),
        ('t', 'a', 'a', 'a'),
    )


def test_paths_does_not_enter_a_leaf_that_holds_an_ancestor() -> None:
    root = Box('root')
    root.children['a'] = Other(root)
    assert paths(root) == ((), ('a',))


def test_leaf_paths_follows_a_tree_deeper_than_the_recursion_limit() -> None:
    depth = sys.getrecursionlimit() + 1000
    assert leaf_paths(_box_chain(depth)) == (('a',) * depth,)


# In the comb, each level has two leaves after the next level, so the walk
# reaches them only after it returns from the levels below.
@pytest.mark.parametrize(
    'make_tree',
    [pytest.param(_box_chain, id='chain'), pytest.param(_box_comb, id='comb')],
)
def test_nodes_of_a_tree_4000_levels_deep_peaks_below_8_mb(
    make_tree: Callable[[int], object],
) -> None:
    # Memory quadratic in the depth, such as a path kept for each node above the
    # current one or for each leaf waiting to be reached, would peak at about
    # 64 MB or more here.
    tree = make_tree(4000)
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    try:
        before, _ = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        nodes(tree)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        if not was_tracing:
            tracemalloc.stop()
    assert peak - before < 8_000_000


# An instance of _AllEqualBox, a subclass of Box, is an internal node, and an
# instance of _AllEqualLeaf is a leaf. Each order makes a different type the
# first that the walk meets. The walk also keeps each type it has seen alive, so
# that no other type can take its id; no test checks this, because a type would
# have to be freed by garbage collection in the middle of a walk.
@pytest.mark.parametrize(
    ('make_children', 'expected'),
    [
        pytest.param(
            lambda leaf: {'a': _AllEqualBox('inner', x=1), 'b': leaf},
            lambda leaf: (1, leaf),
            id='internal-first',
        ),
        pytest.param(
            lambda leaf: {'a': leaf, 'b': _AllEqualBox('inner', x=1)},
            lambda leaf: (leaf, 1),
            id='leaf-first',
        ),
    ],
)
def test_leaves_tells_apart_types_that_a_metaclass_makes_equal(
    make_children: Callable[[object], dict[str, object]],
    expected: Callable[[object], tuple[object, ...]],
) -> None:
    leaf = _AllEqualLeaf()
    assert leaves(Box('root', **make_children(leaf))) == expected(leaf)


@pytest.mark.parametrize(
    'walk', [pytest.param(walk, id=walk.__name__) for walk in _TREE_WALK_FUNCTIONS]
)
@pytest.mark.parametrize(
    ('make_tree', 'message'),
    [
        pytest.param(
            _box_that_contains_itself,
            r"the node at \(\) contains itself at \('a',\)",
            id='node-is-its-own-child',
        ),
        pytest.param(
            _box_that_contains_itself_through_a_child,
            r"the node at \('c',\) contains itself at \('c', 'a', 'b'\)",
            id='node-is-its-own-grandchild',
        ),
        pytest.param(
            _box_that_contains_itself_after_a_deep_child,
            r"the node at \(\) contains itself at \('z', 'back'\)",
            id='node-is-reached-again-after-a-deep-child',
        ),
    ],
)
def test_a_walk_rejects_a_tree_with_infinitely_many_paths(
    walk: Callable[[object], tuple[object, ...]],
    make_tree: Callable[[], Box],
    message: str,
) -> None:
    tree = make_tree()
    with pytest.raises(ValueError, match=f'cannot walk the tree: {message}$'):
        walk(tree)


def test_node_at_path_returns_the_node_in_a_tree_with_infinitely_many_paths() -> None:
    loop = _box_that_contains_itself()
    assert node_at_path(loop, ('a', 'a', 'a')) is loop


@pytest.mark.parametrize(
    ('path', 'expected'),
    [
        pytest.param((), _X, id='root'),
        pytest.param(('u',), _INNER, id='internal-node'),
        pytest.param(('u', 'a'), 1.0, id='leaf'),
        pytest.param(('v',), _OTHER, id='leaf-of-another-node-class'),
    ],
)
def test_node_at_path_returns_the_node_at_the_path(
    path: Path, expected: object
) -> None:
    assert node_at_path(_X, path) is expected


@pytest.mark.parametrize(
    ('x', 'path', 'message'),
    [
        pytest.param(
            _X,
            ('u', 'c'),
            r"\('u', 'c'\) is not a path of the tree: the node at \('u',\) has no "
            r"child with the label 'c'; its labels are \('a', 'b'\)",
            id='no-child-with-the-label',
        ),
        pytest.param(
            _X,
            ('v', 'value'),
            r"\('v', 'value'\) is not a path of the tree: it continues past the "
            r"leaf at \('v',\)",
            id='past-a-leaf-of-another-node-class',
        ),
        pytest.param(
            1.0,
            ('a',),
            r"\('a',\) is not a path of the tree: it continues past the leaf at \(\)",
            id='past-a-root-with-no-node-class',
        ),
    ],
)
def test_node_at_path_rejects_a_path_that_is_not_a_path_of_the_tree(
    x: object, path: Path, message: str
) -> None:
    with pytest.raises(LookupError, match=message):
        node_at_path(x, path)


def test_node_at_path_rejects_a_path_that_is_not_a_tuple() -> None:
    with pytest.raises(TypeError, match='the path must be a tuple, got str'):
        node_at_path(_X, 'ua')  # pyright: ignore[reportArgumentType]  # an untyped caller can pass a string


@pytest.mark.parametrize(
    ('node', 'error', 'message'),
    [
        pytest.param(
            _NoFlatten(None),
            TypeError,
            '_NoFlatten is a node class but has no method __tree_flatten__',
            id='no-flatten-method',
        ),
        pytest.param(
            _Flattens([('a', 1)]),
            TypeError,
            r'_Flattens.__tree_flatten__ must return a pair \(children, auxiliary data\)',
            id='not-a-pair',
        ),
        pytest.param(
            _Flattens(([('a', 1)], None)),
            TypeError,
            r'_Flattens.__tree_flatten__ must return a pair \(children, auxiliary data\)',
            id='children-not-a-tuple',
        ),
        pytest.param(
            _Flattens(((('a', 1, 2),), None)),
            TypeError,
            r'_Flattens.__tree_flatten__ must return a pair \(children, auxiliary data\)',
            id='child-not-a-pair',
        ),
        pytest.param(
            _Flattens(((([], 1),), None)),
            TypeError,
            r'_Flattens.__tree_flatten__ must return hashable labels, got the label \[\]',
            id='unhashable-label',
        ),
        pytest.param(
            _Flattens(((('a', 1), ('a', 2)), None)),
            ValueError,
            "_Flattens.__tree_flatten__ must return distinct labels, got the labels 'a' "
            "and 'a', which are equal",
            id='repeated-label',
        ),
        pytest.param(
            _Flattens((((1, 'x'), (True, 'y')), None)),
            ValueError,
            '_Flattens.__tree_flatten__ must return distinct labels, got the labels 1 '
            'and True, which are equal',
            id='equal-labels',
        ),
    ],
)
@pytest.mark.parametrize(
    ('make_tree', 'path'),
    [
        pytest.param(lambda node: node, ('a',), id='root'),
        pytest.param(
            lambda node: _Flattens(((('b', node),), None)),
            ('b', 'a'),
            id='below-the-root',
        ),
    ],
)
@pytest.mark.parametrize(
    'operation',
    [
        *(
            pytest.param(lambda x, path, walk=walk: walk(x), id=walk.__name__)
            for walk in _TREE_WALK_FUNCTIONS
        ),
        pytest.param(node_at_path, id='node_at_path'),
    ],
)
def test_the_walks_and_node_at_path_reject_a_node_whose_flattening_is_not_valid(
    operation: Callable[[object, Path], object],
    make_tree: Callable[[object], object],
    path: Path,
    node: object,
    error: type[Exception],
    message: str,
) -> None:
    tree = make_tree(node)
    with pytest.raises(error, match=message):
        operation(tree, path)


@pytest.mark.parametrize(
    'make_tree',
    [
        pytest.param(_box_that_is_also_an_other, id='root'),
        pytest.param(lambda: Box('root', a=_box_that_is_also_an_other()), id='child'),
    ],
)
@pytest.mark.parametrize(
    'operation',
    [
        *(pytest.param(walk, id=walk.__name__) for walk in _TREE_WALK_FUNCTIONS),
        pytest.param(lambda node: node_at_path(node, ('a', 'a')), id='node_at_path'),
    ],
)
def test_the_walks_and_node_at_path_reject_a_node_whose_type_has_two_node_classes(
    operation: Callable[[object], object],
    make_tree: Callable[[], Box],
) -> None:
    with pytest.raises(
        TypeError,
        match='cannot find the node class of an object of type Both: Both is a '
        'subclass of two node classes, Box and Other',
    ):
        operation(make_tree())


def test_node_at_path_rejects_a_root_whose_type_has_two_node_classes_at_the_empty_path() -> (
    None
):
    with pytest.raises(
        TypeError, match='Both is a subclass of two node classes, Box and Other'
    ):
        node_at_path(_box_that_is_also_an_other(), ())


@pytest.mark.parametrize(
    ('make_node', 'make_root', 'path'),
    [
        pytest.param(
            lambda: _NoFlatten(None),
            lambda node: _Flattens(((('a', node),), None)),
            ('a',),
            id='no-flatten-method',
        ),
        pytest.param(
            lambda: _Flattens(((('x', 1), ('x', 2)), None)),
            lambda node: _Flattens(((('a', node),), None)),
            ('a',),
            id='repeated-label',
        ),
        pytest.param(
            _box_that_is_also_an_other,
            Other,
            ('value',),
            id='two-node-classes',
        ),
    ],
)
def test_node_at_path_does_not_check_the_node_it_returns(
    make_node: Callable[[], object],
    make_root: Callable[[object], object],
    path: Path,
) -> None:
    node = make_node()
    assert node_at_path(make_root(node), path) is node


def test_node_at_path_compares_labels_with_equality() -> None:
    # Two large integers built apart are equal, and are different objects.
    label, equal_label = int('1' * 30), int('1' * 30)
    assert label is not equal_label
    node = _Flattens((((label, 'child'),), None))
    assert node_at_path(node, (equal_label,)) == 'child'


@given(trees())
@example(_X)
@example(_EMPTY)  # an internal node with no children
def test_items_pairs_each_path_with_the_node_at_it(x: object) -> None:
    for path, node in items(x):
        assert node_at_path(x, path) is node


# design: trees-walks
@pytest.mark.parametrize(
    ('walk', 'select'),
    [
        pytest.param(paths, lambda x, path, node: (True, path), id='paths'),
        pytest.param(nodes, lambda x, path, node: (True, node), id='nodes'),
        pytest.param(
            leaf_paths,
            lambda x, path, node: (_is_leaf_of(x, node), path),
            id='leaf_paths',
        ),
        pytest.param(
            leaves, lambda x, path, node: (_is_leaf_of(x, node), node), id='leaves'
        ),
        pytest.param(
            leaf_items,
            lambda x, path, node: (_is_leaf_of(x, node), (path, node)),
            id='leaf_items',
        ),
    ],
)
@given(x=trees())
@example(x=_X)
@example(x=_EMPTY)
@example(x=Box('y', s=_SHARED, t=_SHARED))
def test_each_walk_selects_its_values_from_the_items_in_order(
    walk: Callable[[object], tuple[object, ...]],
    select: Callable[[object, Path, object], tuple[bool, object]],
    x: object,
) -> None:
    selected = [select(x, path, node) for path, node in items(x)]
    expected = [value for keep, value in selected if keep]
    _assert_same_values(walk, walk(x), tuple(expected))


# design: trees-canonical-order
@given(st.one_of(box_trees(), other_trees()))
@example(_X)
def test_the_paths_of_an_internal_node_are_its_path_then_the_paths_under_each_child(
    x: Box | Other,
) -> None:
    expected: list[Path] = [()]
    children, _ = x.__tree_flatten__()
    for label, child in children:
        if _is_leaf_of(x, child):
            expected.append((label,))
        else:
            expected.extend((label, *path) for path in paths(child))
    assert paths(x) == tuple(expected)


# design: trees-internal-node-tree
@given(trees())
@example(_X)
def test_items_of_an_internal_node_are_the_items_under_its_path(x: object) -> None:
    for prefix, node in items(x):
        if _is_leaf_of(x, node):
            continue
        under = [
            (path[len(prefix) :], subnode)
            for path, subnode in items(x)
            if path[: len(prefix)] == prefix
        ]
        _assert_same_items(items(node), tuple(under))
