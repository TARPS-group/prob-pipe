"""Hypothesis strategies for the tests of ProbPipe."""

from collections.abc import Callable

from hypothesis import strategies as st

from probpipe._testing._node_classes import Box, Other

# Single letters, so that a label is never 'tag', the name of the first
# parameter of Box.
_LABELS = st.sampled_from('abcdef')
_TAGS = st.text(max_size=3)
_OBJECTS_WITH_NO_NODE_CLASS = st.one_of(
    st.none(), st.integers(), st.floats(allow_nan=False), st.text(max_size=3)
)
_MAX_DEPTH = 3
_MAX_CHILDREN = 3


def trees() -> st.SearchStrategy[object]:
    """Return a strategy for objects to view as trees.

    An object drawn is an object with no node class, a tree whose root is a
    ``Box``, or a tree whose root is an ``Other``.
    """
    # Each of the three kinds is drawn as often as the others. one_of would
    # flatten _OBJECTS_WITH_NO_NODE_CLASS into its four strategies, and draw
    # an object with no node class two times in three.
    strategy_of_each_kind = st.sampled_from(
        [_OBJECTS_WITH_NO_NODE_CLASS, box_trees(), other_trees()]
    )
    return strategy_of_each_kind.flatmap(lambda strategy: strategy)


def box_trees() -> st.SearchStrategy[Box]:
    """Return a strategy for trees whose root is a ``Box``.

    The trees include internal nodes with no children, instances of ``Other``
    as leaves, and the same object at more than one path. A leaf that is an
    ``Other`` may hold a ``Box`` that is also an internal node of the tree.
    """
    return _trees_with_root_of_class(Box)


def other_trees() -> st.SearchStrategy[Other]:
    """Return a strategy for trees whose root is an ``Other``.

    Each internal node has one child, so no object is at more than one path.
    The leaf may be a ``Box``.
    """
    return _trees_with_root_of_class(Other)


@st.composite
def _trees_with_root_of_class[N: (Box, Other)](
    draw: st.DrawFn, node_class: type[N]
) -> N:
    return _draw_internal_node(draw, node_class, _MAX_DEPTH, reusable_nodes=[])


def _draw_internal_node[N: (Box, Other)](
    draw: st.DrawFn, node_class: type[N], depth: int, reusable_nodes: list[object]
) -> N:
    """Draw an instance of *node_class*, and add it to *reusable_nodes*.

    At most *depth* levels of new internal nodes are drawn below it. A node
    drawn again from *reusable_nodes* may add more levels.
    """
    if node_class is Box:
        children = _draw_box_children(
            draw, lambda: _draw_node(draw, node_class, depth, reusable_nodes)
        )
        node = node_class(draw(_TAGS), **children)
    else:
        node = node_class(_draw_node(draw, node_class, depth, reusable_nodes))
    reusable_nodes.append(node)
    return node


def _draw_node[N: (Box, Other)](
    draw: st.DrawFn, node_class: type[N], depth: int, reusable_nodes: list[object]
) -> object:
    """Draw a node of a tree whose root is an instance of *node_class*.

    *reusable_nodes* holds the internal nodes and the instances of the other
    node class completed so far, and a node drawn may be one of them. A node
    is added to it only after all its children are drawn, so no node of a
    drawn tree contains itself.
    """
    kinds = ['no node class', 'other node class']
    if depth > 0:
        kinds.append('internal')
    if reusable_nodes:
        kinds.append('reused')
    kind = draw(st.sampled_from(kinds))
    if kind == 'no node class':
        return draw(_OBJECTS_WITH_NO_NODE_CLASS)
    if kind == 'reused':
        return draw(st.sampled_from(reusable_nodes))
    if kind == 'internal':
        return _draw_internal_node(draw, node_class, depth - 1, reusable_nodes)
    return _draw_other_class_leaf(draw, node_class, reusable_nodes)


def _draw_other_class_leaf(
    draw: st.DrawFn, node_class: type[Box | Other], reusable_nodes: list[object]
) -> Box | Other:
    """Draw a leaf of the other node class, and add it to *reusable_nodes*.

    The leaf is an ``Other`` when *node_class* is ``Box``, and a ``Box`` when
    it is ``Other``. Its children are objects with no node class, or nodes in
    *reusable_nodes*, which may be instances of *node_class*.
    """
    child_strategy = (
        st.one_of(_OBJECTS_WITH_NO_NODE_CLASS, st.sampled_from(reusable_nodes))
        if reusable_nodes
        else _OBJECTS_WITH_NO_NODE_CLASS
    )
    if node_class is Box:
        leaf = Other(draw(child_strategy))
    else:
        leaf = Box(
            draw(_TAGS), **_draw_box_children(draw, lambda: draw(child_strategy))
        )
    reusable_nodes.append(leaf)
    return leaf


def _draw_box_children(
    draw: st.DrawFn, draw_child: Callable[[], object]
) -> dict[str, object]:
    """Draw the labelled children of a ``Box``, each with *draw_child*."""
    labels = draw(st.lists(_LABELS, unique=True, max_size=_MAX_CHILDREN))
    return {label: draw_child() for label in labels}
