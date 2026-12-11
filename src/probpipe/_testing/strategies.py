"""Hypothesis strategies for the tests of ProbPipe."""

from collections.abc import Callable

from hypothesis import strategies as st

from probpipe._testing._node_classes import Box, Other

# Single letters, so that a label is never 'tag', the name of the first
# parameter of Box.
_LABELS = st.sampled_from('abcdef')
_TAGS = st.text(max_size=3)
# Objects with no node class.
_PLAIN_VALUES = st.one_of(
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
    # flatten _PLAIN_VALUES into its four strategies, and draw an object with
    # no node class two times in three.
    kinds = st.sampled_from([_PLAIN_VALUES, box_trees(), other_trees()])
    return kinds.flatmap(lambda kind: kind)


def box_trees() -> st.SearchStrategy[Box]:
    """Return a strategy for trees whose root is a ``Box``.

    The trees include internal nodes with no children, instances of ``Other``
    as leaves, and the same object at more than one path. A leaf that is an
    ``Other`` may hold a ``Box`` that is also an internal node of the tree.
    """
    return _rooted_trees(Box)


def other_trees() -> st.SearchStrategy[Other]:
    """Return a strategy for trees whose root is an ``Other``.

    Each internal node has one child, so no object is at more than one path.
    The leaf may be a ``Box``.
    """
    return _rooted_trees(Other)


@st.composite
def _rooted_trees[N: (Box, Other)](draw: st.DrawFn, node_class: type[N]) -> N:
    reusable_nodes: list[object] = []
    return _draw_internal_node(draw, node_class, _MAX_DEPTH, reusable_nodes)


def _draw_node[N: (Box, Other)](
    draw: st.DrawFn, node_class: type[N], depth: int, reusable_nodes: list[object]
) -> object:
    """Draw a node of a tree whose root is an instance of *node_class*.

    *reusable_nodes* holds the internal nodes and the instances of the other
    node class completed so far, and a node drawn may be one of them. A node
    is added to it only after all its children are drawn, so no node of a
    drawn tree contains itself.
    """
    kinds = ['leaf', 'other-class leaf']
    if depth > 0:
        kinds.append('internal')
    if reusable_nodes:
        kinds.append('reused')
    kind = draw(st.sampled_from(kinds))
    if kind == 'leaf':
        return draw(_PLAIN_VALUES)
    if kind == 'reused':
        return draw(st.sampled_from(list(reusable_nodes)))
    if kind == 'internal':
        return _draw_internal_node(draw, node_class, depth - 1, reusable_nodes)
    # The children of an instance of the other node class are objects with no
    # node class, or nodes completed so far, which may be instances of node_class.
    child_strategy = (
        st.one_of(_PLAIN_VALUES, st.sampled_from(list(reusable_nodes)))
        if reusable_nodes
        else _PLAIN_VALUES
    )
    other_class_leaf = (
        Other(draw(child_strategy))
        if node_class is Box
        else Box(draw(_TAGS), **_draw_box_children(draw, lambda: draw(child_strategy)))
    )
    reusable_nodes.append(other_class_leaf)
    return other_class_leaf


def _draw_internal_node[N: (Box, Other)](
    draw: st.DrawFn, node_class: type[N], depth: int, reusable_nodes: list[object]
) -> N:
    if node_class is Box:
        children = _draw_box_children(
            draw, lambda: _draw_node(draw, Box, depth, reusable_nodes)
        )
        node = node_class(draw(_TAGS), **children)
    else:
        node = node_class(_draw_node(draw, Other, depth, reusable_nodes))
    reusable_nodes.append(node)
    return node


def _draw_box_children(
    draw: st.DrawFn, draw_child: Callable[[], object]
) -> dict[str, object]:
    """Draw the labelled children of a ``Box``, each with *draw_child*."""
    labels = draw(st.lists(_LABELS, unique=True, max_size=_MAX_CHILDREN))
    return {label: draw_child() for label in labels}
