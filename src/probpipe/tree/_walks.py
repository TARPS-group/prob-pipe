"""The node at a path of a tree, and the walks over the nodes of a tree."""

from collections.abc import Hashable, Iterator

from probpipe.tree._node_class import _flatten_node, node_class


def node_at_path(x: object, path: tuple[Hashable, ...]) -> object:
    """Return the node of a tree at a path.

    A path is the tuple of labels from the root *x* to a node. The node at
    the path ``()`` is *x* itself. The node at ``path + (label,)`` is the child
    with that label of the node at *path*, when that node is an internal node.

    Parameters
    ----------
    x
        The root of the tree.
    path
        A tuple of labels.

    Returns
    -------
    node
        The node of *x* at *path*.

    Raises
    ------
    TypeError
        If the ``__tree_flatten__`` of an internal node that *path* continues
        past is missing, or returns a result of the wrong form or a label that
        is not hashable. If the type of *x*, or of a node that *path*
        continues past, is a subclass of two node classes.
    ValueError
        If the ``__tree_flatten__`` of an internal node that *path* continues
        past returns two equal labels.
    LookupError
        If *path* is not a path of *x*: when it continues past a leaf, or when
        a node on it has no child with the next label.

    Examples
    --------
    >>> from probpipe.tree import node_at_path, tree_node
    >>> @tree_node
    ... class Pair:
    ...     def __init__(self, left, right):
    ...         self.left, self.right = left, right
    ...
    ...     def __tree_flatten__(self):
    ...         return (('left', self.left), ('right', self.right)), None
    ...
    ...     @classmethod
    ...     def __tree_unflatten__(cls, auxiliary_data, children):
    ...         return cls(*(child for _, child in children))
    >>> node_at_path(Pair(Pair(1, 2), 3), ('left', 'right'))
    2
    """
    if not isinstance(path, tuple):
        raise TypeError(f'the path must be a tuple, got {type(path).__name__}')
    root_class = node_class(x)
    node = x
    for depth, label in enumerate(path):
        path_prefix = path[:depth]
        if _is_leaf(node, root_class):
            raise LookupError(
                f'{path!r} is not a path of the tree: it continues past the leaf at {path_prefix!r}'
            )
        children = _flatten_node(node)[0]
        for child_label, child in children:
            if child_label == label:
                node = child
                break
        else:
            raise LookupError(
                f'{path!r} is not a path of the tree: the node at {path_prefix!r} has no '
                f'child with the label {label!r}; its labels are {tuple(child_label for child_label, _ in children)!r}'
            )
    return node


def paths(x: object) -> tuple[tuple[Hashable, ...], ...]:
    """Return the paths of a tree, in canonical order.

    Canonical order is depth-first: each internal node, then each of its children
    with the nodes below it, in the order of its ``__tree_flatten__``.

    Parameters
    ----------
    x
        The root of the tree.

    Returns
    -------
    paths
        The path of each node of *x*.

    Raises
    ------
    TypeError
        If the ``__tree_flatten__`` of an internal node of *x* is missing, or
        returns a result of the wrong form or a label that is not hashable. If
        the type of a node of *x* is a subclass of two node classes.
    ValueError
        If a node of *x* contains itself, or if the ``__tree_flatten__`` of an
        internal node of *x* returns two equal labels.

    Examples
    --------
    >>> from probpipe.tree import paths, tree_node
    >>> @tree_node
    ... class Pair:
    ...     def __init__(self, left, right):
    ...         self.left, self.right = left, right
    ...
    ...     def __tree_flatten__(self):
    ...         return (('left', self.left), ('right', self.right)), None
    ...
    ...     @classmethod
    ...     def __tree_unflatten__(cls, auxiliary_data, children):
    ...         return cls(*(child for _, child in children))
    >>> paths(Pair(Pair(1, 2), 3))
    ((), ('left',), ('left', 'left'), ('left', 'right'), ('right',))
    """
    return tuple(path for path, _, _ in _walk_tree(x))


def nodes(x: object) -> tuple[object, ...]:
    """Return the nodes of a tree, in canonical order.

    Canonical order is depth-first: each internal node, then each of its children
    with the nodes below it, in the order of its ``__tree_flatten__``.

    Parameters
    ----------
    x
        The root of the tree.

    Returns
    -------
    nodes
        Each node of *x*, internal nodes and leaves.

    Raises
    ------
    TypeError
        If the ``__tree_flatten__`` of an internal node of *x* is missing, or
        returns a result of the wrong form or a label that is not hashable. If
        the type of a node of *x* is a subclass of two node classes.
    ValueError
        If a node of *x* contains itself, or if the ``__tree_flatten__`` of an
        internal node of *x* returns two equal labels.

    Examples
    --------
    >>> from probpipe.tree import nodes, tree_node
    >>> @tree_node
    ... class Pair:
    ...     def __init__(self, left, right):
    ...         self.left, self.right = left, right
    ...
    ...     def __tree_flatten__(self):
    ...         return (('left', self.left), ('right', self.right)), None
    ...
    ...     @classmethod
    ...     def __tree_unflatten__(cls, auxiliary_data, children):
    ...         return cls(*(child for _, child in children))
    ...
    ...     def __repr__(self):
    ...         return f'Pair({self.left!r}, {self.right!r})'
    >>> nodes(Pair(Pair(1, 2), 3))
    (Pair(Pair(1, 2), 3), Pair(1, 2), 1, 2, 3)
    """
    return tuple(node for _, node, _ in _walk_tree(x))


def items(x: object) -> tuple[tuple[tuple[Hashable, ...], object], ...]:
    """Return each node of a tree with its path, in canonical order.

    Canonical order is depth-first: each internal node, then each of its children
    with the nodes below it, in the order of its ``__tree_flatten__``.

    Parameters
    ----------
    x
        The root of the tree.

    Returns
    -------
    items
        A pair ``(path, node)`` for each node of *x*.

    Raises
    ------
    TypeError
        If the ``__tree_flatten__`` of an internal node of *x* is missing, or
        returns a result of the wrong form or a label that is not hashable. If
        the type of a node of *x* is a subclass of two node classes.
    ValueError
        If a node of *x* contains itself, or if the ``__tree_flatten__`` of an
        internal node of *x* returns two equal labels.

    Examples
    --------
    >>> from probpipe.tree import items, tree_node
    >>> @tree_node
    ... class Pair:
    ...     def __init__(self, left, right):
    ...         self.left, self.right = left, right
    ...
    ...     def __tree_flatten__(self):
    ...         return (('left', self.left), ('right', self.right)), None
    ...
    ...     @classmethod
    ...     def __tree_unflatten__(cls, auxiliary_data, children):
    ...         return cls(*(child for _, child in children))
    ...
    ...     def __repr__(self):
    ...         return f'Pair({self.left!r}, {self.right!r})'
    >>> items(Pair(Pair(1, 2), 3))
    (((), Pair(Pair(1, 2), 3)), (('left',), Pair(1, 2)), (('left', 'left'), 1), (('left', 'right'), 2), (('right',), 3))
    """
    return tuple((path, node) for path, node, _ in _walk_tree(x))


def leaf_paths(x: object) -> tuple[tuple[Hashable, ...], ...]:
    """Return the paths of the leaves of a tree, in canonical order.

    Canonical order is depth-first: each internal node, then each of its children
    with the nodes below it, in the order of its ``__tree_flatten__``.

    Parameters
    ----------
    x
        The root of the tree.

    Returns
    -------
    leaf paths
        The path of each leaf of *x*.

    Raises
    ------
    TypeError
        If the ``__tree_flatten__`` of an internal node of *x* is missing, or
        returns a result of the wrong form or a label that is not hashable. If
        the type of a node of *x* is a subclass of two node classes.
    ValueError
        If a node of *x* contains itself, or if the ``__tree_flatten__`` of an
        internal node of *x* returns two equal labels.

    Examples
    --------
    >>> from probpipe.tree import leaf_paths, tree_node
    >>> @tree_node
    ... class Pair:
    ...     def __init__(self, left, right):
    ...         self.left, self.right = left, right
    ...
    ...     def __tree_flatten__(self):
    ...         return (('left', self.left), ('right', self.right)), None
    ...
    ...     @classmethod
    ...     def __tree_unflatten__(cls, auxiliary_data, children):
    ...         return cls(*(child for _, child in children))
    >>> leaf_paths(Pair(Pair(1, 2), 3))
    (('left', 'left'), ('left', 'right'), ('right',))
    """
    return tuple(path for path, _, node_is_leaf in _walk_tree(x) if node_is_leaf)


def leaves(x: object) -> tuple[object, ...]:
    """Return the leaves of a tree, in canonical order.

    Canonical order is depth-first: each internal node, then each of its children
    with the nodes below it, in the order of its ``__tree_flatten__``.

    Parameters
    ----------
    x
        The root of the tree.

    Returns
    -------
    leaves
        Each node of *x* that is not an instance of the node class of *x*.

    Raises
    ------
    TypeError
        If the ``__tree_flatten__`` of an internal node of *x* is missing, or
        returns a result of the wrong form or a label that is not hashable. If
        the type of a node of *x* is a subclass of two node classes.
    ValueError
        If a node of *x* contains itself, or if the ``__tree_flatten__`` of an
        internal node of *x* returns two equal labels.

    Examples
    --------
    >>> from probpipe.tree import leaves, tree_node
    >>> @tree_node
    ... class Pair:
    ...     def __init__(self, left, right):
    ...         self.left, self.right = left, right
    ...
    ...     def __tree_flatten__(self):
    ...         return (('left', self.left), ('right', self.right)), None
    ...
    ...     @classmethod
    ...     def __tree_unflatten__(cls, auxiliary_data, children):
    ...         return cls(*(child for _, child in children))
    >>> leaves(Pair(1, Pair(2, 3)))
    (1, 2, 3)
    """
    return tuple(node for _, node, node_is_leaf in _walk_tree(x) if node_is_leaf)


def leaf_items(x: object) -> tuple[tuple[tuple[Hashable, ...], object], ...]:
    """Return each leaf of a tree with its path, in canonical order.

    Canonical order is depth-first: each internal node, then each of its children
    with the nodes below it, in the order of its ``__tree_flatten__``.

    Parameters
    ----------
    x
        The root of the tree.

    Returns
    -------
    leaf items
        A pair ``(path, leaf)`` for each leaf of *x*.

    Raises
    ------
    TypeError
        If the ``__tree_flatten__`` of an internal node of *x* is missing, or
        returns a result of the wrong form or a label that is not hashable. If
        the type of a node of *x* is a subclass of two node classes.
    ValueError
        If a node of *x* contains itself, or if the ``__tree_flatten__`` of an
        internal node of *x* returns two equal labels.

    Examples
    --------
    >>> from probpipe.tree import leaf_items, tree_node
    >>> @tree_node
    ... class Pair:
    ...     def __init__(self, left, right):
    ...         self.left, self.right = left, right
    ...
    ...     def __tree_flatten__(self):
    ...         return (('left', self.left), ('right', self.right)), None
    ...
    ...     @classmethod
    ...     def __tree_unflatten__(cls, auxiliary_data, children):
    ...         return cls(*(child for _, child in children))
    >>> leaf_items(Pair(Pair(1, 2), 3))
    ((('left', 'left'), 1), (('left', 'right'), 2), (('right',), 3))
    """
    return tuple(
        (path, node) for path, node, node_is_leaf in _walk_tree(x) if node_is_leaf
    )


def _walk_tree(x: object) -> Iterator[tuple[tuple[Hashable, ...], object, bool]]:
    """Create iterator over nodes of tree *x*.

    For each node, yields the node path, the node itself, and whether or not
    the node is a leaf. Node order is depth-first, with the children of an
    internal node ordered as they are in ``__tree_flatten__``. The same
    Python object at different paths is treated separate nodes.

    Parameters
    ----------
    x
        The root of the tree.

    Yields
    ------
    path
        The path of a node of *x*.
    node
        The node at *path*.
    node_is_leaf
        Whether the node is a leaf of *x*.

    Raises
    ------
    TypeError
        If the ``__tree_flatten__`` of an internal node of *x* is missing, or
        returns a result of the wrong form or a label that is not hashable. Or
        if the type of a node of *x* is a subclass of two node classes.
    ValueError
        If a node of *x* contains itself, or if the ``__tree_flatten__`` of an
        internal node of *x* returns two equal labels.

    Notes
    -----
    We implement the iterative form of a pre-order traversal [1]_. This avoids
    having to worry about Python's recursion limit. The walk keeps a stack,
    ``pending_children``, with an iterator over the children of each internal
    node above the current node, the node it is taking: the nodes that a
    recursive walk would have in progress. At each step it takes the next child from the iterator on
    top of the stack and yields it, and for an internal child it pushes an
    iterator over the children of that child. When the iterator on top of the
    stack is exhausted, the walk pops it. [1]_ gives this method for a graph,
    where it also marks each vertex it reaches so as to reach it only once. A
    tree walk does not mark the nodes it has reached, because it reaches a node
    at several paths once for each path.

    A node is an internal node if its node class is not ``None`` and is
    ``node_class(x)``. Otherwise it is a leaf. Since internal node status
    depends only on the type of the object, we avoid calling ``node_class`` on
    every object by caching leaf status by type.

    Beyond the traversal, the walk checks for cycles. The ancestors of a node
    are the internal nodes above it on its path. A cycle occurs when a node of
    *x* contains itself, so that the walk reaches an internal node that is the
    same Python object as one of its own ancestors. The ancestors of the
    current node are the nodes whose iterators are on the stack. An iterator
    does not give its node, so the walk also keeps the ancestors in
    ``ancestor_nodes``, in step with the stack. ``ancestor_depths`` maps the id
    of each ancestor to its depth, the length of its path, which names the
    ancestor's path in the error. ``ancestor_nodes`` keeps each ancestor alive,
    so that no other object can take its id while the id is in
    ``ancestor_depths``.

    The walk keeps the labels of the path of the current node in one list,
    ``path_labels``, which it changes in place, and copies it into a tuple only
    to yield the path. The list has one entry for each iterator on the stack:
    the label of the child that the iterator gave last, or ``None`` until it
    gives its first child. So, besides the paths it yields, the walk holds
    memory in proportion to the depth of *x* and the number of children of the
    nodes on the current path.

    References
    ----------
    .. [1] R. Sedgewick and K. Wayne, *Algorithms*, 4th ed., ``NonrecursiveDFS``,
       in the code for section 4.1 on the book's website.
       https://algs4.cs.princeton.edu/41graph/NonrecursiveDFS.java.html
    """
    root_class = node_class(x)
    yield (), x, root_class is None
    if root_class is None:
        return
    is_leaf_by_type_id: dict[int, bool] = {}
    types_seen: list[type] = []
    pending_children = [iter(_flatten_node(x)[0])]
    ancestor_nodes = [x]
    ancestor_depths = {id(x): 0}
    path_labels: list[Hashable] = [None]
    while pending_children:
        child_step = next(pending_children[-1], None)
        if child_step is None:
            pending_children.pop()
            path_labels.pop()
            del ancestor_depths[id(ancestor_nodes.pop())]
            continue
        label, child = child_step
        path_labels[-1] = label
        path = tuple(path_labels)
        child_type = type(child)
        child_is_leaf = is_leaf_by_type_id.get(id(child_type))
        if child_is_leaf is None:
            child_is_leaf = is_leaf_by_type_id[id(child_type)] = _is_leaf(
                child, root_class
            )
            types_seen.append(child_type)
        if child_is_leaf:
            yield path, child, True
            continue
        if id(child) in ancestor_depths:
            raise ValueError(
                f'cannot walk the tree: the node at {path[: ancestor_depths[id(child)]]!r} '
                f'contains itself at {path!r}'
            )
        yield path, child, False
        pending_children.append(iter(_flatten_node(child)[0]))
        ancestor_depths[id(child)] = len(path)
        ancestor_nodes.append(child)
        path_labels.append(None)


def _is_leaf(node: object, root_class: type | None) -> bool:
    """Return whether *node* is a leaf of a tree whose root has the node class *root_class*."""
    return root_class is None or node_class(node) is not root_class
