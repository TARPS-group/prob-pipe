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
    """Yield the path, the node, and whether it is a leaf, for each node of *x* in canonical order.

    The internal nodes of *x* are the instances of the node class of *x*, and
    every other node is a leaf. Canonical order is depth-first: each internal
    node, then each of its children with the nodes below it, in the order of its
    ``__tree_flatten__``. The same object can be the node at several paths of
    *x*, as when two children of a node are the same object. It is then yielded
    once for each of those paths. ``paths``, ``nodes``, ``items``,
    ``leaf_paths``, ``leaves`` and ``leaf_items`` build their results from this
    generator.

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
        returns a result of the wrong form or a label that is not hashable. If
        the type of a node of *x* is a subclass of two node classes.
    ValueError
        If a node of *x* contains itself, or if the ``__tree_flatten__`` of an
        internal node of *x* returns two equal labels.

    Notes
    -----
    Canonical order is a pre-order, and the walk is the iterative form of a
    pre-order traversal [1]_. In place of recursion, it keeps a stack of pending
    steps and takes the step added last first, so the depth of *x* is not
    limited by Python's recursion limit. A step ``(path, node)`` enters a node
    and yields it. For an internal node, the walk then adds a step for each
    child, in reverse order, so that the first child is entered first. [1]_
    gives the traversal for a binary tree, which pushes the right child before
    the left.

    Unlike the standard traversal, the walk also adds a step ``(None, node)``
    that exits an internal node, before the steps of its children. The exit step
    is under them on the stack, so it is taken only after every node below the
    node is visited. Between its enter and exit steps, an internal node is an
    ancestor of each node visited.

    The walk uses the ancestors to find a node that contains itself. The enter
    step of an internal node adds it to ``ancestors``, and its exit step removes
    it. ``ancestors`` maps the id of each ancestor to the length of its path,
    which is a prefix of the path of the node being visited. A node of *x*
    contains itself exactly when the walk enters an internal node that is
    already an ancestor, and the walk then raises ``ValueError``. While a node
    is in ``ancestors``, its exit step refers to it, so no other object can take
    its id.

    Within one walk, the node class of *x* is fixed, so whether a node is a leaf
    depends only on its type. The walk therefore decides it once for each type,
    not once for each node. ``is_leaf_by_type_id`` holds the answer for each
    type, keyed by the id of the type rather than the type, because a metaclass
    can make two types equal. ``types_seen`` keeps each type alive, so that no
    other type can take its id.

    References
    ----------
    .. [1] "Tree traversal", section "Pre-order implementation", Wikipedia,
       revision of 10 December 2026.
       https://en.wikipedia.org/w/index.php?title=Tree_traversal&oldid=1390746799#Pre-order_implementation
    """
    root_class = node_class(x)
    ancestors: dict[int, int] = {}
    is_leaf_by_type_id: dict[int, bool] = {}
    types_seen: list[type] = []
    pending_steps: list[tuple[tuple[Hashable, ...] | None, object]] = [((), x)]
    while pending_steps:
        path, node = pending_steps.pop()
        if path is None:
            del ancestors[id(node)]
            continue
        node_type = type(node)
        node_is_leaf = is_leaf_by_type_id.get(id(node_type))
        if node_is_leaf is None:
            node_is_leaf = is_leaf_by_type_id[id(node_type)] = _is_leaf(
                node, root_class
            )
            types_seen.append(node_type)
        if not node_is_leaf and id(node) in ancestors:
            raise ValueError(
                f'cannot walk the tree: the node at {path[: ancestors[id(node)]]!r} '
                f'contains itself at {path!r}'
            )
        yield path, node, node_is_leaf
        if node_is_leaf:
            continue
        ancestors[id(node)] = len(path)
        pending_steps.append((None, node))
        children, _ = _flatten_node(node)
        pending_steps.extend(
            (path + (label,), child) for label, child in reversed(children)
        )


def _is_leaf(node: object, root_class: type | None) -> bool:
    """Return whether *node* is a leaf of a tree whose root has the node class *root_class*."""
    return root_class is None or node_class(node) is not root_class
