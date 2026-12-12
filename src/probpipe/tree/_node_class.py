"""Node classes, and the node class of an object."""

import weakref
from collections.abc import Hashable

# _failed_subclasses holds the subclasses whose creation failed because each
# would be a subclass of two node classes. Both dictionaries map the id of a
# class to the class.
_node_classes: weakref.WeakValueDictionary[int, type] = weakref.WeakValueDictionary()
_failed_subclasses: weakref.WeakValueDictionary[int, type] = (
    weakref.WeakValueDictionary()
)


def tree_node[C: type](cls: C) -> C:
    """Make a class a node class.

    The internal nodes of a tree are its nodes that are instances of the
    node class of its root, and every other node is a leaf. An instance of a
    subclass of a node class is also an instance of that node class. No class
    may be a subclass of two node classes: after this call, creating such a
    class raises an error.

    Use ``tree_node`` as a class decorator.

    Parameters
    ----------
    cls
        The class to make a node class. It must not be a subclass of a node
        class, and no existing subclass of it may be a subclass of a node
        class.

    Returns
    -------
    cls
        The same class, now a node class.

    Raises
    ------
    TypeError
        If *cls* is already a node class or a subclass of one, if one of its
        existing subclasses is a subclass of a node class, or if its
        attributes cannot be set, as for a built-in class such as ``int``.

    See Also
    --------
    node_class : The node class that an object is an instance of.

    Examples
    --------
    >>> from probpipe.tree import node_class, tree_node
    >>> @tree_node
    ... class Box:
    ...     pass
    >>> class LabeledBox(Box):
    ...     pass
    >>> node_class(LabeledBox()) is Box
    True
    """
    if not isinstance(cls, type):
        raise TypeError(f'tree_node must decorate a class, got {type(cls).__name__}')
    _refuse_node_class_in_mro(cls)
    _refuse_node_class_in_subclasses(cls)
    _install_subclass_check(cls)
    _node_classes[id(cls)] = cls
    return cls


def node_class(x: object) -> type | None:
    """Return the node class that an object is an instance of.

    An object is an instance of a node class when its class is a subclass of
    that node class. The result depends only on ``type(x)``, so it can differ
    from ``isinstance``: a ``__class__`` attribute of the object, or a class
    registered as a virtual subclass of an abstract base class, does not
    change it.

    Parameters
    ----------
    x
        Any object.

    Returns
    -------
    node class
        The node class of which ``type(x)`` is a subclass, or ``None`` when
        there is none.

    Raises
    ------
    TypeError
        If ``type(x)`` is a subclass of two node classes. Creating such a
        class raises an error, so this error is raised only for a class
        created without that check: when a base of ``type(x)`` that comes
        before both node classes in the method resolution order of
        ``type(x)`` defines ``__init_subclass__`` without calling
        ``super().__init_subclass__``, or when ``__bases__`` of a class is
        assigned.

    See Also
    --------
    tree_node : Make a class a node class.

    Examples
    --------
    >>> from probpipe.tree import node_class, tree_node
    >>> @tree_node
    ... class Box:
    ...     pass
    >>> node_class(Box()) is Box
    True
    >>> node_class(1.0) is None
    True
    """
    node_classes = _node_classes_in(type(x))
    if len(node_classes) > 1:
        raise TypeError(
            f'cannot find the node class of an object of type {type(x).__name__}: '
            f'{type(x).__name__} is a subclass of two node classes, '
            f'{node_classes[0].__name__} and {node_classes[1].__name__}'
        )
    return node_classes[0] if node_classes else None


def _node_classes_in(cls: type) -> tuple[type, ...]:
    """Return the node classes in the method resolution order (MRO) of *cls*, in that order."""
    return tuple(
        base for base in cls.__mro__ if _contains_class_by_identity(_node_classes, base)
    )


def _contains_class_by_identity(
    classes: weakref.WeakValueDictionary[int, type], cls: type
) -> bool:
    """Return whether *classes*, keyed by the id of each class, holds *cls*.

    It finds *cls* itself, never a class that only compares equal to it, and
    it works for a class that is not hashable, whatever ``==`` and hash the
    metaclass of *cls* defines.
    """
    return classes.get(id(cls)) is cls


def _refuse_node_class_in_mro(cls: type) -> None:
    """Raise when *cls* is already a node class or a subclass of one."""
    node_classes = _node_classes_in(cls)
    if not node_classes:
        return
    if node_classes[0] is cls:
        raise TypeError(
            f'cannot make {cls.__name__} a node class: it is already a node class'
        )
    raise TypeError(
        f'cannot make {cls.__name__} a node class: it is a subclass of the '
        f'node class {node_classes[0].__name__}'
    )


def _refuse_node_class_in_subclasses(cls: type) -> None:
    """Raise when an existing subclass of *cls* is a subclass of a node class.

    A subclass whose creation failed because it would be a subclass of two
    node classes is skipped. Such a class stays among the subclasses of its
    bases until it is garbage collected, for example while a traceback refers
    to it.
    """
    subclasses = type.__subclasses__(cls)
    while subclasses:
        subclass = subclasses.pop()
        if _contains_class_by_identity(_failed_subclasses, subclass):
            continue
        node_classes = _node_classes_in(subclass)
        if node_classes and node_classes[0] is subclass:
            raise TypeError(
                f'cannot make {cls.__name__} a node class: its subclass '
                f'{subclass.__name__} is already a node class'
            )
        if node_classes:
            raise TypeError(
                f'cannot make {cls.__name__} a node class: its subclass '
                f'{subclass.__name__} is a subclass of the node class {node_classes[0].__name__}'
            )
        subclasses.extend(type.__subclasses__(subclass))


def _install_subclass_check(cls: type) -> None:
    """Make creating a subclass of *cls* raise when it would have two node classes.

    The check runs in the ``__init_subclass__`` hook of *cls*, before the
    hook that *cls* defines, or before the hook of the next class in the MRO
    when *cls* defines none.
    """
    own_hook: classmethod[type, ..., None] | None = cls.__dict__.get(
        '__init_subclass__'
    )

    def _init_subclass(subclass: type, /, **kwargs: object) -> None:
        node_classes = _node_classes_in(subclass)
        if len(node_classes) > 1:
            _failed_subclasses[id(subclass)] = subclass
            raise TypeError(
                f'cannot create the class {subclass.__name__}: it would be a subclass '
                f'of two node classes, {node_classes[0].__name__} and {node_classes[1].__name__}'
            )
        if own_hook is not None:
            own_hook.__func__(subclass, **kwargs)
        else:
            super(cls, subclass).__init_subclass__(**kwargs)

    try:
        type.__setattr__(cls, '__init_subclass__', classmethod(_init_subclass))
    except TypeError:
        raise TypeError(
            f'cannot make {cls.__name__} a node class: the attributes of '
            f'{cls.__name__} cannot be set. Decorate a subclass of {cls.__name__} instead'
        ) from None


def _flatten_node(node: object) -> tuple[tuple[tuple[Hashable, object], ...], object]:
    """Return the children and the auxiliary data of *node*, after checking their form and labels."""
    flatten = getattr(type(node), '__tree_flatten__', None)
    if flatten is None:
        raise TypeError(
            f'{type(node).__name__} is a node class but has no method __tree_flatten__'
        )
    result = flatten(node)
    if not (
        isinstance(result, tuple)
        and len(result) == 2
        and isinstance(result[0], tuple)
        and all(isinstance(item, tuple) and len(item) == 2 for item in result[0])
    ):
        raise TypeError(
            f'{type(node).__name__}.__tree_flatten__ must return a pair (children, auxiliary '
            f'data), where children is a tuple of (label, child) pairs, got {result!r}'
        )
    children, auxiliary_data = result
    labels: dict[Hashable, Hashable] = {}
    for label, _ in children:
        try:
            hash(label)
        except TypeError:
            raise TypeError(
                f'{type(node).__name__}.__tree_flatten__ must return hashable labels, '
                f'got the label {label!r}'
            ) from None
        if label in labels:
            raise ValueError(
                f'{type(node).__name__}.__tree_flatten__ must return distinct labels, '
                f'got the labels {labels[label]!r} and {label!r}, which are equal'
            )
        labels[label] = label
    return children, auxiliary_data
