"""The node classes ``Box`` and ``Other`` of the tests."""

from collections.abc import Hashable
from typing import Self

from probpipe.tree import tree_node


@tree_node
class Box:
    """A node class whose children are its keyword arguments, and whose auxiliary data is its tag.

    Its repr shows the call that builds it, with the tag and each child shown by
    its own repr.

    >>> Box('outer', u=Box('inner', a=1.0), v=2)
    Box('outer', u=Box('inner', a=1.0), v=2)
    """

    def __init__(self, tag: Hashable, **children: object) -> None:
        self.tag: Hashable = tag
        self.children: dict[str, object] = children

    def __tree_flatten__(self) -> tuple[tuple[tuple[str, object], ...], Hashable]:
        return tuple(self.children.items()), self.tag

    @classmethod
    def __tree_unflatten__(
        cls, auxiliary_data: Hashable, children: tuple[tuple[str, object], ...]
    ) -> Self:
        return cls(auxiliary_data, **dict(children))

    def __repr__(self) -> str:
        arguments = [repr(self.tag)]
        arguments += [f'{label}={child!r}' for label, child in self.children.items()]
        return f'Box({", ".join(arguments)})'


@tree_node
class Other:
    """A node class whose one child is labelled ``'value'``, and whose auxiliary data is ``None``.

    >>> Other(3)
    Other(3)
    """

    def __init__(self, value: object) -> None:
        self.value: object = value

    def __tree_flatten__(self) -> tuple[tuple[tuple[str, object]], None]:
        return (('value', self.value),), None

    @classmethod
    def __tree_unflatten__(
        cls, auxiliary_data: Hashable, children: tuple[tuple[str, object], ...]
    ) -> Self:
        ((_, value),) = children
        return cls(value)

    def __repr__(self) -> str:
        return f'Other({self.value!r})'
