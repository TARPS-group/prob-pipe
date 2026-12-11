import abc
from collections.abc import Callable

import pytest

from probpipe.tree import node_class, tree_node

# design: trees-node-class-of-object. Its failure case is checked by
# test_node_class_rejects_a_type_with_two_node_classes. The remark after it,
# that an object whose class meets the requirement of trees-node-class is an
# instance of at most one node class, has no property test: it restates that
# requirement, which the tests of tree_node below check.


@tree_node
class Box:
    pass


class LabeledBox(Box):
    pass


class LabeledBoxWithTag(LabeledBox):
    pass


@tree_node
class Other:
    pass


@tree_node
class AbstractNode(abc.ABC):  # noqa: B024  # a node class that is an abstract base class, with no abstract method
    pass


class Unrelated:
    pass


AbstractNode.register(Unrelated)


class ClaimsToBeABox:
    @property
    def __class__(self) -> type:  # pyright: ignore[reportIncompatibleMethodOverride]  # isinstance reads __class__, type() does not
        return Box


def test_tree_node_returns_the_class_it_decorates() -> None:
    class Plain:
        pass

    assert tree_node(Plain) is Plain


@pytest.mark.parametrize(
    ('x', 'expected'),
    [
        pytest.param(Box(), Box, id='instance-of-the-node-class'),
        pytest.param(LabeledBox(), Box, id='instance-of-a-subclass'),
        pytest.param(
            LabeledBoxWithTag(), Box, id='instance-of-a-subclass-of-a-subclass'
        ),
        pytest.param(Other(), Other, id='instance-of-another-node-class'),
    ],
)
def test_node_class_returns_the_node_class_of_the_type_of_an_object(
    x: object, expected: type
) -> None:
    assert node_class(x) is expected


@pytest.mark.parametrize(
    'x',
    [
        pytest.param(1.0, id='float'),
        pytest.param(None, id='none'),
        pytest.param([Box()], id='list-of-node-class-instances'),
        pytest.param(Box, id='the-node-class-itself'),
        pytest.param(Unrelated(), id='virtual-subclass-of-an-abc-node-class'),
        pytest.param(
            ClaimsToBeABox(), id='dunder-class-property-that-names-a-node-class'
        ),
    ],
)
def test_node_class_returns_none_when_the_type_of_an_object_has_no_node_class(
    x: object,
) -> None:
    assert node_class(x) is None


def test_tree_node_makes_instances_of_an_existing_subclass_instances_of_the_new_node_class() -> (
    None
):
    class Base:
        pass

    class Derived(Base):
        pass

    tree_node(Base)
    assert node_class(Derived()) is Base


def _already_a_node_class() -> type:
    @tree_node
    class Twice:
        pass

    return Twice


def _subclass_of_a_node_class() -> type:
    class Derived(Box):
        pass

    return Derived


def _base_of_a_node_class() -> type:
    class Base:
        pass

    @tree_node
    class Derived(Base):
        pass

    return Base


def _base_of_a_node_class_two_levels_down() -> type:
    class Base:
        pass

    class Middle(Base):
        pass

    @tree_node
    class Derived(Middle):
        pass

    return Base


def _base_of_a_subclass_of_another_node_class() -> type:
    class Base:
        pass

    class Mixed(Base, Other):
        pass

    return Base


@pytest.mark.parametrize(
    ('make_class', 'message'),
    [
        pytest.param(
            _already_a_node_class,
            'cannot make Twice a node class: it is already a node class',
            id='already-a-node-class',
        ),
        pytest.param(
            _subclass_of_a_node_class,
            'cannot make Derived a node class: it is a subclass of the node class Box',
            id='subclass-of-a-node-class',
        ),
        pytest.param(
            _base_of_a_node_class,
            'cannot make Base a node class: its subclass Derived is already a node class',
            id='base-of-a-node-class',
        ),
        pytest.param(
            _base_of_a_node_class_two_levels_down,
            'cannot make Base a node class: its subclass Derived is already a node class',
            id='base-of-a-node-class-two-levels-down',
        ),
        pytest.param(
            _base_of_a_subclass_of_another_node_class,
            'cannot make Base a node class: its subclass Mixed is a subclass of the node class Other',
            id='base-of-a-subclass-of-another-node-class',
        ),
    ],
)
def test_tree_node_rejects_a_class_that_is_or_has_a_subclass_of_a_node_class(
    make_class: Callable[[], type], message: str
) -> None:
    cls = make_class()
    with pytest.raises(TypeError, match=message):
        tree_node(cls)


def test_tree_node_ignores_a_subclass_whose_creation_failed() -> None:
    class Base:
        pass

    refusal = pytest.raises(TypeError, match='would be a subclass of two node classes')
    with refusal:
        type('Both', (Base, Box, Other), {})
    # refusal holds the traceback of the failure, which keeps the failed class alive.
    assert tree_node(Base) is Base


def test_tree_node_rejects_an_object_that_is_not_a_class() -> None:
    def function() -> None:
        pass

    with pytest.raises(
        TypeError, match='tree_node must decorate a class, got function'
    ):
        tree_node(function)  # pyright: ignore[reportArgumentType]  # an untyped caller can pass any object


def test_tree_node_rejects_a_class_whose_attributes_cannot_be_set() -> None:
    with pytest.raises(
        TypeError,
        match='cannot make int a node class: the attributes of int cannot be set',
    ):
        tree_node(int)


@pytest.mark.parametrize(
    'bases',
    [
        pytest.param((Box, Other), id='two-node-classes'),
        pytest.param((LabeledBox, Other), id='a-subclass-and-a-node-class'),
        pytest.param((Other, LabeledBox), id='a-node-class-and-a-subclass'),
    ],
)
def test_tree_node_makes_creating_a_subclass_of_two_node_classes_fail(
    bases: tuple[type, ...],
) -> None:
    with pytest.raises(
        TypeError,
        match='cannot create the class Both: it would be a subclass of two node classes',
    ):
        type('Both', bases, {})


class _SkipsTheHook:
    def __init_subclass__(cls) -> None:
        pass  # does not call super().__init_subclass__, so no check runs


class _SkipsTheHookBox(Box):
    def __init_subclass__(cls) -> None:
        pass


def _both_through_a_subclass_that_skips_the_hook() -> type:
    class Both(_SkipsTheHookBox, Other):
        pass

    return Both


def _both_through_a_mixin_that_skips_the_hook() -> type:
    class Both(_SkipsTheHook, Box, Other):
        pass

    return Both


def _both_through_assigned_bases() -> type:
    class Both(Box):
        pass

    Both.__bases__ = (Box, Other)
    return Both


@pytest.mark.parametrize(
    'make_class',
    [
        pytest.param(
            _both_through_a_subclass_that_skips_the_hook, id='subclass-skips-the-hook'
        ),
        pytest.param(
            _both_through_a_mixin_that_skips_the_hook, id='mixin-skips-the-hook'
        ),
        pytest.param(_both_through_assigned_bases, id='bases-assigned'),
    ],
)
def test_node_class_rejects_a_type_with_two_node_classes(
    make_class: Callable[[], type],
) -> None:
    cls = make_class()
    with pytest.raises(
        TypeError,
        match='cannot find the node class of an object of type Both: Both is a '
        'subclass of two node classes, Box and Other',
    ):
        node_class(cls())


def test_tree_node_keeps_the_init_subclass_of_the_class_it_decorates() -> None:
    tags: list[object] = []

    @tree_node
    class Tagged:
        def __init_subclass__(cls, tag: object) -> None:
            tags.append(tag)

    class Child(Tagged, tag='child'):
        pass

    assert tags == ['child']


def test_tree_node_passes_keyword_arguments_to_the_init_subclass_of_a_base() -> None:
    tags: list[object] = []

    class Base:
        def __init_subclass__(cls, tag: object = None) -> None:
            tags.append(tag)

    @tree_node
    class Node(Base):
        pass

    class Child(Node, tag='child'):
        pass

    assert tags == [None, 'child']
