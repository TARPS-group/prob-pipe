from collections.abc import Sequence
from unittest import mock

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from probpipe._testing import Box, Other
from probpipe._testing.strategies import box_trees, other_trees, trees
from probpipe.tree import node_class

# design: trees-node-class-requirements. Each test marked with a requirement
# below checks that Box and Other meet it.

_INSTANCES = st.one_of(box_trees(), other_trees())


def _labels(y: Box | Other) -> tuple[str, ...]:
    children, _ = y.__tree_flatten__()
    return tuple(label for label, _ in children)


def _assert_equivalence_with_equal_hashes(values: Sequence[object]) -> None:
    for a in values:
        assert (a == a) is True  # noqa: PLR0124  # this checks that == is reflexive
        for b in values:
            assert type(a == b) is bool
            assert (a == b) == (b == a)
            if a == b:
                assert hash(a) == hash(b)
            for c in values:
                if a == b and b == c:
                    assert a == c


# design: trees-node-class-requirements, requirement 1
@given(_INSTANCES)
@example(Box('empty'))  # an instance with no children
def test_the_labels_of_an_instance_are_distinct(y: Box | Other) -> None:
    labels = _labels(y)
    assert len(set(labels)) == len(labels)


# design: trees-node-class-requirements, requirement 2
@given(st.lists(_INSTANCES, min_size=1, max_size=3))
def test_equality_of_auxiliary_data_and_of_labels_is_an_equivalence_with_equal_hashes(
    ys: list[Box | Other],
) -> None:
    _assert_equivalence_with_equal_hashes([y.__tree_flatten__()[1] for y in ys])
    _assert_equivalence_with_equal_hashes([label for y in ys for label in _labels(y)])


# design: trees-node-class-requirements, requirement 3
@given(_INSTANCES)
def test_two_flattenings_of_an_instance_agree(y: Box | Other) -> None:
    first_children, first_auxiliary_data = y.__tree_flatten__()
    second_children, second_auxiliary_data = y.__tree_flatten__()
    assert [label for label, _ in first_children] == [
        label for label, _ in second_children
    ]
    assert all(
        first is second
        for (_, first), (_, second) in zip(first_children, second_children, strict=True)
    )
    assert first_auxiliary_data == second_auxiliary_data


# design: trees-node-class-requirements, requirement 4
@given(_INSTANCES, st.data())
def test_unflattening_with_new_children_keeps_the_class_labels_and_auxiliary_data(
    y: Box | Other, data: st.DataObject
) -> None:
    _, auxiliary_data = y.__tree_flatten__()
    labels = _labels(y)
    new_children = data.draw(
        st.lists(trees(), min_size=len(labels), max_size=len(labels))
    )
    rebuilt = type(y).__tree_unflatten__(
        auxiliary_data, tuple(zip(labels, new_children, strict=True))
    )
    rebuilt_children, rebuilt_auxiliary_data = rebuilt.__tree_flatten__()
    assert type(rebuilt) is type(y)
    assert tuple(label for label, _ in rebuilt_children) == labels
    assert all(
        child is new_child
        for (_, child), new_child in zip(rebuilt_children, new_children, strict=True)
    )
    assert rebuilt_auxiliary_data == auxiliary_data


# design: trees-node-class-requirements, requirement 5
@given(_INSTANCES)
@example(Box('empty'))  # an instance with no children
def test_unflattening_the_flattening_of_an_instance_succeeds(y: Box | Other) -> None:
    children, auxiliary_data = y.__tree_flatten__()
    type(y).__tree_unflatten__(auxiliary_data, children)


class _ConstructorCalled(Exception):
    pass


def _raise_constructor_called(self: object, *args: object, **kwargs: object) -> None:
    raise _ConstructorCalled('the constructor was called')


# design: trees-node-class-requirements, requirement 6
@given(_INSTANCES)
def test_unflattening_builds_the_instance_through_the_constructor(
    y: Box | Other,
) -> None:
    children, auxiliary_data = y.__tree_flatten__()
    with (
        mock.patch.object(type(y), '__init__', _raise_constructor_called),
        pytest.raises(_ConstructorCalled, match='the constructor was called'),
    ):
        type(y).__tree_unflatten__(auxiliary_data, children)


@given(_INSTANCES)
def test_the_node_class_of_an_instance_is_its_class(y: Box | Other) -> None:
    assert node_class(y) is type(y)


@pytest.mark.parametrize(
    ('y', 'expected'),
    [
        pytest.param(Box('empty'), "Box('empty')", id='box-with-no-children'),
        pytest.param(
            Box('outer', u=Box('inner', a=1.0, b=None), v=Other(3), w=2),
            "Box('outer', u=Box('inner', a=1.0, b=None), v=Other(3), w=2)",
            id='nested-box',
        ),
        pytest.param(Other('s'), "Other('s')", id='other'),
    ],
)
def test_repr_shows_the_call_that_builds_the_instance(
    y: Box | Other, expected: str
) -> None:
    assert repr(y) == expected
