from collections.abc import Sequence
from unittest import mock

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from probpipe._testing import Box, Other
from probpipe._testing.strategies import box_trees, other_trees, trees
from probpipe.tree import node_class

# Each test marked with a requirement of trees-node-class-requirements checks
# that Box and Other meet it, on instances that the strategies draw.

_INSTANCES_OF_BOX_OR_OTHER = st.one_of(box_trees(), other_trees())


def _child_labels(y: Box | Other) -> tuple[str, ...]:
    children, _ = y.__tree_flatten__()
    return tuple(label for label, _ in children)


def _auxiliary_data(y: Box | Other) -> object:
    _, auxiliary_data = y.__tree_flatten__()
    return auxiliary_data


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


class _ConstructorCalled(Exception):
    pass


# design: trees-node-class-requirements, requirement 1
@given(_INSTANCES_OF_BOX_OR_OTHER)
@example(Box('empty'))  # an instance with no children
def test_the_child_labels_of_an_instance_are_distinct(y: Box | Other) -> None:
    labels = _child_labels(y)
    assert len(set(labels)) == len(labels)


# design: trees-node-class-requirements, requirement 2
@given(st.lists(_INSTANCES_OF_BOX_OR_OTHER, min_size=1, max_size=3))
def test_equality_of_auxiliary_data_and_of_child_labels_is_an_equivalence_with_equal_hashes(
    ys: list[Box | Other],
) -> None:
    _assert_equivalence_with_equal_hashes([_auxiliary_data(y) for y in ys])
    _assert_equivalence_with_equal_hashes(
        [label for y in ys for label in _child_labels(y)]
    )


# design: trees-node-class-requirements, requirement 3
@given(_INSTANCES_OF_BOX_OR_OTHER)
@example(Box('empty'))  # an instance with no children
def test_two_flattenings_of_an_instance_agree(y: Box | Other) -> None:
    first_children, first_auxiliary_data = y.__tree_flatten__()
    second_children, second_auxiliary_data = y.__tree_flatten__()
    for (first_label, first_child), (second_label, second_child) in zip(
        first_children, second_children, strict=True
    ):
        assert first_label == second_label
        assert first_child is second_child
    assert first_auxiliary_data == second_auxiliary_data


# design: trees-node-class-requirements, requirement 4
# The test has no @example, because an @example cannot supply the argument
# that st.data() gives. box_trees() often draws a Box with no children.
@given(_INSTANCES_OF_BOX_OR_OTHER, st.data())
def test_unflattening_with_new_children_keeps_the_type_the_labels_and_the_auxiliary_data(
    y: Box | Other, data: st.DataObject
) -> None:
    auxiliary_data = _auxiliary_data(y)
    labels = _child_labels(y)
    new_children = data.draw(
        st.lists(trees(), min_size=len(labels), max_size=len(labels))
    )
    rebuilt = type(y).__tree_unflatten__(
        auxiliary_data, tuple(zip(labels, new_children, strict=True))
    )
    assert type(rebuilt) is type(y)
    rebuilt_children, rebuilt_auxiliary_data = rebuilt.__tree_flatten__()
    for (rebuilt_label, rebuilt_child), label, new_child in zip(
        rebuilt_children, labels, new_children, strict=True
    ):
        assert rebuilt_label == label
        assert rebuilt_child is new_child
    assert rebuilt_auxiliary_data == auxiliary_data


# design: trees-node-class-requirements, requirement 5
@given(_INSTANCES_OF_BOX_OR_OTHER)
@example(Box('empty'))  # an instance with no children
def test_unflattening_the_flattening_of_an_instance_succeeds(y: Box | Other) -> None:
    children, auxiliary_data = y.__tree_flatten__()
    type(y).__tree_unflatten__(auxiliary_data, children)


# design: trees-node-class-requirements, requirement 6
@given(_INSTANCES_OF_BOX_OR_OTHER)
@example(Box('empty'))  # an instance with no children
def test_unflattening_builds_the_instance_through_the_constructor(
    y: Box | Other,
) -> None:
    children, auxiliary_data = y.__tree_flatten__()
    with (
        mock.patch.object(
            type(y),
            '__init__',
            side_effect=_ConstructorCalled('the constructor was called'),
        ),
        pytest.raises(_ConstructorCalled, match='the constructor was called'),
    ):
        type(y).__tree_unflatten__(auxiliary_data, children)


@given(_INSTANCES_OF_BOX_OR_OTHER)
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
