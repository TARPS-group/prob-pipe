# Notation

This section gives the notation that the other design sections use for Python objects, classes, and tuples. Mathematics follows the usual conventions where this section says nothing, and $a := b$ defines $a$ to be $b$.

## Classes and instances

A sans-serif letter, such as $\mathsf{C}$, denotes a class. A class of ProbPipe or of Python is written by its name in the code, as in $\mathtt{TreeStructure}$ or $\mathtt{type}$.

For an object $x$ and a class $\mathsf{C}$, $x \in \mathsf{C}$ means that `isinstance(x, C)` is `True`, and $x \notin \mathsf{C}$ means that it is `False`. The class of $x$ itself, `type(x)`, is written $\mathtt{type}(x)$.

A class $\mathsf{C}'$ is a subclass of $\mathsf{C}$ when `issubclass` returns `True` for $\mathsf{C}'$ and $\mathsf{C}$, in that order. Every class is therefore a subclass of itself.

## Equality and identity

For two Python objects, $x = y$ means that `x == y` returns `True`. A section that defines its own equality for a kind of object, as § Tuples does below, uses $=$ for that equality instead.

$x \mathrel{\mathtt{is}} y$ means that `x is y` is `True`: $x$ and $y$ are the same object.

## None

Python's `None` is written $\mathtt{None}$ in mathematics. $x = \mathtt{None}$ means `x is None`: an object is compared with `None` by identity, as Python's style guide recommends, because a class can define `==` to return `True` for `None`.

## Hashable objects

$\mathsf{Hashable}$ is the set of Python objects $x$ for which `hash(x)` does not raise an exception.

This set is smaller than the instances of `collections.abc.Hashable`. A tuple that contains a list is an instance of `collections.abc.Hashable`, because `tuple` defines `__hash__`, but hashing it raises a `TypeError`, because the list cannot be hashed.

## Tuples

A tuple is a finite sequence. A tuple of length $k$ is written $(a_1, \dots, a_k)$, and it is equal to another tuple when the two have the same length and equal elements at each position.

| Notation | Meaning |
|---|---|
| $()$ | the empty tuple |
| $(a,)$ | the tuple whose one element is $a$ |
| $s + t$ | the concatenation of the tuples $s$ and $t$ |

For example, $() + (a,) + (b, c) = (a, b, c)$.

A tuple in the mathematics is not always a Python `tuple` in the code. A section states when an operation returns a Python `tuple`.

## Operations that fail

An operation fails when it raises an exception. An operation that is defined by recursion fails when any step of the recursion fails.
