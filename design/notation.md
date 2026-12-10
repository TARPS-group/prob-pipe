# Notation

This section defines notation used throughout the following design documents. The design provides
a mathematical and conceptual model, rather than a complete implementation spec. Therefore, it 
largely relies on mathematical notation. However, we seek to tie this model to the codebase 
abstractions as much as possible and therefore must lay out conventions for denoting Python 
objects within mathematical statements.

## General mathematics

The statement $a := b$ means that $a$ is defined to be $b$.

## Classes and instances

A sans-serif name, such as $\mathsf{C}$ or $\mathsf{Hashable}$, denotes a set of Python objects. 
A class is treated as the set of its instances, so a sans-serif letter such as $\mathsf{C}$ usually denotes a class. 
A class that has a name in the code is written with that name in typewriter type, as in $\mathtt{type}$ for Python's `type`.

For an object $x$ and a class $\mathsf{C}$, we define $x \in \mathsf{C}$ to mean that `type(x)` inherits from `C`: 
`C` is in `type(x).__mro__`. $x \notin \mathsf{C}$ means that it is not. The class of $x$ itself, `type(x)`, is written $\mathtt{type}(x)$.

A class $\mathsf{D}$ is a subclass of $\mathsf{C}$ when $\mathsf{C}$ is in `D.__mro__`. Every class is therefore a subclass of itself, and $x \in \mathsf{C}$ if and only if $\mathtt{type}(x)$ is a subclass of $\mathsf{C}$.

These relations differ from `isinstance` and `issubclass` in two cases:
1. An object can set its `__class__` attribute to another class.
2. A class can be registered as a virtual subclass of an abstract base class. 

`isinstance` and `issubclass` can return `True` in both cases, but $x \in \mathsf{C}$ and subclassing do not hold because `type(x)` does not inherit the methods of $\mathsf{C}$.

## Equality and identity

For two Python objects, $x = y$ means that `x == y` returns `True`. For particular objects for which we define
a special notion of equality, $=$ is overridden to mean that notion of equality instead.

$x \mathrel{\mathtt{is}} y$ means that `x is y` is `True`: $x$ and $y$ are the same Python object.

## None

Python's `None` is written $\mathtt{None}$ in mathematical statements, with $x = \mathtt{None}$ taken to mean `x is None` (comparing by identity).

## Hashable objects

$\mathsf{Hashable}$ is the set of Python objects $x$ for which `hash(x)` does not raise an exception. This set is
strictly smaller than the set of instances of `collections.abc.Hashable`. For example, let $x$ be a tuple that
contains a list. Then $x$ is an instance of `collections.abc.Hashable`, but $x \notin \mathsf{Hashable}$.

## Tuples

A tuple is a finite sequence. A tuple of length $k$ is written $(a_1, \dots, a_k)$, and it is equal to another tuple 
when the two have the same length and equal elements at each position.

| Notation | Meaning |
|---|---|
| $()$ | the empty tuple |
| $(a,)$ | the tuple whose one element is $a$ |
| $s + t$ | the concatenation of the tuples $s$ and $t$ |

For example, $() + (a,) + (b, c) = (a, b, c)$.

Tuples feature prominently in both mathematics and the Python language. In this design, a tuple defined in
a mathematical statement does not necessarily imply that the analogous abstraction in the implementation
(if there is one) is a Python tuple. When the distinction is important, we clarify as needed.

## Invalid operations and exceptions

When we say "an operation fails", the translation to Python is "raises an exception".
