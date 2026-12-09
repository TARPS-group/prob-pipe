# Trees

Many ProbPipe objects have nested structure: container-like objects holding other objects, which themselves
might be containers. Such objects can be represented as a *tree*. This section describes ProbPipe's precise
definition of a tree, and various operations that can be applied to trees. 

The functionality described by this design is implemented in the module `probpipe.tree`. 

## Node classes

Any object $x$ can be viewed as a tree in ProbPipe. The structure of the tree (its nodes, leaves, etc.)
is determined by $x$ itself, and the determination of whether an object is an *internal node* or a *leaf*
is made on the basis of its Python class:

1. The *node class* of $x$ determines which objects are internal nodes of the tree. Instances of
the node class are precisely the internal nodes.
2. Every object that is not an internal node of $x$ is a leaf.
3. If $x$ does not have a node class, then it is a single-node tree, and that node is a leaf.

ProbPipe's notion of a tree is thus a functional one. When we view $x$ as a tree, $x$ is its root. The same object $x$ might be a leaf of $y$'s tree.
In other words, whether an object is an internal node or a leaf depends on the tree
it is in. 

### Declaring a node class

:::{prf:definition} Node class
:label: trees-node-class

A *node class* is a class declared with the decorator `@declare_node_class` of `probpipe.tree`. A subclass of a node class inherits the declaration. A class cannot be a subclass of two different node classes.
:::

`@declare_node_class` fails when the class it decorates is already a subclass of a node class, and creating a class fails when the class would be a subclass of two different node classes. A subclass of a node class therefore cannot declare itself a node class.

:::{prf:definition} The node class of an object
:label: trees-node-class-of-object

For an object $y$, $\mathtt{node\_class}(y)$ is the node class $\mathsf{C}$ with $y \in \mathsf{C}$, if one exists, and $\mathtt{None}$ otherwise.
:::

At most one node class $\mathsf{C}$ has $y \in \mathsf{C}$. If $y \in \mathsf{C}_1$ and $y \in \mathsf{C}_2$, then $\mathtt{type}(y)$ is a subclass of both, so $\mathsf{C}_1 = \mathsf{C}_2$ by {prf:ref}`trees-node-class`.

`node_class(y)` looks up the declaration on $\mathtt{type}(y)$, as Python does for a special method. An attribute set on the instance $y$ therefore cannot change it.

### Flattening and unflattening

:::{prf:definition} Flattening
:label: trees-flattening

Each instance $y$ of a node class has a *flattening* operation `y.__tree_flatten__()` that returns the pair $(\operatorname{children}(y), \operatorname{aux}(y))$, where:

- $\operatorname{children}(y) = ((\ell_1, c_1), \dots, (\ell_k, c_k))$, for some $k \geq 0$, is a tuple of labelled 
child nodes. Each *label* satisfies $\ell_i \in \mathsf{Hashable}$, and each *child* $c_i$ is any object.
- $\operatorname{aux}(y) \in \mathsf{Hashable}$ is the *auxiliary data* of $y$: the data needed to rebuild $y$ that is not in its children.
:::


:::{prf:definition} Unflattening
:label: trees-unflattening

Let $\mathsf{T}$ be a node class or a subclass of one. Given auxiliary data $a$ and labelled children $\mathcal{C} = ((\ell_1, c_1), \dots, (\ell_k, c_k))$, the class method `T.__tree_unflatten__(a, C)` builds an instance of $\mathsf{T}$. It returns an object, written $\mathsf{T}\langle a; \mathcal{C} \rangle$, or it fails.

For an instance $y$ of a node class, with labels $\ell_1, \dots, \ell_k$, and objects $c'_1, \dots, c'_k$,

$$
y\langle c'_1, \dots, c'_k \rangle := \mathtt{type}(y)\langle \operatorname{aux}(y); ((\ell_1, c'_1), \dots, (\ell_k, c'_k)) \rangle.
$$
:::

`__tree_unflatten__` must build the object through the class's constructor, so that the constructor's checks run on the new children. A rebuild fails when the constructor refuses the children.

### Requirements on a node class

:::{prf:definition} Requirements on a node class
:label: trees-node-class-requirements

Every node class, including each of its subclasses, must meet the following requirements.
For every instance $y$:

1. The labels of $\operatorname{children}(y)$ must be distinct.
2. `==` on auxiliary data must return a `bool`, and it must be an equivalence relation.
3. The flattening of $y$ must not change: every call to `y.__tree_flatten__()` must return the same labels in the same order, the same children (compared with $\mathtt{is}$), and equal auxiliary data.
4. A successful unflattening must return an object with the given class, children, and auxiliary data:

   $$
   \mathtt{type}(\mathsf{T}\langle a; \mathcal{C} \rangle) \mathrel{\mathtt{is}} \mathsf{T}, \qquad \operatorname{children}(\mathsf{T}\langle a; \mathcal{C} \rangle) = \mathcal{C}, \qquad \operatorname{aux}(\mathsf{T}\langle a; \mathcal{C} \rangle) = a,
   $$

   where the children are compared with $\mathtt{is}$ and the labels with $=$.
5. Flattening then unflattening $y$ must succeed: $\mathtt{type}(y)\langle \operatorname{aux}(y); \operatorname{children}(y) \rangle$ must not fail.
:::

Requirement 4 implies that the auxiliary data must be independent of the children, since
the same auxiliary data is returned regardless of the children $\mathcal{C}$. Hence, the 
auxiliary data cannot be a quantity computed from the children.

Besides its children and auxiliary data, an instance of a node class may hold other state. For example, an instance may cache a value computed from its children, such as the sum of its leaves, the first time the value is needed. Such state should be determined by the children and the auxiliary data. Two instances with the same class, the same children (compared with $\mathtt{is}$), and equal auxiliary data should then agree in this state, and the state should not otherwise change after the instance is built.

The tree operations use only the children and the auxiliary data of a node. Some of them put a node of their input into their result instead of building it anew, as {prf:ref}`trees-replace-leaves` does for each internal node whose leaves all stay the same. The same node is then part of two objects. If its other state could change on its own, a change made through one object would be visible through the other. Whether the node is shared, and so whether the change is visible, would depend on which leaves changed. When the other state is determined by the children and the auxiliary data, a shared node and a rebuilt node differ only in their identity, as compared with `is`.

### Running example 
The following example is used throughout the remainder of the tree section.

:::{prf:example} The node classes `Box` and `Other`
:label: trees-example-box

Consider the following two node classes.

```python
from probpipe.tree import declare_node_class


@declare_node_class
class Box:
    def __init__(self, tag, **children):
        self.tag = tag
        self.children = children

    def __tree_flatten__(self):
        return tuple(self.children.items()), self.tag

    @classmethod
    def __tree_unflatten__(cls, auxiliary_data, children):
        return cls(auxiliary_data, **dict(children))


@declare_node_class
class Other:
    def __init__(self, value):
        self.value = value

    def __tree_flatten__(self):
        return (('value', self.value),), None

    @classmethod
    def __tree_unflatten__(cls, auxiliary_data, children):
        ((_, value),) = children
        return cls(value)
```

The following object is used as an example throughout this section:

```python
inner = Box('inner', a=1.0, b=None)
x = Box('outer', u=inner, v=Other(3), w=2)

x.__tree_flatten__()
# ((('u', inner), ('v', Other(3)), ('w', 2)), 'outer')
```
:::

`Box` meets the requirements of a node class when `tag` is hashable.

## Objects as trees

We now define precisely what we mean when we refer to an object as a tree.
Throughout this section, let $x$ denote an object with $\mathsf{C} = \mathtt{node\_class}(x)$. Note that when $\mathsf{C} = \mathtt{None}$, the statement $y \in \mathsf{C}$ is false for every object $y$.

### Paths and nodes

Each node of $x$ is identified by a *path*: the tuple of labels from $x$ to the node.

:::{prf:definition} The node of an object at a path
:label: trees-node-at-path

The *node* of $x$ at a path $p$, written $x[p]$, is defined by recursion on the length of $p$:

1. $x[()] := x$.
2. $x[p + (\ell,)] := c$ if $x[p]$ is defined, $x[p] \in \mathsf{C}$, and $(\ell, c)$ is in $\operatorname{children}(x[p])$. Otherwise, $x[p + (\ell,)]$ is not defined.

A *path of $x$* is a path $p$ for which $x[p]$ is defined.
:::

The labels of $\operatorname{children}(x[p])$ are distinct by requirement 1 of {prf:ref}`trees-node-class-requirements`, so at most one child of $x[p]$ has the label $\ell$.
The notation $x[p]$ is not meant to imply Python indexing `x[p]`.

The nodes of a tree are identified by their paths, not by the objects at those paths. The same Python object can be the node of $x$ at more than one path. For example, if `b = Box('b', a=1.0)` and `y = Box('y', s=b, t=b)`, then the nodes of `y` at the paths `('s',)` and `('t',)` are both `b`. They are two nodes of `y`, one at each path.

The definitions of this section apply only to an object with finitely many paths. An object that contains itself has infinitely many paths and is thus an invalid tree.

### Internal nodes and leaves

:::{prf:definition} Internal nodes and leaves
:label: trees-internal-node-leaf

Let $p$ be a path of $x$. The node $x[p]$ is an *internal node* of $x$ if $x[p] \in \mathsf{C}$, and a *leaf* of $x$ otherwise. The path $p$ is then an *internal path* or a *leaf path* of $x$, respectively.
:::

By {prf:ref}`trees-node-at-path`, a child of $x[p]$ is a node of $x$ only when $x[p] \in \mathsf{C}$. A leaf of $x$ therefore has no children that are nodes of $x$, even when it is an instance of another node class.

Whether a node is a leaf depends on its class, not on its number of children. An instance of $\mathsf{C}$ with no children is an internal node, not a leaf. For example, `Box('empty')` has one node: the internal node at the path `()`. It therefore has no leaves.

When $\mathsf{C} = \mathtt{None}$, the only path of $x$ is $()$, and $x[()] = x$ is a leaf.

:::{prf:example} The nodes of `x`
:label: trees-example-tree

The object `x` of {prf:ref}`trees-example-box` has these nodes:

| Path | Node | Kind |
|---|---|---|
| `()` | `x` | internal |
| `('u',)` | `inner` | internal |
| `('u', 'a')` | `1.0` | leaf |
| `('u', 'b')` | `None` | leaf |
| `('v',)` | `Other(3)` | leaf |
| `('w',)` | `2` | leaf |

`Other(3)` is a leaf of `x`, because $\mathtt{node\_class}(\texttt{Other(3)})$ is `Other`, not `Box`. `Other(3)` itself has two nodes: an internal node at the path `()`, and the leaf `3` at the path `('value',)`.

`None` is a leaf of `x`, like any other object that is not a `Box`.
:::

### Canonical order

We establish a canonical order of the nodes in a tree via a canonical order
of its paths. We adopt the convention of a depth-first pre-order: each node comes 
before its children, and the children of a node are placed in the order of its flattening.

:::{prf:definition} Canonical order
:label: trees-canonical-order

For a path $p$ of $x$, the tuple of paths $\operatorname{order}_x(p)$ is defined by recursion:

1. If $x[p]$ is a leaf, then $\operatorname{order}_x(p) := (p,)$.
2. If $x[p]$ is an internal node with $\operatorname{children}(x[p]) = ((\ell_1, c_1), \dots, (\ell_k, c_k))$, then

   $$
   \operatorname{order}_x(p) := (p,) + \operatorname{order}_x(p + (\ell_1,)) + \dots + \operatorname{order}_x(p + (\ell_k,)).
   $$

The paths of $x$ in canonical order are $\mathtt{paths}(x) := \operatorname{order}_x(())$.
:::

Each path of $x$ appears in $\mathtt{paths}(x)$ exactly once.

:::{prf:example} The canonical order of `x`
:label: trees-example-canonical-order

For the object `x` of {prf:ref}`trees-example-box`, the rows of the table in {prf:ref}`trees-example-tree` are in canonical order:

```python
paths(x)
# ((), ('u',), ('u', 'a'), ('u', 'b'), ('v',), ('w',))
```
:::

:::{prf:definition} Prefix
:label: trees-prefix

A *prefix* of a path $p$ is a tuple $q$ with $p = q + r$ for some tuple $r$.
:::

Every path is a prefix of itself, and $()$ is a prefix of every path. In $\mathtt{paths}(x)$, the paths of $x$ with a given prefix $p$ appear together, in one run that starts with $p$.

:::{prf:proposition} An internal node is a tree of its own
:label: trees-internal-node-tree

Let $p$ be an internal path of $x$. Then $\mathtt{node\_class}(x[p]) = \mathsf{C}$. For each tuple $r$, the node $x[p][r]$ of $x[p]$ is defined exactly when $x[p + r]$ is, and then $x[p][r] \mathrel{\mathtt{is}} x[p + r]$. In particular, the leaves of $x[p]$ are the leaves of $x$ at the paths with the prefix $p$, in the same order.
:::

The node $x[p]$ is an instance of $\mathsf{C}$. At most one node class has $x[p]$ as an instance, so $\mathtt{node\_class}(x[p]) = \mathsf{C}$. The rest follows by induction on the length of $r$, from {prf:ref}`trees-node-at-path`. A leaf path $p$ of $x$ is excluded, because $x[p]$ can then have a node class of its own, as `Other(3)` does in `x`.

:::{prf:example} The node of `x` at `('u',)`
:label: trees-example-prefix

In the object `x` of {prf:ref}`trees-example-box`, the paths with the prefix `('u',)` are `('u',)`, `('u', 'a')`, and `('u', 'b')`. The node at `('u',)` is `inner`, whose paths are `()`, `('a',)`, and `('b',)`:

```python
leaves(inner)  # (1.0, None), the leaves of x at ('u', 'a') and ('u', 'b')
```
:::

## Walking a tree

We now introduce operations for iterating over a tree to return nodes, paths, or both.
Throughout this section, let $x$ denote an object with $\mathsf{C} = \mathtt{node\_class}(x)$.

### The node at a path

:::{prf:definition} The operation `node_at_path`
:label: trees-node-at-path-operation

For a path $p$, $\mathtt{node\_at\_path}(x, p)$ returns $x[p]$ if $p$ is a path of $x$, and fails otherwise.
:::

When $p$ is not a path of $x$, the error must state why. Let $q$ denote the longest prefix of $p$ that is a path of $x$, and let $\ell$ denote the label that follows $q$ in $p$. Such a $q$ exists, because $()$ is a path of $x$. It is shorter than $p$, because $p$ is not a path of $x$. The error must state $q$ and one of two causes:

1. $x[q]$ is a leaf of $x$, so $p$ continues past a leaf.
2. $x[q]$ is an internal node of $x$, and no child of $x[q]$ has the label $\ell$.

:::{prf:example} The node at a path of `x`
:label: trees-example-node-at-path

For the object `x` of {prf:ref}`trees-example-box`:

```python
node_at_path(x, ('u', 'a'))     # 1.0
node_at_path(x, ('u', 'c'))     # fails: the node at ('u',) has no child with the label 'c'
node_at_path(x, ('v', 'value')) # fails: the path continues past the leaf at ('v',)
```

The last call fails even though `Other(3)` has a child with the label `'value'`, because `Other(3)` is a leaf of `x`.
:::

### Walks

Let $(p_1, \dots, p_n) = \mathtt{paths}(x)$, and let $(q_1, \dots, q_m)$ denote the leaf paths of $x$, in the order in which they appear in $\mathtt{paths}(x)$.

:::{prf:definition} Walks
:label: trees-walks

The six *walks* of $x$ are the operations in this table. Each one returns a tuple in canonical order.

| Walk | Value |
|---|---|
| $\mathtt{paths}(x)$ | $(p_1, \dots, p_n)$ |
| $\mathtt{nodes}(x)$ | $(x[p_1], \dots, x[p_n])$ |
| $\mathtt{items}(x)$ | $((p_1, x[p_1]), \dots, (p_n, x[p_n]))$ |
| $\mathtt{leaf\_paths}(x)$ | $(q_1, \dots, q_m)$ |
| $\mathtt{leaves}(x)$ | $(x[q_1], \dots, x[q_m])$ |
| $\mathtt{leaf\_items}(x)$ | $((q_1, x[q_1]), \dots, (q_m, x[q_m]))$ |
:::

When $\mathsf{C} = \mathtt{None}$, the one node of $x$ is the leaf $x[()] = x$. Then $\mathtt{items}(x) = \mathtt{leaf\_items}(x) = (((), x),)$.

:::{prf:example} The walks of `x`
:label: trees-example-walks

For the object `x` of {prf:ref}`trees-example-box`:

```python
nodes(x)       # (x, inner, 1.0, None, Other(3), 2)
leaf_paths(x)  # (('u', 'a'), ('u', 'b'), ('v',), ('w',))
leaves(x)      # (1.0, None, Other(3), 2)
leaf_items(x)  # ((('u', 'a'), 1.0), (('u', 'b'), None), (('v',), Other(3)), (('w',), 2))
```
:::

## Tree structures

The *tree structure* of an object consists of its class, auxiliary data, and the labels of each of its internal nodes, together with the position of each of its leaves. It does not contain the leaves themselves. Throughout this section, let $x$ denote an object with $\mathsf{C} = \mathtt{node\_class}(x)$.

### Definition

:::{prf:definition} Tree structure
:label: trees-tree-structure

Let $\mathsf{D}$ be a node class. A *tree structure over $\mathsf{D}$* is built by finitely many applications of two rules:

1. The *leaf marker* $\star$ is a tree structure over $\mathsf{D}$.
2. If $\mathcal{T}_1, \dots, \mathcal{T}_k$ are tree structures over $\mathsf{D}$, for some $k \geq 0$, then so is

   $$
   (\mathsf{E}, a, ((\ell_1, \mathcal{T}_1), \dots, (\ell_k, \mathcal{T}_k))),
   $$

   where $\mathsf{E}$ is a subclass of $\mathsf{D}$, $a \in \mathsf{Hashable}$, and the labels $\ell_1, \dots, \ell_k \in \mathsf{Hashable}$ are distinct.

The only tree structure over $\mathtt{None}$ is $\star$.
:::

In code, a tree structure is an instance of the class `TreeStructure`.

:::{prf:definition} The structure of an object
:label: trees-structure-of-object

For an object $y$, define $\mathtt{structure}_{\mathsf{C}}(y)$ by recursion:

1. If $y \notin \mathsf{C}$, then $\mathtt{structure}_{\mathsf{C}}(y) := \star$.
2. If $y \in \mathsf{C}$ and $\operatorname{children}(y) = ((\ell_1, c_1), \dots, (\ell_k, c_k))$, then

   $$
   \mathtt{structure}_{\mathsf{C}}(y) := (\mathtt{type}(y), \operatorname{aux}(y), ((\ell_1, \mathtt{structure}_{\mathsf{C}}(c_1)), \dots, (\ell_k, \mathtt{structure}_{\mathsf{C}}(c_k)))).
   $$

The *tree structure* of $x$ is the tree structure over $\mathsf{C}$ given by $\mathtt{structure}(x) := \mathtt{structure}_{\mathsf{C}}(x)$.
:::

The recursion for $\mathtt{structure}_{\mathsf{C}}(x)$ ends, because $x$ has finitely many paths. When $\mathsf{C} = \mathtt{None}$, $\mathtt{structure}(x) = \star$.

:::{prf:example} The structure of `x`
:label: trees-example-structure

The object `x` of {prf:ref}`trees-example-box` has the following structure, with $\star$ written as `*`:

```text
(Box, 'outer', (
    ('u', (Box, 'inner', (('a', *), ('b', *)))),
    ('v', *),
    ('w', *),
))
```

`Other(3)` is a leaf of `x`, so its position is marked with `*`. Its class does not appear in the structure. The structure of `Box('empty')` is `(Box, 'empty', ())`.
:::

### Paths of a tree structure

A tree structure has nodes and paths, as an object does. Its internal nodes are the tree structures other than $\star$, and the children of $(\mathsf{E}, a, ((\ell_1, \mathcal{T}_1), \dots, (\ell_k, \mathcal{T}_k)))$ are $((\ell_1, \mathcal{T}_1), \dots, (\ell_k, \mathcal{T}_k))$. Its leaves are the leaf markers $\star$. With these internal nodes, children, and leaves, the node $\mathcal{T}[p]$ at a path $p$, the paths of $\mathcal{T}$, its internal paths and leaf paths, and their canonical order are defined as for an object, in {prf:ref}`trees-node-at-path`, {prf:ref}`trees-internal-node-leaf`, and {prf:ref}`trees-canonical-order`.

:::{prf:proposition} An object and its structure have the same paths
:label: trees-structure-paths

Let $\mathcal{T} = \mathtt{structure}(x)$. Then $x$ and $\mathcal{T}$ have the same paths, in the same canonical order. For each path $p$ of $x$, $\mathcal{T}[p] = \mathtt{structure}_{\mathsf{C}}(x[p])$, so $p$ is a leaf path of $\mathcal{T}$ exactly when it is a leaf path of $x$.
:::

The proposition follows by induction on the length of $p$, from {prf:ref}`trees-node-at-path` and {prf:ref}`trees-structure-of-object`.

:::{prf:definition} The methods and properties of a tree structure
:label: trees-structure-walks

A `TreeStructure` $\mathcal{T}$ has these methods and properties:

| Method or property | Value |
|---|---|
| $\mathcal{T}.\mathtt{paths}()$ | the paths of $\mathcal{T}$, in canonical order |
| $\mathcal{T}.\mathtt{leaf\_paths}()$ | the leaf paths of $\mathcal{T}$, in canonical order |
| $\mathcal{T}.\mathtt{num\_nodes}$ | the number of paths of $\mathcal{T}$ |
| $\mathcal{T}.\mathtt{num\_leaves}$ | the number of leaf paths of $\mathcal{T}$ |
| $\mathcal{T}.\mathtt{node\_class}$ | $\mathtt{None}$ if $\mathcal{T} = \star$, and otherwise the node class of which $\mathsf{E}$ is a subclass, where $\mathcal{T}$ has the form $(\mathsf{E}, a, \dots)$ |
:::

By {prf:ref}`trees-structure-of-object`, $\mathtt{structure}(x).\mathtt{node\_class} = \mathsf{C}$. By {prf:ref}`trees-structure-paths`, $\mathtt{structure}(x).\mathtt{paths}() = \mathtt{paths}(x)$ and $\mathtt{structure}(x).\mathtt{leaf\_paths}() = \mathtt{leaf\_paths}(x)$. The functions `paths` and `leaf_paths` of {prf:ref}`trees-walks` do not give these values for a tree structure: a `TreeStructure` is not an instance of a node class, so $\mathtt{paths}(\mathcal{T}) = ((),)$.

:::{prf:example} The methods and properties of the tree structure of `x`
:label: trees-example-structure-walks

For the object `x` of {prf:ref}`trees-example-box`:

```python
t = structure(x)
t.paths() == paths(x)  # True
t.leaf_paths()         # (('u', 'a'), ('u', 'b'), ('v',), ('w',))
t.num_nodes            # 6
t.num_leaves           # 4
t.node_class           # Box
```
:::

### Equality of tree structures

:::{prf:definition} Equality of tree structures
:label: trees-structure-equality

Tree structures $\mathcal{T}$ and $\mathcal{T}'$ are *equal*, written $\mathcal{T} = \mathcal{T}'$, if both are $\star$, or if $\mathcal{T}$ has the form $(\mathsf{E}, a, ((\ell_1, \mathcal{T}_1), \dots, (\ell_k, \mathcal{T}_k)))$ and $\mathcal{T}'$ has the form $(\mathsf{E}', a', ((\ell'_1, \mathcal{T}'_1), \dots, (\ell'_{k'}, \mathcal{T}'_{k'})))$ with:

1. $\mathsf{E} \mathrel{\mathtt{is}} \mathsf{E}'$,
2. $a = a'$,
3. $k = k'$, and
4. $\ell_i = \ell'_i$ and $\mathcal{T}_i = \mathcal{T}'_i$ for each $i$.

Objects $x$ and $y$ have the *same structure* if $\mathtt{structure}(x) = \mathtt{structure}(y)$.
:::

The operation `==` of `TreeStructure` must implement this notion of equality. The hash of a `TreeStructure` must agree with it, so that a `TreeStructure` can be the key of a `dict`. The classes, auxiliary data, and labels of a tree structure are hashable, so its hash can be computed from them.

Equal tree structures have the same paths, in the same canonical order, and the same leaf paths. By {prf:ref}`trees-structure-paths`, the leaves of two objects with the same structure can therefore be paired by their positions in canonical order. The leaves themselves can differ, even in their types.

The order of the labels is part of a structure. Two objects whose nodes have the same children in a different order do not have the same structure. A node class whose children have no natural order should therefore list them in a fixed order, for example sorted by label.

:::{prf:example} Objects with and without the structure of `x`
:label: trees-example-structure-equality

For the object `x` of {prf:ref}`trees-example-box`:

```python
same = Box('outer', u=Box('inner', a=0, b=0), v=1, w=2)
reordered = Box('outer', w=2, v=Other(3), u=inner)
retagged = Box('other', u=inner, v=Other(3), w=2)

structure(same) == structure(x)       # True: only the leaves differ
structure(reordered) == structure(x)  # False: the labels are in another order
structure(retagged) == structure(x)   # False: the auxiliary data differs
```

In `same`, the leaf at the path `('v',)` is `1` instead of `Other(3)`. The structures are still equal, because `Other(3)` is a leaf of `x`.
:::

### Flattening an object

:::{prf:definition} The operation `flatten`
:label: trees-flatten

$\mathtt{flatten}(x) := (\mathtt{leaves}(x), \mathtt{structure}(x))$.
:::

The operation `flatten` applies to a whole object: `flatten(x)` returns every leaf of $x$ and the structure of $x$. The flattening `y.__tree_flatten__()` of a node $y$ returns only the children of $y$ and its auxiliary data.

:::{prf:example} Flattening `x`
:label: trees-example-flatten

For the object `x` of {prf:ref}`trees-example-box`:

```python
leaves_of_x, structure_of_x = flatten(x)
leaves_of_x                      # (1.0, None, Other(3), 2)
structure_of_x == structure(x)   # True
```
:::

## Comparing trees

Two objects are equal as trees when they have the same structure and their leaves are pairwise equal. Python's `==` does not always return a `bool` for two leaves. For example, `==` compares two NumPy arrays elementwise
and returns an array. The tree operation `equal` therefore takes as an argument a function defining what it
means for two leaves to be equal.

:::{prf:definition} The operation `equal`
:label: trees-equal

For objects $x$ and $y$ with $(q_1, \dots, q_m) = \mathtt{leaf\_paths}(x)$, let $\mathtt{leaf\_equal}$ be a function of two arguments. Then $\mathtt{equal}(x, y, \mathtt{leaf\_equal})$ is `True` if

1. $\mathtt{structure}(x) = \mathtt{structure}(y)$, and
2. $\mathtt{leaf\_equal}(x[q_j], y[q_j])$ is `True` for each $j$,

and `False` otherwise. The operation fails if a call to $\mathtt{leaf\_equal}$ fails or returns a value that is not a `bool`.

The default value of $\mathtt{leaf\_equal}$ compares two leaves $a$ and $b$ with `a == b`, so it fails when `a == b` does not return a `bool`.
:::

`equal` must compare the structures first. When they are equal, it must call $\mathtt{leaf\_equal}$ on the pairs of leaves in canonical order, and stop at the first pair for which $\mathtt{leaf\_equal}$ returns `False`.

The type `bool` here is Python's `bool`. NumPy's `numpy.bool_` is not a `bool`, so with the default 
`leaf_equal` argument the call `equal(x, y)` fails when `x` and `y` are NumPy scalars.

A node class may define `__eq__` to be `equal` with some choice of $\mathtt{leaf\_equal}$. Python sets `__hash__` to `None` in a class that defines `__eq__` and not `__hash__`, so the author of such a class should also define `__hash__`, or accept that its instances are not hashable.

:::{prf:example} Comparing `x` with other objects
:label: trees-example-equal

For the object `x` of {prf:ref}`trees-example-box`:

```python
other = node_at_path(x, ('v',))  # the instance Other(3) in x
equal(x, Box('outer', u=Box('inner', a=1.0, b=None), v=other, w=2))  # True
equal(x, Box('outer', u=inner, v=Other(3), w=2))  # False
```

The second call returns `False`, because the two leaves at the path `('v',)` are different instances of `Other`. `Other` does not define `__eq__`, so `==` compares them by identity.

The default fails for leaves that are arrays. A different $\mathtt{leaf\_equal}$ can be given instead:

```python
import numpy as np

a = Box('a', values=np.zeros(2))
b = Box('a', values=np.zeros(2))
equal(a, b)                             # fails: == returns an array
equal(a, b, leaf_equal=np.array_equal)  # True
```
:::

## Building and replacing leaves

Two operations build an object from a tuple of leaves. `T.unflatten(leaves)` builds a new object with the tree structure $\mathcal{T}$. `replace_leaves(x, leaves)` builds an object with the tree structure of $x$, and keeps each internal node of $x$ whose leaves all stay the same. Throughout this section, let $x$ denote an object with $\mathsf{C} = \mathtt{node\_class}(x)$.

### Valid leaves

The *node class* of a tree structure $\mathcal{T}$ is $\mathtt{None}$ if $\mathcal{T} = \star$. If $\mathcal{T}$ has the form $(\mathsf{E}, a, \dots)$, it is the node class of which $\mathsf{E}$ is a subclass. The node class of $\mathtt{structure}(x)$ is $\mathsf{C}$.

:::{prf:definition} Valid leaves for a tree structure
:label: trees-valid-leaves

Let $\mathcal{T}$ be a tree structure with node class $\mathsf{D}$ and $m$ leaf paths. A tuple $u = (u_1, \dots, u_n)$ is a tuple of *valid leaves* for $\mathcal{T}$ if $n = m$ and:

1. if $\mathsf{D} \neq \mathtt{None}$, then $u_j \notin \mathsf{D}$ for each $j$, and
2. if $\mathsf{D} = \mathtt{None}$, then $\mathtt{node\_class}(u_1) = \mathtt{None}$.
:::

A new leaf must not change the tree structure. When $\mathsf{D} \neq \mathtt{None}$, a new leaf $u_j \in \mathsf{D}$ would be an internal node of the result, not a leaf. A new leaf may be an instance of a node class other than $\mathsf{D}$, as `Other(3)` is in `x`. When $\mathsf{D} = \mathtt{None}$, $\mathcal{T} = \star$ has the one leaf path $()$, so the result is $u_1$ itself. The tree structure of $u_1$ is $\star$ only when $\mathtt{node\_class}(u_1) = \mathtt{None}$.

### Building an object from a tree structure

:::{prf:definition} The method `TreeStructure.unflatten`
:label: trees-unflatten

Let $\mathcal{T}$ be a tree structure with leaf paths $(q_1, \dots, q_m)$ in canonical order, and let $u = (u_1, \dots, u_m)$ be valid leaves for $\mathcal{T}$. For each path $p$ of $\mathcal{T}$, define $\operatorname{build}(p)$ by recursion:

1. If $p = q_j$, then $\operatorname{build}(p) := u_j$.
2. If $\mathcal{T}[p]$ has the form $(\mathsf{E}, a, ((\ell_1, \mathcal{T}_1), \dots, (\ell_k, \mathcal{T}_k)))$, then

   $$
   \operatorname{build}(p) := \mathsf{E}\langle a; ((\ell_1, \operatorname{build}(p + (\ell_1,))), \dots, (\ell_k, \operatorname{build}(p + (\ell_k,)))) \rangle.
   $$

Then $\mathcal{T}.\mathtt{unflatten}(u) := \operatorname{build}(())$. The method fails if $u$ is not a tuple of valid leaves for $\mathcal{T}$, or if a call to `__tree_unflatten__` fails.
:::

:::{prf:proposition} Unflattening gives the tree structure and the leaves
:label: trees-unflatten-result

If $y = \mathcal{T}.\mathtt{unflatten}(u)$ succeeds, then $\mathtt{structure}(y) = \mathcal{T}$, and $y[q_j] \mathrel{\mathtt{is}} u_j$ for each $j$.
:::

The proposition follows by induction on $\mathcal{T}$. By requirement 4 of {prf:ref}`trees-node-class-requirements`, each node built in step 2 has the class $\mathsf{E}$, the auxiliary data $a$, and the given children. Because $u$ is a tuple of valid leaves, each $u_j$ is a leaf of $y$.

`unflatten` builds every internal node of the result anew, even when the leaves are those of an object with the tree structure $\mathcal{T}$. To keep the nodes of an object whose leaves do not change, use `replace_leaves`.

:::{prf:example} Unflattening the tree structure of `x`
:label: trees-example-unflatten

For the object `x` of {prf:ref}`trees-example-box`:

```python
t = structure(x)
y = t.unflatten((0, 0, 0, 0))
leaves(y)                          # (0, 0, 0, 0)
structure(y) == t                  # True
node_at_path(y, ('u',)) is inner   # False: every internal node is new

t.unflatten((0, 0, 0))             # fails: t has 4 leaf paths
t.unflatten((Box('b'), 0, 0, 0))   # fails: Box('b') would be an internal node
```
:::

### Replacing the leaves of an object

:::{prf:definition} The operation `replace_leaves`
:label: trees-replace-leaves

Let $(q_1, \dots, q_m) = \mathtt{leaf\_paths}(x)$, and let $u = (u_1, \dots, u_m)$ be valid leaves for $\mathtt{structure}(x)$. For each path $p$ of $x$, define $\operatorname{replace}(p)$ by recursion:

1. If $p = q_j$, then $\operatorname{replace}(p) := u_j$.
2. If $x[p]$ is an internal node with labels $\ell_1, \dots, \ell_k$, let $r_i := \operatorname{replace}(p + (\ell_i,))$ for each $i$. Then:
   - if $r_i \mathrel{\mathtt{is}} x[p + (\ell_i,)]$ for every $i$, so that no child changes, then $\operatorname{replace}(p) := x[p]$;
   - otherwise, $\operatorname{replace}(p) := x[p]\langle r_1, \dots, r_k \rangle$, so that $x[p]$ is rebuilt with the new children.

Then $\mathtt{replace\_leaves}(x, u) := \operatorname{replace}(())$. The operation fails if $u$ is not a tuple of valid leaves for $\mathtt{structure}(x)$, or if a call to `__tree_unflatten__` fails.
:::

:::{prf:proposition} The result of `replace_leaves`
:label: trees-replace-leaves-result

Suppose that $z = \mathtt{replace\_leaves}(x, u)$ succeeds. Say that the leaf of $x$ at $q_j$ is *unchanged* if $u_j \mathrel{\mathtt{is}} x[q_j]$. Then:

1. $\mathtt{structure}(z) = \mathtt{structure}(x)$, and $z[q_j] \mathrel{\mathtt{is}} u_j$ for each $j$.
2. If $p$ is an internal path of $x$ and every leaf of $x[p]$ is unchanged, then $z[p] \mathrel{\mathtt{is}} x[p]$.
3. If every leaf of $x$ is unchanged, then $z \mathrel{\mathtt{is}} x$.
:::

Part 1 follows as {prf:ref}`trees-unflatten-result` does. Parts 2 and 3 follow from step 2 of {prf:ref}`trees-replace-leaves`, by induction on the paths of $x$ from the leaves up.

The result $z$ shares with $x$ each internal node of $x$ whose leaves are all unchanged. A change to a shared node is therefore a change to both $x$ and $z$. For a node class whose instances are immutable, the sharing is safe. Node classes are not required to be immutable, because no operation of `probpipe.tree` changes an object.

:::{prf:example} Replacing the leaves of `x`
:label: trees-example-replace-leaves

For the object `x` of {prf:ref}`trees-example-box`:

```python
old = leaves(x)                     # (1.0, None, Other(3), 2)
z = replace_leaves(x, old[:3] + (7,))
leaves(z)                           # (1.0, None, Other(3), 7)
z is x                              # False: the leaf at ('w',) changed
node_at_path(z, ('u',)) is inner    # True: the leaves at ('u', 'a') and ('u', 'b') are unchanged
replace_leaves(x, old) is x         # True: no leaf changed
```
:::
