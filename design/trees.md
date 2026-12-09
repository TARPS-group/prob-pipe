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

## Walking a tree

We now introduce operations for iterating over a tree to return nodes, paths, or both.
Throughout this section, let $x$ denote an object with $\mathsf{C} = \mathtt{node\_class}(x)$.

### The node at a path

:::{prf:definition} The operation `node_at_path`
:label: trees-node-at-path-operation

For a path $p$, $\mathtt{node\_at\_path}(x, p)$ returns $x[p]$ if $p$ is a path of $x$, and fails otherwise.
:::

When $p$ is not a path of $x$, the error must state why. A *prefix* of $p$ is a tuple $q$ with $p = q + r$ for some tuple $r$. Let $q$ denote the longest prefix of $p$ that is a path of $x$, and let $\ell$ denote the label that follows $q$ in $p$. Such a $q$ exists, because $()$ is a path of $x$. It is shorter than $p$, because $p$ is not a path of $x$. The error must state $q$ and one of two causes:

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
