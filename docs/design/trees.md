# Trees

Many ProbPipe objects have nested structure: container-like objects holding other objects, which themselves
might be containers. Such objects can be represented as a *tree*. This section describes ProbPipe's precise
definition of a tree, and various operations that can be applied to trees. 

The functionality described by this design is implemented in the module `probpipe.tree`. 

## Node classes

An object $x$ can be viewed as a tree in ProbPipe. The structure of the tree (its nodes, leaves, etc.)
is determined by $x$ itself, and the determination of whether an object is an *internal node* or a *leaf*
is made on the basis of its Python class:

1. The *node class* of $x$ determines which objects are internal nodes of the tree. The internal nodes are
precisely the nodes of the tree that are instances of the node class.
2. Every node of the tree that is not an internal node is a leaf.
3. If $x$ does not have a node class, then it is a single-node tree, and that node is a leaf.

When $x$ is viewed as a tree, $x$ is its root, and the node class of $x$ decides which nodes are internal. Whether an object is an internal node or a leaf therefore depends on the tree it is in, not on the object alone. The same object can be an internal node of one tree and a leaf of another.

### Declaring a node class

:::{prf:definition} Node class
:label: trees-node-class

A *node class* is a class decorated with `@tree_node` of `probpipe.tree`. An instance of a subclass of a node class is also an instance of the node class. A class must not be a subclass of two different node classes.
:::

`@tree_node` fails when the class it decorates is already a subclass of a node class, or already has a subclass that is a subclass of a node class. Creating a class fails when the class would be a subclass of two different node classes. This check does not run in two cases: when a base that comes before both node classes in the method resolution order of the new class defines `__init_subclass__` without calling `super().__init_subclass__`, and when the bases of an existing class are assigned.

:::{prf:definition} The node class of an object
:label: trees-node-class-of-object

For an object $y$, $\mathtt{node\_class}(y)$ is the node class $\mathsf{C}$ with $y \in \mathsf{C}$, if one exists, and $\mathtt{None}$ otherwise. It fails when $\mathtt{type}(y)$ is a subclass of two different node classes.
:::

If $\mathtt{type}(y)$ meets the requirement of {prf:ref}`trees-node-class`, at most one node class $\mathsf{C}$ has $y \in \mathsf{C}$. If $y \in \mathsf{C}_1$ and $y \in \mathsf{C}_2$, then $\mathtt{type}(y)$ is a subclass of both, so $\mathsf{C}_1 = \mathsf{C}_2$ by {prf:ref}`trees-node-class`. `node_class(y)` therefore fails only when $\mathtt{type}(y)$ breaks that requirement, in one of the two cases where the check at class creation does not run.

`node_class(y)` depends only on $\mathtt{type}(y)$, just as Python looks up a special method on the type of an object. An attribute set on the instance $y$ therefore cannot change it.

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

Let $\mathsf{T}$ be a node class or a subclass of one. Given auxiliary data $a$ and labelled children $\mathcal{C} = ((\ell_1, c_1), \dots, (\ell_k, c_k))$, the class method `T.__tree_unflatten__(auxiliary_data, children)` builds an instance of $\mathsf{T}$. It returns an object, written $\mathsf{T}\langle a; \mathcal{C} \rangle$, or it fails.

For an instance $y$ of a node class, with labels $\ell_1, \dots, \ell_k$, and objects $c'_1, \dots, c'_k$,

$$
y\langle c'_1, \dots, c'_k \rangle := \mathtt{type}(y)\langle \operatorname{aux}(y); ((\ell_1, c'_1), \dots, (\ell_k, c'_k)) \rangle.
$$
:::

### Requirements on a node class

:::{prf:definition} Requirements on a node class
:label: trees-node-class-requirements

Let $\mathsf{T}$ be a node class or a subclass of one. $\mathsf{T}$ must meet the following requirements, for every instance $y$ of $\mathsf{T}$:

1. The labels of $\operatorname{children}(y)$ must be distinct.
2. `==` on auxiliary data must return a `bool` and be an equivalence relation. The same holds for `==` on labels. Equal values of either kind must have equal hashes.
3. The flattening of $y$ must not change: every call to `y.__tree_flatten__()` must return the same labels in the same order, the same children (compared with $\mathtt{is}$), and equal auxiliary data.
4. Unflattening must rebuild an instance from the auxiliary data and labels of an existing instance, with any children. Let $y$ be an instance of $\mathsf{T}$ with labels $\ell_1, \dots, \ell_k$, and let $c'_1, \dots, c'_k$ be objects. If $y\langle c'_1, \dots, c'_k \rangle$ succeeds, then

   $$
   \mathtt{type}(y\langle c'_1, \dots, c'_k \rangle) \mathrel{\mathtt{is}} \mathsf{T}, \qquad \operatorname{children}(y\langle c'_1, \dots, c'_k \rangle) = ((\ell_1, c'_1), \dots, (\ell_k, c'_k)), \qquad \operatorname{aux}(y\langle c'_1, \dots, c'_k \rangle) = \operatorname{aux}(y),
   $$

   where the children are compared with $\mathtt{is}$ and the labels with $=$.
5. Flattening then unflattening $y$ must succeed: $\mathtt{type}(y)\langle \operatorname{aux}(y); \operatorname{children}(y) \rangle$ must not fail.
6. `__tree_unflatten__` must build its instance through the constructor of $\mathsf{T}$, so that the checks of the constructor run on the new children. A rebuild then fails when the constructor refuses the children.
:::

The operations of `probpipe.tree` call `__tree_unflatten__` only on the auxiliary data and labels of an existing instance, as requirement 4 states. For any other auxiliary data or labels, a node class may fail or return any object. For example, `Other` ignores the auxiliary data and the label it receives, and `Box` keeps one child of each repeated label. Both satisfy requirement 4, because an instance of either class has distinct labels.

Requirement 4 implies that the auxiliary data must be independent of the children, since
the same auxiliary data is returned regardless of the children $c'_1, \dots, c'_k$. Hence, the 
auxiliary data cannot be a quantity computed from the children.

The tree operations defined below use only the children and auxiliary data of a node.
An instance of a node class may also hold *hidden state*: state other than its children and auxiliary data.
Such state should be determined by the children and auxiliary data alone. For example, an instance
$x$ may cache the sum of its leaves (assuming they are numeric values) the first time this 
quantity is queried. Two instances with the same class, the same children 
(compared with $\mathtt{is}$), and equal auxiliary data would then agree on the value of
this computed quantity. Hidden state that is not determined by the children and auxiliary 
data does not have this guarantee. This means that two trees could be considered equal 
(see {prf:ref}`trees-equal`) while disagreeing on such hidden state.

### Running example 
The following example is used throughout the remainder of the tree section.

:::{prf:example} The node classes `Box` and `Other`
:label: trees-example-box

Consider the following two node classes.

```python
from probpipe.tree import tree_node


@tree_node
class Box:
    def __init__(self, tag, **children):
        self.tag = tag
        self.children = children

    def __tree_flatten__(self):
        return tuple(self.children.items()), self.tag

    @classmethod
    def __tree_unflatten__(cls, auxiliary_data, children):
        return cls(auxiliary_data, **dict(children))


@tree_node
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

`Box` satisfies the requirements of a node class under two conditions:

1. `==` on its tags returns a `bool` and is an equivalence relation. This holds for strings, but not for `float('nan')`, because `nan == nan` is `False`.
2. Its `children` dictionary does not change after the instance is built.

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

The node at a path, internal nodes and leaves, and prefixes are defined for any object. Canonical order, and every definition built on it, applies only to an object with finitely many paths. An object $x$ has infinitely many paths exactly when one of its nodes contains itself: $x[p] \mathrel{\mathtt{is}} x[p + r]$ for some path $p$ with $x[p] \in \mathsf{C}$ and some nonempty tuple $r$. Such a node gives the paths $p + r$, $p + r + r$, and so on. Conversely, each node has finitely many children, and the children of a node do not change, so an object can have infinitely many paths only if some node appears twice along one path. Every operation of `probpipe.tree` that reads every node of an object must fail on an object with infinitely many paths. The node $x[p]$ depends only on the nodes along $p$, so `node_at_path` returns it for each path $p$ of such an object, without reading the rest of the object.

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

Every path is a prefix of itself, and $()$ is a prefix of every path.

:::{prf:proposition} An internal node is a tree
:label: trees-internal-node-tree

Let $p$ be an internal path of $x$ so that $\mathtt{node\_class}(x[p]) = \mathsf{C}$. Then, for each tuple $r$:
1. $x[p][r]$ is defined if and only if $x[p + r]$ is defined;  
2. if $x[p][r]$ is defined, then $x[p][r] \mathrel{\mathtt{is}} x[p + r]$.

In particular, the leaves of $x[p]$ are the leaves of $x$ at the paths with prefix $p$, in the same order.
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

Let $\mathsf{D}$ be a node class or $\mathtt{None}$. A *tree structure over $\mathsf{D}$* is built by finitely many applications of two rules:

1. The *leaf marker* $\star$ is a tree structure over $\mathsf{D}$.
2. If $\mathsf{D} \neq \mathtt{None}$, and $\mathcal{T}_1, \dots, \mathcal{T}_k$ are tree structures over $\mathsf{D}$, for some $k \geq 0$, then so is

   $$
   (\mathsf{E}, a, ((\ell_1, \mathcal{T}_1), \dots, (\ell_k, \mathcal{T}_k))),
   $$

   where $\mathsf{E}$ is a subclass of $\mathsf{D}$, $a \in \mathsf{Hashable}$, and the labels $\ell_1, \dots, \ell_k \in \mathsf{Hashable}$ are distinct.

Rule 2 does not apply when $\mathsf{D} = \mathtt{None}$, so the only tree structure over $\mathtt{None}$ is $\star$.
:::

In code, a tree structure is an instance of the class `TreeStructure`. A `TreeStructure` is obtained only from `structure`, so the auxiliary data and labels in it always come from an instance of its class.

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

A tree structure has nodes and paths, as an object does.

:::{prf:definition} The nodes and paths of a tree structure
:label: trees-structure-nodes

Let $\mathcal{T}$ be a tree structure. The *children* of a tree structure $(\mathsf{E}, a, ((\ell_1, \mathcal{T}_1), \dots, (\ell_k, \mathcal{T}_k)))$ are $((\ell_1, \mathcal{T}_1), \dots, (\ell_k, \mathcal{T}_k))$. With these children, the following are defined as for an object, with $\mathcal{T}[p] \neq \star$ in place of $x[p] \in \mathsf{C}$:

- the node $\mathcal{T}[p]$ at a path $p$, in {prf:ref}`trees-node-at-path`;
- the paths, internal paths, and leaf paths of $\mathcal{T}$, in {prf:ref}`trees-internal-node-leaf`;
- their canonical order, in {prf:ref}`trees-canonical-order`.

The *internal nodes* of $\mathcal{T}$ are its nodes $\mathcal{T}[p]$ other than $\star$, and its *leaves* are its nodes equal to $\star$.
:::

:::{prf:proposition} An object and its structure have the same paths
:label: trees-structure-paths

Let $\mathcal{T} = \mathtt{structure}(x)$. Then $x$ and $\mathcal{T}$ have the same paths, in the same canonical order. For each path $p$ of $x$, $\mathcal{T}[p] = \mathtt{structure}_{\mathsf{C}}(x[p])$, so $p$ is a leaf path of $\mathcal{T}$ exactly when it is a leaf path of $x$.
:::

The proposition follows by induction on the length of $p$, from {prf:ref}`trees-node-at-path` and {prf:ref}`trees-structure-of-object`.

:::{prf:definition} The methods and properties of a tree structure
:label: trees-structure-methods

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
:label: trees-example-structure-methods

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

and `False` otherwise. The operation fails if a call to `leaf_equal` fails or returns a value that is not a `bool`.

The default value of `leaf_equal` compares two leaves $a$ and $b$ with `a == b`, so it fails when `a == b` does not return a `bool`.
:::

`equal` must compare the structures first. When they are equal, it must call `leaf_equal` on the pairs of leaves in canonical order, and stop at the first pair for which $\mathtt{leaf\_equal}$ returns `False`.

The type `bool` here is Python's `bool`. NumPy's `numpy.bool_` is not a `bool`, so with the default 
`leaf_equal` argument the call `equal(x, y)` fails when `x` and `y` are NumPy scalars.

A node class may define `__eq__` to be `equal` with some choice of `leaf_equal`. Python sets `__hash__` to `None` in a class that defines `__eq__` and not `__hash__`, so the author of such a class should also define `__hash__`, or accept that its instances are not hashable.

:::{prf:example} Comparing `x` with other objects
:label: trees-example-equal

For the object `x` of {prf:ref}`trees-example-box`:

```python
other = node_at_path(x, ('v',))  # the instance Other(3) in x
equal(x, Box('outer', u=Box('inner', a=1.0, b=None), v=other, w=2))  # True
equal(x, Box('outer', u=inner, v=Other(3), w=2))  # False
```

The second call returns `False`, because the two leaves at the path `('v',)` are different instances of `Other`. `Other` does not define `__eq__`, so `==` compares them by identity.

The default fails for leaves that are arrays. A different `leaf_equal` can be given instead:

```python
import numpy as np

a = Box('a', values=np.zeros(2))
b = Box('a', values=np.zeros(2))
equal(a, b)                             # fails: == returns an array
equal(a, b, leaf_equal=np.array_equal)  # True
```
:::

## Building and replacing leaves

We now introduce two operations that build an object from a tuple of leaves. 
Throughout this section, let $x$ denote an object with $\mathsf{C} = \mathtt{node\_class}(x)$.

### Valid leaves

Both operations we consider here create a tree with a particular structure $\mathcal{T}$ by filling
the leaf positions. In this process, if a leaf were turned into an internal node then the structure
of the resulting tree would not be $\mathcal{T}$. To prevent this, the new leaves must be valid 
in the following sense.

:::{prf:definition} Valid leaves for a tree structure
:label: trees-valid-leaves

Let $\mathcal{T}$ be a tree structure with node class $\mathsf{D}$ and $m$ leaf paths. A tuple $u = (u_1, \dots, u_n)$ is a tuple of *valid leaves* for $\mathcal{T}$ if $n = m$ and:

1. if $\mathsf{D} \neq \mathtt{None}$, then $u_j \notin \mathsf{D}$ for each $j$, and
2. if $\mathsf{D} = \mathtt{None}$, then $\mathtt{node\_class}(u_1) = \mathtt{None}$.
:::

Recall $\mathsf{D} = \mathtt{None}$ implies that $\mathcal{T} = \star$ has a single leaf path $()$.
Thus, the second item above pertains to the setting in which $n=1$. 


### Building an object from a tree structure

A tree structure has the leaf marker $\star$ at each leaf path. The method `TreeStructure.unflatten`
builds an object by putting a leaf in place of each $\star$.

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

:::{prf:proposition} Unflattening preserves tree structure and leaves
:label: trees-unflatten-result

If $y = \mathcal{T}.\mathtt{unflatten}(u)$ succeeds, then $\mathtt{structure}(y) = \mathcal{T}$, and $y[q_j] \mathrel{\mathtt{is}} u_j$ for each $j$.
:::

The proposition follows by induction on $\mathcal{T}$.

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

For a tree structure `t`, `t.unflatten(u)` builds a tree with the structure `t`.
The operation `replace_leaves(x, u)` builds a tree with the structure `structure(x)`.
It could be implemented as `structure(x).unflatten(u)`. However, this would call 
`__tree_unflatten__` for every single internal node. Instead, we define `replace_leaves` 
so that only the internal nodes that have a changed leaf are built anew.

:::{prf:definition} The operation `replace_leaves`
:label: trees-replace-leaves

Let $(q_1, \dots, q_m) = \mathtt{leaf\_paths}(x)$, and let $u = (u_1, \dots, u_m)$ be valid leaves for $\mathtt{structure}(x)$. For each path $p$ of $x$, define $\operatorname{replace}(p)$ by recursion:

1. If $p = q_j$, then $\operatorname{replace}(p) := u_j$.
2. If $x[p]$ is an internal node with labels $\ell_1, \dots, \ell_k$, let $r_i := \operatorname{replace}(p + (\ell_i,))$ for each $i$. Then:
   - if $r_i \mathrel{\mathtt{is}} x[p + (\ell_i,)]$ for every $i$ (i.e., no child changes) then $\operatorname{replace}(p) := x[p]$;
   - otherwise, $\operatorname{replace}(p) := x[p]\langle r_1, \dots, r_k \rangle$ ($x[p]$ is rebuilt with the new children).

Then $\mathtt{replace\_leaves}(x, u) := \operatorname{replace}(())$. The operation fails if $u$ is not a tuple of valid leaves for $\mathtt{structure}(x)$, or if a call to `__tree_unflatten__` fails.
:::

:::{prf:proposition} `replace_leaves` keeps each node whose leaves are unchanged
:label: trees-replace-leaves-result

Suppose that $z = \mathtt{replace\_leaves}(x, u)$ succeeds. Say that the leaf of $x$ at $q_j$ is *unchanged* if $u_j \mathrel{\mathtt{is}} x[q_j]$. Then:

1. $\mathtt{structure}(z) = \mathtt{structure}(x)$, and $z[q_j] \mathrel{\mathtt{is}} u_j$ for each $j$.
2. If $p$ is an internal path of $x$ and every leaf of $x[p]$ is unchanged, then $z[p] \mathrel{\mathtt{is}} x[p]$.
3. If every leaf of $x$ is unchanged, then $z \mathrel{\mathtt{is}} x$.
:::

Part 1 follows analogously to {prf:ref}`trees-unflatten-result`. Parts 2 and 3 follow from item 2 of {prf:ref}`trees-replace-leaves`, by induction on the paths of $x$.

`z = replace_leaves(x, u)` is not a copy of `x`. The objects `x` and `z` share each internal 
node of `x` whose leaves are all unchanged. Sharing a node between two objects is safe as long as the node is never modified. 
By requirement 3 of {prf:ref}`trees-node-class-requirements`, the children and auxiliary data of a node can never change. A shared node and a rebuilt node therefore give the same result in every tree operation; their difference
is only visible when compared with `is`. However, a node can still be modified in other ways. Setting hidden state on a shared node would modify both `x` and `z`.
This is why hidden state should be determined by the children and auxiliary data, as stated after {prf:ref}`trees-node-class-requirements`.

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

## Mapping

The operation `map_leaves` applies a function to the leaves of one or more objects with the same tree structure, and builds an object with that structure from the results. The operation `map_leaves_with_paths` also passes the path of each leaf to the function. Throughout this section, let $x^{(1)}, \dots, x^{(n)}$ denote objects, for some $n \geq 1$, and let $(q_1, \dots, q_m) = \mathtt{leaf\_paths}(x^{(1)})$.

### Mapping a function over leaves

:::{prf:definition} The operations `map_leaves` and `map_leaves_with_paths`
:label: trees-map

Let $f$ be a function of $n$ arguments. If $x^{(1)}, \dots, x^{(n)}$ have the same tree structure, then

$$
\mathtt{map\_leaves}(f, x^{(1)}, \dots, x^{(n)}) := \mathtt{replace\_leaves}(x^{(1)}, (v_1, \dots, v_m)),
$$

where $v_j := f(x^{(1)}[q_j], \dots, x^{(n)}[q_j])$ for each $j$.

For a function $g$ of $n + 1$ arguments, $\mathtt{map\_leaves\_with\_paths}(g, x^{(1)}, \dots, x^{(n)})$ is defined in the same way, with $v_j := g(q_j, x^{(1)}[q_j], \dots, x^{(n)}[q_j])$.

Each operation fails if the tree structures differ, if a call to the function fails, or if `replace_leaves` fails.
:::

Each operation must compare the tree structures before it calls the function. It must then call the function once for each leaf path, in canonical order.

By {prf:ref}`trees-replace-leaves-result`, the result has the tree structure of $x^{(1)}$, and it shares with $x^{(1)}$ each internal node of $x^{(1)}$ for which the function returns every leaf as it is, compared with $\mathtt{is}$. In particular, 
`map_leaves(f, x) is x` when `f = lambda v: v`. The new leaves must be valid for $\mathtt{structure}(x^{(1)})$ ({prf:ref}`trees-valid-leaves`). If the function returns an instance of $\mathtt{node\_class}(x^{(1)})$, the operation therefore fails.

### When the tree structures differ

When the tree structures differ, the error must state where they first differ. Let $\mathcal{T} = \mathtt{structure}(x^{(1)})$, and let $i$ be the first position with $\mathtt{structure}(x^{(i)}) \neq \mathcal{T}$. Let $\mathcal{T}'$ denote $\mathtt{structure}(x^{(i)})$, $(p_1, \dots, p_N) = \mathcal{T}.\mathtt{paths}()$, and $p = p_k$ be the first path in this tuple at which $\mathcal{T}[p]$ and $\mathcal{T}'[p]$ differ in one of these ways:

1. one of them is $\star$, and the other is not;
2. their classes differ;
3. their auxiliary data differ; or
4. their labels differ, in number, in value, or in order.

Such a $p$ exists, because $\mathcal{T}' \neq \mathcal{T}$. The error must state the position $i$, the path $p$, and which of the four reasons applies. At each of $p_1, \dots, p_{k-1}$, the two structures agree in all four ways, so $\mathcal{T}'[p]$ is defined.

:::{prf:example} Mapping over `x`
:label: trees-example-map

For the object `x` of {prf:ref}`trees-example-box`:

```python
map_leaves(lambda v: v, x) is x     # True: every leaf is unchanged
y = map_leaves(lambda v: 0, x)
leaves(y)                           # (0, 0, 0, 0)
leaves(map_leaves(lambda a, b: (a, b), x, y))
# ((1.0, 0), (None, 0), (Other(3), 0), (2, 0))
leaves(map_leaves_with_paths(lambda path, v: path[-1], x))
# ('a', 'b', 'v', 'w')

map_leaves(lambda a, b: a, x, Box('outer', u=inner, v=Other(3)))
# fails: at the path (), the second object has other labels
map_leaves(lambda v: Box('b'), x)
# fails: Box('b') would be an internal node
```
:::

## ProbPipe and JAX pytrees

JAX has its own notion of a tree, referred to as a [*pytree*](https://docs.jax.dev/en/latest/101/pytrees.html). This section compares ProbPipe's trees with 
pytrees, and describes how a node class can be used with JAX. Throughout this section, let $x$ denote an 
object with $\mathsf{C} = \mathtt{node\_class}(x)$.

### Differences from JAX pytrees

| | JAX pytree | ProbPipe tree |
|---|---|---|
| Internal nodes | instances of the types in one registry, shared by the whole Python process | instances of the node class of the root |
| Subclasses | not covered by the registration of their parent type | inherit the node class |
| `dict`, `list`, `tuple` | internal nodes | leaves |
| `None` | an internal node with no children | a leaf |
| Order of children | set by each type: a `dict`'s children are sorted by key | set by the flattening of each node class |
| Labels | optional, from a separate flattening with keys; unflattening does not receive them | part of the children and of the tree structure; unflattening receives them |
| Rebuilding a node | calls the registered unflattening, sometimes with placeholder objects such as `None` in place of the leaves, so the constructor must not check them | calls `__tree_unflatten__` with the real children, so the constructor can refuse them |
| Mapping a function | builds every internal node anew | keeps each internal node whose leaves are unchanged |
| Mapping over several objects | the other objects may have a subtree where the first has a leaf | the tree structures must be equal |

ProbPipe cannot use JAX pytrees for its tree abstraction for three reasons.

1. JAX treats every `tuple`, `list`, `dict`, and `None` as an internal node. In ProbPipe, we view these as values, not containers.
2. The registry of pytree node types is shared by the whole Python process. A library that registers a type changes the leaves of every object that holds an instance of that type. The leaves of a ProbPipe object depend only on the object, because the node class of its root determines its internal nodes.
3. JAX's transformations call the unflattening with placeholder objects in place of the children, so the constructor of a pytree node type must not check them (see [Initialization with unexpected values](https://docs.jax.dev/en/latest/101/pytrees.html#initialization-with-unexpected-values) in JAX's documentation). A ProbPipe class can check its children when it is built. If ProbPipe used JAX's tree functions, `map_leaves` would return an object that breaks the invariants of its class instead of failing.

The operations of `probpipe.tree` must not be implemented with JAX's tree functions. The rest of this section shows that JAX's functions give different results in some cases, even with the arguments that make them agree on the leaves.

### Registering a node class with JAX

A node class must be registered with JAX for its instances to be pytree nodes. This is required, for example,
in order for an instance to be an argument of a function compiled with `jax.jit`. JAX's transformations sometimes call 
the unflattening of a pytree node with placeholder objects in place of its children, so JAX requires the 
unflattening to accept any children. ProbPipe's unflattening can validate the passed children, so registering as a 
pytree node requires a separate unflattening operation. 

:::{prf:definition} Unchecked unflattening
:label: trees-unchecked-unflattening

Let $\mathsf{T}$ be a node class or a subclass of one. Given auxiliary data $a$ and labelled children $\mathcal{C}$, the class method `T.__tree_unflatten_unchecked__(auxiliary_data, children)` returns an object, written $\mathsf{T}\langle\!\langle a; \mathcal{C} \rangle\!\rangle$. Let $a = \operatorname{aux}(y)$ and let $\mathcal{C}$ have the labels of $y$, for some instance $y$ of $\mathsf{T}$, with any objects as children. Then the method must not fail, and it must satisfy the three equations of requirement 4 of {prf:ref}`trees-node-class-requirements`:

$$
\mathtt{type}(\mathsf{T}\langle\!\langle a; \mathcal{C} \rangle\!\rangle) \mathrel{\mathtt{is}} \mathsf{T}, \qquad \operatorname{children}(\mathsf{T}\langle\!\langle a; \mathcal{C} \rangle\!\rangle) = \mathcal{C}, \qquad \operatorname{aux}(\mathsf{T}\langle\!\langle a; \mathcal{C} \rangle\!\rangle) = a.
$$
:::

An object returned by the unchecked unflattening can break the invariants of its class; for example, when its children are placeholder objects. JAX builds each pytree node that it returns with the registered unflattening. Each instance of a node class in the output of a JAX function, such as `jax.jit`, `jax.vmap`, or `jax.tree.map`, therefore comes from the unchecked unflattening. Such an instance has the children it was built with, but the checks of its constructor have not run on them. `structure(y).unflatten(leaves(y))` rebuilds each internal node of an output $y$ with `__tree_unflatten__`, so the checks run, and the call fails if a leaf breaks an invariant of its class. `replace_leaves(y, leaves(y))` does not run them, because it returns $y$ itself. The operations of `probpipe.tree` must not use the unchecked unflattening. Even so, the object must have the children it was built with, $\operatorname{children}(\mathsf{T}\langle\!\langle a; \mathcal{C} \rangle\!\rangle) = \mathcal{C}$. JAX can flatten an object that it has just unflattened, and it must then get back the children it passed in.

:::{prf:definition} The function `register_as_pytree`
:label: trees-register-as-pytree

The function `register_as_pytree(C)` of `probpipe.tree` adds three methods to a node class $\mathsf{C}$. It then registers $\mathsf{C}$, and each subclass $\mathsf{T}$ of $\mathsf{C}$, as a pytree node type with `jax.tree_util.register_pytree_with_keys_class`, which calls these methods. A subclass created after the call is registered as well. The call fails if $\mathsf{C}$ already has an attribute with the name of one of the methods. It also fails if $\mathsf{C}$ does not define the class method `__tree_unflatten_unchecked__` of {prf:ref}`trees-unchecked-unflattening`, or if $\mathsf{C}$ is not a node class. For an instance $y$ with $\operatorname{children}(y) = ((\ell_1, c_1), \dots, (\ell_k, c_k))$, the methods are:

1. `y.tree_flatten()`, which returns $((c_1, \dots, c_k), (\operatorname{aux}(y), (\ell_1, \dots, \ell_k)))$;
2. `y.tree_flatten_with_keys()`, which returns $(((\mathtt{DictKey}(\ell_1), c_1), \dots, (\mathtt{DictKey}(\ell_k), c_k)), (\operatorname{aux}(y), (\ell_1, \dots, \ell_k)))$, where $\mathtt{DictKey}$ is `jax.tree_util.DictKey`, which accepts any hashable label. JAX calls this method to give the path of each leaf, for example in `jax.tree_util.tree_flatten_with_path`; and
3. the class method `T.tree_unflatten(aux_data, children)`, which, given `aux_data` $= (a, (\ell_1, \dots, \ell_k))$ and `children` $= (c'_1, \dots, c'_k)$, returns $\mathsf{T}\langle\!\langle a; ((\ell_1, c'_1), \dots, (\ell_k, c'_k)) \rangle\!\rangle$.
:::

ProbPipe's node labels become part of the pytree's auxiliary data. JAX requires the auxiliary data of a pytree node to be hashable and comparable with `==`. The pair $(\operatorname{aux}(y), (\ell_1, \dots, \ell_k))$ meets both requirements, because ProbPipe's auxiliary data and labels are hashable, and `==` on auxiliary data returns a `bool` by requirement 2 of {prf:ref}`trees-node-class-requirements`.

### When JAX and ProbPipe agree

JAX's tree functions take an argument `is_leaf`, a function that returns `True` for an object that JAX must treat as a leaf. We can thus ask how a JAX call with 
`is_leaf` set to $v \mapsto (v \notin \mathsf{C})$ would differ from the analogous 
call to a `probpipe.tree` function.

:::{prf:proposition} JAX's leaves agree with `leaves`
:label: trees-jax-leaves

Suppose that $\mathsf{C} = \mathtt{None}$ or that $\mathsf{C}$ is registered with `register_as_pytree`, and let `is_leaf` be $v \mapsto (v \notin \mathsf{C})$.

1. `jax.tree.leaves(x, is_leaf=is_leaf)` returns the objects of $\mathtt{leaves}(x)$, in the same order.
2. `jax.tree.leaves(x)`, without `is_leaf`, returns the objects of $\mathtt{leaves}(x)$ exactly when no leaf of $x$ has a type equal to a pytree node type.
:::

:::{prf:proposition} `jax.tree.map` agrees with `map_leaves` on leaves and structure
:label: trees-jax-map

Suppose that $\mathsf{C}$ is registered with `register_as_pytree`. Let `is_leaf` be $v \mapsto (v \notin \mathsf{C})$ and suppose that $y = \mathtt{map\_leaves}(f, x)$ succeeds. Let $y'$ be `jax.tree.map(f, x, is_leaf=is_leaf)`. Then:

1. the two operations call $f$ on the same leaves, in the same order;
2. $\mathtt{structure}(y') = \mathtt{structure}(y)$; and
3. `jax.tree.map` calls the `tree_unflatten` of $\mathtt{type}(x[p])$ once for each internal path $p$ of $x$, even when $f$ returns each leaf of $x$ as it is. When each of these calls returns a new object, as the unchecked unflattening of {prf:ref}`trees-example-jax` does, $y'[p] \mathrel{\mathtt{is}} x[p]$ does not hold for any internal path $p$. In particular, $y' \mathrel{\mathtt{is}} x$ does not hold.
:::

`jax.tree.map` can also succeed where `map_leaves` fails. It builds each node with the unchecked unflattening, so when a constructor would refuse a new leaf, `jax.tree.map` returns an object that breaks the invariants of its class. When $f$ returns an instance of $\mathsf{C}$, `jax.tree.map` returns an object with a different tree structure, while $\mathtt{map\_leaves}$ fails because the new leaves are not valid.

:::{prf:example} JAX's tree functions on `x`
:label: trees-example-jax

`Box` and `Other` must define the unchecked unflattening before they can be registered. Each builds its instance with `object.__new__`, so that the constructor does not run:

```python
@tree_node
class Box:
    ...  # as in the running example

    @classmethod
    def __tree_unflatten_unchecked__(cls, auxiliary_data, children):
        box = object.__new__(cls)
        box.tag = auxiliary_data
        box.children = dict(children)
        return box


@tree_node
class Other:
    ...  # as in the running example

    @classmethod
    def __tree_unflatten_unchecked__(cls, auxiliary_data, children):
        other = object.__new__(cls)
        ((_, other.value),) = children
        return other
```

For the object `x` of {prf:ref}`trees-example-box`, after `register_as_pytree(Box)`:

```python
import jax

is_leaf = lambda y: not isinstance(y, Box)
jax.tree.leaves(x, is_leaf=is_leaf)   # [1.0, None, Other(3), 2], the leaves of x
jax.tree.leaves(x)                    # [1.0, Other(3), 2]: JAX treats None as a node

jax.tree.map(lambda v: v, x, is_leaf=is_leaf) is x  # False: every internal node is new
map_leaves(lambda v: v, x) is x                     # True
```

`Other` is not registered, so JAX treats `Other(3)` as a leaf. After `register_as_pytree(Other)`, `jax.tree.leaves(x)` would be `[1.0, 3, 2]`.
:::
