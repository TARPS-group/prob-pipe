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

ProbPipe's notion of a tree is thus a functional one. When we ask about the tree of $x$, we are treating
$x$ as the root node of the tree. The same object $x$ might be a leaf of $y$'s tree.

### Declaring a node class

:::{prf:definition} Node class
:label: trees-node-class

A *node class* is a class declared with the decorator `@declare_node_class` of `probpipe.tree`. A subclass of a node class inherits the declaration. A class must not be a subclass of two different node classes.
:::

`@declare_node_class` fails when the class it decorates is already a subclass of a node class, and creating a class fails when the class would be a subclass of two different node classes. A subclass of a node class therefore cannot declare itself a node class.

:::{prf:definition} The node class of an object
:label: trees-node-class-of-object

For an object $y$, $\mathtt{node\_class}(y)$ is the node class $\mathsf{C}$ with $y \in \mathsf{C}$, if one exists, and $\mathtt{None}$ otherwise.
:::

At most one node class $\mathsf{C}$ has $y \in \mathsf{C}$. If $y \in \mathsf{C}_1$ and $y \in \mathsf{C}_2$, then $\mathtt{type}(y)$ is a subclass of both, so $\mathsf{C}_1 = \mathsf{C}_2$ by {prf:ref}`trees-node-class`.

`node_class(y)` looks up the declaration on $\mathtt{type}(y)$, as Python looks up a special method, so an attribute set on the instance $y$ cannot change it.

### Flattening

:::{prf:definition} Flattening
:label: trees-flattening

Each instance $y$ of a node class has a *flattening*: the pair $(\operatorname{children}(y), \operatorname{aux}(y))$ that the method `y.__tree_flatten__()` returns.

- $\operatorname{children}(y) = ((\ell_1, c_1), \dots, (\ell_k, c_k))$, for some $k \geq 0$, is a tuple of labelled children. Each *label* $\ell_i$ is in $\mathsf{Hashable}$, and each *child* $c_i$ is any object.
- $\operatorname{aux}(y) \in \mathsf{Hashable}$ is the *auxiliary data* of $y$: the data needed to rebuild $y$ that is not in its children.
:::

A child may be an instance of any class, including a node class. Whether a child is an internal node or a leaf depends on the tree it is in, which § The tree of an object describes.

### Rebuilding

:::{prf:definition} Rebuilding
:label: trees-rebuilding

Let $\mathsf{T}$ be a node class or a subclass of one. Given auxiliary data $a$ and labelled children $\mathcal{C} = ((\ell_1, c_1), \dots, (\ell_k, c_k))$, the class method `T.__tree_unflatten__(a, C)` *rebuilds* an instance of $\mathsf{T}$. It returns an object, written $\mathsf{T}\langle a; \mathcal{C} \rangle$, or it fails.

For an instance $y$ of a node class, with labels $\ell_1, \dots, \ell_k$, and objects $c'_1, \dots, c'_k$,

$$
y\langle c'_1, \dots, c'_k \rangle := \mathtt{type}(y)\langle \operatorname{aux}(y); ((\ell_1, c'_1), \dots, (\ell_k, c'_k)) \rangle
$$

is $y$ rebuilt with new children.
:::

`__tree_unflatten__` must build the object through the class's constructor, so that the constructor's checks run on the new children. A rebuild fails when the constructor refuses the children.

### Requirements on a node class

Every node class, and each of its subclasses, must meet these requirements, for every instance $y$:

1. The labels of $\operatorname{children}(y)$ must be distinct.
2. `==` on auxiliary data must return a `bool`, and it must be an equivalence relation.
3. The flattening of $y$ must not change: every call to `y.__tree_flatten__()` must return the same labels in the same order, the same children (compared with $\mathtt{is}$), and equal auxiliary data.
4. A rebuild that succeeds must return an object with the given class, children, and auxiliary data:

   $$
   \mathtt{type}(\mathsf{T}\langle a; \mathcal{C} \rangle) \mathrel{\mathtt{is}} \mathsf{T}, \qquad \operatorname{children}(\mathsf{T}\langle a; \mathcal{C} \rangle) = \mathcal{C}, \qquad \operatorname{aux}(\mathsf{T}\langle a; \mathcal{C} \rangle) = a,
   $$

   where the children are compared with $\mathtt{is}$ and the labels with $=$.
5. Rebuilding $y$ from its own flattening must succeed: $\mathtt{type}(y)\langle \operatorname{aux}(y); \operatorname{children}(y) \rangle$ must not fail.

Requirement 4 makes the auxiliary data independent of the children: a rebuild with any children returns the auxiliary data it was given. So the auxiliary data cannot hold a quantity computed from the children, such as their number.

:::{prf:example} The node classes `Box` and `Other`
:label: trees-example-box

`Box` holds a tag and any number of children, labelled by keyword. Its tag is its auxiliary data. `Other` holds one child, labelled `"value"`, and has no auxiliary data.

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
        return (("value", self.value),), None

    @classmethod
    def __tree_unflatten__(cls, auxiliary_data, children):
        ((_, value),) = children
        return cls(value)
```

The rest of this section uses this object:

```python
inner = Box("inner", a=1.0, b=None)
x = Box("outer", u=inner, v=Other(3), w=2)

x.__tree_flatten__()
# ((("u", inner), ("v", Other(3)), ("w", 2)), "outer")
```
:::

`Box` meets the requirements when its tag is hashable. Its labels are keyword names, which are distinct, and its flattening returns the objects it holds, in the order they were given.
