"""Trees: objects viewed as nested structures of nodes.

An object can be viewed as a tree whose root is the object itself. Whether a
node of the tree is an internal node or a leaf depends on its class. A class
decorated with ``tree_node`` is a *node class*. The internal nodes of a tree
are its nodes that are instances of the node class of its root, and every other
node is a leaf. An object that is an instance of no node class is a tree with
one node, a leaf.

Decorate a class with ``tree_node`` to make it a node class, and call
``node_class`` to find the node class that an object is an instance of.

Examples
--------
>>> from probpipe.tree import node_class, tree_node
>>> @tree_node
... class Box:
...     pass
>>> node_class(Box()) is Box
True
>>> node_class([1, 2]) is None
True
"""

from probpipe.tree._node_class import node_class, tree_node

__all__ = ['node_class', 'tree_node']
