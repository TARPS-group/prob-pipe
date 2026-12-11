# Layers

ProbPipe is built in layers of abstraction, as [`principles.md`](principles.md) describes. The lowest layers define basic mathematical objects, and each higher layer is built from the layers below it. This section says how the layers are laid out in the package, and lists them in order.

## Layers and subpackages

:::{prf:definition} Layer
:label: layers-layer

A *layer* is a subpackage of `probpipe` that implements one abstraction of the design, together with the operations on it. The layers are in a fixed order, and the code of a layer may import only from its own layer and from the layers before it in that order.
:::

A layer must be named for the abstraction it implements, as `probpipe.tree` is named for trees. A generic name such as `core`, `utils`, `common`, or `base` must not be used. Such a name does not say which abstraction the code implements, and code that belongs to no particular layer can collect under it.

A layer must be a package whose `__init__.py` is its public interface. The `__init__.py` must list the layer's public names in `__all__`, and import them from the layer's private submodules, whose names start with an underscore, such as `probpipe.tree._walks`. A user of the layer then imports each name from one place, and code can move between the private submodules without changing that place. A layer that grows large can be split into subpackages in the same way.

## The order of the layers

The layers, from the lowest up:

| Layer | What it implements | Design |
|---|---|---|
| `probpipe.tree` | Trees: node classes, tree structures, and the operations that walk, compare, rebuild, and map over a tree. | [`trees.md`](trees.md) |

A new layer must be added to this table, at its place in the order, before the first code of the layer is merged.

## Code outside the layers

Two parts of the package belong to no layer:

- The package `probpipe` itself holds the high-level interface. It may import from every layer, and no layer may import from it.
- The private package `probpipe._testing` holds the code that the tests share. It may import from every layer, and no layer may import from it.

## Checking the order

The order can be checked from the import statements alone: a module of a layer breaks it when it imports a later layer, `probpipe`, or `probpipe._testing`.
