# Package Layers

ProbPipe is designed carefully in terms of layers of abstraction, as described in [`principles.md`](principles.md). This document describes how 
these layers are translated into layers of the Python package.

## Layers and subpackages

We use the term *layer* to mean a subpackage of `probpipe` that implements one abstraction of the design, along with its associated functionality
(e.g., operations on the abstraction). The layers are placed in a fixed order, and the code of a layer may import only from its own layer and 
from the layers before it. A layer must be clearly named for the abstraction it implements. Generic names such as `core`, `utils`, `common`, or 
`base` should not be used.

A layer must be a package, with `__init__.py` giving its public interface. The `__init__.py` must list the layer's public names in `__all__`, and import 
them from the layer's private submodules. The private submodule names should start with an underscore. A layer that grows large can be split into 
subpackages in the same way.

## Layer order

The following table is ordered starting from the lowest layer.

| Layer | Contains | Design |
|---|---|---|
| `probpipe.tree` | Trees | [`trees.md`](trees.md) |

A new layer must be added to this table at the proper level before the first code implementating that layer is merged.

## Code outside the layers

The following parts of the package do not belong to any layer:

- The package `probpipe` itself holds the high-level interface. It may import from every layer, and no layer may import from it.
- The private package `probpipe._testing` holds shared test code. It may import from every layer, and no layer may import from it.

## Checking the order

The order can be checked from the import statements alone. A module of a layer breaks the ordering when it imports a later layer, `probpipe`, or `probpipe._testing`.
