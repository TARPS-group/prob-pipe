# Code rules

These rules cover naming, helpers, imports, the order of the code in a module, type annotations, and string quotes. All code must follow them, private code included. Names must also follow `contributing/rules/prose.md` § Use the project's existing terms.

Each rule states the requirement and its justification, gives an example, and describes how it is checked.

## Name a function by what it does

A function's name must say what it does or what it returns. Generic names such as `next`, `_merge`, `_is`, and `_root` are not allowed, nor are names that shadow a builtin. A reader should be able to understand a call without opening the function.

Before:

```python
class _ProcessKeys:
    def next(self) -> PRNGKey: ...

def _root(value): ...          # the square root of each coordinate
def _present(self, key, leaf): ...
```

After:

```python
class _ForkSafeKeyStream:
    def split_key(self) -> PRNGKey: ...

def _elementwise_sqrt(value): ...
def _field_view(self, key, leaf): ...
```

`next` suggests Python's iterator protocol, which the class does not implement. `_root` reads as the root of a tree. `_present` can be read as a verb or as an adjective.

Checked by: ruff's `A` rules for names that shadow a builtin, and the prose reviewer.

## Name a variable by its role

A variable's name must say what the value is. A reader can then follow the code without tracing where each value came from. Short mathematical names such as `x`, `mu`, and `n` are allowed where they match the mathematics the code implements.

Before:

```python
head, sep, rest = key.partition('/')
```

After:

```python
child_name, sep, descendant_key = key.partition('/')
```

Checked by: the prose reviewer.

## Give one name one meaning

Within the package, a name must have one meaning, and two names must not differ only in word order. A reader, or a search, must be able to tell which meaning a call uses.

Before:

```python
# Module A: how many axes each level of atoms holds
def _ranks(atoms): ...

# Module B: the rank of each entry of a point among draws
def _ranks(point, draws): ...
```

```text
_distribution_array.py
_array_distributions.py
```

After:

```python
def _axes_per_level(atoms): ...
def _rank_statistics(point, draws): ...
```

```text
_distribution_array.py
_numeric_record_distribution.py
```

Checked by: the design reviewer.

## Use existing operations

Before writing a helper, search for an operation that already does the job. If it lacks something a caller needs, extend it instead of writing a second version. Each extra version is code to maintain, and the versions can disagree.

Before, in three modules:

```python
def _flat(value, spec):
    return jnp.concatenate([jnp.ravel(leaf) for leaf in _raw_leaves(value, spec)])
```

After:

```python
to_vector(value)
```

Checked by: the design reviewer.

## Define each computation once

A helper must be defined in one module, which every caller imports. When two modules define functions that answer the same question, decide which definition is right before changing either:

1. If one definition is right everywhere, keep it in a module that both callers import, and delete the other.
2. If both are needed, define them side by side in one module, with names that state the difference.

Renaming one copy does not settle which definition is right, so it does not satisfy this rule. Copies of a helper can come to give different results, as in the first example below, and two definitions with one name give no sign that they differ.

Before, two copies of one helper, where the second lost an argument:

```python
def _canonical_json(value) -> bytes:  # module A
    return json.dumps(value, sort_keys=True, allow_nan=False).encode()

def _canonical_json(value) -> bytes:  # module B
    return json.dumps(value, sort_keys=True).encode()
```

After, one definition in a shared module:

```python
def _canonical_json(value) -> bytes:
    return json.dumps(value, sort_keys=True, allow_nan=False).encode()
```

Before, two predicates for "is this dtype numeric?" that give different answers:

```python
def _is_numeric_dtype(dtype): ...  # module A: NumPy kinds only
def _is_numeric_dtype(dtype): ...  # module B: also accepts random-key dtypes
```

After, if both are needed:

```python
def _is_numeric_dtype(dtype): ...
def _is_numeric_or_key_dtype(dtype): ...
```

Checked by: the design reviewer, which asks which definition is right when it finds a duplicate.

## Replace near-identical functions with one

When several functions differ only in a value, write one function that takes the value as a parameter. A new case then needs no new function.

Before:

```python
def _log_prob_result(d, value):
    return _score_declaration(d, value, 'log_prob', NumericArraySpec(()))

def _prob_result(d, value):
    return _score_declaration(d, value, 'prob', NumericArraySpec((), support=non_negative))
```

After:

```python
def _scalar_score_result(output_name, support=None):
    """Return the result function of a score operation named *output_name*."""
    spec = NumericArraySpec((), support=support)
    return lambda d, value: _score_declaration(d, value, output_name, spec)
```

Checked by: the design reviewer.

## Import only from lower layers

The packages form layers, from basic mathematical objects up (`docs/design/principles.md` § Carefully designed layers of abstraction), and `docs/design/layers.md` lists them in order. A module must import only from its own layer or the layers below it. A circular import must be fixed by moving code to the right layer, not by an import inside a function. An import inside a function hides a dependency: the imports at the top of the module do not show it.

Before:

```python
def _is_empirical(obj):
    try:
        from ..distributions._empirical import EmpiricalDistribution
        return isinstance(obj, EmpiricalDistribution)
    except ImportError:
        return False
```

After: move the check into a module in the lowest layer that may import both types, and import them at the top of that module.

Checked by: the design reviewer.

## Put the public interface of a module before its helpers

In a module of the package, the imports and the module-level values must come first, then the public functions and classes, and then the private functions and classes. A reader opens a module to learn what it offers, and this order shows that first.

Python allows this order for most code. The body of a function looks up each name when the function is called, which for most functions is after the module is imported, so a public function may call a private function defined below it. Code that runs while the module is imported must instead come after each name that it uses. Examples of such code are a decorator and the functions it calls, a base class, a parameter's default value, an annotation, the body of a class, and a module-level value or statement. A definition may leave the order above only as far as such code requires: a module-level value that uses a class of the module, for example, must come after that class.

Before:

```python
def _node_classes_in(cls: type) -> tuple[type, ...]: ...


def _refuse_node_class_in_mro(cls: type) -> None: ...


def tree_node[C: type](cls: C) -> C: ...


def node_class(x: object) -> type | None: ...
```

After:

```python
def tree_node[C: type](cls: C) -> C: ...


def node_class(x: object) -> type | None: ...


def _node_classes_in(cls: type) -> tuple[type, ...]: ...


def _refuse_node_class_in_mro(cls: type) -> None: ...
```

Checked by: the design reviewer.

## Annotate every function

Every function and method, private ones included, must annotate each parameter and its return type. Every public attribute must have a type annotation. A type must be written only in the annotations, and a docstring must not repeat it (`contributing/rules/docstrings.md` § Fill in the docstring template). A type checker can then verify every type, and the documentation shows each type with its signature.

Before:

```python
def quantile(d, q):
```

After:

```python
def quantile(d: Distribution, q: float | Sequence[float]) -> Array:
```

Checked by: ruff's `ANN` rules for missing annotations of parameters and return types, pyright for whether the annotations are correct, and the prose reviewer for attribute annotations and for types repeated in a docstring.

## Annotate with `Any` only when no other type can express the value

An annotation must not use `Any` when another type can express the value. A value that can be any Python object must be annotated with `object`. When one type depends on another, the dependence must be written with a type parameter. Where only `Any` can express a value, the line that holds it must end with `# noqa: ANN401` and a comment that gives the reason.

Before:

```python
def node_at_path(x: Any, path: tuple[Any, ...]) -> Any: ...
def first(values: Sequence[Any]) -> Any: ...
```

After:

```python
def node_at_path(x: object, path: tuple[Hashable, ...]) -> object: ...
def first[T](values: Sequence[T]) -> T: ...
```

Checked by: ruff's `ANN401` rule, which reports each `Any` in an annotation, and the design reviewer for whether `object` or a type parameter could replace an `Any` that a `noqa` comment allows.

## Quote strings with single quotes

A Python string must be written in single quotes, or in double quotes when that needs fewer backslashes than single quotes would. A docstring, and any other triple-quoted string outside a docstring, must be written in triple double quotes. A triple-quoted string in a docstring's code example must be written in triple single quotes, because triple double quotes would end the docstring. Python code examples in docstrings and in Markdown files must follow the same rule. Python writes the repr of a string, which a doctest shows as its output, in single quotes when the string contains none, so a doctest's input then matches its output.

Before:

```python
>>> split_first("model/theta/loc")
('model', 'theta/loc')
```

After:

```python
>>> split_first('model/theta/loc')
('model', 'theta/loc')
```

Checked by: ruff format in `.py` files and in the code examples of their docstrings, and the prose reviewer in Markdown files.
