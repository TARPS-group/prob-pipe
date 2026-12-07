# Checks

This document lists the automatic checks: the rules each one enforces, where it runs, and its configuration. A check runs in the pre-commit hooks, in continuous integration (CI), or in both. A failing check blocks the commit or the merge. Each rule's "Checked by" line names what enforces it: one of these checks, a reviewer, or the maintainer.

## Summary

The rule files named below are in `contributing/rules/`.

| Check | What it enforces | Rule | Runs in |
|---|---|---|---|
| ruff format | the code format | | pre-commit, CI |
| ruff lint, default rules | common errors | | pre-commit, CI |
| ruff lint, `ANN` rules | every parameter and return type is annotated | `code.md` § Annotate every function | pre-commit, CI |
| ruff lint, `A` rules | no name shadows a builtin | `code.md` § Name a function by what it does | pre-commit, CI |
| ruff lint, `D301` rule | a docstring that contains a backslash is a raw string | `docstrings.md` § Define the mathematics an object implements | pre-commit, CI |
| `numpydoc lint` | the sections, their order, the form of the summary, and an `Examples` section in each public function and class | `docstrings.md` § Fill in the docstring template | pre-commit, CI |
| `pydoclint` | the parameters, the return value, and the errors, against the code | `docstrings.md` § Fill in the docstring template | pre-commit, CI |
| pyright | the annotations are correct | `code.md` § Annotate every function | CI |
| pytest, with doctests | the tests pass, and every example runs | `docstrings.md` § Give each public function, class, and module a runnable example | CI |
| `conventional-pre-commit` | the form of each commit subject | `issues-and-pull-requests.md` § Make one change per commit | pre-commit, as a `commit-msg` hook |

CI runs pyright and the tests on Python 3.13 and on the newest Python release that JAX supports.

## ruff

ruff formats and lints the code. Besides its default rules, it selects these:

```toml
[tool.ruff.lint]
extend-select = [
    "ANN",  # every parameter and return type is annotated
    "A",    # no name shadows a builtin
    "D301", # a docstring that contains a backslash is a raw string
]
```

The `ANN` rules include `ANN401`, which forbids `Any` as an annotation.

## numpydoc lint

`numpydoc lint` checks each docstring against the NumPy format. Its settings are in `pyproject.toml`:

```toml
[tool.numpydoc_validation]
checks = [
    "all",   # run every check, except the ones listed below
    "ES01",  # no extended summary: the description is optional for a function
    "SA01",  # no See Also section: the section is optional
    "PR04",  # parameter has no type: types come from the type hints
]
exclude = [
    '\._[^_]\w*$',   # private functions, classes, and methods
    '\.__init__$',   # constructors, documented in the class docstring
]
```

These are the checks that matter most for the docstring templates:

| Code | Fails when |
|---|---|
| `SS05` | the summary does not start with an imperative verb ("Returns" instead of "Return") |
| `GL07` | the sections are in the wrong order |
| `GL08` | a public object has no docstring |
| `PR01` | a parameter is not documented |
| `RT01` | a function that returns a value has no `Returns` section |
| `EX01` | a public function or class has no `Examples` section |

A property needs no `Returns` or `Examples` section, but `numpydoc lint` checks it as a function. The `def` line of each property must therefore end with `# numpydoc ignore=RT01,EX01` (`docstrings.md` § Fill in the docstring template).

Each `exclude` pattern ends with `$`, so it matches only the last part of an object's name. A public class defined in a private module, such as `probpipe._tree.Tree`, is therefore still checked.

## pydoclint

`pydoclint` compares each docstring with the function's signature and body: every parameter must be documented, in order, and every exception that the body raises must be listed under `Raises`. Its settings are in `pyproject.toml`:

```toml
[tool.pydoclint]
style = "numpy"
arg-type-hints-in-signature = true     # the signature has the types
arg-type-hints-in-docstring = false    # the docstring does not repeat them
check-return-types = false             # Returns names the result, not its type
check-yield-types = false
skip-checking-raises = false           # each error raised on purpose is listed
allow-init-docstring = false           # constructor arguments go in the class docstring
check-class-attributes = false         # Attributes lists only what the constructor does not set
```

`pydoclint` skips a docstring that has only a summary, so a private function whose docstring has only a summary passes.

## pyright

pyright checks that the annotations are correct. It runs in CI in `standard` mode, and a failure blocks the merge. CI pins its version.

## Doctests

pytest runs every `>>>` example in the package:

```toml
[tool.pytest.ini_options]
addopts = "--doctest-modules"
doctest_optionflags = "NORMALIZE_WHITESPACE ELLIPSIS"
```

An example must import each name it uses, as a user would.

## Commit messages

The `conventional-pre-commit` hook runs on each commit message, and it rejects a subject that does not have the form `type(scope): description`.
