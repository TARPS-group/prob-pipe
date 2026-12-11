# Checks

This document lists the automatic checks: the rules each one enforces, where it runs, and how it is configured. The configuration itself is in `pyproject.toml`, `.pre-commit-config.yaml`, and `.github/workflows/ci.yml`. The configuration of the documentation build is in `docs/conf.py` and `.readthedocs.yaml`. A check runs in the pre-commit hooks, in continuous integration (CI), or in both. The documentation build also runs on Read the Docs. A failing check blocks the commit or the merge. Each rule's "Checked by" line names what enforces it: one of these checks, a reviewer, or the maintainer.

## Summary

The rule files named below are in `contributing/rules/`.

| Check | What it enforces | Rule | Runs in |
|---|---|---|---|
| ruff format | the code format, in the code and in the examples of docstrings, with strings in single quotes | `code.md` § Quote strings with single quotes | pre-commit, CI |
| ruff lint, default rules | common errors | | pre-commit, CI |
| ruff lint, `ANN` rules | every parameter and return type is annotated, and no annotation uses `Any` without a `noqa` comment | `code.md` § Annotate every function, and § Annotate with `Any` only when no other type can express the value | pre-commit, CI |
| ruff lint, `A` rules | no name shadows a builtin | `code.md` § Name a function by what it does | pre-commit, CI |
| ruff lint, `D301` rule | a docstring that contains a backslash is a raw string | `docstrings.md` § Define the mathematics an object implements | pre-commit, CI |
| `numpydoc lint` | the sections, their order, the form of the summary, and an `Examples` section in each public function and class | `docstrings.md` § Fill in the docstring template | pre-commit, CI |
| `pydoclint` | the parameters, the return value, and the errors, against the code | `docstrings.md` § Fill in the docstring template | pre-commit, CI |
| pyright | the annotations are correct | `code.md` § Annotate every function | CI |
| pytest, with doctests | the tests pass, and every example runs | `docstrings.md` § Give each public function, class, and module a runnable example | CI |
| `conventional-pre-commit` | the form of each commit subject | `issues-and-pull-requests.md` § Make one change per commit | pre-commit, as a `commit-msg` hook |
| `sphinx-build -W` | the documentation site builds without a warning | | CI, Read the Docs |

CI runs pyright and the tests on Python 3.13 and on the newest Python release that JAX supports.

## ruff

ruff formats and lints the code. Its formatter writes a string in single quotes, or in double quotes when that needs fewer backslashes, as set by `quote-style` in the `[tool.ruff.format]` table of `pyproject.toml`. It writes docstrings, and other triple-quoted strings outside a docstring, in triple double quotes. `docstring-code-format`, in the same table, makes it format the code examples in docstrings too. Besides its default rules, it selects the `ANN`, `A`, and `D301` rules, in the `[tool.ruff.lint]` table of `pyproject.toml`. The `ANN` rules include `ANN401`, which reports each `Any` in an annotation. A line that must use `Any` ends with `# noqa: ANN401` and a comment that gives the reason.

## numpydoc lint

`numpydoc lint` checks each docstring against the NumPy format. Its settings are in the `[tool.numpydoc_validation]` table of `pyproject.toml`. It runs every check except three: `ES01` for a missing description, `SA01` for a missing `See Also` section, and `PR04` for a parameter without a type. The comment beside each code in `pyproject.toml` gives the reason it is turned off.

Its `exclude` patterns skip private functions, classes, and methods, and constructors, which are documented in the class docstring. Each pattern ends with `$`, so it matches only the last part of an object's name. A public class defined in a private module, such as `probpipe._tree.Tree`, is therefore still checked.

These are the checks that matter most for the docstring templates:

| Code | Fails when |
|---|---|
| `SS05` | the summary does not start with an imperative verb ("Returns" instead of "Return") |
| `GL07` | the sections are in the wrong order |
| `GL08` | a public object has no docstring |
| `PR01` | a parameter is not documented |
| `RT01` | a function that returns a value has no `Returns` section |
| `EX01` | a public function or class has no `Examples` section |

`numpydoc lint` checks a property as a function, so it reports a property without a `Returns` or an `Examples` section. `docstrings.md` § Fill in the docstring template therefore has the `def` line of each property end with `# numpydoc ignore=RT01,EX01`, and the `def` line of its setter, which has no docstring, end with `# numpydoc ignore=GL08`.

## pydoclint

`pydoclint` compares each docstring with the function's signature and body: every parameter must be documented, in order, and every exception that the body raises must be listed under `Raises`. Its settings are in the `[tool.pydoclint]` table of `pyproject.toml`. They make it expect the types in the signature and not in the docstring's parameter list, and the constructor's arguments in the class docstring. It does not compare a `Returns` section with the return annotation, so the prose reviewer checks that the section gives no type (`code.md` § Annotate every function).

`pydoclint` skips a docstring that has only a summary, so a private function whose docstring has only a summary passes.

## pyright

pyright checks that the annotations are correct. It runs in CI in `standard` mode, and a failure blocks the merge. CI pins its version.

## Doctests

pytest runs every `>>>` example in the package. The `[tool.pytest.ini_options]` table of `pyproject.toml` turns on `--doctest-modules` and the doctest flags `NORMALIZE_WHITESPACE` and `ELLIPSIS`.

An example must import each name it uses, as a user would.

## Documentation build

Sphinx builds the documentation site from the Markdown files in `docs/`. Its configuration is in `docs/conf.py`. CI runs this command, from the repository root:

```bash
uv run sphinx-build -W --keep-going -E docs docs/_build/html
```

`-W` turns each warning into an error, so a broken link to a page, a definition, or an equation fails the build. `--keep-going` reports every warning before the build fails, not only the first. `-E` reads every page again, so a second build into the same folder also reports the warnings of pages that did not change.

Read the Docs builds the site with the same `sphinx-build` options, with the settings in `.readthedocs.yaml`, and publishes it. With pull request builds turned on in the Read the Docs project, it also builds a preview of the site for each pull request.

## Commit messages

The `conventional-pre-commit` hook runs on each commit message, and it rejects a subject that does not have the form `type(scope): description`.
