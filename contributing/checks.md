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
| ruff lint, `B` rules | likely bugs in all code, among them a comparison in a test written without `assert` | `tests.md` § Check that each new test fails when the code is wrong | pre-commit, CI |
| ruff lint, `PT` rules | the style of pytest tests, with a `match=` argument and a single statement in each `pytest.raises` and `pytest.warns` block | `tests.md` § Check an error by its type and its message | pre-commit, CI |
| ruff lint, `TID251` rule | no file other than `tests/conftest.py` sets Hypothesis settings or the time limit of a test | `tests.md` § Keep each test fast | pre-commit, CI |
| `numpydoc lint` | the sections, their order, the form of the summary, and an `Examples` section in each public function and class | `docstrings.md` § Fill in the docstring template | pre-commit, CI |
| `pydoclint` | the parameters and the return value, against the code | `docstrings.md` § Fill in the docstring template | pre-commit, CI |
| pyright | the annotations are correct | `code.md` § Annotate every function | CI |
| pytest | the tests pass, with no warning, in strict mode | | CI |
| pytest, on the doctests | every example runs | `docstrings.md` § Give each public function, class, and module a runnable example | CI |
| `pytest-fail-slow` | each test takes at most 2 s, or 30 s when it is marked `slow` | `tests.md` § Keep each test fast | CI |
| coverage | every branch of the package, other than the Hypothesis strategies, runs in the tests of `tests/` | `tests.md` § Test each contract in `tests/`, even when a doctest shows it | CI |
| `conventional-pre-commit` | the form of each commit subject | `issues-and-pull-requests.md` § Make one change per commit | pre-commit, as a `commit-msg` hook |
| `sphinx-build -W` | the documentation site builds without a warning | | CI, Read the Docs |

CI runs pyright and the tests on Python 3.13 and on the newest Python release that JAX supports.

## ruff

ruff formats and lints the code. Its formatter writes a string in single quotes, or in double quotes when that needs fewer backslashes, as set by `quote-style` in the `[tool.ruff.format]` table of `pyproject.toml`. It writes docstrings, and other triple-quoted strings outside a docstring, in triple double quotes. `docstring-code-format`, in the same table, makes it format the code examples in docstrings too. `exclude`, in the same table, keeps the formatter out of the Markdown files that it finds by searching a folder, as `ruff format .` does. ruff skips a Markdown file named in the command only when the command passes `--force-exclude`. Without the setting, ruff would format the Python code blocks in Markdown files, whose layout is chosen by hand, for example with comments aligned in a column.

Besides its default rules, ruff selects the `ANN`, `A`, `B`, `PT`, `TID251`, and `D301` rules, in the `[tool.ruff.lint]` table of `pyproject.toml`. The `ANN` rules include `ANN401`, which reports each `Any` in an annotation. A line that must use `Any` ends with `# noqa: ANN401` and a comment that gives the reason.

The `B` rules apply to all code. For example, `B905` requires `strict=` in each call of `zip`, and `B028` requires `stacklevel=` in each call of `warnings.warn`.

The rules below check the tests:

| Code | Fails when |
|---|---|
| `B015` | a comparison is written as a statement, so its result is not used, as when `assert` is left out |
| `PT011` | a `pytest.raises` has no `match=` argument |
| `PT012` | a `pytest.raises` block holds more than one statement |
| `PT030` | a `pytest.warns` has no `match=` argument |
| `PT031` | a `pytest.warns` block holds more than one statement |
| `TID251` | a file other than `tests/conftest.py` uses `hypothesis.settings` or `pytest.mark.fail_slow` |

By default, `PT011` and `PT030` require `match=` only for a few broad classes, such as `ValueError`. The `[tool.ruff.lint.flake8-pytest-style]` table sets them to require it for every class. The names that `TID251` forbids are listed, each with its message, in the `[tool.ruff.lint.flake8-tidy-imports.banned-api]` table. `tests/conftest.py` may use both names, because it registers the Hypothesis profiles. ruff cannot allow one banned name in a file and forbid the other.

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

`pydoclint` compares each docstring with the function's signature and body: every parameter must be documented, in order. It does not check the `Raises` section. It can compare that section only with the `raise` statements of the function's own body, but the section lists the errors a caller can rely on, which may be raised by a function it calls, and leaves out an error raised for an argument of the wrong type (`docstrings.md` § List the errors a caller can rely on). The correctness reviewer checks the section instead. Its settings are in the `[tool.pydoclint]` table of `pyproject.toml`. They make it expect the types in the signature and not in the docstring's parameter list, and the constructor's arguments in the class docstring. It does not compare a `Returns` section with the return annotation, so the prose reviewer checks that the section gives no type (`code.md` § Annotate every function).

`pydoclint` skips a docstring that has only a summary, so a private function whose docstring has only a summary passes.

## pyright

pyright checks that the annotations are correct. It runs in CI in `standard` mode, and a failure blocks the merge. CI pins its version.

## pytest

pytest runs the tests in `tests/` and the examples in the docstrings of `src/`. Its settings are in the `[tool.pytest]` table of `pyproject.toml`, which needs pytest 9 or later:

| Setting | Effect |
|---|---|
| `strict = true` | An unregistered marker or an unknown setting is an error, two cases of one parametrized test with the same `id` are an error, and a test marked `xfail` fails when it passes. |
| `filterwarnings = ["error"]` | A warning raised during a test, or during a doctest, fails it. A test of a warning must catch it with `pytest.warns`. |
| `--import-mode=importlib` | pytest imports each test file without adding its directory to the import path, so two directories of `tests/` may each hold a test file of the same name. A test file cannot import another test file. |
| `-m "not slow"` | The tests marked `slow` run only when selected, with `-m slow`. |

CI runs the tests in four steps, whose commands are in `.github/workflows/ci.yml`:

| Step | Timeout of the step |
|---|---|
| The tests not marked `slow`, each within a time limit of 2 s | 10 minutes |
| The tests marked `slow`, each within a time limit of 30 s | 30 minutes |
| The report of branch coverage | |
| The doctests | 10 minutes |

`--fail-slow`, an option of the `pytest-fail-slow` plugin, fails a test whose function took longer than its time limit. It measures the test function only, without its fixtures, and it lets the test finish. The time limits of the tests are checked only in CI, because the time a test takes depends on the machine. `--durations=10` lists the ten slowest tests.

The timeouts of the steps, their `timeout-minutes` in `ci.yml`, bound the time of the whole suite. A suite that grows slowly passes until it reaches a step's timeout, and raising the timeout needs a change to `ci.yml`.

pytest exits with code 5 when it collects no test, as when no test is marked `slow`. The step for the slow tests passes on that code, because a suite may have no slow test. The step for the doctests fails on it, because every public module must have an example.

## Hypothesis

`tests/conftest.py` registers two profiles of Hypothesis settings. Hypothesis loads `default` on a developer's machine, and `ci` when the environment variable `CI` is set, as it is in CI. Each extends Hypothesis's built-in profile of the same name, and both set 100 inputs for each property test.

| Setting | `default` | `ci` |
|---|---|---|
| Inputs | random on each run | the same on every run |
| Failing inputs | saved in `.hypothesis/` and run first on the next run | not saved; the failure report prints a decorator, `@reproduce_failure`, that runs the failing input again |
| Deadline on each input | none | none |
| Health check for slow input generation | on | off |

Hypothesis's own default deadline fails a test when one input takes longer than 200 ms, and reports the test as flaky when that input then runs faster. A JAX function compiles on its first call, so the first input of a property test of a JAX function takes far longer than the rest. The time limits of the tests in CI bound each test instead.

## Coverage

`coverage` measures which branches of the package run in the tests of `tests/`. Its settings are in the `[tool.coverage.run]` and `[tool.coverage.report]` tables of `pyproject.toml`. `coverage report` fails when a branch does not run (`fail_under = 100`). In CI, the tests not marked `slow` and the tests marked `slow` add to one measurement.

`omit` leaves out the Hypothesis strategies, in `probpipe._testing.strategies`. Which branches of a strategy run depends on the inputs that Hypothesis draws, and those inputs are random on a developer's machine, so the coverage of a strategy could change from one run to the next. The rest of `probpipe._testing` is measured.

The doctests run in a separate step, without coverage, so code that only a doctest runs is reported as not covered. `exclude_also` excludes the lines that only a type checker reads: the block of `if TYPE_CHECKING:` and each function decorated with `@overload`. A line that no test can run must end with `# pragma: no cover`, followed by the reason.

## Doctests

pytest runs every `>>>` example in the package, with `--doctest-modules` and the doctest flags `NORMALIZE_WHITESPACE` and `ELLIPSIS`, set in the `[tool.pytest]` table of `pyproject.toml`.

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
