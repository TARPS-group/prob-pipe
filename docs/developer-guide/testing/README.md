# Testing

ProbPipe's tests check what the code promises: the statements made in its docstrings, its error messages, and its design. This page describes the tools that run the tests and how they are configured. The rules that each test must follow are in the repository, in `contributing/testing.md` and `contributing/rules/tests.md`.

## Running the tests

Run these commands from the root of the repository:

```bash
uv run pytest           # the tests not marked slow, and the examples in the docstrings
uv run pytest -m slow   # the tests marked slow
```

## The tools

| Tool | What it does for ProbPipe |
|---|---|
| pytest | Runs the tests in `tests/` and the examples in the docstrings. |
| Hypothesis | Generates the inputs of each property test: a test of a statement that must hold for every input. |
| coverage.py | Measures which branches of the package the tests run. |
| ruff | Lints the code, the tests included. |

## How the suite is configured

- pytest runs in its strict mode. An unknown marker or setting is an error, and a test marked as expected to fail fails when it passes.
- A warning raised during a test fails the test.
- In continuous integration (CI), each test must finish within 2 seconds. A test that needs longer must be marked `slow`. It then runs only when selected, and it must finish within 30 seconds. The time limits are checked only in CI, because the time a test takes depends on the machine.
- Hypothesis generates 100 inputs for each property test, both on a developer's machine and in CI. On a developer's machine, the inputs are random on each run, and Hypothesis saves each input that fails and runs it first on the next run. In CI, the inputs are the same on every run.
- Hypothesis sets no deadline on each input. A JAX function compiles on its first call, so the first input of a property test of a JAX function takes far longer than the others.
- CI fails when a branch of the package does not run in the tests of `tests/`. The examples in the docstrings do not count, and the Hypothesis strategies of the tests are not measured.

`contributing/checks.md` lists each of these settings and the file that configures it.

## Resources

- [Testing](https://learn.scientific-python.org/development/guides/pytest/), in the Scientific Python Development Guide: how to lay out and configure the tests of a scientific Python package. ProbPipe's tests follow its layout.
- [Good Integration Practices](https://docs.pytest.org/en/stable/explanation/goodpractices.html), in the pytest documentation: the layout of the tests, pytest's import modes, and its strict mode.
- [Configuring test settings](https://hypothesis.readthedocs.io/en/latest/tutorial/settings.html), in the Hypothesis documentation: the settings of a property test, and the profiles that set them for the whole suite.
- [Branch coverage measurement](https://coverage.readthedocs.io/en/latest/branch.html), in the coverage.py documentation.
- [pytest-fail-slow](https://github.com/jwodder/pytest-fail-slow): the pytest plugin that checks the time limit of each test.
- [mutmut](https://mutmut.readthedocs.io/): a mutation tester. It changes the code in many small ways and reports each change that no test detects, which shows where a test is missing or too weak.
