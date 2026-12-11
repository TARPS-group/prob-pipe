# Testing

This document describes how ProbPipe is tested: what a test checks, the kinds of test, where the tests and the code they share go, and how the suite is configured. `contributing/rules/tests.md` lists the rules that each test must follow, and `contributing/checks.md` lists the automatic checks.

A test is read by a developer whose change made it fail. From the test alone, that developer must be able to tell which statement about the code no longer holds.

## What a test checks

A test checks a *contract*: a statement about what the code does, made in a docstring, in an error message, or in `docs/design/`. The design is not a full specification of the code, and most contracts are stated only in a docstring or an error message.

### Contracts from the design

A statement that must hold for every input is called a *property* here, in the sense of property-based testing, and not in the sense of a Python `property`. A *property test* checks a property on many inputs that Hypothesis, a library for property-based testing, generates.

A design section states two kinds of contract that are checked with property tests: propositions and requirements.

A *proposition* is a claim in a box titled Proposition, with a label such as `trees-unflatten-result`. It must hold for every input, so it is a property. `contributing/rules/tests.md` § Test a property with a property test says when a proposition may go without one.

A *requirement* states what code outside ProbPipe must do to work with ProbPipe, such as the requirements on a node class in `trees-node-class-requirements`. ProbPipe cannot test that every class a user writes meets them: a conformance suite checks one user's class (§ Kinds of test). Each class of ProbPipe or of its test code that must meet a requirement must have a property test of it (`contributing/rules/tests.md` § Test a property with a property test). Where ProbPipe checks a requirement and raises an error when it is broken, that error is a contract like any other.

## Kinds of test

| Kind | What it checks | Conventions |
|---|---|---|
| Doctest | That the example in a docstring runs and prints what it shows. | `contributing/rules/docstrings.md` § Give each public function, class, and module a runnable example |
| Example-based test | One contract, on inputs written in the test, often as the cases of one parametrized test. | `contributing/rules/tests.md` |
| Property test | One property, on many inputs that Hypothesis generates. | `contributing/rules/tests.md` |
| Statistical test | A contract of code that draws random numbers. Such a test can fail by chance when the code is correct. | None |
| Transformation test | That a function gives the same result under a JAX transformation, such as `jax.jit` or `jax.vmap`, as without it, and that its gradient is correct where it has one. | None |
| Integration test | That ProbPipe works with a tool it connects to, such as an inference backend that is an optional dependency. | None |
| Conformance suite | That code outside ProbPipe meets a requirement of the design. Its author runs the suite on that code. | None |

A doctest is written for a reader of the docstring. It shows a typical call and leaves out most edge cases and errors, so it does not replace a test in `tests/`.

## Where the tests go

The layout follows the [Scientific Python Development Guide's recommendations for pytest](https://learn.scientific-python.org/development/guides/pytest/).

- The tests must be in the directory `tests/`, beside `src/`. They then run against the installed package, and they are not installed with it.
- The directories of `tests/` must match the public modules: the tests of `probpipe.tree` go in `tests/tree/`. Each file must hold the tests of one public class or of one group of related public functions, and its name must say which.
- `tests/` must have no `__init__.py`. pytest must import the test files in its `importlib` mode, which lets two directories each hold a test file of the same name.

### Shared test code

A fixture that more than one test file uses must be defined in the `conftest.py` of the closest directory that holds all those files.

Other code that more than one test file uses must be defined in the private package `probpipe._testing`. Examples are a Hypothesis strategy, a node class written for the tests, and a function that builds inputs. It is inside ProbPipe, not in `tests/`, for two reasons:

- pytest can import it without settings that change the import path;
- a part of it that users need, such as a conformance suite, can become a public module `probpipe.testing` that imports from it, without moving any code. pandas keeps its test code the same way: `pandas.testing` imports from `pandas._testing`.

Every file in `src/probpipe/` is installed with ProbPipe, so `probpipe._testing` is installed on every user's machine. Its name is private, and it must not be documented.

Code that imports Hypothesis, such as a strategy, must be in the submodule `probpipe._testing.strategies`, which nothing else in `probpipe._testing` imports. Hypothesis is a development dependency, so a user may not have it. The rest of `probpipe._testing`, and any public module that imports from it, then works without Hypothesis. xarray keeps its public strategies apart the same way, in `xarray.testing.strategies`.

Only the tests, and a public module for testing such as `probpipe.testing`, may import `probpipe._testing`, and only the tests may import `probpipe._testing.strategies`. Test code makes no promise of stability: any PR may change it when the tests need it to. A module of the package that imported the strategies would fail to import for a user without Hypothesis, and continuous integration (CI) would not catch the failure, because the development environment has Hypothesis.

## How the suite is configured

Every developer should run the whole suite on every change, so a slow test costs each developer on each run. CI must give each test a time limit. A test that needs longer must be marked `slow` (`contributing/rules/tests.md` § Keep each test fast), and the pytest settings must run it only when selected. A test marked `slow` must have a time limit too, a longer one. The limits must be checked only in CI, because the time a test takes depends on the machine, and CI runs every test on the same kind of machine.

A Hypothesis profile must set the number of inputs that each property test generates. The number must be the same on a developer's machine and in CI, so that a test does the same work in both, and CI limits its time. On a developer's machine, Hypothesis must draw new random inputs on each run and save the inputs that fail. In CI, it must draw the same inputs on every run, so that a test gives the same result on every run. No profile may set a deadline on each input, because a JAX function compiles on its first call: the first input of a property test of a JAX function takes far longer than the rest.

pytest must run in its strict mode, in which an unknown marker or setting is an error, and a test marked as expected to fail fails when it passes. A warning raised during a test must fail the test, because a warning that only prints is lost among the output of the other tests.

## Finding weak tests

Three methods find missing and weak tests:

- Each new test must be run on wrong code to confirm that it fails (`contributing/rules/tests.md` § Check that each new test fails when the code is wrong).
- Branch coverage shows which branches of the code no test runs, so it shows where tests are missing. CI must fail when a branch of the package does not run in the tests of `tests/`. The Hypothesis strategies must not count, because which of their branches run depends on the inputs that Hypothesis draws. The doctests must not count, because a doctest does not replace a test in `tests/`. Coverage does not show whether a test checks the result of the code it runs, so a test written only to cover a branch must still check a contract.
- A mutation tester changes the code in many small ways and reports each change that no test detects. `mutmut` is a mutation tester for Python. One run takes far longer than a run of the suite, so a mutation tester should be run by hand on one module, not in CI.
