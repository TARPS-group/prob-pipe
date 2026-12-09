# Python and JAX version support

This page states which versions of Python and JAX each ProbPipe release supports, and what a change of ProbPipe's version number means for code that uses it.

## Python

ProbPipe requires Python 3.13 or later. Each ProbPipe release must support every Python version from 3.13 on that JAX supports at the time of the release, so ProbPipe drops a Python version only when JAX drops it.

JAX supports each Python feature release for at least 45 months after the Python release. That is nine months longer than the [SPEC 0](https://scientific-python.org/specs/spec-0000/) recommendation of the Scientific Python project. [JAX's support policy](https://docs.jax.dev/en/latest/deprecation.html) lists the date until which it supports each Python version.

## JAX

ProbPipe requires the version of JAX given in its package metadata, or a later one. The minimum should be raised only when ProbPipe needs a feature of a newer JAX release.

## Version numbers

A ProbPipe version number has the form `MAJOR.MINOR.PATCH`. Before version 1.0:

- a minor release, such as 0.3.0 after 0.2.4, may change the public API in a way that breaks code that uses it;
- a patch release, such as 0.2.5 after 0.2.4, must not change the public API.

The release notes must list each change that breaks code.
