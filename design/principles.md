# Design principles

ProbPipe is a probabilistic workflow language for Python. It is designed to connect the tools an analyst already uses, such as JAX, samplers, and simulators, into one workflow that runs from data preparation through fitting, prediction, and decisions. Each step of a workflow is meant to be stated in terms of mathematical objects, such as arrays, functions, and probability distributions.

This document states the principles that guide the design of every part of ProbPipe. Each principle gives a goal, and then what the goal requires of a change to the code. The design reviewer must check each change against these requirements.

## One language for data-driven workflows

ProbPipe's goal is one set of abstractions in which a data-driven workflow from any field can be written: data science and machine learning, classical statistics, Bayesian statistics, and uncertainty quantification. Workflows from these fields should use the same objects and the same operations.

A change must use the existing objects and operations wherever they apply. When a feature seems to need its own kind of object, or its own version of an existing operation, the author of the change should ask the maintainer about it, because the need may show that a general abstraction is missing.

## Connect existing tools instead of replacing them

ProbPipe should call the libraries that implement numerical algorithms, such as JAX for array computation, and samplers and optimizers from other packages. It should give the inputs and outputs of these libraries one consistent interface. ProbPipe seeks to leverage the extensive ecosystem of 
tools for numerical computation, machine learning, and probabilistic inference. The goal is not to replace these tools, but rather to connect them
within a unified framework.

A proposed change must consider if that change is already addressed by a dependable Python library, or if the change is something that ProbPipe
should implement natively.

## Layers, from mathematical foundations up

ProbPipe should be built in layers. The lowest layers define basic mathematical objects, such as nested structures of values and arrays with named axes, and each higher layer builds only on the layers beneath it. Each layer should have a public interface. A user who wants more control than a high-level interface gives can then work one layer down, without reading internal code.

A module must import only from its own layer and the layers below it (`contributing/rules/code.md` § Import only from lower layers). A layer's public interface must be complete enough that a user of the layer does not need its private code.

## What a result means is separate from how it is computed

The design separates what a result represents from how its value is computed. A result can be computed from an exact formula, from samples, or by a compiled program, and on one machine or on many.

A choice of how to compute a result must not change what the result represents. It may change only the result's accuracy, the time the computation takes, and the memory it uses.

## Simple interfaces for non-experts, precise abstractions for experts

ProbPipe should serve two kinds of users. A user who is not an expert in statistics or numerical computation should be able to run a standard analysis with a few high-level operations and their defaults. An expert should be able to build a model or a workflow from mathematical abstractions whose meaning is defined mathematically.

A high-level interface must be built from the public abstractions of the layers below it, so that an expert can see what it does and rewrite it with lower-level operations.

## Code that a person can check

Code written with ProbPipe should be stated in terms of mathematical objects, so that a person can read a workflow, including one that an agent wrote, and check it against the mathematics it implements. A goal for the future is to connect formal verification tools to ProbPipe.

Code that uses ProbPipe, including its tutorials and its own higher layers, should use ProbPipe's operations wherever they apply. It should not extract raw arrays to compute by hand what a ProbPipe operation can already compute.
