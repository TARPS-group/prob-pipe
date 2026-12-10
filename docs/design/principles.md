# Design principles

ProbPipe's design must follow the following general principles. This page is a work in progress.

## Carefully designed layers of abstraction

The foundational layers define core mathematical objects (arrays, functions, probability distributions, etc.).
Each layer building on this foundation must provide clearly defined abstractions with a public interface.
This may mean that a cool idea for a high-level modeling interface might have to wait for the relevant 
layers of abstraction to be built up in order to support the idea.

While this is more work, it has several benefits:
1. A ProbPipe workflow can be viewed as a sequence of well-defined mathematical operations. It can be viewed at various levels of abstraction; the higher-level view defined in terms of the higher-level abstractions, all the way down to the core mathematical operations.
2. We can properly serve a wide variety of users. Users can work at the level of abstraction they are comfortable with. Some may prefer to stick to high-level interfaces and not think about the details, while others like thinking about constructing a workflow as they would writing out the mathematics. Having well-defined abstractions and interfaces at each level means that users can choose to work at the level of abstraction that suits
them, and nobody except for the developers needs to read internal code.

Each layer of ProbPipe should be implemented using the layers below it. Before implementing a new helper function
or building a new interface, ask yourself: are there existing ProbPipe abstractions that can be used here? What 
is the clean, idiomatic way to express this in ProbPipe? 

## Separating definition, representation, and computation

ProbPipe must draw a clear line between the mathematical meaning of an operation, versus its computational details and 
representation. For example `mean(my_distribution)` mathematically signifies computing the expectation of a probability
distribution. In practice, the expectation may be available exactly in closed-form (e.g., the mean of a normal distribution),
but in other cases might have to be approximated (e.g., by taking samples of the distribution and computing the mean of
the samples). These are computational details that do not change the fundamental mathematical meaning of this operation.
Separating mathematical definition from computational details allows us to think about a workflow from different perspectives.
For operations or abstractions more complicated than `mean`, drawing the line here may be trickier. One must think through 
this carefully and justify their decisions. 

A third category is how an operation is run on a computer. For example, if `mean(my_distribution)` is estimated from 
samples, those samples could be computed locally, parallelized, distributed over a cluster, run on a GPU, etc. Neither 
the mathematical definition nor the representation should change based on how a result is computed (up to floating
point error). 

## Verifiable workflows

At this point, this idea is still somewhat vague. The general idea is to think about formal guarantees that we can derive
from the fact that ProbPipe workflows can be stated in terms of mathematical objects. Eventually, our goal is to 
connect ProbPipe to formal verification tools.