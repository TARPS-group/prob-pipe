> **AI-generated.** An AI assistant drafted this page, and no maintainer has reviewed it yet. Please report errors on the issue tracker.

# Functions

A `Function` is an immutable callable with a frozen signature, and calling it with a distribution or a batch as an argument lifts the call over that argument.
This page also documents the capabilities a function claims and the errors a call raises.
The operations, which are functions with several implementations, are on [Operations](operations.md), and the workflow scopes that key a call's random draws are on [Workflows and reproducibility](workflows.md).

## Functions

::: probpipe.Function

::: probpipe.function

::: probpipe.FunctionBatch

## Mapping fixed values

A deterministic function of fixed inputs still has a fixed result.
When all lifted inputs are `Dirac` laws, exact enumeration evaluates the
function at their locations and returns a `Dirac` for a finite scalar or
array output. The result keeps its output declaration and supports
`log_prob` in later calls.

```python
from probpipe import Dirac, function, log_prob

@function
def square(x):
    return x * x

squared = square(Dirac("x", -3.0))
assert isinstance(squared, Dirac)
assert float(squared) == 9.0
assert float(log_prob(squared, 9.0)) == 0.0
```

Ordinary fixed arguments can accompany the Dirac inputs. A single retained
empirical draw cannot establish that a value is fixed. An ordinary empirical
input, a managed random draw in the function, an explicit sampling lift or
`include_inputs=True` keeps the result empirical. ProbPipe can observe only
randomness managed by the workflow. Use its sampling operations for random
draws inside a lifted function.

## Binding arguments

Pass an ordinary bound method to `Function` when a computation uses an object's
state. Use `bind=` for arguments supplied at construction; call arguments
replace those bindings, and omitted arguments use the callable's defaults.

```python
from probpipe import Function


class Affine:
    def __init__(self, offset):
        self.offset = offset

    def evaluate(self, x, scale=1.0):
        return (x + self.offset) * scale


compute = Function(Affine(3.0).evaluate, bind={"scale": 2.0})
assert float(compute(1.0)) == 8.0
assert float(compute(1.0, scale=3.0)) == 12.0
```

## Differentiability and invertibility

::: probpipe.SupportsDifferentiation

::: probpipe.is_differentiable

::: probpipe.SupportsInverse

::: probpipe.is_invertible

::: probpipe.SupportsLogDetJacobian

## Checking a call

::: probpipe.CallReport

::: probpipe.ApplicabilityError

::: probpipe.ResultKindError

::: probpipe.ResultSchemaError
