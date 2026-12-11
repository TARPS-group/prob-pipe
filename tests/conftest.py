from hypothesis import settings

# Both profiles generate the same number of inputs for each property test, so
# a test does the same work on a developer's machine as in CI, where its time
# is limited. Hypothesis loads `default` on a developer's machine, and `ci`
# when the environment variable CI is set.
#
# Neither profile has a deadline on each input. Hypothesis's default deadline
# fails a test when one input takes longer than 200 ms, and reports the test
# as flaky when that input then runs faster. A JAX function compiles on its
# first call, so the first input of a property test of a JAX function takes far
# longer than the rest. The time limit of each test in CI bounds the whole test
# instead. Hypothesis's built-in `ci` profile already has no deadline.
settings.register_profile(
    'default', settings.get_profile('default'), max_examples=100, deadline=None
)
settings.register_profile('ci', settings.get_profile('ci'), max_examples=100)
