"""Tests for the discrete parametric families."""

import pickle

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.stats
import tensorflow_probability.substrates.jax.bijectors as tfb

from probpipe import (
    Dirac,
    EmpiricalDistribution,
    Normal,
    NumericArrayBatch,
    NumericArraySpec,
    NumericDistribution,
    OutputSpec,
    SupportsLogProb,
    TFPDistribution,
    condition_on,
    conditional_distribution,
    cov,
    expectation,
    function,
    integer_interval,
    log_prob,
    mean,
    prob,
    quantile,
    sample,
    unnormalized_log_prob,
    variance,
    workflow_run,
)
from probpipe.families import (
    Bernoulli,
    BijectorTransformedDistribution,
    Binomial,
    Categorical,
    MixtureDistribution,
    NegativeBinomial,
    Poisson,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def key():
    return jax.random.PRNGKey(42)


@pytest.fixture(
    params=[
        pytest.param(lambda: Bernoulli("x", probs=0.7), id="Bernoulli"),
        pytest.param(lambda: Binomial("x", total_count=10, probs=0.3), id="Binomial"),
        pytest.param(lambda: Poisson("x", rate=5.0), id="Poisson"),
        pytest.param(lambda: Categorical("x", probs=[0.2, 0.3, 0.5]), id="Categorical"),
        pytest.param(
            lambda: NegativeBinomial("x", total_count=5, probs=0.4),
            id="NegativeBinomial",
        ),
    ]
)
def discrete_dist(request):
    return request.param()


# ---------------------------------------------------------------------------
# Generic tests
# ---------------------------------------------------------------------------


class TestGeneric:
    def test_is_distribution(self, discrete_dist):
        assert isinstance(discrete_dist, TFPDistribution)
        assert isinstance(discrete_dist, NumericDistribution)

    def test_event_shape(self, discrete_dist):
        assert isinstance(discrete_dist.event_shape, tuple)

    def test_sample_shape(self, discrete_dist, key):
        samples = sample(discrete_dist, sample_shape=(5,))
        assert samples.shape == (5, *discrete_dist.event_shape)

    def test_log_prob_shape(self, discrete_dist, key):
        samples = sample(discrete_dist, sample_shape=(5,))
        lp = log_prob(discrete_dist, samples)
        # Distributions are scalar (no batch_shape); the log-prob
        # shape is just the sample_shape prefix.
        assert lp.shape == (5,)

    def test_repr(self, discrete_dist):
        r = repr(discrete_dist)
        assert type(discrete_dist).__name__ in r

    def test_name(self, discrete_dist):
        class_name = type(discrete_dist).__name__
        assert discrete_dist.label == class_name
        assert str(discrete_dist) == f"{class_name}(x)"


_LABELED_DISTS = {
    "Bernoulli": lambda label: Bernoulli("x", probs=0.5, label=label),
    "Binomial": lambda label: Binomial("x", total_count=10, probs=0.3, label=label),
    "Poisson": lambda label: Poisson("x", rate=5.0, label=label),
    "Categorical": lambda label: Categorical("x", probs=[0.2, 0.3, 0.5], label=label),
    "NegativeBinomial": lambda label: NegativeBinomial("x", total_count=5, probs=0.4, label=label),
}


@pytest.mark.parametrize("family", list(_LABELED_DISTS))
def test_label_set(family):
    """Every discrete distribution must store the ``label`` constructor arg."""
    dist = _LABELED_DISTS[family](label="my_dist")
    assert dist.label == "my_dist"


# ---------------------------------------------------------------------------
# Distribution-specific tests
# ---------------------------------------------------------------------------


class TestBernoulli:
    def test_samples_zero_or_one(self, key):
        dist = Bernoulli("x", probs=0.7)
        samples = jnp.asarray(sample(dist, sample_shape=(1000,)))
        assert jnp.all((samples == 0) | (samples == 1))

    def test_works_with_probs(self, key):
        dist = Bernoulli("x", probs=0.7)
        samples = sample(dist, sample_shape=(10,))
        assert samples.shape == (10,)

    def test_works_with_logits(self, key):
        dist = Bernoulli("x", logits=0.0)
        samples = sample(dist, sample_shape=(10,))
        assert samples.shape == (10,)

    def test_error_if_both_probs_and_logits(self):
        with pytest.raises(ValueError, match="exactly one of probs or logits"):
            Bernoulli("x", probs=0.5, logits=0.0)


class TestBinomial:
    def test_samples_nonneg_leq_total_count(self, key):
        dist = Binomial("x", total_count=10, probs=0.3)
        samples = jnp.asarray(sample(dist, sample_shape=(1000,)))
        assert jnp.all(samples >= 0)
        assert jnp.all(samples <= 10)

    def test_samples_are_integers(self, key):
        dist = Binomial("x", total_count=10, probs=0.3)
        samples = jnp.asarray(sample(dist, sample_shape=(100,)))
        assert jnp.allclose(samples, jnp.round(samples))


class TestPoisson:
    def test_samples_nonneg_integers(self, key):
        dist = Poisson("x", rate=5.0)
        samples = jnp.asarray(sample(dist, sample_shape=(1000,)))
        assert jnp.all(samples >= 0)
        assert jnp.allclose(samples, jnp.round(samples))


class TestCategorical:
    def test_samples_are_valid_indices(self, key):
        probs = [0.2, 0.3, 0.5]
        dist = Categorical("x", probs=probs)
        samples = jnp.asarray(sample(dist, sample_shape=(1000,)))
        assert jnp.all(samples >= 0)
        assert jnp.all(samples < len(probs))

    def test_samples_are_integers(self, key):
        dist = Categorical("x", probs=[0.2, 0.3, 0.5])
        samples = jnp.asarray(sample(dist, sample_shape=(100,)))
        assert jnp.allclose(samples, jnp.round(samples))

    @pytest.mark.parametrize("parameter", ["probs", "logits"])
    def test_support_spans_the_categories(self, parameter):
        dist = Categorical("x", **{parameter: [0.2, 0.3, 0.5]})
        assert dist.support == integer_interval(0, 2)


class TestNegativeBinomial:
    def test_samples_nonneg_integers(self, key):
        dist = NegativeBinomial("x", total_count=5, probs=0.4)
        samples = jnp.asarray(sample(dist, sample_shape=(1000,)))
        assert jnp.all(samples >= 0)
        assert jnp.allclose(samples, jnp.round(samples))

    def test_works_with_probs(self, key):
        dist = NegativeBinomial("x", total_count=5, probs=0.4)
        samples = sample(dist, sample_shape=(10,))
        assert samples.shape == (10,)

    def test_works_with_logits(self, key):
        dist = NegativeBinomial("x", total_count=5, logits=0.0)
        samples = sample(dist, sample_shape=(10,))
        assert samples.shape == (10,)

    def test_error_if_both_probs_and_logits(self):
        with pytest.raises(ValueError, match="exactly one of probs or logits"):
            NegativeBinomial("x", total_count=5, probs=0.4, logits=0.0)


# ---------------------------------------------------------------------------
# Probs/logits validation: both given or neither given
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "cls,kwargs_both,kwargs_neither",
    [
        pytest.param(
            Bernoulli,
            {"probs": 0.5, "logits": 0.0},
            {},
            id="Bernoulli",
        ),
        pytest.param(
            Binomial,
            {"total_count": 10, "probs": 0.3, "logits": 0.0},
            {"total_count": 10},
            id="Binomial",
        ),
        pytest.param(
            Categorical,
            {"probs": [0.5, 0.5], "logits": [0.0, 0.0]},
            {},
            id="Categorical",
        ),
        pytest.param(
            NegativeBinomial,
            {"total_count": 5, "probs": 0.4, "logits": 0.0},
            {"total_count": 5},
            id="NegativeBinomial",
        ),
    ],
)
class TestProbsLogitsValidation:
    def test_error_both_provided(self, cls, kwargs_both, kwargs_neither):
        with pytest.raises(ValueError, match="exactly one of probs or logits"):
            cls("x", **kwargs_both)

    def test_error_neither_provided(self, cls, kwargs_both, kwargs_neither):
        with pytest.raises(ValueError, match="exactly one of probs or logits"):
            cls("x", **kwargs_neither)


# ---------------------------------------------------------------------------
# Numerical baselines — validate mean/variance against analytical formulas
# ---------------------------------------------------------------------------


def _chi2_discrete(observed_counts, expected_probs, min_expected=5):
    """Chi-squared goodness-of-fit for discrete samples.

    Normalizes expected_probs to sum to 1 (handles truncated PMFs),
    merges bins with expected count < ``min_expected`` into one overflow
    bin, then runs scipy.stats.chisquare.
    """
    expected_probs = expected_probs / expected_probs.sum()
    n = observed_counts.sum()
    expected = expected_probs * n
    keep = expected >= min_expected
    obs = observed_counts[keep]
    exp = expected[keep]
    if (~keep).any():
        obs = np.append(obs, observed_counts[~keep].sum())
        exp = np.append(exp, expected[~keep].sum())
    return scipy.stats.chisquare(obs, exp)


class TestDiscreteMoments:
    """Mean/variance match scipy; samples pass chi-squared goodness-of-fit."""

    def test_bernoulli_mean_and_variance(self):
        d = Bernoulli("x", probs=0.7)
        np.testing.assert_allclose(float(mean(d)), 0.7, rtol=1e-6)
        np.testing.assert_allclose(float(variance(d)), 0.7 * 0.3, rtol=1e-6)

    def test_bernoulli_samples_chi2(self):
        """Bernoulli(0.7) samples must pass a chi-squared test."""
        d = Bernoulli("x", probs=0.7)
        with workflow_run(seed=42):
            s = np.asarray(sample(d, sample_shape=(50_000,)))
        counts = np.bincount(s.astype(int), minlength=2)
        _, p = _chi2_discrete(counts, np.array([0.3, 0.7]))
        assert p > 0.001, f"chi2 failed: p={p:.4e}"

    def test_binomial_mean_and_variance(self):
        n, p = 10, 0.3
        d = Binomial("x", total_count=n, probs=p)
        np.testing.assert_allclose(float(mean(d)), n * p, rtol=1e-6)
        np.testing.assert_allclose(float(variance(d)), n * p * (1 - p), rtol=1e-6)

    def test_binomial_samples_chi2(self):
        """Binomial(10, 0.3) samples must pass a chi-squared test."""
        d = Binomial("x", total_count=10, probs=0.3)
        with workflow_run(seed=42):
            s = np.asarray(sample(d, sample_shape=(50_000,)))
        counts = np.bincount(s.astype(int), minlength=11)
        expected_probs = scipy.stats.binom.pmf(np.arange(11), 10, 0.3)
        _, p = _chi2_discrete(counts, expected_probs)
        assert p > 0.001, f"chi2 failed: p={p:.4e}"

    def test_poisson_mean_and_variance(self):
        d = Poisson("x", rate=5.0)
        np.testing.assert_allclose(float(mean(d)), 5.0, rtol=1e-6)
        np.testing.assert_allclose(float(variance(d)), 5.0, rtol=1e-6)

    def test_poisson_samples_chi2(self):
        """Poisson(5) samples must pass a chi-squared test."""
        d = Poisson("x", rate=5.0)
        with workflow_run(seed=42):
            s = np.asarray(sample(d, sample_shape=(50_000,)))
        max_k = int(s.max()) + 1
        counts = np.bincount(s.astype(int), minlength=max_k)
        expected_probs = scipy.stats.poisson.pmf(np.arange(max_k), 5.0)
        _, p = _chi2_discrete(counts, expected_probs)
        assert p > 0.001, f"chi2 failed: p={p:.4e}"

    def test_poisson_log_prob_matches_scipy(self):
        """log_prob must match scipy.stats.poisson.logpmf."""
        d = Poisson("x", rate=5.0)
        k = jnp.array([0, 1, 5, 10])
        np.testing.assert_allclose(
            np.asarray(
                log_prob(
                    d,
                    NumericArrayBatch(
                        k,
                        "point",
                        label="k",
                    ),
                )
            ),
            scipy.stats.poisson.logpmf(np.asarray(k), 5.0),
            rtol=1e-5,
        )

    def test_binomial_log_prob_matches_scipy(self):
        """log_prob must match scipy.stats.binom.logpmf."""
        d = Binomial("x", total_count=10, probs=0.3)
        k = jnp.array([0, 3, 5, 10])
        np.testing.assert_allclose(
            np.asarray(
                log_prob(
                    d,
                    NumericArrayBatch(
                        k,
                        "point",
                        label="k",
                    ),
                )
            ),
            scipy.stats.binom.logpmf(np.asarray(k), 10, 0.3),
            rtol=1e-5,
        )


class TestDirac:
    def test_one_vector_is_one_atom(self):
        d = Dirac("x", [2.0, 3.0])
        assert d.label == "Dirac"
        assert d.num_atoms == 1
        np.testing.assert_array_equal(sample(d, sample_shape=(2, 3)), np.tile([2, 3], (2, 3, 1)))
        np.testing.assert_array_equal(mean(d), [2, 3])
        np.testing.assert_array_equal(variance(d), [0, 0])
        np.testing.assert_array_equal(cov(d), np.zeros((2, 2)))
        np.testing.assert_array_equal(quantile(d, 0.7), [2, 3])
        np.testing.assert_array_equal(
            expectation.with_options(exact_only=True)(d, lambda x: x**2), [4, 9]
        )
        assert float(log_prob(d, jnp.array([2.0, 3.0]))) == 0
        assert float(unnormalized_log_prob(d, jnp.array([2.0, 4.0]))) == -np.inf

    def test_matrix_events_keep_leading_axes(self):
        d = Dirac("x", jnp.eye(2))
        points = jnp.broadcast_to(jnp.eye(2), (2, 3, 2, 2)).at[0, 1, 0, 1].set(1e-6)
        expected = np.zeros((2, 3))
        expected[0, 1] = -np.inf
        np.testing.assert_array_equal(jax.jit(d._log_prob)(points), expected)
        values = NumericArrayBatch(
            points,
            ("rows", "cols"),
            element_spec=NumericArraySpec((2, 2)),
            axes_per_level=(1, 1),
            label="values",
        )
        scores = log_prob(d, values)
        assert scores.level_names == ("rows", "cols")
        np.testing.assert_array_equal(scores, expected)

    def test_scalar_lift_enumerates_once(self):
        @function
        def square(x):
            return x * x

        d = Dirac("x", 3.0, label="fixed")
        assert d.label == "fixed"
        pushed = square(d)
        assert pushed.num_atoms == 1
        assert float(mean(pushed)) == 9.0
        assert float(log_prob(d, 3.0)) == 0
        assert float(log_prob(d, 3.00001)) == -np.inf

    def test_conflicting_event(self):
        with pytest.raises(ValueError):
            Dirac("x", 1.0, event_spec=OutputSpec(y=NumericArraySpec(())))

    def test_rejects_nonfinite_location(self):
        with pytest.raises(ValueError, match="finite"):
            Dirac("x", jnp.nan)

    def test_exact_update_keeps_the_only_possible_parameter_value(self):
        prior = Dirac("mu", 3.0)
        kernel = conditional_distribution(
            lambda mu: Normal("y", mu, 1.0),
            given_spec={"mu": NumericArraySpec(())},
            label="observation",
        )
        post = condition_on.with_options(exact_only=True)(kernel * prior, {"y": 0.4})
        assert post.provenance.metadata["method"] == "empirical_reweighting"
        np.testing.assert_array_equal(post.atoms["mu"], [3.0])
        np.testing.assert_array_equal(post.weights, [1.0])

    @pytest.mark.parametrize("loc", [2.5, [2.5], [[2.5]]])
    def test_scalar_conversions_require_one_element(self, loc):
        law = Dirac("x", loc)
        assert law.item() == float(law) == 2.5
        assert int(law) == 2
        assert np.asarray(law).shape == np.shape(loc)
        assert isinstance(Dirac("i", 2).item(), int)

    def test_array_conversions_preserve_the_whole_event(self):
        loc = np.array([[1, 2], [3, 4]], dtype=np.int32)
        law = Dirac("x", loc)
        np.testing.assert_array_equal(np.asarray(law), loc)
        np.testing.assert_array_equal(jnp.asarray(law), loc)
        copied = np.array(law, dtype=np.float64, copy=True)
        assert copied.dtype == np.float64
        copied[0, 0] = -1
        np.testing.assert_array_equal(law.loc, loc)
        for convert in (int, float, Dirac.item):
            with pytest.raises(TypeError, match="one element"):
                convert(law)

    def test_jax_conversion_keeps_a_traced_location(self):
        @jax.jit
        def fixed(x):
            law = Dirac("x", x)
            return jnp.asarray(law), law._log_prob(x)

        point, score = fixed(jnp.array([1.0, 2.0]))
        np.testing.assert_array_equal(point, [1.0, 2.0])
        assert float(score) == 0.0

    def test_no_broadcasting_over_missing_event_coordinates(self):
        with pytest.raises(ValueError, match="event shape"):
            Dirac("x", [1.0, 1.0])._log_prob(1.0)

    def test_pickle_preserves_the_location_and_declaration(self):
        spec = OutputSpec(beta=NumericArraySpec((2,)))
        original = Dirac("beta", [0.0, 1.0], event_spec=spec, label="fixed")
        law = pickle.loads(pickle.dumps(original))
        assert isinstance(law, Dirac)
        assert law.label == "fixed"
        assert law.event_spec == original.event_spec
        np.testing.assert_array_equal(law.loc, [0.0, 1.0])

    def test_one_empirical_draw_does_not_claim_log_mass(self):
        spike = EmpiricalDistribution(jnp.array([0.0]), component="beta")
        prior = MixtureDistribution([spike, Normal("beta", 0.0, 1.0)], [0.3, 0.7])
        assert not isinstance(spike, SupportsLogProb)
        assert not isinstance(prior, SupportsLogProb)

    def test_spike_and_slab_mass_and_density(self):
        prior = MixtureDistribution([Dirac("beta", 0.0), Normal("beta", 0.0, 1.0)], [0.3, 0.7])
        np.testing.assert_allclose(float(prob(prior, 0.0)), 0.3, rtol=1e-6)
        np.testing.assert_allclose(
            float(prob(prior, 1.0)), 0.7 * scipy.stats.norm.pdf(1.0), rtol=1e-6
        )
        scaled = BijectorTransformedDistribution("y", prior, tfb.Scale(2.0))
        np.testing.assert_allclose(float(prob(scaled, 0.0)), 0.3, rtol=1e-6)
        np.testing.assert_allclose(
            float(prob(scaled, 2.0)), 0.35 * scipy.stats.norm.pdf(1.0), rtol=1e-6
        )

    def test_coincident_atoms_add_across_discrete_families(self):
        law = MixtureDistribution(
            [Dirac("x", 0), Dirac("x", 0), Bernoulli("x", probs=0.5)], [0.2, 0.3, 0.5]
        )
        scores = jax.jit(law._log_prob)(jnp.array([0.0, 1.0, 0.5]))
        np.testing.assert_allclose(jnp.exp(scores), [0.75, 0.25, 0.0], rtol=1e-6)

    def test_renamed_field_scores_the_exact_forward_image(self):
        view = (Dirac("x", 0.1) * Normal("other", 0.0, 1.0))["x"]
        renamed = view.with_path_names(x="beta")
        law = BijectorTransformedDistribution("y", renamed, tfb.Exp())
        image = jnp.exp(jnp.asarray(0.1))
        assert float(log_prob(law, image)) == 0.0
        assert float(log_prob(law, jnp.nextafter(image, jnp.inf))) == -np.inf
        mixed = MixtureDistribution([renamed, Normal("beta", 0.0, 1.0)], [0.3, 0.7])
        np.testing.assert_allclose(float(prob(mixed, 0.1)), 0.3, rtol=1e-6)
