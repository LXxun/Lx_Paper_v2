"""Small synthetic checks for the dynamic-SCM conditional-gain oracle."""
from __future__ import annotations

import importlib.util
import unittest

import numpy as np

import reliability_core as core
import scm_generate as scm
import validate_shared_state_gain as shared

HAS_SCIPY = importlib.util.find_spec("scipy") is not None


class SharedStateGainTests(unittest.TestCase):
    def test_finite_window_covariance_matches_noise_impulse_sum(self):
        a = scm.make_truth(73)
        _, actual = shared.exact_feature_distribution(a)
        total = scm.BURN_IN + scm.LENGTH
        start = scm.BURN_IN + scm.FEATURE_START
        width = scm.LENGTH - scm.FEATURE_START
        powers = [np.eye(scm.CHANNELS)]
        for _ in range(total):
            powers.append(a @ powers[-1])
        expected = np.zeros_like(actual)
        for noise_time in range(total):
            transfer = sum((powers[t - noise_time] for t in range(max(start, noise_time), total)),
                           np.zeros_like(a)) / width
            expected += scm.NOISE_SD ** 2 * transfer @ transfer.T
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)

    def test_mean_obeys_original_finite_fault_onset_dynamics(self):
        a = scm.make_truth(79)
        actual, _ = shared.exact_feature_distribution(a)
        for cls in range(scm.CLASSES):
            state = np.zeros(scm.CHANNELS)
            trajectory = []
            for t in range(scm.LENGTH):
                state = a @ state
                if t >= scm.FAULT_START:
                    state[cls] += 0.7
                trajectory.append(state.copy())
            expected = np.mean(trajectory[scm.FEATURE_START:], axis=0)
            np.testing.assert_allclose(0.7 * actual[cls], expected, rtol=1e-12, atol=1e-12)

    def test_state_masks_have_balanced_budgets_and_two_states_per_run(self):
        a = scm.make_truth(79)
        fixture = shared.generate_state_sources(a, 79, 5)
        counts = np.bincount(fixture["source_rows"], minlength=len(fixture["x"]))
        np.testing.assert_array_equal(counts, 2)
        budgets = fixture["masks"].sum(axis=1)
        for budget in shared.BUDGETS:
            self.assertEqual(int(np.sum(budgets == budget)), 8)
        self.assertEqual(len(np.unique(fixture["run_seeds"])), 20)
        replay = shared.generate_state_sources(a, 79, 5)
        for key in fixture:
            np.testing.assert_array_equal(fixture[key], replay[key])

    def test_mechanism_oof_uses_held_out_trajectory_models(self):
        a = scm.make_truth(91)
        train = scm.generate_split(a, 91, "train", 5)
        normal = scm.generate_normal_train(a, 91)
        normal = {key: value[:8] for key, value in normal.items()}
        banks, arrays, manifest = shared.fit_mechanism_banks(a, 91, train, normal)
        coverage = np.zeros(len(train["y"]), dtype=int)
        for fold in manifest["folds"]:
            fit = np.array(fold["fit_fault_rows"])
            hold = np.array(fold["heldout_fault_rows"])
            self.assertFalse(np.intersect1d(fit, hold).size)
            self.assertEqual(len(fit) + len(hold), len(train["y"]))
            coverage[hold] += 1
            for quality in ("clean", "perturbed"):
                mu = arrays[f"fold_member0_mu_{quality}"][fold["fold"]]
                var = arrays[f"fold_member0_var_{quality}"][fold["fold"]]
                np.testing.assert_array_equal(banks[quality]["oof_terms"][hold],
                                              core.likelihood_terms(train["x"][hold], mu, var))
        np.testing.assert_array_equal(coverage, 1)
        for quality in ("clean", "perturbed"):
            np.testing.assert_array_equal(banks[quality]["means"], arrays[f"mu_{quality}"][0])
            np.testing.assert_array_equal(banks[quality]["variances"], arrays[f"var_{quality}"][0])

    @unittest.skipUnless(HAS_SCIPY, "SciPy unavailable")
    def test_adaptive_amplitude_class_posterior_matches_independent_quad(self):
        from scipy.integrate import quad
        means = np.array([[0.8, 0.2, -0.1], [1.8, -0.4, 0.3]])
        covariance = np.array([[0.08, 0.01, 0.0], [0.01, 0.12, 0.02], [0.0, 0.02, 0.1]])
        oracle = shared.ConditionalOracle(means, covariance)
        observed = np.array([1.25, np.nan, np.nan])
        mask = np.array([True, False, False])
        _, weights, _ = oracle.posterior_components(observed, mask, 128)
        evidence = []
        for cls in range(2):
            def integrand(z):
                prior = np.exp(-0.5 * ((z - oracle.log_mean) / oracle.log_sd) ** 2) / oracle.log_sd
                likelihood = np.exp(-0.5 * (observed[0] - np.exp(z) * means[cls, 0]) ** 2 / covariance[0, 0])
                return prior * likelihood
            evidence.append(quad(integrand, -5, 5, epsabs=1e-12, epsrel=1e-12)[0])
        expected = np.asarray(evidence) / np.sum(evidence)
        np.testing.assert_allclose(weights.sum(axis=1), expected, rtol=1e-10, atol=1e-10)

    @unittest.skipUnless(HAS_SCIPY, "SciPy unavailable")
    def test_oracle_gaussian_amplitude_limit_matches_conditional_normal_quad(self):
        from scipy.integrate import quad
        from scipy.stats import norm
        means = np.array([[-0.8, -0.4], [0.8, 0.6]])
        covariance = np.array([[0.5, 0.2], [0.2, 0.7]])
        oracle = shared.ConditionalOracle(means, covariance, amplitude_log_sd=1e-8)
        obs, mask = np.array([0.3, np.nan]), np.array([True, False])
        diagnostic_variance = np.array([[0.8, 0.9], [0.8, 0.9]])
        q = np.log(np.array([0.4, 0.6]))
        actual, true_posterior = oracle.gains(q, obs, mask, means, diagnostic_variance, 64, 128)
        evidence = norm.pdf(obs[0], loc=means[:, 0], scale=np.sqrt(covariance[0, 0]))
        expected_posterior = evidence / evidence.sum()
        np.testing.assert_allclose(true_posterior, expected_posterior, rtol=1e-10, atol=1e-10)
        expected = 0.0
        variance = covariance[1, 1] - covariance[1, 0] ** 2 / covariance[0, 0]
        for cls in range(2):
            center = means[cls, 1] + covariance[1, 0] / covariance[0, 0] * (obs[0] - means[cls, 0])
            def integrand(value):
                ell = -0.5 * (np.log(2 * np.pi * diagnostic_variance[:, 1]) +
                              (value - means[:, 1]) ** 2 / diagnostic_variance[:, 1])
                gain = ell[cls] - core.logsumexp(q + ell, axis=0)
                return norm.pdf(value, center, np.sqrt(variance)) * gain
            expected += expected_posterior[cls] * quad(integrand, -12, 12, epsabs=1e-12)[0]
        self.assertAlmostEqual(actual[1], expected, places=9)
        self.assertTrue(np.isnan(actual[0]))

    @unittest.skipUnless(HAS_SCIPY, "SciPy unavailable")
    def test_oracle_conditions_on_observations_not_diagnostic_class_weights(self):
        means = np.array([[-1., -1.], [1., 1.]])
        oracle = shared.ConditionalOracle(means, np.eye(2) * 0.3)
        obs, mask = np.array([0.8, np.nan]), np.array([True, False])
        a, p1 = oracle.gains(np.log([0.99, 0.01]), obs, mask, means, np.ones((2, 2)), 64, 64)
        b, p2 = oracle.gains(np.log([0.01, 0.99]), obs, mask, means, np.ones((2, 2)), 64, 64)
        np.testing.assert_array_equal(p1, p2)
        self.assertGreater(p1[1], 0.95)
        self.assertGreater(abs(a[1] - b[1]), 0.1)
        with self.assertRaisesRegex(ValueError, "unread"):
            oracle.gains(np.log([0.5, 0.5]), np.array([0.8, 9.]), mask, means, np.ones((2, 2)))

    @unittest.skipUnless(HAS_SCIPY, "SciPy unavailable")
    def test_independent_random_importance_check_matches_quadrature(self):
        means = np.array([[-0.8, -0.2], [0.8, 0.6]])
        covariance = np.array([[0.5, 0.2], [0.2, 0.7]])
        oracle = shared.ConditionalOracle(means, covariance)
        obs, mask = np.array([0.3, np.nan]), np.array([True, False])
        variance = np.array([[0.8, 0.9], [0.8, 0.9]])
        q = np.log([0.4, 0.6])
        expected, _ = oracle.gains(q, obs, mask, means, variance, 128, 128)
        mc = oracle.monte_carlo_gain(q, obs, mask, means, variance, [1], seed=522, draws_per_class=32768)
        row = mc["channels"][0]
        self.assertLess(abs(expected[1] - row["estimate"]), 5 * row["standard_error"] + 0.005)

    @unittest.skipUnless(HAS_SCIPY, "SciPy unavailable")
    def test_plugin_identical_class_density_has_zero_information(self):
        means = np.array([[0.1, -0.4], [0.1, -0.4]])
        variance = np.array([[0.6, 1.2], [0.6, 1.2]])
        q = np.log([[0.9, 0.1], [0.3, 0.7]])
        mask = np.array([[False, False], [True, False]])
        result = shared.plugin_scores(q, mask, means, variance, 64)
        np.testing.assert_allclose(result[~mask], 0, atol=1e-12, rtol=0)
        self.assertTrue(np.isneginf(result[1, 0]))

    def test_run_cluster_bootstrap_identical_methods_has_zero_difference(self):
        rows = np.repeat(np.arange(8), 2)
        labels = np.repeat(np.arange(4), 2)
        regret = np.arange(16) / 20
        per_method = {method: {"regret": regret.copy()} for method in shared.METHODS}
        result = shared.bootstrap_regret(per_method, rows, labels, 71, draws=20)
        for value in result["comparisons"].values():
            self.assertEqual(value["mean_regret_reduction_baseline_minus_ccg"], 0)
            self.assertEqual(value["percentile_95_ci"], [0, 0])

    def test_standardized_controls_keep_native_likelihoods_and_hidden_nan(self):
        x = np.array([[10., 2., 5.], [14., 4., 5.], [18., 6., 5.]])
        means = np.array([[12., 3., 5.], [16., 5., 5.]])
        terms = np.arange(18.).reshape(3, 2, 3)
        bank = {"X": x, "means": means, "oof_terms": terms}
        observed = np.array([[14., np.nan, np.nan]])
        reference, obs, transformed_means, center, scale = shared.standardized_controls(bank, bank, observed)
        np.testing.assert_array_equal(center, x.mean(axis=0))
        np.testing.assert_allclose(reference["X"][:, :2].std(axis=0), 1)
        self.assertEqual(scale[2], 1)
        self.assertTrue(np.isnan(obs[0, 1:]).all())
        self.assertIs(reference["oof_terms"], terms)
        np.testing.assert_array_equal(transformed_means, (means - center) / scale)
        self.assertEqual(shared.KNN_K, 40)


if __name__ == "__main__":
    unittest.main(verbosity=2)
