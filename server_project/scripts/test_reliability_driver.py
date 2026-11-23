"""Synthetic-only end-to-end checks for the frozen reliability driver.

No file, real observation, or performance-tuning data is read. Q=8 is only
a small quadrature fixture for functional tests, never a research setting.
"""
from __future__ import annotations

import importlib.util
import unittest

import numpy as np

import reliability_core as core
import run_reliability_v1 as driver
from tep_baselines import evaluate_path, likelihood_terms, log_softmax


class ReliabilityDriverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(2026111809)
        cls.train_y = np.repeat(np.arange(28), 6)
        class_means = rng.normal(0, 0.35, size=(28, 41))
        raw = class_means[cls.train_y] + rng.normal(size=(len(cls.train_y), 41))
        cls.bank = core.build_reference_bank(raw, cls.train_y, n_folds=3, seed=503)
        cls.plugin = driver.plugin_bank(cls.bank, 8)
        cls.y = np.array([0, 9, 27])
        queries = class_means[cls.y] + rng.normal(size=(3, 41))
        cls.x = (queries - cls.bank["scaler_mean"]) / cls.bank["scaler_scale"]
        cls.ids = np.array([9001, 9002, 9003])
        cls.methods = ["ccg", *driver.BASELINES]
        cls.rolls = {}
        cls.logq = log_softmax(rng.normal(size=(3, 28)))
        cls.mask = np.zeros((3, 41), dtype=bool)
        cls.mask[1, [0, 5]] = True
        cls.mask[2, [1, 7, 9]] = True
        cls.obs = np.where(cls.mask, cls.x, np.nan)
        if importlib.util.find_spec("torch"):
            import torch
            torch.set_num_threads(2)

    def roll(self, method):
        if method not in self.rolls:
            self.rolls[method] = driver.rollout(
                self.x, self.y, self.ids, self.bank, self.plugin,
                method, 1.0, "cpu", knn_k=20)
        return self.rolls[method]

    def test_original_posterior_matches_existing_baseline_at_every_budget(self):
        actual = self.roll("posterior_mean_separation")
        terms = likelihood_terms(self.x, self.bank["means"], self.bank["variances"])
        expected = evaluate_path(terms, self.bank["means"], "posterior_mean_separation")
        for budget in [0, 1, 2, 4, 8, 16, 41]:
            with self.subTest(budget=budget):
                logp = (actual["logp_full41"] if budget == 41 else
                        actual["logp_states_0_to_16"][:, budget])
                np.testing.assert_allclose(logp, expected[budget][0], rtol=1e-10, atol=1e-9)
                if budget <= 16:
                    np.testing.assert_array_equal(actual["paths"][:, :budget], expected[budget][1])

    def test_all_nine_methods_have_valid_distinct_action_paths(self):
        self.assertEqual(len(self.methods), 9)
        self.assertEqual(len(set(self.methods)), 9)
        for method in self.methods:
            with self.subTest(method=method):
                roll = self.roll(method)
                self.assertEqual(roll["paths"].shape, (3, 41))
                np.testing.assert_array_equal(np.sort(roll["paths"], axis=1),
                                              np.broadcast_to(np.arange(41), (3, 41)))
                self.assertEqual(roll["logp_states_0_to_16"].shape, (3, 17, 28))
                self.assertTrue(np.isfinite(roll["logp_states_0_to_16"]).all())
                self.assertTrue(np.isfinite(roll["predicted_selected_gains"]).all())
                np.testing.assert_allclose(np.exp(roll["logp_states_0_to_16"]).sum(axis=2),
                                           1.0, rtol=1e-12, atol=1e-12)
                np.testing.assert_array_equal(roll["maxgain"], roll["predicted_selected_gains"])

    def test_all_methods_share_full_gaussian_endpoint(self):
        terms = likelihood_terms(self.x, self.bank["means"], self.bank["variances"])
        expected = log_softmax(terms.sum(axis=2) - np.log(28))
        for method in self.methods:
            with self.subTest(method=method):
                np.testing.assert_allclose(self.roll(method)["logp_full41"], expected,
                                           rtol=1e-10, atol=1e-9)

    def test_query_labels_and_row_identifiers_do_not_drive_actions(self):
        expected = self.roll("ccg")
        altered = driver.rollout(self.x, (self.y + 1) % 28, self.ids + 10000,
                                 self.bank, self.plugin, "ccg", 1.0, "cpu")
        np.testing.assert_array_equal(altered["paths"], expected["paths"])
        np.testing.assert_array_equal(altered["logp_states_0_to_16"], expected["logp_states_0_to_16"])
        np.testing.assert_array_equal(altered["logp_full41"], expected["logp_full41"])

    def test_knn_zero_context_is_uniform_all_reference_formula(self):
        reference = driver.insample_bank(self.bank)
        obs = np.full((3, 41), np.nan)
        mask = np.zeros_like(obs, dtype=bool)
        actual = driver.knn_empirical_scores(self.logq, obs, mask, reference, k=1)
        ell = reference["oof_terms"]
        true = ell[np.arange(len(ell)), reference["y"]]
        expected = np.stack([(true - core.logsumexp(
            self.logq[b][None, :, None] + ell, axis=1)).mean(axis=0) for b in range(3)])
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
        # k is ignored only at an empty context, where all references contribute.
        np.testing.assert_array_equal(actual, driver.knn_empirical_scores(
            self.logq, obs, mask, reference, k=40))

    def test_knn_nonempty_context_matches_explicit_neighbor_formula(self):
        reference = driver.insample_bank(self.bank)
        actual = driver.knn_empirical_scores(self.logq, self.obs, self.mask, reference, k=20)
        ell, labels = reference["oof_terms"], reference["y"]
        for b in (1, 2):
            distance = ((reference["X"][:, self.mask[b]] - self.obs[b, self.mask[b]]) ** 2).mean(axis=1)
            nearest = np.argsort(distance, kind="stable")[:20]
            truth = ell[nearest, labels[nearest]]
            denominator = core.logsumexp(self.logq[b][None, :, None] + ell[nearest], axis=1)
            expected = (truth - denominator).mean(axis=0)
            expected[self.mask[b]] = -np.inf
            np.testing.assert_allclose(actual[b], expected, rtol=1e-12, atol=1e-12)

    def test_knn_never_receives_hidden_values(self):
        reference = driver.insample_bank(self.bank)
        with self.assertRaisesRegex(ValueError, "unread"):
            driver.knn_empirical_scores(self.logq, self.x, self.mask, reference, k=20)
        expected = driver.knn_empirical_scores(self.logq, self.obs, self.mask, reference, k=20)
        changed = self.x.copy()
        changed[~self.mask] += 10000
        allowed = np.where(self.mask, changed, np.nan)
        np.testing.assert_array_equal(expected, driver.knn_empirical_scores(
            self.logq, allowed, self.mask, reference, k=20))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch unavailable")
    def test_knn_and_ccg_torch_match_numpy(self):
        import torch
        reference = driver.insample_bank(self.bank)
        devices = ["torch:cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])
        expected_knn = driver.knn_empirical_scores(self.logq, self.obs, self.mask, reference, k=20)
        expected_ccg = core.scores(self.logq, self.obs, self.mask, self.bank)
        for device in devices:
            with self.subTest(device=device):
                np.testing.assert_allclose(driver.knn_empirical_scores(
                    self.logq, self.obs, self.mask, reference, k=20, device=device),
                    expected_knn, rtol=1e-10, atol=1e-10)
                np.testing.assert_allclose(core.scores(self.logq, self.obs, self.mask,
                    self.bank, device=device), expected_ccg, rtol=1e-10, atol=1e-10)

    def test_identical_paired_bootstrap_is_exactly_zero(self):
        roll = self.roll("posterior_mean_separation")
        result = driver.paired_bootstrap(roll, {"same": roll})["comparisons"]["same"]
        self.assertEqual(result["bac_auc_difference"], 0.0)
        self.assertEqual(result["nll8_difference"], 0.0)
        self.assertEqual(result["bac_auc_95_percentile_ci"], [0.0, 0.0])
        self.assertEqual(result["nll8_95_percentile_ci"], [0.0, 0.0])

    def test_stopping_probe_uses_expected_number_of_already_read_features(self):
        gains = np.ones((3, 16))
        gains[:, 0] = -1.0  # Rule enforces at least one acquired channel.
        gains[0, 1] = -0.2
        gains[1, 4] = 0.0
        logp = np.full((3, 17, 28), -np.log(28))
        fixture = {"ys": np.array([0, 1, 2]), "maxgain": gains,
                   "logp_states_0_to_16": logp}
        actual = driver.stop_probe(fixture)
        self.assertEqual(actual["stop_budgets"], [1, 4, 16])
        self.assertEqual(actual["budget_counts"], {"1": 1, "4": 1, "16": 1})
        self.assertEqual(actual["budget_mean"], 7.0)
        self.assertAlmostEqual(actual["metrics"]["nll_all_28_classes"], np.log(28), places=13)


if __name__ == "__main__":
    unittest.main(verbosity=2)
