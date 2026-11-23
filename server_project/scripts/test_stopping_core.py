"""Meaningful source-isolation, residual-calibration and threshold-policy tests."""
import json
import unittest

import numpy as np

import reliability_stopping_core as stopping


class StoppingCoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(143)
        cls.labels = np.repeat(np.arange(3), 10)
        cls.ids = rng.permutation(np.arange(30)) + 1000
        raw = rng.normal(.2, .3, (30, 15))
        entropy = rng.uniform(0, 1, raw.shape)
        tv = rng.uniform(0, 1, raw.shape)
        budget = np.broadcast_to(np.arange(1, 16) / 41., raw.shape)
        gap = rng.uniform(0, .4, raw.shape)
        cls.features = np.stack([raw, gap, entropy, tv, budget], axis=2)
        cls.raw = raw
        cls.actual = raw - (.3 + .5 * entropy - .7 * tv + .08 * budget) + rng.normal(0, .02, raw.shape)
        cls.fit = stopping.fit_calibrator(cls.features, cls.raw, cls.actual, cls.labels, cls.ids)

    def test_online_observations_hide_unread_and_no_query_label(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(60, 41))
        bank = {"X": x, "y": np.repeat(np.arange(3), 20),
                "means": np.zeros((3, 41)), "variances": np.ones((3, 41)),
                "oof_terms": np.zeros((60, 3, 41))}
        mask = np.zeros((2, 41), bool)
        mask[:, [0, 4]] = True
        observed = np.where(mask, x[:2], np.nan)
        logq = np.log(np.array([[.7, .2, .1], [.2, .3, .5]]))
        scores = rng.normal(size=(2, 41))
        scores[mask] = -np.inf
        original_scores = scores.copy()
        result = stopping.winner_features(logq, observed, mask, bank, scores)
        np.testing.assert_array_equal(scores, original_scores)
        np.testing.assert_array_equal(result["winner"], scores.argmax(axis=1))
        np.testing.assert_array_equal(result["features"][:, 0], scores.max(axis=1))
        np.testing.assert_allclose(result["features"][:, 4], 2 / 41)
        hidden_changed = x[:2].copy()
        hidden_changed[~mask] = 1e12
        same = stopping.winner_features(logq, np.where(mask, hidden_changed, np.nan), mask, bank, scores)
        np.testing.assert_array_equal(same["features"], result["features"])
        exposed = observed.copy()
        exposed[~mask] = 999.
        with self.assertRaisesRegex(ValueError, "unobserved|unread|NaN"):
            stopping.winner_features(logq, exposed, mask, bank, scores)

    def test_folds_keep_whole_runs_and_are_input_order_invariant(self):
        folds = stopping.grouped_folds(self.labels, self.ids)
        order = np.random.default_rng(7).permutation(len(folds))
        reordered = stopping.grouped_folds(self.labels[order], self.ids[order])
        np.testing.assert_array_equal(reordered, folds[order])
        _, diagnostics, arrays = self.fit
        for record in diagnostics["fold_models"]:
            fit, held = np.array(record["fit_source_rows"]), np.array(record["heldout_source_rows"])
            self.assertFalse(set(fit) & set(held))
            self.assertEqual(set(fit) | set(held), set(range(30)))
            self.assertTrue(np.all(folds[held] == record["fold"]))
            self.assertEqual(record["model"]["fit_states"], len(fit) * 15)
        self.assertEqual(arrays["cv_predictions"].shape, (4, 30, 15))

    def test_fold_scales_and_rms_exclude_heldout_values(self):
        _, diagnostics, arrays = self.fit
        altered = self.features.copy()
        actual = self.actual.copy()
        held = arrays["fold_ids"] == 0
        altered[held, :, 0] += 10000
        altered[held, :, 1] += 10000
        actual[held] -= 50000
        _, changed, _ = stopping.fit_calibrator(altered, altered[:, :, 0], actual, self.labels, self.ids)
        original_models = [r["model"] for r in diagnostics["fold_models"] if r["fold"] == 0]
        changed_models = [r["model"] for r in changed["fold_models"] if r["fold"] == 0]
        self.assertEqual(original_models, changed_models)
        record = next(r for r in diagnostics["fold_models"] if r["fold"] == 0)
        fit = np.array(record["fit_source_rows"])
        weights = stopping.balanced_run_weights(self.labels[fit])
        expected_mean = np.sum(weights[:, None] * self.features[fit].mean(axis=1), axis=0)
        expected_rms = np.sqrt(np.sum(weights * np.mean(self.actual[fit] ** 2, axis=1)))
        np.testing.assert_allclose(record["model"]["feature_mean"], expected_mean, atol=1e-14)
        self.assertAlmostEqual(record["model"]["gain_scale"], expected_rms, places=14)

    def test_realized_winner_residual_direction_and_unpenalized_intercept(self):
        model, diagnostics, arrays = self.fit
        shifted_model, _, shifted = stopping.fit_calibrator(self.features, self.raw, self.actual + 2,
                                                            self.labels, self.ids)
        # Every individual fixed-lambda fold solution shifts by +2 in gain units.
        np.testing.assert_allclose(shifted["cv_predictions"], arrays["cv_predictions"] + 2, atol=2e-13)
        weights = stopping.balanced_run_weights(self.labels)
        residual_mean = np.sum(weights * np.mean(arrays["full_fit_scores"] - self.actual, axis=1))
        self.assertAlmostEqual(residual_mean, 0, places=13)
        self.assertLess(diagnostics["selected_oof_weighted_mse"], diagnostics["raw_weighted_mse"])
        np.testing.assert_array_equal(arrays["realized_winner_gain"], self.actual)
        self.assertEqual(model["feature_indices"], [0, 1, 2, 3, 4])
        json.dumps(model, allow_nan=False)
        json.dumps(diagnostics, allow_nan=False)

    def test_affine_ablation_and_negative_predictions_retained(self):
        model, _, arrays = stopping.fit_calibrator(self.features, self.raw, self.actual - 10,
                                                  self.labels, self.ids, mode="affine")
        self.assertEqual(model["feature_indices"], [0])
        self.assertEqual(len(model["slopes"]), 1)
        self.assertTrue(np.all(arrays["full_fit_scores"] < 0))
        changed = self.features.copy()
        changed[:, :, 2:4] = 0.
        np.testing.assert_array_equal(stopping.predict_calibrated(self.raw, changed, model), arrays["full_fit_scores"])

    def test_exact_cv_ties_choose_stronger_lambda_and_gain_floor(self):
        features = self.features.copy()
        features[:, :, 0] = 0.
        model, diagnostics, arrays = stopping.fit_calibrator(features, np.zeros_like(self.raw), np.zeros_like(self.actual),
                                                            self.labels, self.ids)
        self.assertEqual(diagnostics["oof_weighted_mse"], [0.] * 4)
        self.assertEqual(model["lambda"], 1.)
        self.assertEqual(model["gain_scale"], 1e-4)
        self.assertTrue(np.all(arrays["oof_scores"] == 0))

    def test_prefix_frontier_matches_brute_force_first_stop(self):
        scores = np.random.default_rng(51).integers(-3, 4, size=(11, 15)).astype(float)
        frontier = stopping.threshold_frontier(scores)
        self.assertEqual(frontier["expected_reads"][0], 16)
        for threshold, expected in zip(frontier["thresholds"][1:], frontier["expected_reads"][1:]):
            brute = []
            for row in scores:
                hits = np.flatnonzero(row <= threshold)
                brute.append(int(hits[0]) + 1 if len(hits) else 16)
            self.assertAlmostEqual(np.mean(brute), expected, places=13)
        for budget in (1, 4, 8, 12, 14, 16):
            policy = stopping.fit_budget_policy(scores, budget)
            self.assertAlmostEqual(stopping.apply_budget_policy(scores, policy)["expected_reads"].mean(), budget, places=12)
            json.dumps(policy, allow_nan=False)

    def test_threshold_mixture_is_once_per_run_and_handles_endpoints(self):
        scores = np.zeros((6, 15))
        policy = stopping.fit_budget_policy(scores, 8)
        applied = stopping.apply_budget_policy(scores, policy)
        self.assertAlmostEqual(policy["probability_high"], 8 / 15)
        np.testing.assert_array_equal(applied["read_count_low"], 16)
        np.testing.assert_array_equal(applied["read_count_high"], 1)
        np.testing.assert_allclose(applied["expected_reads"], 8)
        self.assertNotAlmostEqual(8, 1 / policy["probability_high"])  # Not per-step geometric stopping.
        for budget in (1, 16):
            endpoint = stopping.fit_budget_policy(scores, budget)
            np.testing.assert_array_equal(stopping.apply_budget_policy(scores, endpoint)["expected_reads"], budget)

    def test_policy_outcomes_mix_outcomes_not_posteriors(self):
        policy = stopping.fit_budget_policy(np.zeros((2, 15)), 8)
        applied = stopping.apply_budget_policy(np.zeros((2, 15)), policy)
        probabilities = np.full((2, 17, 2), .5)
        probabilities[:, 1] = [.9, .1]
        probabilities[:, 16] = [.2, .8]
        labels = np.array([0, 1])
        result = stopping.expected_policy_outcomes(np.log(probabilities), labels, applied)
        p = policy["probability_high"]
        np.testing.assert_allclose(result["expected_correct"], [p, 1-p])
        np.testing.assert_allclose(result["expected_nll"], [-(1-p)*np.log(.2)-p*np.log(.9),
                                                           -(1-p)*np.log(.8)-p*np.log(.1)])


if __name__ == "__main__":
    unittest.main()
