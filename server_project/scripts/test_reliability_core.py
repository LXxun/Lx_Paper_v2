"""Scientific integrity tests; all data here are synthetic, never TEP tuning."""
from __future__ import annotations

import importlib.util
import unittest

import numpy as np

from reliability_core import (build_reference_bank, likelihood_terms,
                              log_softmax, numpy_reference, scores, _fit_gaussian)


class ReliabilityCoreTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(503)
        self.y = np.repeat(np.arange(3), [7, 11, 9])
        self.x = rng.normal(size=(len(self.y), 5)) + self.y[:, None] * 0.7
        means, variances, _, _, _ = _fit_gaussian(self.x, self.y, 3)
        self.bank = {"X": self.x, "y": self.y, "means": means,
                     "variances": variances,
                     "oof_terms": likelihood_terms(self.x, means, variances)}
        self.query = rng.normal(size=(4, 5))
        self.mask = np.array([[0, 0, 0, 0, 0], [1, 0, 0, 0, 0],
                              [0, 1, 0, 1, 0], [1, 1, 0, 0, 1]], dtype=bool)
        self.obs = np.where(self.mask, self.query, np.nan)
        self.logq = log_softmax(rng.normal(size=(4, 3)))

    def test_vectorized_numpy_matches_literal_formula(self):
        for mode in ("global", "contextual"):
            for h, kappa in ((0.5, 0), (1, 8), (2, 8)):
                expected = numpy_reference(self.logq, self.obs, self.mask, self.bank, mode, h, kappa)
                actual = scores(self.logq, self.obs, self.mask, self.bank, mode, h, kappa, batch_size=2)
                np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)

    def test_unread_query_features_are_not_available(self):
        original = scores(self.logq, self.obs, self.mask, self.bank)
        hidden_changed = self.query.copy()
        hidden_changed[~self.mask] += 1e6
        safe_obs = np.where(self.mask, hidden_changed, np.nan)
        np.testing.assert_array_equal(original, scores(self.logq, safe_obs, self.mask, self.bank))
        with self.assertRaisesRegex(ValueError, "unread"):
            scores(self.logq, hidden_changed, self.mask, self.bank)

    def test_no_context_equals_global_and_ess_is_class_count(self):
        mask = np.zeros_like(self.mask)
        obs = np.full_like(self.obs, np.nan)
        contextual, diagnostic = scores(self.logq, obs, mask, self.bank, return_diagnostics=True)
        global_score = scores(self.logq, obs, mask, self.bank, mode="global")
        np.testing.assert_allclose(contextual, global_score, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(diagnostic["class_ess"], np.broadcast_to([7, 11, 9], (4, 3)))

    def test_class_weighting_unchanged_by_duplicating_one_class(self):
        # Empirical class frequencies must not silently replace q's class mass.
        duplicate = np.flatnonzero(self.y == 1)
        take = np.concatenate([np.arange(len(self.y)), duplicate])
        bank = dict(self.bank)
        for key in ("X", "y", "oof_terms"):
            bank[key] = self.bank[key][take]
        a = scores(self.logq, self.obs, self.mask, self.bank, mode="global")
        b = scores(self.logq, self.obs, self.mask, bank, mode="global")
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12)

    def test_full_acquisition_has_no_remaining_action(self):
        mask = np.ones_like(self.mask)
        actual = scores(self.logq, self.query, mask, self.bank)
        self.assertTrue(np.isneginf(actual).all())
        terms = likelihood_terms(self.query, self.bank["means"], self.bank["variances"])
        forward = log_softmax(terms.sum(axis=2))
        reverse = log_softmax(terms[:, :, ::-1].sum(axis=2))
        np.testing.assert_allclose(forward, reverse, rtol=1e-12, atol=1e-12)

    def test_class_independent_density_constants_cancel(self):
        # Fold-specific scaler Jacobians are constant across candidate classes.
        altered = dict(self.bank)
        offset = np.arange(len(self.y) * 5).reshape(len(self.y), 1, 5) * 0.03
        altered["oof_terms"] = self.bank["oof_terms"] + offset
        a = scores(self.logq, self.obs, self.mask, self.bank)
        b = scores(self.logq, self.obs, self.mask, altered)
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12)

    def test_misleading_evidence_retains_negative_expected_gain(self):
        y = np.array([0, 0, 1, 1])
        ell = np.zeros((4, 2, 1))
        ell[np.arange(4), y, 0] = -2.0
        bank = {"X": np.zeros((4, 1)), "y": y, "oof_terms": ell,
                "variances": np.ones((2, 1))}
        value = scores(np.log([[0.5, 0.5]]), np.array([[np.nan]]),
                       np.array([[False]]), bank)
        self.assertLess(float(value[0, 0]), 0.0)
        expected = -2 - np.log(0.5 * np.exp(-2) + 0.5)
        self.assertAlmostEqual(float(value[0, 0]), expected, places=13)

    @unittest.skipUnless(importlib.util.find_spec("sklearn"), "scikit-learn unavailable")
    def test_crossfit_coverage_exclusion_and_scaler_isolation(self):
        from sklearn.preprocessing import StandardScaler
        bank = build_reference_bank(self.x, self.y, n_folds=3, seed=71)
        coverage = np.zeros(len(self.y), dtype=int)
        for fold in bank["fold_manifest"]:
            train = np.asarray(fold["fit_indices"])
            hold = np.asarray(fold["heldout_indices"])
            self.assertEqual(len(np.intersect1d(train, hold)), 0)
            self.assertEqual(len(train) + len(hold), len(self.y))
            coverage[hold] += 1
            scaler = StandardScaler().fit(self.x[train])
            np.testing.assert_array_equal(fold["scaler_mean"], scaler.mean_)
            means, var, _, _, _ = _fit_gaussian(scaler.transform(self.x[train]), self.y[train], 3)
            expected = likelihood_terms(scaler.transform(self.x[hold]), means, var)
            np.testing.assert_allclose(bank["oof_terms"][hold], expected, rtol=0, atol=0)
            self.assertTrue(np.all(bank["fold_ids"][hold] == fold["fold"]))
        np.testing.assert_array_equal(coverage, 1)
        self.assertEqual(bank["X"].shape[0], len(self.y))

    @unittest.skipUnless(importlib.util.find_spec("sklearn"), "scikit-learn unavailable")
    def test_full_gaussian_is_existing_28_class_baseline(self):
        from sklearn.preprocessing import StandardScaler
        from tep_baselines import fit_gaussian
        rng = np.random.default_rng(79)
        y = np.repeat(np.arange(28), 6)
        x = rng.normal(size=(len(y), 4))
        bank = build_reference_bank(x, y, n_folds=3)
        expected = fit_gaussian(StandardScaler().fit_transform(x), y)
        for key, value in zip(("means", "variances", "variance_floor", "fisher", "fixed_order"), expected):
            np.testing.assert_array_equal(bank[key], value)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch unavailable")
    def test_torch_matches_numpy_and_replaced_terms_invalidate_cache(self):
        import torch
        devices = ["torch:cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])
        for device in devices:
            for mode in ("global", "contextual"):
                expected = numpy_reference(self.logq, self.obs, self.mask, self.bank, mode)
                actual = scores(self.logq, self.obs, self.mask, self.bank, mode, device=device, batch_size=2)
                np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)
            altered = dict(self.bank)
            altered["oof_terms"] = self.bank["oof_terms"].copy()
            altered["oof_terms"][:, 0, :] += 0.25
            expected = numpy_reference(self.logq, self.obs, self.mask, altered)
            actual = scores(self.logq, self.obs, self.mask, altered, device=device)
            np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)


if __name__ == "__main__":
    unittest.main(verbosity=2)
