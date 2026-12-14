"""Synthetic scientific checks for fixed-denominator outer-weight correction."""
from __future__ import annotations

import importlib.util
import unittest

import numpy as np

import reliability_core as v1
import reliability_weight_core as v2


class ReliabilityWeightCoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(713)
        cls.y = np.repeat(np.arange(3), [18, 24, 30])
        cls.x = rng.normal(size=(len(cls.y), 5)) + 0.7 * cls.y[:, None]
        cls.folds = np.concatenate([np.arange(count) % 3 for count in [18, 24, 30]])
        means, var, _, _, _ = v1._fit_gaussian(cls.x, cls.y, 3)
        terms = np.empty((len(cls.y), 3, 5))
        for fold in range(3):
            selected = cls.folds != fold
            mu, vv, _, _, _ = v1._fit_gaussian(cls.x[selected], cls.y[selected], 3)
            terms[~selected] = v1.likelihood_terms(cls.x[~selected], mu, vv)
        cls.bank = {"X": cls.x, "y": cls.y, "means": means, "variances": var, "oof_terms": terms}
        cls.query = rng.normal(size=(4, 5))
        cls.mask = np.array([[0, 0, 0, 0, 0], [1, 0, 0, 0, 0],
                            [1, 0, 1, 0, 0], [1, 1, 1, 1, 1]], dtype=bool)
        cls.obs = np.where(cls.mask, cls.query, np.nan)
        cls.logq = v1.log_softmax(rng.normal(size=(4, 3)))

    def test_q_outer_weight_reproduces_v1(self):
        table = v2.class_conditional_gains(self.logq, self.obs, self.mask, self.bank)
        result = v2.weighted_scores(table, np.exp(self.logq), self.mask)
        expected = v1.scores(self.logq, self.obs, self.mask, self.bank, bandwidth=0.5, kappa=8)
        np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)
        self.assertTrue(np.all(table[np.broadcast_to(self.mask[:, None, :], table.shape)] == 0))

    def test_diagnostic_denominator_stays_q_when_outer_weights_change(self):
        # Empty-state within-class weights are uniform, giving a literal check.
        q = np.log(np.array([[0.8, 0.15, 0.05]]))
        outer = np.array([[0.05, 0.15, 0.8]])
        mask = np.zeros((1, 5), dtype=bool)
        obs = np.full((1, 5), np.nan)
        table = v2.class_conditional_gains(q, obs, mask, self.bank)
        actual = v2.weighted_scores(table, outer, mask)[0]
        expected = np.zeros(5)
        ell = self.bank["oof_terms"]
        for cls in range(3):
            rows = self.y == cls
            denominator = v1.logsumexp(q[0][None, :, None] + ell[rows], axis=1)
            expected += outer[0, cls] * (ell[rows, cls, :] - denominator).mean(axis=0)
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
        wrong = v2.weighted_scores(v2.class_conditional_gains(np.log(outer), obs, mask, self.bank), outer, mask)[0]
        self.assertGreater(np.max(np.abs(actual - wrong)), 0.1)

    def test_hidden_query_values_are_rejected_and_do_not_change_scores(self):
        with self.assertRaisesRegex(ValueError, "unread"):
            v2.class_conditional_gains(self.logq, self.query, self.mask, self.bank)
        with self.assertRaisesRegex(ValueError, "unread"):
            v2.neighbor_posterior(self.query, self.mask, self.x, self.y)
        changed = self.query.copy()
        changed[~self.mask] += 1e5
        allowed = np.where(self.mask, changed, np.nan)
        np.testing.assert_array_equal(v2.class_conditional_gains(self.logq, allowed, self.mask, self.bank),
                                      v2.class_conditional_gains(self.logq, self.obs, self.mask, self.bank))

    def test_prior_correction_and_pseudocount_have_fixed_total_mass(self):
        x = np.concatenate([np.arange(4.), np.arange(100., 108.)])[:, None]
        y = np.repeat([0, 1], [4, 8])
        obs, mask = np.array([[1.0]]), np.array([[True]])
        all_reference = v2.neighbor_posterior(obs, mask, x, y, k=len(x))
        np.testing.assert_allclose(all_reference, [[0.5, 0.5]], rtol=0, atol=1e-15)
        local = v2.neighbor_posterior(obs, mask, x, y, k=3)
        np.testing.assert_allclose(local, [[0.875, 0.125]], rtol=0, atol=1e-15)

    def test_empty_context_is_uniform_without_neighbor_lookup(self):
        obs = np.full((2, 5), np.nan)
        mask = np.zeros_like(obs, dtype=bool)
        p, audit = v2.neighbor_posterior(obs, mask, self.x, self.y, return_diagnostics=True)
        np.testing.assert_array_equal(p, np.full((2, 3), 1 / 3))
        np.testing.assert_array_equal(audit["effective_k"], 0)
        np.testing.assert_array_equal(audit["neighbor_indices"], -1)
        np.testing.assert_array_equal(audit["mean_squared_distance"], 0)

    def test_entire_reference_fold_and_its_scaler_are_excluded(self):
        obs = self.x[:3].copy()
        mask = np.ones_like(obs, dtype=bool)
        p, audit = v2.neighbor_posterior(obs, mask, self.x, self.y,
            reference_fold_ids=self.folds, query_fold_ids=self.folds[:3], return_diagnostics=True)
        for row in range(3):
            pool = self.folds != self.folds[row]
            neighbors = audit["neighbor_indices"][row]
            neighbors = neighbors[neighbors >= 0]
            self.assertTrue(np.all(self.folds[neighbors] != self.folds[row]))
            self.assertNotIn(row, neighbors)
            np.testing.assert_array_equal(audit["reference_mean"][row], self.x[pool].mean(axis=0))
            np.testing.assert_array_equal(audit["reference_scale"][row], self.x[pool].std(axis=0))
        np.testing.assert_allclose(p.sum(axis=1), 1, rtol=0, atol=1e-15)

    def test_oof_state_pool_has_expected_masks_labels_and_balancing(self):
        pool = v2.training_state_pool(self.bank, self.folds, seed=27)
        np.testing.assert_array_equal(np.unique(pool["budget"]), [0, 1, 2, 4])
        np.testing.assert_array_equal(pool["budget"], pool["mask"].sum(axis=1))
        np.testing.assert_array_equal(pool["labels"], self.y[pool["source_row"]])
        np.testing.assert_array_equal(pool["fold_id"], self.folds[pool["source_row"]])
        expected = v1.log_softmax((self.bank["oof_terms"][pool["source_row"]] * pool["mask"][:, None]).sum(axis=2))
        np.testing.assert_allclose(pool["logq"], expected, rtol=1e-12, atol=1e-12)
        for cls in range(3):
            self.assertAlmostEqual(pool["training_weight"][pool["labels"] == cls].sum(), 1 / 3, places=14)
        for row in range(len(self.x)):
            weight = pool["training_weight"][pool["source_row"] == row].sum()
            self.assertAlmostEqual(weight, 1 / (3 * np.sum(self.y == self.y[row])), places=14)
        for row, indices in enumerate(pool["neighbor_indices"]):
            valid = indices[indices >= 0]
            self.assertTrue(np.all(self.folds[valid] != pool["fold_id"][row]))
        replay = v2.training_state_pool(self.bank, self.folds, seed=27)
        np.testing.assert_array_equal(pool["mask"], replay["mask"])

    def test_gate_analytic_gradient_matches_finite_difference(self):
        rng = np.random.default_rng(731)
        features = rng.normal(size=(19, 7))
        theta = rng.normal(size=8)
        logq_y = -rng.uniform(0.05, 8, size=19)
        logq_y[0] = -1000  # Stable gradient when the classifier is badly wrong.
        logr_y = -rng.uniform(0.05, 4, size=19)
        weights = rng.uniform(size=19)
        weights /= weights.sum()
        _, gradient = v2.gate_objective(theta, features, logq_y, logr_y, weights)
        numerical = np.zeros_like(theta)
        epsilon = 1e-6
        for i in range(len(theta)):
            delta = np.zeros_like(theta)
            delta[i] = epsilon
            hi = v2.gate_objective(theta + delta, features, logq_y, logr_y, weights)[0]
            lo = v2.gate_objective(theta - delta, features, logq_y, logr_y, weights)[0]
            numerical[i] = (hi - lo) / (2 * epsilon)
        np.testing.assert_allclose(gradient, numerical, rtol=1e-6, atol=1e-8)
        _, no_penalty = v2.gate_objective(theta, features, logq_y, logr_y, weights, slope_l2=0)
        self.assertAlmostEqual(gradient[0], no_penalty[0], places=14)

    def test_mixture_endpoints_and_temperature_one(self):
        model = {"classes": 3, "dimensions": 5, "feature_names": v2.FEATURE_NAMES, "k": 40,
                 "feature_mean": np.zeros(7).tolist(), "feature_scale": np.ones(7).tolist(),
                 "gate_slopes": np.zeros(7).tolist(), "temperature": 1.0,
                 "gate_intercept": -1000., "global_alpha": 0.0}
        output = v2.outer_weights(self.logq, self.obs, self.mask, self.bank, model)
        for method in ("global", "temperature", "gate"):
            np.testing.assert_array_equal(output["weights"][method], output["weights"]["q"])
        model["gate_intercept"], model["global_alpha"] = 1000., 1.0
        output = v2.outer_weights(self.logq, self.obs, self.mask, self.bank, model)
        np.testing.assert_array_equal(output["weights"]["global"], output["weights"]["neighbor"])
        np.testing.assert_array_equal(output["weights"]["gate"], output["weights"]["neighbor"])
        for value in output["weights"].values():
            np.testing.assert_allclose(value.sum(axis=1), 1, rtol=1e-14, atol=1e-14)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch unavailable")
    def test_torch_conditional_table_matches_numpy_and_v1(self):
        import torch
        torch.set_num_threads(2)
        expected = v2.class_conditional_gains(self.logq, self.obs, self.mask, self.bank)
        for device in ["torch:cpu"] + (["cuda:0"] if torch.cuda.is_available() else []):
            actual = v2.class_conditional_gains(self.logq, self.obs, self.mask, self.bank, device=device, batch_size=2)
            np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)
            score = v2.weighted_scores(actual, np.exp(self.logq), self.mask)
            original = v1.scores(self.logq, self.obs, self.mask, self.bank, bandwidth=0.5, device=device)
            np.testing.assert_allclose(score, original, rtol=1e-10, atol=1e-10)

    @unittest.skipUnless(importlib.util.find_spec("scipy"), "SciPy unavailable")
    def test_calibrator_optimizers_preserve_endpoints_and_improve_objective(self):
        import json
        model, states = v2.fit_calibrator(self.bank, self.folds, seed=35)
        json.dumps(model, allow_nan=False)
        self.assertTrue(all(isinstance(value, np.ndarray) for value in states.values()))
        self.assertTrue(0.25 <= model["temperature"] <= 8)
        self.assertTrue(0 <= model["global_alpha"] <= 1)
        opt = model["optimization"]
        self.assertLessEqual(opt["temperature"]["training_nll"], opt["q_training_nll"] + 1e-12)
        self.assertLessEqual(opt["global"]["training_nll"], min(opt["q_training_nll"], opt["neighbor_training_nll"]) + 1e-12)
        self.assertLessEqual(opt["gate"]["final_objective"], opt["gate"]["initial_objective"] + 1e-10)
        self.assertLessEqual(opt["gate"]["iterations"], 500)
        output = v2.outer_weights(self.logq, self.obs, self.mask, self.bank, model)
        self.assertTrue(np.isfinite(output["weights"]["gate"]).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)
