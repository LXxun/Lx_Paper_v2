"""Small synthetic C=3,D=41 regressions for the v2 TEP driver.

No real data or fitted research artifacts are accessed. The handcrafted
stopping fixture has varying per-run budgets, including boundary budgets.
"""
from __future__ import annotations

import unittest

import numpy as np

import reliability_core as core
import reliability_weight_core as weight
import run_reliability_v1 as v1
import run_weight_tep_v2 as driver
import compare_stopping_matched_cost as stopping


class WeightTEPDriverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(722)
        y = np.repeat(np.arange(3), 24)
        class_means = rng.normal(0, 0.2, size=(3, 41))
        x = class_means[y] + rng.normal(size=(len(y), 41))
        folds = np.tile(np.arange(24) % 3, 3)
        means, variance, _, _, _ = core._fit_gaussian(x, y, 3)
        oof = np.empty((len(y), 3, 41))
        for fold in range(3):
            fit = folds != fold
            mu, var, _, _, _ = core._fit_gaussian(x[fit], y[fit], 3)
            oof[~fit] = core.likelihood_terms(x[~fit], mu, var)
        cls.bank = {"X": x, "y": y, "means": means, "variances": variance, "oof_terms": oof}
        cls.model = {"classes": 3, "dimensions": 41, "feature_names": weight.FEATURE_NAMES, "k": 40,
                     "feature_mean": [0.] * 7, "feature_scale": [1.] * 7,
                     "gate_intercept": 0.2, "gate_slopes": [0.1, -0.2, 0.1, 0.3, -0.1, 0.1, 0.05],
                     "global_alpha": 0.35, "temperature": 1.4}
        cls.query_y = np.array([0, 1, 2])
        cls.query_x = class_means[cls.query_y] + rng.normal(size=(3, 41))
        cls.ids = np.arange(3) + 101
        cls.rolls = {}

    def roll(self, method):
        if method not in self.rolls:
            self.rolls[method] = driver.rollout(self.query_x, self.query_y, self.ids,
                self.bank, self.model, method, "cpu")
        return self.rolls[method]

    def test_q_paths_and_posteriors_reproduce_frozen_v1_ccg(self):
        actual = self.roll("q")
        expected = v1.rollout(self.query_x, self.query_y, self.ids, self.bank,
                              None, "ccg", 0.5, "cpu", knn_k=40)
        np.testing.assert_array_equal(actual["paths"], expected["paths"])
        np.testing.assert_allclose(actual["logp_states_0_to_16"], expected["logp_states_0_to_16"], rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(actual["logp_full41"], expected["logp_full41"], rtol=1e-10, atol=1e-9)
        self.assertLess(float(actual["q_identity_max_absolute_error"]), 1e-10)

    def test_all_outer_methods_have_same_gaussian_full_endpoint(self):
        expected = core.log_softmax(core.likelihood_terms(
            self.query_x, self.bank["means"], self.bank["variances"]).sum(axis=2))
        for method in driver.METHODS:
            with self.subTest(method=method):
                roll = self.roll(method)
                np.testing.assert_allclose(roll["logp_full41"], expected, rtol=1e-10, atol=1e-9)
                np.testing.assert_array_equal(np.sort(roll["paths"], axis=1),
                                              np.broadcast_to(np.arange(41), (3, 41)))
                np.testing.assert_allclose(roll["auxiliary_class_weights_0_to_15"].sum(axis=2), 1, rtol=1e-12, atol=1e-12)

    def test_query_labels_and_source_ids_never_affect_acquisition(self):
        expected = self.roll("gate")
        actual = driver.rollout(self.query_x, (self.query_y + 1) % 3, self.ids + 1000,
                                 self.bank, self.model, "gate", "cpu")
        np.testing.assert_array_equal(actual["paths"], expected["paths"])
        np.testing.assert_array_equal(actual["logp_states_0_to_16"], expected["logp_states_0_to_16"])
        np.testing.assert_array_equal(actual["auxiliary_class_weights_0_to_15"], expected["auxiliary_class_weights_0_to_15"])

    def test_realized_gain_indices_match_already_acquired_count(self):
        roll = self.roll("gate")
        lp = roll["logp_states_0_to_16"]
        truth_logp = lp[np.arange(3)[:, None], np.arange(17)[None, :], self.query_y[:, None]]
        np.testing.assert_allclose(np.diff(truth_logp, axis=1), roll["realized_selected_gains"], rtol=1e-12, atol=1e-12)

    @staticmethod
    def stopping_fixture():
        rng = np.random.default_rng(73)
        y = np.repeat(np.arange(3), 2)
        logits = rng.normal(size=(6, 17, 3))
        lp = core.log_softmax(logits.reshape(-1, 3)).reshape(6, 17, 3)
        costs = np.array([1, 2, 4, 8, 15, 16])
        gains = np.ones((6, 16))
        gains[:, 0] = -3  # The prespecified rule requires one initial reading.
        for row, cost in enumerate(costs):
            if cost < 16:
                gains[row, cost] = 0
        return {"ys": y, "logp_states_0_to_16": lp, "maxgain": gains}, costs

    def test_stopping_indices_recover_known_read_budgets(self):
        roll, costs = self.stopping_fixture()
        values, _ = driver.stop_values(roll)
        np.testing.assert_array_equal(values["cost"], costs)
        expected = -roll["logp_states_0_to_16"][np.arange(6), costs, roll["ys"]]
        np.testing.assert_array_equal(values["nll"], expected)

    def test_exact_cost_difference_is_zero_in_every_bootstrap_draw(self):
        fixture, costs = self.stopping_fixture()
        rolls = {method: fixture for method in driver.METHODS}
        lock = {method: stopping.mixture(13.25) for method in driver.METHODS}
        result, draws, _ = driver.stopping(rolls, lock)
        self.assertAlmostEqual(result["gate_stop"]["cost"], costs.mean(), places=14)
        matches = [row for row in result["policies"] if row["kind"] == "exact_cost_mix"]
        self.assertEqual(len(matches), 2)
        for row in matches:
            self.assertEqual(row["gate_minus_policy"]["cost"]["difference"], 0)
            self.assertEqual(row["gate_minus_policy"]["cost"]["ci95"], [0, 0])
            np.testing.assert_array_equal(draws[row["policy"] + "__cost"], 0)
        own = next(row for row in result["policies"] if row["policy"] == "gate_tau0")
        for metric in ("bac", "nll", "cost"):
            self.assertEqual(own["gate_minus_policy"][metric]["difference"], 0)
            self.assertEqual(own["gate_minus_policy"][metric]["ci95"], [0, 0])

    def test_identical_rollout_paired_bootstrap_is_zero(self):
        fixture, _ = self.stopping_fixture()
        result, draws = driver.paired({"gate": fixture, "q": fixture})
        for value in result["comparisons"]["q"].values():
            self.assertEqual(value["difference"], 0)
            self.assertEqual(value["ci95"], [0, 0])
        for value in draws.values():
            np.testing.assert_array_equal(value, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
