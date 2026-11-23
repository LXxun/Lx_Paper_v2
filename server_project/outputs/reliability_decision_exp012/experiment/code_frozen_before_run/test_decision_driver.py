"""Synthetic EXP-012 checks; no real study inputs or fitting are accessed."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

import reliability_core as core
import reliability_weight_core as weight
import reliability_decision_core as decision
import run_decision_exp012 as driver


class DecisionDriverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(812)
        y = np.repeat(np.arange(3), 24)
        centers = rng.normal(0, .4, (3, 41))
        x = centers[y] + rng.normal(size=(len(y), 41))
        folds = np.tile(np.arange(24) % 3, 3)
        mu, var, *_ = core._fit_gaussian(x, y, 3)
        oof = np.empty((len(y), 3, 41))
        for fold in range(3):
            keep = folds != fold
            a, b, *_ = core._fit_gaussian(x[keep], y[keep], 3)
            oof[~keep] = core.likelihood_terms(x[~keep], a, b)
        cls.bank = {"X": x, "y": y, "means": mu, "variances": var, "oof_terms": oof}
        shared = {"classes": 3, "dimensions": 41, "k": 40, "feature_names": weight.FEATURE_NAMES,
                  "feature_mean": [0.] * 7, "feature_scale": [1.] * 7}
        cls.model = {**shared, "joint_global_alpha": .4,
            "gates": {name: {"intercept": .1 * i, "slopes": [.02 * i] * 7} for i, name in enumerate(decision.GATES)}}
        cls.legacy = {**shared, "gate_intercept": -.1, "gate_slopes": [.03] * 7, "global_alpha": .3, "temperature": 1.2}
        cls.query_y = np.arange(3)
        cls.query_x = centers[cls.query_y] + rng.normal(size=(3, 41))
        cls.ids = np.arange(3) + 100
        cls.rolls = {}

    def roll(self, method):
        if method not in self.rolls:
            self.rolls[method] = driver.rollout(self.query_x, self.query_y, self.ids,
                self.bank, self.model, self.legacy, method, "cpu")
        return self.rolls[method]

    def test_q_matches_original_scores_and_sequential_updates(self):
        actual = self.roll("q")
        mask = np.zeros_like(self.query_x, bool)
        observed = np.full_like(self.query_x, np.nan)
        state = np.full((3, 3), -np.log(3))
        for t in range(16):
            lp = core.log_softmax(state)
            score = core.scores(lp, observed, mask, self.bank, bandwidth=.5, kappa=8)
            chosen = score.argmax(axis=1)
            np.testing.assert_array_equal(chosen, actual["paths"][:, t])
            np.testing.assert_allclose(lp, actual["logp_states_0_to_16"][:, t], atol=1e-10)
            np.testing.assert_allclose(score, actual["score_candidates"][:, t], atol=1e-10)
            rows = np.arange(3)
            x = self.query_x[rows, chosen]
            mu, var = self.bank["means"][:, chosen].T, self.bank["variances"][:, chosen].T
            state += -.5 * (np.log(2 * np.pi * var) + (x[:, None] - mu) ** 2 / var)
            observed[rows, chosen], mask[rows, chosen] = x, True

    def test_all_methods_share_full_endpoint_and_aligned_realized_gain(self):
        expected = core.log_softmax(core.likelihood_terms(self.query_x, self.bank["means"], self.bank["variances"]).sum(axis=2))
        for method in driver.METHODS:
            with self.subTest(method=method):
                roll = self.roll(method)
                np.testing.assert_allclose(roll["logp_full41"], expected, rtol=1e-10, atol=1e-9)
                np.testing.assert_array_equal(np.sort(roll["paths"], axis=1), np.broadcast_to(np.arange(41), (3, 41)))
                lp = roll["logp_states_0_to_16"]
                truth = lp[np.arange(3)[:, None], np.arange(17), self.query_y[:, None]]
                np.testing.assert_allclose(np.diff(truth, axis=1), roll["realized_selected_gains"], atol=1e-12)
                np.testing.assert_allclose(roll["score_candidates"].max(axis=2), roll["maxgain"], atol=1e-12)

    def test_labels_and_source_ids_cannot_change_acquisition(self):
        before = self.roll("joint_gate")
        after = driver.rollout(self.query_x, (self.query_y + 1) % 3, self.ids + 200,
                               self.bank, self.model, self.legacy, "joint_gate", "cpu")
        for key in ("paths", "logp_states_0_to_16", "score_candidates", "auxiliary_class_weights_0_to_15"):
            np.testing.assert_array_equal(before[key], after[key])

    def test_hidden_query_values_rejected_by_score_interface(self):
        logq = np.full((3, 3), -np.log(3))
        mask = np.zeros((3, 41), bool)
        with self.assertRaisesRegex(ValueError, "unread"):
            driver.all_weights(logq, self.query_x, mask, self.bank, self.model, self.legacy)

    @staticmethod
    def stopping_fixture():
        rng = np.random.default_rng(904)
        y = np.repeat(np.arange(3), 2)
        lp = core.log_softmax(rng.normal(size=(6 * 17, 3))).reshape(6, 17, 3)
        costs = np.array([1, 2, 4, 8, 15, 16])
        gains = np.ones((6, 16)); gains[:, 0] = -2
        for i, c in enumerate(costs):
            if c < 16:
                gains[i, c] = 0
        return {"ys": y, "logp_states_0_to_16": lp, "logp_full41": lp[:, 16], "maxgain": gains}, costs

    def test_stopping_boundaries_and_all_read16_degenerate_mixture(self):
        roll, costs = self.stopping_fixture()
        values, _, _ = driver.stop_values(roll)
        np.testing.assert_array_equal(values["cost"], costs)
        np.testing.assert_array_equal(values["nll"], -roll["logp_states_0_to_16"][np.arange(6), costs, roll["ys"]])
        indices, edges = driver.draw_runs(roll["ys"], repeats=43)
        for degenerate in (False, True):
            if degenerate:
                roll["maxgain"][:] = 1
            result, draws, _ = driver.tep_stopping({m: roll for m in driver.METHODS}, indices, edges)
            for entry in result["policies"]:
                if entry["kind"] == "own_exact_cost_mix":
                    np.testing.assert_array_equal(draws[entry["policy"] + "__own_stop_minus_cost"], 0)
                    self.assertEqual(entry["own_stop_minus_mix"]["cost"]["ci95"], [0, 0])
                    if degenerate:
                        for metric in ("bac", "nll", "cost"):
                            np.testing.assert_array_equal(draws[entry["policy"] + "__own_stop_minus_" + metric], 0)
            for body in result["comparisons"].values():
                for item in body.values():
                    self.assertEqual(item["mean"], 0)
                    self.assertEqual(item["ci95"], [0, 0])

    def test_identical_tep_trajectories_have_zero_paired_intervals(self):
        roll, _ = self.stopping_fixture()
        indices, edges = driver.draw_runs(roll["ys"], repeats=43)
        rows, _, paired, _ = driver.tep_metrics({m: roll for m in driver.METHODS}, indices, edges)
        self.assertEqual(len(rows), 8 * 18)
        for body in paired["comparisons"].values():
            for item in body.values():
                self.assertEqual(item["mean"], 0)
                self.assertEqual(item["ci95"], [0, 0])

    @staticmethod
    def scm_fixture():
        mask = np.zeros((8, 3), bool); mask[1:, 0] = True
        oracle = np.array([[.2, .1, -.1], [0, .4, .1], [0, -.3, -.2], [0, .4, -.2],
                           [0, -.1, -.2], [0, .3, .1], [0, .001, -.2], [0, -.2, -.1]])
        score = np.array([[-.1, -.2, -.3], [0, -.1, -.2], [0, .5, .4], [0, .1, .8],
                          [0, -.1, -.2], [0, .5, .1], [0, -.1, -.2], [0, 0, -.1]])
        oracle[mask] = np.nan; score[mask] = -np.inf
        truth = np.full((8, 2), .5)
        states = {"mask": mask, "oracle_gain": oracle, "true_conditional_class_posterior": truth}
        scores = {m: score.copy() for m in driver.SCM_METHODS}
        masses = {m: truth.copy() for m in driver.SCM_METHODS}
        return states, scores, masses

    def test_joint_stop_regret_distinguishes_wrong_stop_bad_continue_bad_action(self):
        states, scores, masses = self.scm_fixture()
        values, allowed = driver.scm_measurements(states, scores, masses)
        result = values[driver.PRIMARY]
        self.assertFalse(allowed[0]); self.assertTrue(np.isnan(result["stop_aware_regret"][0]))
        np.testing.assert_allclose(result["stop_aware_regret"][1:], [.4, .3, .6, 0, 0, .001, 0])
        np.testing.assert_array_equal(result["false_stop"][[1, 6]], 1)
        self.assertEqual(result["false_stop_robust"][6], 0)
        self.assertEqual(result["false_continue"][2], 1)
        self.assertEqual(result["false_continue"][3], 0)
        self.assertEqual(result["negative_continue"][3], 1)
        self.assertEqual(result["selected_negative_robust"][4], 1)
        self.assertEqual(result["negative_continue_robust"][4], 0)
        np.testing.assert_allclose(result["candidate_mse"], result["centered_mse"] + result["level_squared"])

    def test_scm_bootstrap_retains_both_states_and_conditional_denominator(self):
        states, scores, masses = self.scm_fixture()
        values, _ = driver.scm_measurements(states, scores, masses)
        source_y = np.array([0, 0, 1, 1]); rows = np.repeat(np.arange(4), 2); state_y = source_y[rows]
        indices = np.array([[0, 1, 2, 3], [0, 0, 2, 3], [1, 1, 3, 3]])
        edges = np.array([0, 2, 4])
        summary, paired, draws = driver.scm_bootstrap(values, rows, source_y, state_y, indices, edges)
        raw = values[driver.PRIMARY]["stop_aware_regret"]
        expected = np.array([np.mean([np.nanmean(raw[np.ravel(np.column_stack([sample[a:b]*2, sample[a:b]*2+1]))])
                                     for a, b in zip(edges[:-1], edges[1:])]) for sample in indices])
        np.testing.assert_allclose(draws[driver.PRIMARY + "__stop_aware_regret"], expected)
        self.assertAlmostEqual(summary[driver.PRIMARY]["stop_aware_regret"]["mean"], ((.4 + .3 + .6) / 3 + .001 / 4) / 2)
        for body in paired["comparisons"].values():
            for item in body.values():
                self.assertEqual(item["mean"], 0)
                self.assertEqual(item["ci95"], [0, 0])

    def test_source_gate_prevents_evaluation_before_training_lock(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "synthetic.json"
            path.write_text("{}", encoding="utf-8")
            sources = driver.Sources(folder)
            with self.assertRaisesRegex(RuntimeError, "before all training fits"):
                sources.json(path, "evaluation")
            sources.evaluation_allowed = True
            self.assertEqual(sources.json(path, "evaluation"), {})
            path.write_text('{"changed":true}', encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "changed"):
                sources.verify()


if __name__ == "__main__":
    unittest.main(verbosity=2)
