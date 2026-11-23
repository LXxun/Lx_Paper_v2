"""Synthetic EXP-014 cost-matching, identity and pre-evaluation gate checks."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

import run_stopping_exp014 as driver


class StoppingDriverTests(unittest.TestCase):
    @staticmethod
    def records():
        prior = [{"fault_id": f, "run_id": r, "seed": 1000 * f + r}
                 for f in range(1, 29) for r in range(1, 121)]
        current = [{"fault_id": f, "run_id": r, "seed": 1000 * f + r, "status": "included", "mode": 1,
                    "magnitude_percent": 100, "raw_row_interval_zero_based": [600, 700],
                    "measurement_column_indices_zero_based": list(range(1, 42))}
                   for f in range(1, 29) for r in range(121, 141)]
        protocol = {"fault_ids": list(range(1, 29)), "requested_run_ids_per_fault": list(range(121, 141)),
                    "mode": 1, "magnitude_percent": 100, "window_zero_based_rows": [600, 700],
                    "columns_zero_based": list(range(1, 42))}
        return prior, current, protocol, {"all_requested_runs_accounted_for": True}

    def test_fixed_request_exclusions_and_seed_disjointness(self):
        prior, current, protocol, extraction = self.records()
        current[0].update(status="excluded", reason="nonfinite_fixed_window_values")
        accepted, audit = driver.audit_tep_records(prior, current, protocol, extraction)
        self.assertEqual(len(accepted), 559)
        self.assertEqual(audit["prior_records"], 3360)
        self.assertEqual(audit["counts_by_fault"][1], 19)
        current[0]["seed"] = prior[0]["seed"]
        with self.assertRaisesRegex(ValueError, "collision"):
            driver.audit_tep_records(prior, current, protocol, extraction)

    def test_missing_class_or_replaced_request_rejected(self):
        prior, current, protocol, extraction = self.records()
        for row in current[:20]:
            row.update(status="excluded", reason="run_ended_before_complete_fixed_window")
        with self.assertRaisesRegex(ValueError, "no complete"):
            driver.audit_tep_records(prior, current, protocol, extraction)
        current[0]["run_id"] = 141
        with self.assertRaisesRegex(ValueError, "fixed 560"):
            driver.audit_tep_records(prior, current, protocol, extraction)

    def test_stable_cost_only_bracketing(self):
        self.assertEqual(driver.bracket_cost([16, 8, 1, 8, 12], 8), (1, 1, 0.))
        self.assertEqual(driver.bracket_cost([16, 8, 1, 8, 12], 10), (1, 4, .5))
        self.assertEqual(driver.bracket_cost([1, 16], 1), (0, 0, 0.))
        self.assertEqual(driver.bracket_cost([1, 16], 16), (1, 1, 0.))
        with self.assertRaisesRegex(ValueError, "cover"):
            driver.bracket_cost([4, 8], 12)

    def test_development_hull_uses_all_fixed_budgets_and_endpoints(self):
        hull = driver.lower_hull([1, 2, 3, 4], [4, 3.8, 2, 1.8])
        self.assertEqual(hull["vertices"], [1, 3, 4])
        straight = driver.lower_hull([1, 2, 3], [3, 2, 1])
        self.assertEqual(straight["vertices"], [1, 3])

    def test_noise_is_source_stable_shared_direction(self):
        seeds = np.asarray([10, 2 ** 63 + 17, 900], np.uint64)
        a = driver.noise_directions(seeds)
        b = driver.noise_directions(seeds[::-1])[::-1]
        np.testing.assert_array_equal(a, b)
        np.testing.assert_allclose(.1 * a, 2 * (.05 * a), rtol=0, atol=0)
        self.assertFalse(np.array_equal(a[0], a[1]))

    def test_expected_loss_mix_does_not_mix_probabilities(self):
        p = np.full((2, 17, 2), .5)
        p[:, 1] = [.9, .1]
        p[:, 16] = [.2, .8]
        roll = {"ys": np.array([0, 1]), "logp_states_0_to_16": np.log(p)}
        out, applied = driver.outcome_from_counts(roll, [16, 16], [1, 1], .25)
        expected = .75 * -np.log([.2, .8]) + .25 * -np.log([.9, .1])
        np.testing.assert_allclose(out["nll"], expected)
        np.testing.assert_array_equal(out["bac"], [.25, .75])
        np.testing.assert_array_equal(out["cost"], [12.25, 12.25])
        self.assertFalse(np.allclose(out["nll"], -np.log(.75 * np.array([.2, .8]) + .25 * np.array([.9, .1]))))

    def test_matching_rematches_each_draw_and_ignores_losses(self):
        y = np.array([0, 0, 1, 1])
        indices = np.array([[0, 0, 2, 2], [1, 1, 3, 3], [0, 1, 2, 3]])
        edges = np.array([0, 2, 4])
        values = {"a": {"cost": np.ones(4), "bac": np.array([0., 1., 0., 1.]), "nll": np.array([2., 1., 4., 3.])},
                  "b": {"cost": np.array([7., 12., 8., 13.]), "bac": np.array([1., 1., 0., 1.]), "nll": np.ones(4)},
                  "c": {"cost": np.full(4, 16.), "bac": np.ones(4), "nll": np.zeros(4)}}
        target = {"cost": np.array([6., 13., 7., 14.]), "bac": np.ones(4), "nll": np.ones(4)}
        mixed, point, draws, spec, choice = driver.match_cost(values, ["a", "b", "c"], target, y, indices, edges)
        self.assertTrue(np.any(choice["low_index"] != choice["low_index"][0]))
        for i, sampled in enumerate(indices):
            low, high, p = driver.bracket_cost([values[k]["cost"][sampled].mean() for k in ("a", "b", "c")],
                                              target["cost"][sampled].mean())
            self.assertEqual(choice["low_index"][i], low)
            self.assertEqual(choice["high_index"][i], high)
            self.assertAlmostEqual(choice["probability_high"][i], p)
            self.assertAlmostEqual(draws["cost"][i], target["cost"][sampled].mean())
        for item in values.values():
            item["nll"] *= -900
            item["bac"] = 1 - item["bac"]
        again = driver.match_cost(values, ["a", "b", "c"], target, y, indices, edges)
        self.assertEqual(spec, again[3])
        for key in choice:
            np.testing.assert_array_equal(choice[key], again[4][key])

    def test_source_gate_and_stopping_lock_reject_changed_code(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp).resolve()
            out = project / "experiment"
            out.mkdir()
            source = project / "code.py"
            source.write_text("frozen", encoding="utf-8")
            model = out / "model.json"
            model.write_text("{}", encoding="utf-8")
            lock = {"version": driver.VERSION, "evaluation_arrays_loaded": False,
                    "all_calibration_and_policies_finished": True, "budgets": driver.BUDGETS,
                    "artifact_sha256": {"model.json": driver.sha(model)}, "source_sha256": {str(source): driver.sha(source)}}
            driver.dump(out / "stopping_lock_before_evaluation.json", lock)
            sources = driver.Sources(project)
            driver.verify_stopping_lock(out, sources)
            with self.assertRaisesRegex(RuntimeError, "before frozen"):
                sources.json(model, "evaluation")
            source.write_text("mutated", encoding="utf-8")
            with self.assertRaises((RuntimeError, ValueError)):
                driver.verify_stopping_lock(out, sources)

    def test_exact_cost_identity_even_with_nested_policy_mixtures(self):
        y = np.array([0, 0, 0, 1, 1])
        indices, edges = driver.old.draw_runs(y, repeats=25, seed=77)
        rng = np.random.default_rng(4)
        values = {str(b): {"cost": np.full(5, b, float) if b in (1, 16) else rng.uniform(2, 14, 5),
                           "bac": rng.uniform(0, 1, 5), "nll": rng.uniform(0, 3, 5)} for b in driver.BUDGETS}
        target = {"cost": rng.uniform(1, 16, 5), "bac": rng.uniform(0, 1, 5), "nll": rng.uniform(0, 3, 5)}
        _, point, draws, _, _ = driver.match_cost(values, list(values), target, y, indices, edges)
        self.assertAlmostEqual(point["cost"], target["cost"].mean())
        np.testing.assert_allclose(draws["cost"], target["cost"][indices].mean(axis=1), atol=1e-12, rtol=0)

    def test_complete_statistical_schema_and_all_prespecified_policies(self):
        rng = np.random.default_rng(90)
        y = np.array([0, 0, 0, 1, 1, 1])
        lp = driver.old.core.log_softmax(rng.normal(size=(6 * 17, 2))).reshape(6, 17, 2)
        maxgain = rng.normal(size=(6, 16))
        rolls = {path: {"ys": y, "logp_states_0_to_16": lp.copy(), "maxgain": maxgain.copy()} for path in driver.PATHS}
        winners = {path: {"delta": rng.normal(size=(6, 15))} for path in driver.PATHS}
        scores = {name: rng.normal(size=(6, 15)) for name in driver.FAMILIES}
        locked = {"families": {name: {str(b): driver.stopping.fit_budget_policy(score, b) for b in driver.BUDGETS}
                               for name, score in scores.items()},
                  "hulls": {path: {"vertices": [1, 6, 16]} for path in driver.PATHS}}
        indices, edges = driver.old.draw_runs(y, repeats=12, seed=4)
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            summary = driver.evaluate_statistics(folder, rolls, winners, scores, locked, y, indices, edges)
            self.assertEqual(len(summary["deployment"]), 76)
            self.assertEqual(len(summary["comparisons"]), 60)
            self.assertTrue(summary["cost_matching_all_draws_passed"])
            metadata = json.loads((folder / "comparison_metadata.json").read_text(encoding="utf-8"))
            self.assertEqual({r["comparator_type"] for r in metadata}, {"family", "hull", "integer"})
            primary = next(r for r in summary["comparisons"] if r["comparison_id"] == "joint_calibrated_B8_vs_joint_raw_gain")
            self.assertEqual(primary["differences"]["cost"], {"mean": 0., "ci95": [0., 0.]})
            with np.load(folder / "bootstrap_draws.npz", allow_pickle=False) as saved:
                self.assertEqual(saved["difference__joint_calibrated_B8_vs_joint_raw_gain__nll"].shape, (12,))
                np.testing.assert_array_equal(saved["difference__joint_calibrated_B8_vs_joint_raw_gain__cost"], 0.)


if __name__ == "__main__":
    unittest.main()
