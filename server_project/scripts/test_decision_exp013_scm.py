"""Checks for independent source generation and frozen oracle-only confirmation."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

import generate_decision_exp013_scm as gen


class ToyOracle:
    def __init__(self, amplitude_error=100., noise_error=200., inverse_power=2):
        self.amplitude_error, self.noise_error = amplitude_error, noise_error
        self.inverse_power = inverse_power
        self.calls = []

    def gains(self, logq, observed, mask, means, variances, a, n):
        assert np.isnan(observed[~mask]).all()
        self.calls.append((a, n))
        error = self.amplitude_error / a ** self.inverse_power + self.noise_error / n ** self.inverse_power
        gains = np.arange(len(mask), dtype=float) + np.nansum(observed) + error
        gains[mask] = np.nan
        return gains, np.ones(len(logq)) / len(logq)


class ConfirmationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.graph = gen.GRAPH_SEEDS[0]
        cls.source = gen.generate_sources(gen.scm.make_truth(cls.graph), cls.graph, runs_per_class=5)
        cls.rows = cls.source["source_rows"]
        cls.masks = cls.source["masks"]
        cls.observed = np.where(cls.masks, cls.source["x"][cls.rows], np.nan)
        cls.labels = cls.source["y"][cls.rows]
        cls.means = np.zeros((4, 12))
        cls.variances = np.ones((4, 12))
        cls.logq = np.full((len(cls.rows), 4), -np.log(4))

    def test_full_trajectories_and_locked_rng(self):
        source = self.source
        self.assertEqual(source["trajectories"].shape, (20, 96, 12))
        np.testing.assert_array_equal(source["x"], source["trajectories"][:, 64:].mean(axis=1))
        np.testing.assert_array_equal(source["run_seeds"], gen.planned_seeds(self.graph, 5)[0])
        self.assertEqual(set(source["masks"].sum(axis=1)), set(gen.BUDGETS))
        for budget in gen.BUDGETS:
            self.assertEqual(np.sum(source["masks"].sum(axis=1) == budget), 8)
        for state, (row, slot) in enumerate(zip(source["source_rows"], source["state_slots"])):
            expected_seed = gen.scm.child_seed(self.graph, 1302, int(row), int(slot))
            self.assertEqual(int(source["mask_seeds"][state]), expected_seed)
            budget = gen.BUDGETS[(int(row) + 2 * int(slot)) % 5]
            chosen = np.random.default_rng(expected_seed).choice(12, budget, replace=False)
            self.assertEqual(set(np.flatnonzero(source["masks"][state])), set(chosen))

    def test_seed_collision_never_replaced(self):
        plans = {g: gen.planned_seeds(g, 5) for g in gen.GRAPH_SEEDS}
        self.assertTrue(gen.check_seed_independence(np.array([1, 2], dtype=np.uint64), plans)["passed"])
        collision = plans[self.graph][0][0]
        check = gen.check_seed_independence(np.array([collision], dtype=np.uint64), plans)
        self.assertFalse(check["passed"])
        self.assertEqual(check["trajectory_collision_values"], [int(collision)])
        self.assertFalse(check["replacement_or_seed_changes_permitted"])

    def test_fixed_audit_state_selection(self):
        indices = gen.fixed_audit_indices(self.masks, self.labels)
        self.assertEqual(len(indices), 20)
        for index, (cls, budget) in zip(indices, [(c, b) for c in range(4) for b in gen.BUDGETS]):
            self.assertEqual(self.labels[index], cls)
            self.assertEqual(self.masks[index].sum(), budget)
            self.assertFalse(np.any((self.labels[:index] == cls) & (self.masks[:index].sum(axis=1) == budget)))

    def test_axis_escalation_and_final_corner_rechecked(self):
        oracle = ToyOracle()
        audit, arrays = gen.audit_condition(oracle, self.logq, self.observed, self.masks,
            self.labels, self.means, self.variances)
        self.assertTrue(audit["passed"])
        self.assertEqual((audit["selected_amplitude_nodes"], audit["selected_noise_nodes"]), (256, 512))
        self.assertEqual((audit["rounds"][-1]["amplitude_nodes"], audit["rounds"][-1]["noise_nodes"]), (256, 512))
        self.assertIn((512, 512), oracle.calls)
        self.assertIn((256, 1024), oracle.calls)
        self.assertIn("gain_a256_n512", arrays)
        self.assertFalse(audit["method_scores_computed"])

    def test_unconverged_reference_limit_fails(self):
        oracle = ToyOracle(amplitude_error=8., noise_error=0., inverse_power=1)
        audit, _ = gen.audit_condition(oracle, self.logq, self.observed, self.masks,
            self.labels, self.means, self.variances)
        self.assertFalse(audit["passed"])
        self.assertIsNone(audit["selected_amplitude_nodes"])
        self.assertEqual(audit["rounds"][-1]["amplitude_reference_nodes"], 1024)
        self.assertLessEqual(max(max(pair) for pair in oracle.calls), 1024)

    def test_shared_state_q_and_label_amplitude_isolation(self):
        bank = {"means": self.means.copy(), "variances": self.variances.copy()}
        bank["means"][:, 0] = np.arange(4)
        result = gen.compute_shared_states(self.source, bank, ToyOracle(), (128, 128))
        self.assertTrue(np.isnan(result["observed_x"][~self.masks]).all())
        terms = gen.core.likelihood_terms(self.source["x"][self.rows], bank["means"], bank["variances"])
        expected = gen.core.log_softmax((terms * self.masks[:, None]).sum(axis=2) - np.log(4))
        np.testing.assert_array_equal(result["logq"], expected)
        changed = dict(self.source, y=(self.source["y"] + 1) % 4, amplitudes=self.source["amplitudes"] * 100)
        other = gen.compute_shared_states(changed, bank, ToyOracle(), (128, 128))
        np.testing.assert_array_equal(result["logq"], other["logq"])
        np.testing.assert_array_equal(result["oracle_gain"], other["oracle_gain"])
        np.testing.assert_array_equal(result["true_conditional_class_posterior"], other["true_conditional_class_posterior"])

    def test_inventory_collects_all_stored_splits(self):
        with tempfile.TemporaryDirectory() as temp:
            project = Path(temp)
            for i, graph in enumerate(gen.GRAPH_SEEDS):
                directory = project / "outputs/reliability_confirmation_v1/scm" / f"seed_{graph}"
                directory.mkdir(parents=True)
                np.savez(directory / "training_and_models.npz", train_run_seeds=np.array([10+i], dtype=np.uint64),
                         normal_train_run_seeds=np.array([20+i], dtype=np.uint64))
                np.savez(directory / "independent_state_sources.npz", run_seeds=np.array([30+i], dtype=np.uint64))
            pilot = project / "data/scm/pilot_v1"
            pilot.mkdir(parents=True)
            np.savez(pilot / "seed_11.npz", train_run_seeds=np.array([101], dtype=np.uint64),
                     val_run_seeds=np.array([102], dtype=np.uint64), test_run_seeds=np.array([103], dtype=np.uint64))
            seeds, records = gen.collect_old_seed_inventory(project)
            self.assertEqual(set(map(int, seeds)), {10,11,12,20,21,22,30,31,32,101,102,103})
            self.assertEqual(len(records), 7)

    def test_frozen_training_artifacts_reject_mutation(self):
        with tempfile.TemporaryDirectory() as temp:
            project = Path(temp)
            exp = project / "outputs/reliability_decision_exp012/experiment"
            exp.mkdir(parents=True)
            artifacts = {}
            for i in range(42):
                path = exp / f"artifact{i}.json"
                path.write_text(str(i), encoding="utf-8")
                artifacts[path.name] = gen.sha(path)
            fit = exp / "fit_lock_before_evaluation.json"
            fit.write_text(json.dumps({"training_conditions": 7, "all_training_models_finished_before_evaluation": True,
                                       "artifact_sha256": artifacts}), encoding="utf-8")
            lock = project / "freeze.json"
            lock.write_text(json.dumps({"files": [{"path": fit.relative_to(project).as_posix(), "sha256": gen.sha(fit),
                                                     "bytes": fit.stat().st_size}]}), encoding="utf-8")
            gen.verify_frozen_inputs(project, lock)
            (exp / "artifact0.json").write_text("changed", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "artifact mismatch"):
                gen.verify_frozen_inputs(project, lock)

    @unittest.skipUnless(importlib.util.find_spec("scipy"), "SciPy required only for the actual conditional oracle")
    def test_actual_oracle_shared_schema(self):
        truth_a = gen.scm.make_truth(self.graph)
        means, covariance = gen.original.exact_feature_distribution(truth_a)
        source = {key: value.copy() for key, value in self.source.items()}
        source["source_rows"] = source["source_rows"][:3]
        source["masks"] = source["masks"][:3]
        oracle = gen.original.ConditionalOracle(means, covariance)
        bank = {"means": means, "variances": np.repeat(np.diag(covariance)[None], 4, axis=0)}
        result = gen.compute_shared_states(source, bank, oracle, (32, 32))
        self.assertEqual(result["oracle_gain"].shape, (3, 12))
        self.assertTrue(np.isfinite(result["oracle_gain"][~result["mask"]]).all())
        np.testing.assert_allclose(result["true_conditional_class_posterior"].sum(axis=1), 1, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
