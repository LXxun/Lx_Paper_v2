"""Synthetic EXP-013 interface, provenance, and statistical checks."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

import run_decision_exp013 as driver
import scm_generate as scm
from test_decision_driver import DecisionDriverTests


class ConfirmationTests(unittest.TestCase):
    @staticmethod
    def manifest_fixture():
        old = [{"fault_id": f, "run_id": r, "seed": f * 1000 + r}
               for f in range(1, 29) for r in range(1, 101)]
        new = [{"fault_id": f, "run_id": r, "seed": f * 1000 + r, "status": "included",
                "mode": 1, "magnitude_percent": 100, "raw_row_interval_zero_based": [600, 700],
                "measurement_column_indices_zero_based": list(range(1, 42))}
               for f in range(1, 29) for r in range(101, 121)]
        protocol = {"fault_ids": list(range(1, 29)), "requested_run_ids_per_fault": list(range(101, 121)),
                    "window_zero_based_rows": [600, 700], "columns_zero_based": list(range(1, 42)),
                    "mode": 1, "magnitude_percent": 100}
        return old, new, protocol, {"all_requested_runs_accounted_for": True}

    def test_fixed_requests_allow_exclusion_without_replacement(self):
        old, new, protocol, extraction = self.manifest_fixture()
        new[0].update(status="excluded", reason="run_ended_before_complete_fixed_window")
        accepted, audit = driver.audit_tep_records(old, new, protocol, extraction)
        self.assertEqual(len(accepted), 559)
        self.assertEqual(audit["counts_by_fault"][1], 19)
        self.assertEqual(len(audit["excluded"]), 1)
        self.assertTrue(audit["no_replacements"])
        new[0]["run_id"] = 121
        with self.assertRaisesRegex(ValueError, "exactly Run101"):
            driver.audit_tep_records(old, new, protocol, extraction)

    def test_collision_even_excluded_request_stops_evaluation(self):
        old, new, protocol, extraction = self.manifest_fixture()
        new[0].update(seed=old[0]["seed"], status="excluded", reason="nonfinite_fixed_window_values")
        with self.assertRaisesRegex(ValueError, "collision"):
            driver.audit_tep_records(old, new, protocol, extraction)
        new[0]["seed"] = new[1]["seed"]
        with self.assertRaisesRegex(ValueError, "collision"):
            driver.audit_tep_records(old, new, protocol, extraction)

    def test_zero_included_class_is_not_silently_dropped(self):
        old, new, protocol, extraction = self.manifest_fixture()
        for row in new[:20]:
            row.update(status="excluded", reason="nonfinite_fixed_window_values")
        with self.assertRaisesRegex(ValueError, "no complete"):
            driver.audit_tep_records(old, new, protocol, extraction)

    def test_source_roles_and_eval_gate_preserve_content_integrity(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name).resolve()
            path = root / "model.json"
            path.write_text("{}", encoding="utf-8")
            source = driver.Sources(root)
            source.add(path, "freeze")
            source.add(path, "frozen_model")
            self.assertEqual(source.files[str(path)]["roles"], ["freeze", "frozen_model"])
            source.verify()
            with self.assertRaisesRegex(RuntimeError, "before frozen"):
                source.npz(path, "evaluation")
            source.evaluation_allowed = True
            self.assertEqual(source.json(path, "evaluation"), {})
            path.write_text('{"modified":true}', encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "changed"):
                source.verify()

    def test_generation_lock_rejects_changed_artifact_or_protocol(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name).resolve()
            protocol, artifact, lockpath = root / "protocol.md", root / "model.json", root / "lock.json"
            protocol.write_text("fixed", encoding="utf-8")
            artifact.write_text("{}", encoding="utf-8")
            lockpath.write_text(json.dumps({"locked_utc": "2026-11-18T00:00:00Z",
                "protocol_sha256": driver.sha(protocol), "files": [{"path": str(artifact),
                    "sha256": driver.sha(artifact), "bytes": artifact.stat().st_size}]}), encoding="utf-8")
            driver.verify_generation_lock(lockpath, driver.Sources(root), protocol)
            artifact.write_text("{ }", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "source changed"):
                driver.verify_generation_lock(lockpath, driver.Sources(root), protocol)
            protocol.write_text("changed", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Protocol differs"):
                driver.verify_generation_lock(lockpath, driver.Sources(root), protocol)

    def test_independent_graph_substreams_and_confirm_metadata(self):
        seeds = [driver.derived_seed(s) for s in driver.GRAPH_SEEDS]
        self.assertEqual(len(set(seeds)), 3)
        y = np.repeat(np.arange(4), 80)
        a, edges = driver.old.draw_runs(y, repeats=20, seed=seeds[0])
        again, _ = driver.old.draw_runs(y, repeats=20, seed=seeds[0])
        other, _ = driver.old.draw_runs(y, repeats=20, seed=seeds[1])
        np.testing.assert_array_equal(a, again)
        self.assertFalse(np.array_equal(a, other))
        roll, _ = DecisionDriverTests.stopping_fixture()
        indices, edges = driver.old.draw_runs(roll["ys"], repeats=33, seed=driver.BOOTSTRAP_SEED)
        rows, _, paired, _, stopping, draws, _ = driver.confirmation_summaries({m: roll for m in driver.METHODS}, indices, edges)
        self.assertEqual({r["split"] for r in rows}, {"confirmation"})
        self.assertEqual(paired["seed"], 2026111813)
        self.assertEqual(stopping["seed"], 2026111813)
        self.assertEqual(paired["scope"], "independent_run_confirmation")
        for entry in stopping["policies"]:
            if entry["kind"] == "own_exact_cost_mix":
                np.testing.assert_array_equal(draws[entry["policy"] + "__own_stop_minus_cost"], 0)

    def test_macro_equal_graph_mean_and_paired_distribution(self):
        conditions, distributions = [], {}
        for i, seed in enumerate(driver.GRAPH_SEEDS):
            summary, draws = {}, {}
            for j, method in enumerate(driver.SCM_METHODS):
                summary[method] = {m: {"mean": float(i + j)} for m in driver.old.SCM_METRICS}
                for metric in driver.old.SCM_METRICS:
                    draws[method + "__" + metric] = np.array([i + j - .2, i + j, i + j + .2])
            conditions.append({"graph_seed": seed, "quality": "perturbed", "summary": summary})
            distributions[(seed, "perturbed")] = draws
        macro, draws = driver.macro_perturbed(conditions, distributions)
        for j, method in enumerate(driver.SCM_METHODS):
            self.assertEqual(macro["summary"][method]["candidate_rmse"]["mean"], 1 + j)
        # The identical replicate perturbation cancels in paired differences.
        expected = driver.SCM_METHODS.index(driver.PRIMARY)
        np.testing.assert_allclose(draws["joint_minus_q__selection_regret"], expected)
        self.assertEqual(macro["comparisons"]["q"]["selection_regret"]["ci95"], [expected, expected])

    @staticmethod
    def scm_source_fixture(seed):
        y = np.repeat(np.arange(4), 80)
        trajectories = np.random.default_rng(78).normal(size=(320, 96, 12))
        masks, maskseeds = np.zeros((640, 12), bool), []
        for row in range(320):
            for slot in range(2):
                s = scm.child_seed(seed, 1302, row, slot)
                maskseeds.append(s)
                budget = (0, 1, 2, 4, 8)[(row + 2 * slot) % 5]
                masks[2 * row + slot, np.random.default_rng(s).choice(12, budget, replace=False)] = True
        rows = np.repeat(np.arange(320), 2)
        source = {"x": trajectories[:, 64:].mean(1), "y": y, "trajectories": trajectories,
            "run_seeds": np.array([scm.child_seed(seed, 1301, c, r) for c in range(4) for r in range(80)], np.uint64),
            "mask_seeds": np.array(maskseeds, np.uint64), "source_rows": rows, "masks": masks}
        states = {"mask": masks, "observed_x": np.where(masks, source["x"][rows], np.nan),
            "source_rows": rows, "source_y": y[rows], "oracle_gain": np.where(masks, np.nan, .02),
            "logq": np.full((640, 4), -np.log(4)), "true_conditional_class_posterior": np.full((640, 4), .25)}
        return source, states

    def test_scm_new_namespace_masks_and_640_state_schema(self):
        source, states = self.scm_source_fixture(driver.GRAPH_SEEDS[0])
        driver.validate_scm_source(source, driver.GRAPH_SEEDS[0])
        driver.validate_scm(states, source)
        states["mask"] = states["mask"][:320]
        with self.assertRaisesRegex(ValueError, "640"):
            driver.validate_scm(states, source)

    def test_generator_completion_seed_inventory_and_integral_locks(self):
        with tempfile.TemporaryDirectory() as temporary:
            project = Path(temporary).resolve()
            directory, out = project / "generator", project / "experiment"
            directory.mkdir(); out.mkdir()
            protocol, freeze = project / "protocol.md", project / "freeze.json"
            protocol.write_text("frozen", encoding="utf-8")
            freeze.write_text("{}", encoding="utf-8")
            oldseedpath = project / "old_sources.npz"
            np.savez_compressed(oldseedpath, run_seeds=np.array([1, 2], np.uint64))
            old_record = {"path": str(oldseedpath), "sha256": driver.sha(oldseedpath), "bytes": oldseedpath.stat().st_size}
            before = {"root_freeze_lock_sha256": driver.sha(freeze), "protocol_sha256": driver.sha(protocol),
                      "new_trajectories_generated": False, "methods_evaluated": False, "files": [old_record]}
            driver.dump(directory / "generation_manifest_before.json", before)
            driver.dump(directory / "source_manifest_after.json", {"all_inputs_unchanged": True, "files": [old_record]})
            np.savez_compressed(directory / "old_seed_inventory.npz", run_seeds=np.array([1, 2], np.uint64))
            checks = {k: True for k in ("new_trajectory_seeds_unique", "new_mask_seeds_unique",
                "new_trajectory_seeds_disjoint_from_all_old_scm", "new_mask_seeds_disjoint_from_old_trajectory_seeds",
                "new_trajectory_and_mask_seeds_disjoint")}
            driver.dump(directory / "seed_independence.json", {"passed": True, "checks": checks,
                "state_namespace": 1301, "mask_namespace": 1302, "runs_per_class": 80, "graph_seeds": driver.GRAPH_SEEDS,
                "old_unique_trajectory_seeds": 2, "new_trajectory_seeds": 960, "new_mask_seeds": 1920,
                "old_source_files": [{**old_record, "seed_array_counts": {"run_seeds": 2}}]})
            conditions = []
            for graph in driver.GRAPH_SEEDS:
                source, _ = self.scm_source_fixture(graph)
                target = directory / f"seed_{graph}"
                target.mkdir()
                np.savez_compressed(target / "independent_state_sources.npz", **source)
                original = project / "outputs/reliability_confirmation_v1/scm" / f"seed_{graph}" / "integration_lock_before_state_generation.json"
                original.parent.mkdir(parents=True)
                original.write_text("{}", encoding="utf-8")
                orders = {"old_amplitude_nodes": 128, "old_noise_nodes": 128,
                          "selected_amplitude_nodes": 128, "selected_noise_nodes": 128}
                for quality in driver.QUALITIES:
                    driver.dump(target / f"oracle_audit_{quality}.json", {"passed": True, **orders})
                    conditions.append({"graph_seed": graph, "quality": quality, "source_runs": 320, "states": 640,
                        "source_class_counts": [80] * 4, "budget_counts": {str(b): 128 for b in (0, 1, 2, 4, 8)},
                        "oracle_amplitude_nodes": 128, "oracle_noise_nodes": 128})
                driver.dump(target / "integration_lock_before_method_evaluation.json", {"method_scores_computed": False,
                    "original_lock_sha256": driver.sha(original), "qualities": {q: orders for q in driver.QUALITIES},
                    "audit_sha256": {q: driver.sha(target / f"oracle_audit_{q}.json") for q in driver.QUALITIES}})
            driver.dump(directory / "completion.json", {"status": "completed", "all_inputs_unchanged": True,
                "all_seed_independence_checks_passed": True, "models_fitted": 0, "method_scores_computed": False,
                "conditions": conditions})
            driver.dump(directory / "artifact_sha256.json", {p.relative_to(directory).as_posix(): driver.sha(p)
                for p in directory.rglob("*") if p.is_file()})
            sources = driver.Sources(project); sources.evaluation_allowed = True
            check = driver.verify_scm_generation(directory, sources, freeze, protocol, out)
            self.assertTrue(check["passed"])
            self.assertEqual(check["new_unique_sources"], 960)
            changed = directory / f"seed_{driver.GRAPH_SEEDS[0]}" / "oracle_audit_clean.json"
            changed.write_text('{"passed":false}', encoding="utf-8")
            sources = driver.Sources(project); sources.evaluation_allowed = True
            with self.assertRaisesRegex(ValueError, "artifact changed"):
                driver.verify_scm_generation(directory, sources, freeze, protocol, out)


if __name__ == "__main__":
    unittest.main(verbosity=2)
