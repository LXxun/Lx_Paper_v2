"""Synthetic correctness checks for nested decision-supervised calibration."""
from __future__ import annotations

import importlib.util
import json
import unittest

import numpy as np

import reliability_core as core
import reliability_weight_core as weight
import reliability_decision_core as decision

HAS_SKLEARN = importlib.util.find_spec("sklearn") is not None
HAS_SCIPY = importlib.util.find_spec("scipy") is not None


def regression_fixture():
    rng = np.random.default_rng(817)
    n, d = 18, 5
    candidate = np.ones((n, d), bool)
    candidate[1::2, 0] = False
    candidate[2::3, 1] = False
    gq, gn, target = [rng.normal(size=(n, d)) for _ in range(3)]
    for value in [gq, gn, target]:
        value[~candidate] = np.nan
    logq = core.log_softmax(rng.normal(size=(n, 3)))
    neighbor = np.exp(core.log_softmax(rng.normal(size=(n, 3))))
    return {"candidate_mask": candidate, "mask": ~candidate, "Gq": gq, "GNN": gn,
            "Delta": target, "training_weight": np.full(n, 1 / n),
            "features_raw": rng.normal(size=(n, 7)), "logq": logq, "r": neighbor,
            "labels": np.arange(n) % 3, "source_row": np.arange(n), "budget": (~candidate).sum(axis=1)}


class DecisionLossTests(unittest.TestCase):
    def test_rank_plus_level_is_direct_candidate_mse_and_common_scale(self):
        states = regression_fixture()
        result = decision.loss_components(states)
        alpha = np.linspace(0, 1, len(states["labels"]))
        errors = states["Gq"] + alpha[:, None] * (states["GNN"] - states["Gq"]) - states["Delta"]
        expected_mse, expected_rank, expected_level = [], [], []
        for row, valid in enumerate(states["candidate_mask"]):
            e = errors[row, valid]
            expected_mse.append(np.mean(e ** 2))
            expected_rank.append(np.mean((e - e.mean()) ** 2))
            expected_level.append(e.mean() ** 2)
        for key, expected in [("joint", expected_mse), ("rank", expected_rank), ("level", expected_level)]:
            coef = result[key]
            np.testing.assert_allclose(coef[:, 0] * alpha ** 2 + 2 * coef[:, 1] * alpha + coef[:, 2], expected, atol=1e-14)
        expected_scale = np.mean([np.mean(states["Delta"][i, mask] ** 2) for i, mask in enumerate(states["candidate_mask"])])
        self.assertAlmostEqual(result["s2"], expected_scale)

    def test_analytic_gradient_for_three_objectives_and_nll(self):
        states = regression_fixture()
        components = decision.loss_components(states)
        theta = np.linspace(-.4, .3, 8)
        objectives = [(decision.decision_objective, (states["features_raw"], components[key],
                         states["training_weight"], components["s2"])) for key in ["rank", "level", "joint"]]
        rows = np.arange(len(states["labels"]))
        objectives += [(weight.gate_objective, (states["features_raw"],
                        states["logq"][rows, states["labels"]], np.log(states["r"][rows, states["labels"]]),
                        states["training_weight"]))]
        for objective, arguments in objectives:
            _, gradient = objective(theta, *arguments)
            numerical = np.empty_like(theta)
            for j in range(len(theta)):
                plus, minus = theta.copy(), theta.copy()
                plus[j] += 1e-6
                minus[j] -= 1e-6
                numerical[j] = (objective(plus, *arguments)[0] - objective(minus, *arguments)[0]) / 2e-6
            np.testing.assert_allclose(gradient, numerical, rtol=1e-5, atol=5e-9)

    def test_training_target_unread_mask_and_zero_energy_floor(self):
        states = regression_fixture()
        states["Delta"][states["candidate_mask"]] = 0.
        self.assertEqual(decision.loss_components(states)["s2"], decision.SCALE_FLOOR)
        states["Delta"][~states["candidate_mask"]] = 0.
        with self.assertRaisesRegex(ValueError, "NaN"):
            decision.loss_components(states)

    @unittest.skipUnless(HAS_SCIPY, "SciPy not installed locally")
    def test_fit_fixed_initialization_global_optimum_and_json_schema(self):
        states = regression_fixture()
        model, diagnostics = decision.fit_decision_calibrators(states)
        self.assertTrue(diagnostics["all_optimizers_success"])
        self.assertEqual(model["initial_alpha_all_gates"], .5)
        self.assertEqual(model["initial_slopes_all_gates"], 0.)
        for gate in decision.GATES:
            entry = model["optimization"][gate]
            self.assertLessEqual(entry["final_objective"], entry["initial_objective"] + 1e-10)
            self.assertEqual(entry["settings"]["maxiter"], 500)
        valid = states["candidate_mask"]
        def direct(alpha):
            error = states["Gq"] + alpha * (states["GNN"] - states["Gq"]) - states["Delta"]
            return np.mean([np.mean(error[i, mask] ** 2) for i, mask in enumerate(valid)])
        best = direct(model["joint_global_alpha"])
        self.assertLessEqual(best, min(direct(a) for a in np.linspace(0, 1, 501)) + 1e-12)
        json.dumps(model, allow_nan=False)
        json.dumps(diagnostics, allow_nan=False)


class NestedSCMTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import scm_generate as scm
        import validate_shared_state_gain as validation
        seed = 712
        truth = scm.make_truth(seed)
        train = scm.generate_split(truth, seed, "train", 6)
        normal = {"trajectories": np.stack([scm.generate_run(truth, 9920 + i, None)[0] for i in range(8)])}
        banks, models, _ = validation.fit_mechanism_banks(truth, seed, train, normal, n_folds=3)
        cls.training = {**models, **{"train_" + k: v for k, v in train.items()},
                        "normal_train_trajectories": normal["trajectories"]}
        cls.bank = banks["perturbed"]
        cls.states, cls.audit, cls.nested = decision.build_scm_training_states(cls.training, "perturbed", seed, 832, "cpu")

    def test_nested_entire_fold_and_bootstrap_exclusion(self):
        states, nested = self.states, self.nested
        folds = nested["source_fold_ids"]
        for pair, (f, g) in enumerate(nested["pair_folds"]):
            np.testing.assert_array_equal(nested["pair_fit_mask"][pair], (folds != f) & (folds != g))
            for key in ["pair_bootstrap_prefault_global_rows", "pair_bootstrap_fault_global_rows"]:
                rows = nested[key][pair].ravel()
                rows = rows[rows >= 0]
                self.assertTrue(np.all((folds[rows] != f) & (folds[rows] != g)))
        for row, neighbors in enumerate(states["neighbor_indices"]):
            refs = neighbors[neighbors >= 0]
            self.assertTrue(np.all(folds[refs] != states["fold_id"][row]))
            self.assertEqual(states["eligible_reference_count"][row], int(np.sum(folds != states["fold_id"][row])))
        self.assertTrue(self.audit["held_fault_prefault_trajectories_also_excluded"])
        self.assertFalse(self.audit["truth_parameters_accessed"])

    def test_target_is_outer_diagnostic_true_label_log_probability_increment(self):
        s, n = self.states, self.nested
        for row in [0, 1, 4, 17, len(s["source_row"]) - 1]:
            fold, source = s["fold_id"][row], s["source_row"][row]
            full = n["source_X_native"][source:source + 1]
            ell = core.likelihood_terms(full, n["outer_means"][fold], n["outer_variances"][fold])[0]
            for j in np.flatnonzero(s["candidate_mask"][row]):
                posterior_after = core.log_softmax((s["logq"][row] + ell[:, j])[None])[0]
                target = posterior_after[s["labels"][row]] - s["logq"][row, s["labels"][row]]
                self.assertAlmostEqual(s["Delta"][row, j], target, places=11)

    def test_nested_gq_reconstructs_original_ccg_from_eligible_reference_models(self):
        s, n = self.states, self.nested
        for fold in range(3):
            refs = np.flatnonzero(n["source_fold_ids"] != fold)
            terms = np.empty((len(refs), 4, 12))
            for i, source in enumerate(refs):
                inner = n["source_fold_ids"][source]
                pair = np.flatnonzero(np.all(n["pair_folds"] == sorted((fold, inner)), axis=1))[0]
                terms[i] = core.likelihood_terms(n["source_X_native"][source:source + 1],
                    n["pair_means"][pair], n["pair_variances"][pair])[0]
            bank = {"X": n["source_X_native"][refs], "y": n["source_y"][refs], "oof_terms": terms,
                    "means": n["outer_means"][fold], "variances": n["outer_variances"][fold]}
            rows = np.flatnonzero(s["fold_id"] == fold)[:7]
            original = core.scores(s["logq"][rows], s["observed_x"][rows], s["mask"][rows], bank,
                                   bandwidth=.5, kappa=8, device="cpu")
            valid = s["candidate_mask"][rows]
            np.testing.assert_allclose(s["Gq"][rows][valid], original[valid], rtol=1e-10, atol=1e-10)

    def test_deployment_q_identity_mixture_endpoints_and_hidden_value_rejection(self):
        bank = self.bank
        x = bank["X"][:3]
        mask = np.zeros_like(x, bool)
        mask[:, 0] = True
        obs = np.where(mask, x, np.nan)
        lq = core.log_softmax((core.likelihood_terms(x, bank["means"], bank["variances"]) * mask[:, None]).sum(2))
        model = {"classes": 4, "dimensions": 12, "k": 40, "feature_names": weight.FEATURE_NAMES,
                 "feature_mean": [0.] * 7, "feature_scale": [1.] * 7, "joint_global_alpha": 0.,
                 "gates": {name: {"intercept": 1000. if name == "joint_gate" else -1000., "slopes": [0.] * 7}
                           for name in decision.GATES}}
        result = decision.predict_outer(lq, obs, mask, bank, model)
        np.testing.assert_allclose(result["weights"]["joint_global"], np.exp(lq), atol=1e-14)
        np.testing.assert_allclose(result["weights"]["joint_gate"], result["weights"]["neighbor"], atol=1e-14)
        h = weight.class_conditional_gains(lq, obs, mask, bank)
        original = core.scores(lq, obs, mask, bank, bandwidth=.5, kappa=8)
        actual = weight.weighted_scores(h, result["weights"]["q"], mask)
        np.testing.assert_allclose(actual[~mask], original[~mask], atol=1e-11)
        leaked = np.where(mask, x, 0.)
        with self.assertRaisesRegex(ValueError, "NaN"):
            decision.predict_outer(lq, leaked, mask, bank, model)


@unittest.skipUnless(HAS_SKLEARN, "scikit-learn not installed locally")
class NestedTEPTests(unittest.TestCase):
    def test_fold_scalers_preserve_v2_states_and_are_query_fold_independent(self):
        rng = np.random.default_rng(992)
        y = np.repeat(np.arange(3), 12)
        x = rng.normal(size=(len(y), 7)) * np.arange(1, 8) + y[:, None]
        bank = core.build_reference_bank(x, y, n_folds=3, seed=84)
        before = {k: v.copy() for k, v in bank.items() if isinstance(v, np.ndarray)}
        states, audit, nested = decision.build_tep_training_states(bank, 954, "cpu")
        legacy = weight.training_state_pool(bank, bank["fold_ids"], 954)
        for name in ["mask", "source_row", "fold_id", "labels", "budget"]:
            np.testing.assert_array_equal(states[name], legacy[name])
        for name in ["logq", "q", "r", "features_raw", "training_weight"]:
            np.testing.assert_allclose(states[name], legacy[name], rtol=1e-10, atol=1e-10)
        altered = x.copy()
        altered[bank["fold_ids"] == 0] += 25
        new_bank = core.build_reference_bank(altered, y, n_folds=3, seed=84)
        _, _, other = decision.build_tep_training_states(new_bank, 954, "cpu")
        for key in ["scaler_mean", "scaler_scale", "means", "variances"]:
            np.testing.assert_allclose(nested["outer_" + key][0], other["outer_" + key][0], rtol=1e-11, atol=1e-11)
            pairs = np.any(nested["pair_folds"] == 0, axis=1)
            np.testing.assert_allclose(nested["pair_" + key][pairs], other["pair_" + key][pairs], rtol=1e-11, atol=1e-11)
        for key, expected in before.items():
            np.testing.assert_array_equal(bank[key], expected)
        self.assertEqual(audit["unique_inner_pair_fits"], 3)


if __name__ == "__main__":
    unittest.main()
