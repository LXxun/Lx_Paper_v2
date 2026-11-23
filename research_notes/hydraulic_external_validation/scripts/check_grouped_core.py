#!/usr/bin/env python3
"""Server-only numerical verification of the grouped physical-channel core.

Uses deterministic SYNTHETIC data only; never reads hydraulic validation/test
arrays. The project-root argument locates preserved original TEP code. This
script was prepared locally but must be executed on the authorized 4090 host.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.special import logsumexp

import grouped_acquisition as grouped


def max_error(a, b):
    finite = np.isfinite(a) & np.isfinite(b)
    if not np.array_equal(np.isfinite(a), np.isfinite(b)):
        raise AssertionError("Finite/candidate masks disagree")
    return float(np.max(np.abs(a[finite] - b[finite]))) if finite.any() else 0.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    started = time.perf_counter()
    original_dir = args.project_root / "outputs/sci_minimal/scripts"
    sys.path.insert(0, str(original_dir.resolve()))
    original = importlib.import_module("reliability_core")
    original_runner = importlib.import_module("run_reliability_v1")
    rng = np.random.default_rng(20261119)
    report = {"scope": "synthetic numerical/unit checks only; no real-data evaluation",
              "host": platform.node(), "python": sys.version, "numpy": np.__version__,
              "version": grouped.VERSION, "source_sha256": grouped.source_provenance(args.project_root),
              "implementation_sha256": hashlib.sha256(Path(grouped.__file__).read_bytes()).hexdigest(),
              "test_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "checks": {}}

    # F=1 must reduce to the original ungrouped implementation for all controls
    # that do not change their integration rule.
    y = np.repeat(np.arange(3), 60)
    raw = rng.normal(size=(len(y), 5)) + y[:, None] * np.array([0.4, 0.8, -0.2, 0.3, -0.5])
    original_bank = original.build_reference_bank(raw, y, n_folds=5, seed=20261119)
    bank1 = grouped.build_bank(raw[:, :, None], y, original_bank["fold_ids"])
    scalar_parameters = {}
    for key in ("X", "means", "variances", "scaler_mean", "scaler_scale"):
        err = float(np.max(np.abs(bank1[key][..., 0] - original_bank[key])))
        np.testing.assert_allclose(bank1[key][..., 0], original_bank[key], atol=1e-12, rtol=1e-12)
        scalar_parameters[key] = err
    np.testing.assert_allclose(bank1["oof_terms"], original_bank["oof_terms"], atol=1e-10, rtol=1e-12)
    scalar_parameters["oof_terms"] = float(np.max(np.abs(bank1["oof_terms"] - original_bank["oof_terms"])))
    masks = np.array([[0, 0, 0, 0, 0], [1, 0, 0, 0, 0], [0, 1, 1, 0, 0],
                      [0, 0, 1, 1, 1], [1, 1, 1, 1, 1]], dtype=bool)
    observed = np.where(masks[:, :, None], bank1["X"][:len(masks)], np.nan)
    lq = grouped.posterior(observed, masks, bank1)
    errors = {}
    for method, mode in (("ccg", "contextual"), ("oof_global", "global")):
        new = grouped.scores(lq, observed, masks, bank1, method=method)
        old = original.scores(lq, observed[:, :, 0], masks, original_bank,
                              mode=mode, bandwidth=0.5, kappa=8, device="numpy")
        np.testing.assert_allclose(new, old, atol=1e-10, rtol=1e-11)
        errors[method] = max_error(new, old)
    old_ref = original_runner.insample_bank(original_bank)
    old_knn = original_runner.knn_empirical_scores(lq, observed[:, :, 0], masks, old_ref, k=40)
    new_knn = grouped.scores(lq, observed, masks, bank1, method="knn_empirical_gain")
    np.testing.assert_allclose(new_knn, old_knn, atol=1e-10, rtol=1e-11)
    errors["knn_empirical_gain"] = max_error(new_knn, old_knn)
    q = np.exp(lq)
    old_sep = q @ original_bank["means"] ** 2 - (q @ original_bank["means"]) ** 2
    old_sep[masks] = -np.inf
    new_sep = grouped.scores(lq, observed, masks, bank1, method="posterior_mean_separation")
    np.testing.assert_allclose(new_sep, old_sep, atol=1e-12, rtol=1e-12)
    errors["posterior_mean_separation"] = max_error(new_sep, old_sep)
    report["checks"]["scalar_equivalence_to_original"] = {
        "passed": True, "max_parameter_differences": scalar_parameters,
        "max_finite_score_differences": errors, "atol": 1e-10}

    # Four statistics per group: sequential atomic updates reproduce a flat
    # Gaussian; reveal cost increments by one group, not four scalar entries.
    raw4 = rng.normal(size=(len(y), 5, 4)) + y[:, None, None] * rng.normal(size=(1, 5, 4)) * 0.4
    bank = grouped.build_bank(raw4, y, original_bank["fold_ids"])
    x = bank["X"][:7]
    logq = np.full((len(x), 3), -np.log(3))
    mask = np.zeros((len(x), 5), dtype=bool)
    obs = np.full_like(x, np.nan)
    paths = np.stack([rng.permutation(5) for _ in range(len(x))])
    all_diffs = []
    for t in range(5):
        chosen = paths[:, t]
        read = x[np.arange(len(x)), chosen]
        logq = grouped.update_logq(logq, read, chosen, bank)
        mask[np.arange(len(x)), chosen] = True
        obs[np.arange(len(x)), chosen] = read
        np.testing.assert_array_equal(mask.sum(axis=1), t + 1)
        simultaneous = grouped.posterior(obs, mask, bank)
        np.testing.assert_allclose(logq, simultaneous, atol=1e-11, rtol=1e-11)
        all_diffs.append(float(np.max(np.abs(logq - simultaneous))))
    flat_terms = original.likelihood_terms(x.reshape(len(x), -1), bank["means"].reshape(3, -1),
                                         bank["variances"].reshape(3, -1))
    flat_posterior = original.log_softmax(flat_terms.sum(axis=2) - np.log(3))
    np.testing.assert_allclose(logq, flat_posterior, atol=1e-11, rtol=1e-11)
    grouped_terms = grouped.likelihood_terms(x, bank["means"], bank["variances"])
    np.testing.assert_allclose(grouped_terms, flat_terms.reshape(len(x), 3, 5, 4).sum(axis=3),
                               atol=1e-12, rtol=1e-12)
    report["checks"]["atomic_group_updates"] = {"passed": True, "group_size": 4,
        "max_step_differences": all_diffs, "final_flat_difference": float(np.max(np.abs(logq - flat_posterior))),
        "cost_unit": "one physical group, all four scalar statistics revealed together"}

    # Held-out rows cannot fit their own OOF scaler or Gaussian.
    fold0 = int(bank["fold_values"][0])
    changed = raw4.copy()
    changed[bank["fold_ids"] == fold0] += 100.0
    changed_bank = grouped.build_bank(changed, y, original_bank["fold_ids"])
    for key in ("fold_scaler_mean", "fold_scaler_scale", "fold_means", "fold_variances"):
        np.testing.assert_array_equal(bank[key][0], changed_bank[key][0])
    report["checks"]["oof_training_isolation"] = {
        "passed": True, "mutated_heldout_rows": int(np.sum(bank["fold_ids"] == fold0)),
        "unchanged": ["fold scaler mean", "fold scaler scale", "fold Gaussian means", "fold Gaussian variances"]}

    # Every scorer rejects real unread inputs and enforces identical candidate
    # masks. Hidden-value perturbations cannot change masked input or output.
    mask = masks.copy()
    obs = np.where(mask[:, :, None], bank["X"][:len(mask)], np.nan)
    lq = grouped.posterior(obs, mask, bank)
    hidden_alternative = bank["X"][:len(mask)].copy()
    hidden_alternative[~mask] += 1e6
    alternate_obs = np.where(mask[:, :, None], hidden_alternative, np.nan)
    plugin = grouped.make_plugin_bank(bank, n_samples=128)
    leakage = {}
    for method in grouped.METHODS:
        a = grouped.scores(lq, obs, mask, bank, method=method, plugin=plugin)
        b = grouped.scores(lq, alternate_obs, mask, bank, method=method, plugin=plugin)
        np.testing.assert_array_equal(a, b)
        assert np.isneginf(a[mask]).all() and np.isfinite(a[~mask]).all()
        exposed = obs.copy(); exposed[~mask] = 0.0
        rejected = False
        try:
            grouped.scores(lq, exposed, mask, bank, method=method, plugin=plugin)
        except ValueError:
            rejected = True
        assert rejected, method + " accepted unread values"
        leakage[method] = {"unread_values_rejected": True, "hidden_input_invariant": True,
                           "read_groups_negative_infinity": True, "unread_scores_finite": True}
    report["checks"]["query_isolation_and_candidate_masks"] = leakage

    # Test genuinely joint two-statistic integration against deterministic 2D
    # Gauss-Hermite quadrature; summing marginal EIGs would fail this check.
    means = np.array([[[-0.7, -0.4], [0.0, -0.3]], [[0.7, 0.4], [0.8, 0.3]]])
    variances = np.array([[[0.9, 0.8], [1.1, 0.7]], [[1.0, 0.7], [0.8, 0.9]]])
    synthetic = {"X": np.zeros((80, 2, 2)), "means": means, "variances": variances}
    lq = np.log(np.array([[0.5, 0.5], [0.8, 0.2], [0.05, 0.95]]))
    mask = np.zeros((3, 2), dtype=bool); obs = np.full((3, 2, 2), np.nan)
    nodes, weights = hermgauss(64)
    za, zb = np.meshgrid(nodes * np.sqrt(2), nodes * np.sqrt(2), indexing="ij")
    z = np.stack([za.ravel(), zb.ravel()], axis=1)
    quad_weight = np.outer(weights, weights).ravel() / np.pi
    truth = np.zeros((3, 2))
    for candidate in range(2):
        for cls in range(2):
            draws = means[cls, candidate] + np.sqrt(variances[cls, candidate]) * z
            ell = (-0.5 * (np.log(2 * np.pi * variances[:, candidate])[None] +
                           (draws[:, None] - means[:, candidate][None]) ** 2 /
                           variances[:, candidate][None])).sum(axis=2)
            denominator = logsumexp(lq[:, None, :] + ell[None], axis=2)
            truth[:, candidate] += np.exp(lq[:, cls]) * ((ell[None, :, cls] - denominator) * quad_weight).sum(axis=1)
    convergence, saved_draws = [], None
    for n_samples in (64, 256, 1024, 4096):
        ref = grouped.make_plugin_bank(synthetic, n_samples=n_samples, seed=20261119)
        estimate = grouped.scores(lq, obs, mask, synthetic, method="plugin_eig", plugin=ref)
        error = float(np.max(np.abs(estimate - truth)))
        convergence.append({"samples_per_class": n_samples, "max_absolute_error_nats": error})
        if saved_draws is not None:
            np.testing.assert_array_equal(saved_draws, ref["sobol_normal_draws"][:len(saved_draws)])
        saved_draws = ref["sobol_normal_draws"]
    assert convergence[-1]["max_absolute_error_nats"] < 0.002
    assert np.min(estimate) >= -0.002
    report["checks"]["joint_plugin_integration"] = {"passed": True,
        "reference": "64x64 Gauss-Hermite product quadrature, diagonal 2D Gaussian per class",
        "convergence": convergence, "final_tolerance_nats": 0.002,
        "common_random_number_prefixes_equal": True, "reference_eig_nats": truth.tolist()}
    report["status"] = "passed"
    report["elapsed_seconds"] = time.perf_counter() - started
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(json.dumps({"status": "passed", "elapsed_seconds": report["elapsed_seconds"],
                      "output": str(args.output.resolve()), "scalar_score_max_errors": errors,
                      "plugin_final_max_error": convergence[-1]["max_absolute_error_nats"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
