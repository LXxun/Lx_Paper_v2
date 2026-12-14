#!/usr/bin/env python3
"""Frozen HYD mechanism diagnostics on shared, label-independent channel masks.

All numerical execution is restricted to the project directory on Linux.
No diagnostic/ref-bank fitting and no new adaptive rollout occur here.
The scorer receives observed raw values, their mask and the current posterior;
query labels/unread measurements enter only the subsequent outcome evaluator.
"""
from __future__ import annotations

import os
for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "2"

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import logsumexp
from scipy.stats import chi2
from threadpoolctl import threadpool_limits

TASKS = ("cooler", "valve", "pump", "accumulator")
BUDGETS = (0, 1, 2, 3, 7, 13)
MASK_SEED = 2026112320
SUBSET_SEEDS = tuple(range(2026112321, 2026112326))
PLUGIN_SEED, INDEPENDENT_PLUGIN_SEED = 2026112101, 2026112331
METHODS = ("ccg", "global", "knn", "eig", "separation", "ccg_deploy",
           "global_deploy", "ccg_outer_r", "ccg_deploy_outer_r", "ccg_k0")
CORE_METHODS = ("ccg", "oof_global", "knn_empirical_gain", "plugin_eig",
                "posterior_mean_separation")


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def load_npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def save_json_new(path, record):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(record, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def subsets_from_training(train):
    """Same nested source-group subsets for every task; no query-label access."""
    groups = np.unique(train["group_ids"])
    require(len(groups) == 78, "Expected the original 78 training proxy groups")
    labels = train["y"]
    needed_all = {(ti, int(c)) for ti in range(4) for c in np.unique(labels[:, ti])}
    group_labels = {int(g): {(ti, int(c)) for ti in range(4)
                            for c in np.unique(labels[train["group_ids"] == g, ti])}
                    for g in groups}
    subsets, metadata = [], []
    for seed in SUBSET_SEEDS:
        order = np.random.default_rng(seed).permutation(groups)
        preceding = set()
        for fraction, tag in ((.25, "f25"), (.50, "f50")):
            base_count = int(np.ceil(fraction * len(groups)))
            selected = set(map(int, order[:base_count])) | preceding
            added = []
            covered = set().union(*(group_labels[g] for g in selected))
            while covered != needed_all:
                missing = needed_all - covered
                extra = next((int(g) for g in order if int(g) not in selected
                              and group_labels[int(g)] & missing), None)
                require(extra is not None, "Cannot cover all training target classes")
                selected.add(extra)
                added.append(extra)
                covered |= group_labels[extra]
            require(preceding.issubset(selected), "Subsets are not nested")
            ids = np.flatnonzero(np.isin(train["group_ids"], list(selected)))
            preceding = selected.copy()
            key = f"{tag}_s{seed}"
            subsets.append((key, ids))
            metadata.append({"key": key, "seed": seed, "fraction": fraction,
                             "group_permutation": order.tolist(), "base_group_count": base_count,
                             "actual_group_count": len(selected), "actual_reference_count": len(ids),
                             "selected_group_ids_in_permutation_order": [int(g) for g in order if int(g) in selected],
                             "coverage_added_group_ids": added,
                             "source_cycle_ids": train["cycle_ids"][ids].tolist(),
                             "class_counts_all_tasks": {task: np.bincount(labels[ids, ti]).tolist()
                                                        for ti, task in enumerate(TASKS)},
                             "training_only_selection": True})
    return subsets, metadata


class FrozenScorer:
    """One-state scorer; no query labels or query unread-value backing store."""
    def __init__(self, core, bank, subsets):
        self.core, self.bank, self.subsets = core, bank, subsets
        self.n, self.g, self.f = bank["raw"].shape
        self.c = len(bank["means"])
        self.y = bank["y"]
        self.rows = np.arange(self.n)
        self.class_ids = [np.flatnonzero(self.y == c) for c in range(self.c)]
        self.reference_cache, self.eig_cache = {}, {}
        self.support_names = tuple(f"{m}_{key}" for key, _ in subsets for m in ("ccg", "global", "knn"))

    def _reference_basis(self, mask):
        """Reuse frozen reference projections for each of the fixed masks.

        LDA candidate contrasts depend on query observations only through a
        classwise translation. This exact factorization avoids repeating the
        reference matrix products while preserving the original scorer.
        """
        key = mask.tobytes()
        if key in self.reference_cache:
            return self.reference_cache[key]
        unread = np.flatnonzero(~mask)
        result = {"unread": unread}
        for name, partitions in (("deployment", [(None, self.rows)]),
                                 ("oof", [(fi, np.flatnonzero(self.bank["fold_ids"] == fold))
                                          for fi, fold in enumerate(self.bank["fold_values"])])):
            entries = []
            for fi, ids in partitions:
                groups = []
                for j in unread:
                    state, item = self.core._conditional_cache(self.bank, mask, int(j), fi)
                    model = state["model"]
                    ref = ((self.bank["raw"][ids, j] - model["scaler_mean"][j])
                           / model["scaler_scale"][j])
                    base = ((ref - item["offsets"][0]) @ item["precision_delta"]
                            - .5 * np.square(item["whitened_delta"]).sum(axis=1))
                    groups.append((state, item, base))
                entries.append((ids, groups))
            result[name] = entries
        self.reference_cache[key] = result
        return result

    def reference_gains(self, lq, obs, mask):
        basis = self._reference_basis(mask)
        matrices = []
        for name in ("oof", "deployment"):
            ell = np.empty((self.n, self.c, len(basis["unread"])))
            for ids, groups in basis[name]:
                for jj, (state, item, base) in enumerate(groups):
                    observed = self.core._observed_standardized(obs, state)
                    translation = (observed @ item["regression"]) @ item["precision_delta"]
                    ell[ids, :, jj] = base - translation[None]
            true_class = np.take_along_axis(ell, self.y[:, None, None], axis=1)[:, 0]
            matrices.append(true_class - logsumexp(lq[None, :, None] + ell, axis=1))
        return basis["unread"], matrices[0], matrices[1]

    def _weights(self, distance, ids, posterior, outer=None, kappa=8.):
        weights = np.zeros(self.n)
        global_weights = np.zeros(self.n)
        ess, rho = np.empty(self.c), np.empty(self.c)
        outer = posterior if outer is None else outer
        for c in range(self.c):
            members = ids[self.y[ids] == c]
            require(len(members) > 0, "Missing reference class")
            logits = -distance[members] / (2 * .5 ** 2)
            unshrunk = np.exp(logits - logsumexp(logits))
            ess[c] = 1 / np.square(unshrunk).sum()
            rho[c] = ess[c] / (ess[c] + kappa)
            weights[members] = outer[c] * (rho[c] * unshrunk + (1 - rho[c]) / len(members))
            global_weights[members] = outer[c] / len(members)
        return weights, global_weights, ess, rho

    def eig(self, lq, mask, unread, n=8192, seed=PLUGIN_SEED):
        draws = self.core._normal_draws(self.bank, n, seed)
        result = np.empty(len(unread))
        for jj, j in enumerate(unread):
            key = (mask.tobytes(), int(j), n, seed)
            if key not in self.eig_cache:
                _, item = self.core._conditional_cache(self.bank, mask, int(j))
                delta = item["whitened_delta"]
                projection = draws @ delta.T
                shifts = delta @ delta.T - .5 * np.square(delta).sum(axis=1)[None]
                self.eig_cache[key] = (projection, shifts)
            projection, shifts = self.eig_cache[key]
            class_gains = np.empty(self.c)
            for c in range(self.c):
                ell = projection + shifts[c]
                class_gains[c] = np.mean(ell[:, c] - logsumexp(lq[None] + ell, axis=1))
            result[jj] = np.exp(lq) @ class_gains
        return result

    def score(self, lq, obs, mask):
        require(mask.shape == (self.g,) and mask.dtype == bool, "Expected a physical-channel mask")
        require(obs.shape == (self.g, self.f), "Unexpected observed-state shape")
        require(np.isnan(obs[~mask]).all() and np.isfinite(obs[mask]).all(), "Unread values at scorer boundary")
        require(lq.shape == (self.c,) and np.isfinite(lq).all(), "Bad current posterior")
        require(abs(logsumexp(lq)) < 1e-10, "Unnormalized posterior")
        unread, goof, gdeploy = self.reference_gains(lq, obs, mask)
        q = np.exp(lq)
        if mask.any():
            observed = (obs - self.bank["scaler_mean"]) / self.bank["scaler_scale"]
            diff2 = np.square(observed[mask][None] - self.bank["X"][:, mask])
            distance = (diff2 / self.bank["variances"][self.y][:, mask]).mean(axis=(1, 2))
            knn_distance = diff2.mean(axis=(1, 2))
            neighbors = np.argsort(knn_distance, kind="stable")[:40]
        else:
            distance = knn_distance = np.zeros(self.n)
            neighbors = self.rows
        r = np.bincount(self.y[neighbors], minlength=self.c) / len(neighbors)
        wc, wg, ess, rho = self._weights(distance, self.rows, q)
        wr, _, _, _ = self._weights(distance, self.rows, q, outer=r)
        w0, _, _, _ = self._weights(distance, self.rows, q, kappa=0.)
        values = np.full((self.g, len(METHODS)), -np.inf)
        values[unread, 0] = wc @ goof
        values[unread, 1] = wg @ goof
        values[unread, 2] = gdeploy[neighbors].mean(axis=0)
        values[unread, 3] = self.eig(lq, mask, unread)
        for jj, j in enumerate(unread):
            _, item = self.core._conditional_cache(self.bank, mask, int(j))
            mu = item["offsets"] - item["offsets"][0]
            values[j, 4] = np.mean(q @ np.square(mu) - np.square(q @ mu))
        values[unread, 5] = wc @ gdeploy
        values[unread, 6] = wg @ gdeploy
        values[unread, 7] = wr @ goof
        values[unread, 8] = wr @ gdeploy
        values[unread, 9] = w0 @ goof
        support = np.full((self.g, len(self.support_names)), -np.inf)
        support_ess, support_rho = [], []
        for si, (_, ids) in enumerate(self.subsets):
            wcs, wgs, es, rs = self._weights(distance, ids, q)
            selected = ids[np.argsort(knn_distance[ids], kind="stable")[:min(40, len(ids))]] if mask.any() else ids
            support[unread, 3 * si] = wcs @ goof
            support[unread, 3 * si + 1] = wgs @ goof
            support[unread, 3 * si + 2] = gdeploy[selected].mean(axis=0)
            support_ess.append(es)
            support_rho.append(rs)
        require(np.isfinite(values[unread]).all() and np.isfinite(support[unread]).all(), "Nonfinite candidate scores")
        return {"scores": values, "support_scores": support, "class_ess": ess, "class_rho": rho,
                "support_class_ess": np.stack(support_ess, axis=1),
                "support_class_rho": np.stack(support_rho, axis=1),
                "q_tv_knn": float(.5 * np.abs(q - r).sum()), "knn_class_probability": r,
                "knn_mean_squared_distance": float(knn_distance[neighbors].mean())}


def evaluate_outcomes(core, bank, obs, mask, lq, query_raw, label):
    """Label/unread-value boundary: executed only after all scores are fixed."""
    g, f = obs.shape
    delta = np.full(g, np.nan)
    accuracy = np.full(g, np.nan)
    mahal = np.full(g, np.nan)
    tail = np.zeros(g, bool)
    cutoff = chi2.ppf(.95, f)
    before_correct = int(lq.argmax() == label)
    for j in np.flatnonzero(~mask):
        ell = core._candidate_contrasts(obs, mask, bank, int(j), query_raw[j:j + 1])[0]
        updated = lq + ell
        delta[j] = ell[label] - logsumexp(updated)
        accuracy[j] = int(updated.argmax() == label) - before_correct
        state, item = core._conditional_cache(bank, mask, int(j))
        mean, _ = core.conditional_parameters(obs, mask, bank, int(j))
        fitted = state["model"]
        x = (query_raw[j] - fitted["scaler_mean"][j]) / fitted["scaler_scale"][j]
        residual = solve_triangular(item["factor"][0], x - mean[label], lower=True, check_finite=False)
        squared = float(residual @ residual)
        mahal[j] = squared / f
        tail[j] = squared > cutoff
    return delta, accuracy, mahal, tail


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--cohort", choices=("development", "test"), required=True)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    root, project = args.root.resolve(), args.project_root.resolve()
    require(platform.system() == "Linux" and root.is_relative_to(Path(__file__).resolve().parents[3]), "Server-only execution")
    require(project.is_relative_to(Path(__file__).resolve().parents[3]) and root != project, "Independent experiment root required")
    backend = project / "experiments/hydraulic_partial_observation"
    trainpath = project / "experiments/hydraulic_diagnostic_adaptation/data/train_temporal.npz"
    datapath = (trainpath if args.smoke else project / (
        "experiments/hydraulic_development_validation/data/validation_temporal.npz" if args.cohort == "development"
        else "experiments/hydraulic_final_test/data/test_temporal.npz"))
    corepath = backend / "scripts/lda_acquisition.py"
    bankpath = backend / "models" / f"full_train_{args.task}.npz"
    paths = [Path(__file__).resolve(), corepath, trainpath, datapath, bankpath,
             backend / "models/bank_manifest.json", root / "configs/protocol.json"]
    require(all(p.is_file() for p in paths), "Missing frozen input or current experiment protocol")
    input_hashes = {str(p): sha(p) for p in paths}
    stem = f"hydraulic_{args.task}_{args.cohort}"
    folder = root / ("smoke" if args.smoke else "states")
    output, metadata_path = folder / f"{stem}.npz", folder / f"{stem}.json"
    started_path = folder / f"{stem}.started.json"
    if output.exists() and metadata_path.exists():
        prior = json.loads(metadata_path.read_text())
        require(prior["status"] == "PASS" and prior["inputs_sha256"] == input_hashes
                and prior["output_sha256"] == sha(output), "Completed result changed; preserve and investigate")
        print(json.dumps({"status": "already_complete", "output": str(output)}), flush=True)
        return
    require(not output.exists() and not metadata_path.exists() and not started_path.exists(), "Preserve partial artifacts; archive before an explicit restart")
    folder.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    save_json_new(started_path, {"utc": utc(), "command": [sys.executable, *sys.argv],
                                 "inputs_sha256": input_hashes, "smoke": args.smoke})
    spec = importlib.util.spec_from_file_location("mechanism_frozen_hydraulic", corepath)
    core = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = core
    spec.loader.exec_module(core)
    bank, train, data = core.load_bank(bankpath), load_npz(trainpath), load_npz(datapath)
    manifest = json.loads((backend / "models/bank_manifest.json").read_text())
    require(manifest[f"full_train_{args.task}"]["sha256"] == sha(bankpath), "Original bank manifest mismatch")
    ti = TASKS.index(args.task)
    require(train["X"].shape == (1360, 14, 16), "Unexpected training representation")
    np.testing.assert_array_equal(bank["raw"], train["X"])
    np.testing.assert_array_equal(bank["y"], train["y"][:, ti])
    for bkey, tkey in (("source_cycle_ids", "cycle_ids"), ("source_group_ids", "group_ids"), ("fold_ids", "fold_ids")):
        np.testing.assert_array_equal(bank[bkey], train[tkey])
    if args.smoke:
        data = {k: v[:8] if isinstance(v, np.ndarray) and v.ndim and len(v) == 1360 else v for k, v in data.items()}
    else:
        require(len(data["X"]) == (422 if args.cohort == "development" else 423), "Unexpected original cohort")
        require(not set(data["cycle_ids"]) & set(train["cycle_ids"]), "Source overlap")
        require(not set(data["group_ids"]) & set(train["group_ids"]), "Proxy-group overlap")
    subsets, subset_metadata = subsets_from_training(train)
    scorer = FrozenScorer(core, bank, subsets)
    rng = np.random.default_rng(MASK_SEED)
    templates = np.stack([rng.permutation(14) for _ in range(8)])
    template_ids = np.asarray([int.from_bytes(hashlib.sha256(f"{MASK_SEED}|{int(cid)}".encode()).digest()[:8], "big") % 8
                               for cid in data["cycle_ids"]], dtype=np.int64)
    n, c, ns = len(data["X"]), len(bank["means"]), len(data["X"]) * len(BUDGETS)
    source = np.repeat(np.arange(n), len(BUDGETS))
    budget = np.tile(np.asarray(BUDGETS), n)
    mask = np.zeros((ns, 14), bool)
    for s, (row, t) in enumerate(zip(source, budget)):
        mask[s, templates[template_ids[row], :t]] = True
    arrays = {"source": source, "source_id": data["cycle_ids"][source], "cluster": data["group_ids"][source],
              "y": data["y"][source, ti], "budget": budget, "mask": mask, "candidate_mask": ~mask,
              "logq": np.empty((ns, c)), "Delta": np.full((ns, 14), np.nan),
              "delta_accuracy": np.full((ns, 14), np.nan), "methods": np.asarray(METHODS),
              "scores": np.full((ns, 14, len(METHODS)), -np.inf),
              "class_ess": np.empty((ns, c)), "class_rho": np.empty((ns, c)),
              "mahal_ratio": np.full((ns, 14), np.nan), "mahal_tail": np.zeros((ns, 14), bool),
              "q_tv_knn": np.empty(ns), "knn_class_probability": np.empty((ns, c)),
              "knn_mean_squared_distance": np.empty(ns),
              "support_scores": np.full((ns, 14, len(scorer.support_names)), -np.inf),
              "support_methods": np.asarray(scorer.support_names),
              "support_class_ess": np.empty((ns, c, len(subsets))),
              "support_class_rho": np.empty((ns, c, len(subsets))),
              "support_ess_methods": np.asarray([key for key, _ in subsets]),
              "mask_template_id": template_ids[source], "mask_templates": templates}
    check_errors = {name: 0. for name in CORE_METHODS}
    precision_records = []
    max_update_error = 0.
    with threadpool_limits(limits=2):
        for s, row in enumerate(source):
            observed = np.where(mask[s, :, None], data["X"][row], np.nan)
            lq = core.posterior(observed[None], mask[s:s+1], bank)[0]
            record = scorer.score(lq, observed, mask[s])
            arrays["logq"][s] = lq
            for key, value in record.items():
                arrays[key][s] = value
            unread = np.flatnonzero(~mask[s])
            if s < min(12, ns):
                for mi, method in enumerate(CORE_METHODS):
                    original = core.scores(lq[None], observed[None], mask[s:s+1], bank, method=method,
                                           bandwidth=.5, kappa=8., knn_k=40, plugin_n=8192, plugin_seed=PLUGIN_SEED)[0]
                    np.testing.assert_allclose(record["scores"][unread, mi], original[unread], rtol=3e-10, atol=3e-9)
                    check_errors[method] = max(check_errors[method], float(np.max(np.abs(record["scores"][unread, mi] - original[unread]))))
                baseline = record["scores"][unread, 3]
                high = scorer.eig(lq, mask[s], unread, n=16384, seed=PLUGIN_SEED)
                independent = scorer.eig(lq, mask[s], unread, n=8192, seed=INDEPENDENT_PLUGIN_SEED)
                precision_records.append({"state_index": s, "source_id": int(data["cycle_ids"][row]),
                    "budget": int(budget[s]), "candidate_channels": unread.tolist(),
                    "baseline_8192": baseline.tolist(), "higher_16384": high.tolist(),
                    "independent_8192": independent.tolist(),
                    "maximum_higher_q_absolute_difference": float(np.max(np.abs(high - baseline))),
                    "maximum_independent_seed_absolute_difference": float(np.max(np.abs(independent - baseline))),
                    "baseline_action": int(unread[baseline.argmax()]),
                    "higher_q_action": int(unread[high.argmax()]),
                    "independent_seed_action": int(unread[independent.argmax()])})
            # Query labels and unread measurements enter only after score completion.
            delta, accuracy, mahal, tail = evaluate_outcomes(core, bank, observed, mask[s], lq,
                                                             data["X"][row], int(arrays["y"][s]))
            arrays["Delta"][s], arrays["delta_accuracy"][s] = delta, accuracy
            arrays["mahal_ratio"][s], arrays["mahal_tail"][s] = mahal, tail
            if s < min(12, ns):
                j = int(unread[np.argmax(record["scores"][unread, 0])])
                newmask = mask[s].copy(); newmask[j] = True
                newobs = observed.copy(); newobs[j] = data["X"][row, j]
                direct = core.posterior(newobs[None], newmask[None], bank)[0]
                label = int(arrays["y"][s])
                error = abs(float(direct[label] - lq[label] - delta[j]))
                max_update_error = max(max_update_error, error)
                np.testing.assert_allclose(direct[label] - lq[label], delta[j], rtol=2e-8, atol=2e-7)
            if (s + 1) % 100 == 0 or s + 1 == ns:
                print(json.dumps({"task": args.task, "cohort": args.cohort, "states_done": s + 1,
                                  "states_total": ns, "elapsed_seconds": time.perf_counter() - start}), flush=True)
    require(np.isfinite(arrays["Delta"][arrays["candidate_mask"]]).all(), "Nonfinite actual gains")
    require(np.isfinite(arrays["mahal_ratio"][arrays["candidate_mask"]]).all(), "Nonfinite diagnostic residuals")
    require(input_hashes == {p: sha(p) for p in input_hashes}, "Frozen input changed during diagnosis")
    with output.open("xb") as handle:
        np.savez_compressed(handle, **arrays)
    report = {"status": "PASS", "exploratory": True, "task": args.task, "cohort": args.cohort,
              "smoke_training_only": args.smoke, "utc": utc(), "states": ns, "sources": n,
              "proxy_groups": len(np.unique(data["group_ids"])), "budgets": list(BUDGETS),
              "physical_channels": data["physical_channels"].tolist(), "features_per_channel": 16,
              "source_class_counts": np.bincount(data["y"][:, ti]).tolist(),
              "methods": list(METHODS), "support_methods": list(scorer.support_names),
              "reference_gain_target": "signed deployment log-score gain; OOF and deployment reference contrasts computed once per state; actual outcomes after all scoring",
              "outer_r_definition": "Original full-reference kNN empirical class frequencies; same current q retained inside gain denominator; t0 uses all references",
              "support_definition": "Frozen original models/scalers/context variances/fold models; nested training proxy-group subsets common to all four tasks; class coverage uses training labels only",
              "support_subsets": subset_metadata,
              "mask_rule": {"seed": MASK_SEED, "templates": templates.tolist(),
                            "assignment": "int.from_bytes(sha256(f'{seed}|{cycle_id}').digest()[:8], 'big') % 8", "label_independent": True},
              "core_checks": {"states_checked": min(12, ns), "maximum_score_absolute_error": check_errors,
                              "maximum_direct_update_gain_error": max_update_error},
              "eig_precision": {"state_rule": "first two sources, each of the six frozen budgets",
                                "baseline_n": 8192, "baseline_seed": PLUGIN_SEED, "higher_n": 16384,
                                "independent_n": 8192, "independent_seed": INDEPENDENT_PLUGIN_SEED,
                                "no_result_dependent_Q_selection": True, "records": precision_records},
              "model_fits": 0, "new_rollouts": 0, "runtime_seconds": time.perf_counter() - start,
              "python": sys.version, "numpy": np.__version__, "threads": 2,
              "inputs_sha256": input_hashes, "output_sha256": sha(output),
              "command": [sys.executable, *sys.argv]}
    save_json_new(metadata_path, report)
    print(json.dumps({"status": "PASS", "task": args.task, "cohort": args.cohort,
                      "output": str(output), "runtime_seconds": report["runtime_seconds"]}), flush=True)


if __name__ == "__main__":
    main()
