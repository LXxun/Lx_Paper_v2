#!/usr/bin/env python3
"""Isolate the outer class weights on frozen shared-state SCM experiments.

Only the training reference bank and its existing OOF likelihoods fit the
calibrator. All six calibrators are saved and locked before evaluation arrays
are loaded. No diagnostic model, reference likelihood or oracle is refitted.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import shutil
import time

import numpy as np

import reliability_core as original_core
import reliability_weight_core as weight_core

VERSION = "outer_weight_shared_state_v2"
GRAPH_SEEDS = (2026111801, 2026111802, 2026111803)
QUALITIES = ("clean", "perturbed")
METHODS = ("q", "neighbor", "half", "global", "temperature", "gate", "true_weight_probe")
BACKGROUND = "background_knn_full"
ALL_METHODS = METHODS + (BACKGROUND,)
BASELINES = ("q", "global", "neighbor", "temperature")
CALIBRATION_BASE_SEED = 2026111809
BOOTSTRAP_DRAWS = 2000
H_BANDWIDTH = 0.5
KAPPA = 8.0
NEGATIVE_TOLERANCE = 0.002
KL_PROBABILITY_FLOOR = 1e-300


def utc():
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 ** 2), b""):
            digest.update(block)
    return digest.hexdigest()


def safe(value):
    if isinstance(value, dict):
        return {str(k): safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return safe(value.tolist())
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def dump(path, value):
    Path(path).write_text(json.dumps(safe(value), ensure_ascii=False, indent=2,
                                    allow_nan=False), encoding="utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key].copy() for key in archive.files}


def manifest(folder):
    return {p.relative_to(folder).as_posix(): {"sha256": sha(p), "bytes": p.stat().st_size}
            for p in sorted(folder.rglob("*")) if p.is_file()}


def derived_seed(*items):
    return int(np.random.SeedSequence(items).generate_state(1, dtype=np.uint64)[0])


def verify_original_archive(source, before):
    expected = read_json(source / "artifact_sha256.json")
    for name, digest in expected.items():
        value = digest["sha256"] if isinstance(digest, dict) else digest
        if name not in before or before[name]["sha256"] != value:
            raise ValueError("Frozen SCM source artifact fails its own manifest: " + name)
    config = read_json(source / "configuration_frozen_before_run.json")
    if tuple(config["graph_seeds"]) != GRAPH_SEEDS or config["fixed_diagnostic_member"] != 0:
        raise ValueError("Unexpected frozen SCM design")
    for key, expected_value in (("h", H_BANDWIDTH), ("kappa", KAPPA),
                                ("negative_gain_tolerance", NEGATIVE_TOLERANCE)):
        if config[key] != expected_value:
            raise ValueError("Source configuration differs on " + key)
    return config


def training_bank(path, quality):
    # Deliberately do not read shared-state, oracle, or generated query files.
    with np.load(path, allow_pickle=False) as archive:
        bank = {"X": archive["train_x"].copy(), "y": archive["train_y"].copy(),
                "means": archive[f"mu_{quality}"][0].copy(),
                "variances": archive[f"var_{quality}"][0].copy(),
                "oof_terms": archive[f"oof_terms_{quality}"].copy()}
        folds = archive["fold_ids"].copy()
    n, d = bank["X"].shape
    c = len(bank["means"])
    if folds.shape != (n,) or set(np.unique(folds)) != set(range(5)):
        raise ValueError("Expected existing five-fold training split")
    if bank["oof_terms"].shape != (n, c, d) or not np.isfinite(bank["oof_terms"]).all():
        raise ValueError("Invalid frozen OOF likelihood bank")
    return bank, folds


def audit_training_states(states, bank, folds):
    required = ("source_row", "fold_id", "mask", "observed_x", "logq", "q", "r",
                "labels", "budget", "training_weight", "neighbor_indices")
    if any(key not in states for key in required) or any(not isinstance(v, np.ndarray) for v in states.values()):
        raise ValueError("Calibration states must contain required non-object NumPy arrays")
    if any(v.dtype.hasobject for v in states.values()):
        raise ValueError("Object arrays cannot enter the calibration archive")
    rows, mask = states["source_row"], states["mask"]
    n, d = bank["X"].shape
    budgets = np.array([b for b in (0, 1, 2, 4, 8, 12, 16) if b < d])
    if mask.dtype != bool or mask.shape != (n * len(budgets), d):
        raise ValueError("Unexpected fixed random-mask training pool")
    np.testing.assert_array_equal(states["fold_id"], folds[rows])
    np.testing.assert_array_equal(states["labels"], bank["y"][rows])
    np.testing.assert_array_equal(states["budget"], mask.sum(axis=1))
    np.testing.assert_array_equal(states["observed_x"][mask], bank["X"][rows][mask])
    if not np.isnan(states["observed_x"][~mask]).all():
        raise ValueError("Calibration exposes unobserved feature values")
    expected_logq = original_core.log_softmax(np.where(mask[:, None, :], bank["oof_terms"][rows], 0).sum(axis=2))
    np.testing.assert_allclose(states["logq"], expected_logq, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(states["q"], np.exp(expected_logq), atol=1e-12)
    for row in range(n):
        np.testing.assert_array_equal(np.sort(states["budget"][rows == row]), budgets)
    indices = states["neighbor_indices"]
    if indices.shape[0] != len(rows) or not np.issubdtype(indices.dtype, np.integer):
        raise ValueError("Neighbor audit indices must use original training row numbers")
    valid = indices >= 0
    if (indices[valid] >= n).any():
        raise ValueError("Neighbor index is outside the training bank")
    if (folds[indices[valid]] == np.broadcast_to(states["fold_id"][:, None], indices.shape)[valid]).any():
        raise ValueError("A calibration neighbor belongs to the held-out fold")
    weights = states["training_weight"]
    if (weights < 0).any() or not np.isfinite(weights).all() or weights.sum() <= 0:
        raise ValueError("Invalid calibration training weights")
    class_mass = np.array([weights[states["labels"] == c].sum() for c in range(len(bank["means"]))])
    np.testing.assert_allclose(class_mass, class_mass.mean(), rtol=1e-12, atol=1e-12)
    return {"states": len(rows), "source_training_runs": n, "budgets": budgets,
            "held_out_fold_neighbors": 0, "q_reproduced_from_frozen_oof": True,
            "unread_values_all_nan": True, "balanced_class_mass": class_mass}


def validate_eval(states, sources):
    mask, obs, logq = states["mask"], states["observed_x"], states["logq"]
    rows, y = states["source_rows"], states["source_y"]
    n, d = mask.shape
    if mask.dtype != bool or obs.shape != (n, d) or n != 320:
        raise ValueError("Unexpected frozen shared-state layout")
    np.testing.assert_array_equal(rows, sources["source_rows"])
    np.testing.assert_array_equal(mask, sources["masks"])
    np.testing.assert_array_equal(y, sources["y"][rows])
    np.testing.assert_array_equal(np.bincount(rows, minlength=len(sources["y"])), 2)
    np.testing.assert_array_equal(obs[mask], sources["x"][rows][mask])
    if not np.isnan(obs[~mask]).all() or not np.isfinite(obs[mask]).all():
        raise ValueError("Observed values must be finite and hidden values must be NaN")
    oracle = states["oracle_gain"]
    if not np.isnan(oracle[mask]).all() or not np.isfinite(oracle[~mask]).all():
        raise ValueError("Invalid original conditional oracle")
    if not np.isfinite(logq).all() or np.any(mask.all(axis=1)):
        raise ValueError("Invalid diagnostic log posterior or no candidate remaining")
    np.testing.assert_allclose(np.exp(logq).sum(axis=1), 1, atol=1e-12)
    truth = states["true_conditional_class_posterior"]
    if truth.shape != logq.shape or not np.isfinite(truth).all() or (truth < 0).any():
        raise ValueError("Invalid true conditional class posterior")
    np.testing.assert_allclose(truth.sum(axis=1), 1, atol=1e-12)


def evaluate_fixed_h(states, bank, model, device):
    logq, obs, mask = (states[key] for key in ("logq", "observed_x", "mask"))
    # H receives original log q, never auxiliary class weights or query labels.
    h = weight_core.class_conditional_gains(logq, obs, mask, bank, device=device,
                                            h=H_BANDWIDTH, kappa=KAPPA)
    if h.shape != (len(logq), logq.shape[1], mask.shape[1]) or not np.isfinite(h).all():
        raise ValueError("Invalid shared class-conditional gain tensor")
    if np.any(h[np.broadcast_to(mask[:, None, :], h.shape)] != 0):
        raise ValueError("Read-channel H values must be zero")
    prediction = weight_core.outer_weights(logq, obs, mask, bank, model)
    weights = dict(prediction["weights"])
    if set(weights) != set(METHODS[:-1]):
        raise ValueError("Unexpected prespecified outer weight methods")
    weights["true_weight_probe"] = states["true_conditional_class_posterior"].copy()
    np.testing.assert_allclose(weights["q"], np.exp(logq), rtol=1e-12, atol=1e-12)
    scores = {}
    for method, r in weights.items():
        if r.shape != logq.shape or not np.isfinite(r).all() or (r < 0).any():
            raise ValueError("Invalid class weights for " + method)
        np.testing.assert_allclose(r.sum(axis=1), 1, atol=1e-12)
        scores[method] = weight_core.weighted_scores(h, r, mask)
        expected = np.einsum("bcd,bc->bd", h, r)
        expected[mask] = -np.inf
        np.testing.assert_allclose(scores[method], expected, rtol=1e-11, atol=1e-11)
    valid = ~mask
    np.testing.assert_allclose(scores["q"][valid], states["score_ccg"][valid],
                               rtol=1e-9, atol=1e-9, err_msg="r=q must reproduce frozen CCG v1")
    # Background is the complete original kNN rule, not a one-factor ablation.
    scores[BACKGROUND] = states["score_knn_empirical_gain"].copy()
    for method, values in scores.items():
        if values.shape != mask.shape or not np.isfinite(values[valid]).all() or not np.isneginf(values[mask]).all():
            raise ValueError("Invalid selected-channel mask for " + method)
    alpha = dict(prediction["alpha"])
    alpha.update(q=np.zeros(len(logq)), neighbor=np.ones(len(logq)))
    for method, a in alpha.items():
        if np.asarray(a).shape != (len(logq),) or not np.isfinite(a).all() or np.any((a < 0) | (a > 1)):
            raise ValueError("Invalid mixing alpha for " + method)
    return h, weights, scores, alpha, prediction["diagnostics"]


def measurements(states, h, weights, scores, alpha):
    mask, truth, oracle = states["mask"], states["true_conditional_class_posterior"], states["oracle_gain"]
    n = len(mask)
    best = np.nanmax(oracle, axis=1)
    result, state_records, candidate_records = {}, [], []
    q = np.exp(states["logq"])
    diagnostic_correct = q.argmax(axis=1) == states["source_y"]
    wrong_confident = (~diagnostic_correct) & (q.max(axis=1) >= 0.8)
    for method in ALL_METHODS:
        chosen = scores[method].argmax(axis=1)
        gain = oracle[np.arange(n), chosen]
        error = np.where(mask, 0, scores[method]) - np.where(mask, 0, oracle)
        mae = np.abs(error).sum(axis=1) / (~mask).sum(axis=1)
        tv, kl = np.full(n, np.nan), np.full(n, np.nan)
        if method in weights:
            r = weights[method]
            tv = 0.5 * np.abs(truth - r).sum(axis=1)
            # Metric-only clipping; no change to the distributions used in H or scoring.
            logtruth = np.log(np.maximum(truth, KL_PROBABILITY_FLOOR))
            logr = np.log(np.maximum(r, KL_PROBABILITY_FLOOR))
            kl = np.sum(truth * (logtruth - logr), axis=1)
            if np.any(kl < -1e-10):
                raise ValueError("Negative KL divergence beyond floating-point tolerance")
            kl = np.maximum(kl, 0)
        result[method] = {"regret": best - gain, "gain": gain, "candidate_mae": mae,
                          "weight_tv": tv, "weight_kl": kl,
                          "negative": (gain < -NEGATIVE_TOLERANCE).astype(float),
                          "raw_negative": (gain < 0).astype(float),
                          "near_zero": (np.abs(gain) <= NEGATIVE_TOLERANCE).astype(float),
                          "alpha": alpha.get(method, np.full(n, np.nan)), "chosen_channel": chosen}
        if np.any(result[method]["regret"] < -1e-12):
            raise ValueError("Selection regret is negative")
        for i in range(n):
            state_records.append({"state": i, "source_run": int(states["source_rows"][i]),
                "class": int(states["source_y"][i]), "budget": int(mask[i].sum()), "method": method,
                "is_single_factor": method != BACKGROUND,
                "diagnostic_class": int(q[i].argmax()), "diagnostic_confidence": q[i].max(),
                "high_confidence_wrong": bool(wrong_confident[i]),
                **{key: values[i] for key, values in result[method].items()}})
    for i in range(n):
        for j in np.flatnonzero(~mask[i]):
            candidate_records.append({"state": i, "source_run": int(states["source_rows"][i]),
                "class": int(states["source_y"][i]), "budget": int(mask[i].sum()), "channel": int(j),
                "oracle_gain": oracle[i, j], **{f"H_class_{c}": h[i, c, j] for c in range(h.shape[1])},
                **{f"score_{method}": scores[method][i, j] for method in ALL_METHODS}})
    strata = {"all": np.ones(n, dtype=bool), "diagnostic_correct": diagnostic_correct,
              "high_confidence_wrong": wrong_confident,
              "gate_alpha_low": alpha["gate"] < 1 / 3,
              "gate_alpha_mid": (alpha["gate"] >= 1 / 3) & (alpha["gate"] < 2 / 3),
              "gate_alpha_high": alpha["gate"] >= 2 / 3}
    strata.update({f"budget_{int(b)}": mask.sum(axis=1) == b for b in np.unique(mask.sum(axis=1))})
    summaries = {}
    for name, included in strata.items():
        entry = {"states": int(included.sum()),
                 "source_runs": len(np.unique(states["source_rows"][included])), "methods": {}}
        for method, values in result.items():
            metrics = {}
            for key, value in values.items():
                if key == "chosen_channel":
                    continue
                valid = included & np.isfinite(value)
                metrics[key] = float(value[valid].mean()) if valid.any() else None
            valid_alpha = values["alpha"][included & np.isfinite(values["alpha"])]
            metrics["alpha_quantiles_p10_p50_p90"] = np.quantile(valid_alpha, [.1, .5, .9]) if len(valid_alpha) else None
            entry["methods"][method] = metrics
        summaries[name] = entry
    return result, summaries, state_records, candidate_records


def bootstrap(values, rows, source_y, graph_seed):
    """A draw resamples runs within each class, retaining both shared states."""
    seed = derived_seed(CALIBRATION_BASE_SEED, graph_seed, 411)
    rng = np.random.default_rng(seed)
    clusters = [np.flatnonzero(rows == source) for source in range(len(source_y))]
    if any(len(ids) != 2 for ids in clusters):
        raise ValueError("Bootstrap requires both states for every source run")
    classes = np.unique(source_y)
    sampled = [rng.choice(np.flatnonzero(source_y == c),
                          size=(BOOTSTRAP_DRAWS, np.sum(source_y == c)), replace=True) for c in classes]
    samples = np.concatenate(sampled, axis=1)
    distributions, points, absolute = {}, {}, {}
    for method, metrics in values.items():
        absolute[method] = {}
        for key in ("regret", "gain", "negative", "candidate_mae", "weight_tv", "weight_kl", "alpha"):
            if not np.isfinite(metrics[key]).all():
                continue
            run_means = np.array([metrics[key][indices].mean() for indices in clusters])
            distribution = np.stack([run_means[ids].mean(axis=1) for ids in sampled]).mean(axis=0)
            point = np.mean([run_means[source_y == c].mean() for c in classes])
            points[(method, key)], distributions[f"{method}__{key}"] = point, distribution
            absolute[method][key] = {"mean": point, "ci95": np.percentile(distribution, [2.5, 97.5])}
    comparisons = {}
    for baseline in BASELINES:
        comparisons[baseline] = {}
        for key in ("regret", "weight_tv"):
            diff = distributions[f"{baseline}__{key}"] - distributions[f"gate__{key}"]
            comparisons[baseline][key] = {"baseline_minus_gate": points[(baseline, key)] - points[("gate", key)],
                                          "ci95": np.percentile(diff, [2.5, 97.5])}
    return {"seed": seed, "draws": BOOTSTRAP_DRAWS,
            "unit": "source run, both states retained; paired class-stratified resampling",
            "difference_sign": "baseline minus gate; positive values favor gate",
            "absolute": absolute, "comparisons": comparisons}, {"sampled_source_rows": samples, **distributions}


def write_csv(path, records):
    with Path(path).open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(safe(record) for record in records)


def flatten_arrays(data, prefix=""):
    result = {}
    for key, value in data.items():
        name = prefix + key
        if isinstance(value, dict):
            result.update(flatten_arrays(value, name + "__"))
        elif isinstance(value, np.ndarray) and not value.dtype.hasobject:
            result[name] = value
    return result


def write_report(path, conditions):
    lines = ["# EXP-009：外层类别权重单因素机制检验", "",
        "本实验复用 EXP-007 的三个图、六种图/模型条件和冻结共享状态。校准仅使用各图原训练参考库及既有 OOF 预测；全部校准器先冻结，再读取评估状态。该分析不属于新增独立确认。", "",
        "固定原诊断 q、H、类内权重及诊断更新，仅改变外层类别概率 r。gate 是运行前指定主方法；true_weight_probe 使用真实条件类别概率，但 H 仍有估计误差，因此不是性能上界。background_knn_full 是原完整近邻方法，不能把它与 gate 的差异解释为单一权重因素。", "",
        "| 图/条件 | q regret | gate regret | neighbor regret | global regret | temperature regret | probe regret | 完整 kNN regret |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for item in conditions:
        m = item["summary"]["all"]["methods"]
        order = ("q", "gate", "neighbor", "global", "temperature", "true_weight_probe", BACKGROUND)
        lines.append(f"| {item['graph_seed']} / {item['quality']} | " + " | ".join(f"{m[key]['regret']:.6f}" for key in order) + " |")
    lines += ["", "所有配对差值均为“基线 − gate”，正值表示 gate 改善；95% 区间使用 2000 次按类别分层的来源运行配对 bootstrap，每次保留同一运行的两个状态。六条件分别报告。", "",
              "| 图/条件 | 对照 | regret 改善 [95% CI] | 权重 TV 改善 [95% CI] |", "|---|---|---:|---:|"]
    for item in conditions:
        for baseline, comparison in item["bootstrap"]["comparisons"].items():
            def cell(metric):
                value = comparison[metric]
                return f"{value['baseline_minus_gate']:+.6f} [{value['ci95'][0]:+.6f}, {value['ci95'][1]:+.6f}]"
            lines.append(f"| {item['graph_seed']} / {item['quality']} | {baseline} | {cell('regret')} | {cell('weight_tv')} |")
    lines += ["", "| 图/条件 | gate α均值 | α的10/50/90分位数 | q TV | gate TV | gate 候选MAE | gate 负收益率 |", "|---|---:|---|---:|---:|---:|---:|"]
    for item in conditions:
        methods = item["summary"]["all"]["methods"]
        g = methods["gate"]
        quantiles = "/".join(f"{v:.4f}" for v in g["alpha_quantiles_p10_p50_p90"])
        lines.append(f"| {item['graph_seed']} / {item['quality']} | {g['alpha']:.4f} | {quantiles} | {methods['q']['weight_tv']:.6f} | {g['weight_tv']:.6f} | {g['candidate_mae']:.6f} | {100*g['negative']:.2f}% |")
    lines += ["", "完整 half 对照、预算与固定 α 区间分层、高置信错误状态、原始负收益及近零收益均在 summary.json 和逐状态 CSV 中保留。负收益阈值为 −0.002 nats。候选 MAE 先对每状态未读通道平均，再对状态平均。TV/KL 比较真实条件类别分布与外层权重，不改变实际诊断概率；KL 为 KL(true || r)，仅计算该指标时对概率应用 1e−300 下限。", "",
        "源文件、代码及协议在运行前后分别哈希核验；原 CCG 分数逐候选复现检查见 checks.json。每条件原数组、固定 H、全部权重、分数、混合系数和指标见 state_results_*.npz；校准状态、参数及冻结锁独立保存。所有正向和负向差异完整保留，不能用权重 TV 改善代替动作 regret 改善。", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--protocol-file", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    started = time.monotonic()
    project, source, output = (path.resolve() for path in (args.project_root, args.source_dir, args.output_dir))
    if not output.is_relative_to(project):
        raise ValueError("Output must stay within the authorized project")
    if output == source or output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError("New output must be disjoint from the frozen source tree")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError("A fresh, empty output directory is required")
    before = manifest(source)
    source_config = verify_original_archive(source, before)
    protocol = args.protocol_file.resolve()
    code_paths = [Path(__file__).resolve(), Path(weight_core.__file__).resolve(), Path(original_core.__file__).resolve()]
    code_before = {p.name: sha(p) for p in code_paths}
    protocol_hash = sha(protocol)
    output.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(protocol, output / "protocol_frozen_before_run.md")
    (output / "code_frozen_before_run").mkdir()
    for path in code_paths:
        shutil.copyfile(path, output / "code_frozen_before_run" / path.name)
    dump(output / "source_manifest_sha256.json", before)
    import scipy
    environment = {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__, "device": args.device}
    if args.device not in ("cpu", "numpy"):
        import torch
        torch.set_num_threads(2)
        if args.device.startswith("cuda"):
            torch.cuda.set_per_process_memory_fraction(0.2, args.device)
        environment.update(torch=torch.__version__, cuda_runtime=torch.version.cuda)
    configuration = {"version": VERSION, "started_utc": utc(), "primary_method": "gate",
        "source_dir": str(source), "source_version": source_config["version"], "evaluation_reuses_exp007": True,
        "graph_seeds": GRAPH_SEEDS, "qualities": QUALITIES, "single_factor_methods": METHODS,
        "background_method": BACKGROUND, "fixed_diagnostic_member": 0, "h": H_BANDWIDTH, "kappa": KAPPA,
        "calibration_base_seed": CALIBRATION_BASE_SEED, "calibration_seed_derivation": "SeedSequence([base,graph_seed,quality_index]).uint64",
        "bootstrap_draws": BOOTSTRAP_DRAWS, "negative_gain_tolerance": NEGATIVE_TOLERANCE,
        "kl_definition": "KL(true conditional class posterior || outer weight), metric-only floor", "kl_probability_floor": KL_PROBABILITY_FLOOR,
        "code_sha256": code_before, "protocol_sha256": protocol_hash, "environment": environment}
    dump(output / "configuration_frozen_before_run.json", configuration)
    fitted, training_checks, calibration_files = {}, [], {}
    # Complete ALL calibration fits before loading ANY old query-state array.
    for seed in GRAPH_SEEDS:
        destination = output / f"seed_{seed}"
        destination.mkdir()
        for quality_index, quality in enumerate(QUALITIES):
            bank, folds = training_bank(source / f"seed_{seed}" / "training_and_models.npz", quality)
            fit_seed = derived_seed(CALIBRATION_BASE_SEED, seed, quality_index)
            model, train_states = weight_core.fit_calibrator(bank, folds, fit_seed)
            audit = audit_training_states(train_states, bank, folds)
            model_path = destination / f"calibration_{quality}.json"
            states_path = destination / f"calibration_states_{quality}.npz"
            dump(model_path, {"model": model, "seed": fit_seed, "graph_seed": seed, "quality": quality,
                              "training_source_sha256": sha(source / f"seed_{seed}" / "training_and_models.npz"),
                              "frozen_utc": utc(), "training_audit": audit})
            np.savez_compressed(states_path, **train_states)
            # Preserve the failed fit and its exact training pool for debugging;
            # never evaluate a substitute or a silently nonconverged rule.
            for component in ("temperature", "global", "gate"):
                if not model["optimization"][component]["success"]:
                    raise RuntimeError(f"Calibration {seed}/{quality}/{component} did not converge; fit artifacts saved")
            for path in (model_path, states_path):
                calibration_files[path.relative_to(output).as_posix()] = sha(path)
            fitted[(seed, quality)] = bank, model
            training_checks.append({"graph_seed": seed, "quality": quality, **audit})
            print(f"calibration frozen: {seed}/{quality}", flush=True)
    dump(output / "calibration_lock_before_evaluation.json", {"locked_utc": utc(),
        "calibration_artifact_sha256": calibration_files, "evaluated_state_arrays_loaded": False,
        "code_sha256": code_before, "protocol_sha256": protocol_hash})
    all_conditions, all_states, all_candidates, eval_checks = [], [], [], []
    for seed in GRAPH_SEEDS:
        original = source / f"seed_{seed}"
        destination = output / f"seed_{seed}"
        sources = load_npz(original / "independent_state_sources.npz")
        np.savez_compressed(destination / "original_state_sources.npz", **sources)
        for quality in QUALITIES:
            states = load_npz(original / f"shared_states_{quality}.npz")
            validate_eval(states, sources)
            bank, model = fitted[(seed, quality)]
            h, weights, scores, alpha, diagnostics = evaluate_fixed_h(states, bank, model, args.device)
            original_arrays = load_npz(original / f"shared_states_{quality}.npz")
            for key in states:
                np.testing.assert_array_equal(states[key], original_arrays[key],
                                              err_msg="Original state array changed in memory: " + key)
            values, summary, state_records, candidate_records = measurements(states, h, weights, scores, alpha)
            intervals, boot_arrays = bootstrap(values, states["source_rows"], sources["y"], seed)
            arrays = {**states, "H": h, **{f"weight_{m}": r for m, r in weights.items()},
                      **{f"score_v2_{m}": s for m, s in scores.items()},
                      **{f"alpha_{m}": a for m, a in alpha.items()},
                      **{f"metric_{m}__{key}": value for m, body in values.items() for key, value in body.items()},
                      **flatten_arrays(diagnostics, "outer_diagnostic__")}
            np.savez_compressed(destination / f"state_results_{quality}.npz", **arrays)
            np.savez_compressed(destination / f"bootstrap_draws_{quality}.npz", **boot_arrays)
            dump(destination / f"summary_{quality}.json", summary)
            dump(destination / f"paired_run_bootstrap_{quality}.json", intervals)
            all_conditions.append({"graph_seed": seed, "quality": quality, "summary": summary, "bootstrap": intervals})
            all_states.extend({"graph_seed": seed, "quality": quality, **r} for r in state_records)
            all_candidates.extend({"graph_seed": seed, "quality": quality, **r} for r in candidate_records)
            eval_checks.append({"graph_seed": seed, "quality": quality, "states": len(states["mask"]),
                "q_score_max_abs_error": np.max(np.abs(scores["q"][~states["mask"]] - states["score_ccg"][~states["mask"]])),
                "all_methods_share_H_and_original_logq": True, "source_rows_and_masks_reproduced": True,
                "q_score_reproduces_old_ccg": True, "true_weight_probe_is_not_bound": True})
            print(f"evaluation complete: {seed}/{quality}", flush=True)
    dump(output / "summary.json", {"version": VERSION, "conditions": all_conditions})
    write_csv(output / "state_method_metrics.csv", all_states)
    write_csv(output / "candidate_scores.csv", all_candidates)
    write_report(output / "report_zh.md", all_conditions)
    after = manifest(source)
    code_after = {p.name: sha(p) for p in code_paths}
    calibration_after = {name: sha(output / name) for name in calibration_files}
    checks = {"training": training_checks, "evaluation": eval_checks,
              "source_files_unchanged": before == after, "code_unchanged": code_before == code_after,
              "protocol_unchanged": protocol_hash == sha(protocol),
              "calibration_artifacts_unchanged_after_evaluation": calibration_files == calibration_after}
    dump(output / "source_manifest_after.json", after)
    dump(output / "checks.json", checks)
    if not all(checks[key] for key in ("source_files_unchanged", "code_unchanged", "protocol_unchanged", "calibration_artifacts_unchanged_after_evaluation")):
        raise RuntimeError("Frozen inputs changed during experiment; results are invalid")
    dump(output / "completion.json", {"completed_utc": utc(), "elapsed_seconds": time.monotonic() - started,
        "condition_count": len(all_conditions), "state_method_rows": len(all_states),
        "candidate_rows": len(all_candidates), "checks_passed": True})
    dump(output / "artifact_sha256.json", manifest(output))


if __name__ == "__main__":
    main()
