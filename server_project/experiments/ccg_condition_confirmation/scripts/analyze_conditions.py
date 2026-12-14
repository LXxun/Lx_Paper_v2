#!/usr/bin/env python3
"""COND-001 new-condition source-paired analysis; adapted from DGR-004. Execute only on the authorized Linux server.

All five trained regressors are evaluated separately. Their aggregate is the mean
of five metric values, never a probability or acquisition-score ensemble.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "2"
import numpy as np

BOOTSTRAP_SEED = 2026112342
REPEATS = 2000
FIXED_MODEL_SEEDS = [2026112311, 2026112312, 2026112313, 2026112314, 2026112315]
AGGREGATE = "DGR_seed_mean"
PRIMARY_BUDGETS = np.asarray([0, 1, 2, 4, 8])


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False,
                                   allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def trapezoid(a, x, axis=1):
    # np.trapezoid is unavailable in some of the existing server environments.
    return np.sum((np.take(a, np.arange(len(x)-1), axis=axis) +
                   np.take(a, np.arange(1, len(x)), axis=axis)) *
                  np.diff(x).reshape([len(x)-1 if i == axis else 1
                                      for i in range(a.ndim)]) / 2, axis=axis)


def require(condition, message):
    if not bool(condition):
        raise ValueError(message)


def ci(values):
    return tuple(float(v) for v in np.percentile(values, [2.5, 97.5]))


def text_array(array):
    return [str(x.decode() if isinstance(x, bytes) else x) for x in array]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--cohort", choices=("mode1_mag50", "mode2_mag100"), required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    require(platform.system() == "Linux" and root.resolve().is_relative_to(Path(__file__).resolve().parents[3]),
            "Numerical analysis must run on the authorized Linux environment")
    folder = root / "analysis" / args.cohort
    if folder.exists():
        raise FileExistsError(f"Preserve existing analysis products: {folder}")
    evaluation = root / "evaluation" / args.cohort
    inputs = {}
    evaluation_complete = evaluation / "complete.json"
    completion_record = json.loads(evaluation_complete.read_text(encoding="utf-8-sig"))
    require(completion_record.get("status") in ("complete", "PASS"), "Evaluation completion record is not successful")
    inputs[str(evaluation_complete.resolve())] = sha(evaluation_complete)
    evaluation_inputs = evaluation / "inputs.json"
    binding = json.loads(evaluation_inputs.read_text(encoding="utf-8-sig"))
    require(binding["input_fingerprint"] == completion_record["input_fingerprint"], "Evaluation source fingerprint differs")
    require(binding["cohort"] == args.cohort, "Evaluation source condition differs")
    require(all(sha(path) == digest for path, digest in binding["files_sha256"].items()),
            "A frozen evaluation dependency changed")
    inputs[str(evaluation_inputs.resolve())] = sha(evaluation_inputs)

    def load(path):
        path = Path(path).resolve()
        inputs[str(path)] = sha(path)
        with np.load(path, allow_pickle=False) as item:
            return {key: item[key] for key in item.files}

    data = load(evaluation / "trajectories" / "CCG.npz")
    y = np.asarray(data["y"], dtype=int)
    seeds = np.asarray(data["seed"])
    n = len(y)
    classes, counts = np.unique(y, return_counts=True)
    require(np.array_equal(classes, np.arange(28)), "The prespecified 28-class cohort must retain all classes after window exclusions")
    require(len(np.unique(seeds)) == n, "Cohort source seeds must be unique")
    files = {p.stem: p for p in (evaluation / "trajectories").glob("*.npz")}
    seed_methods = sorted([name for name in files if name.startswith("DGR_seed_")],
                          key=lambda name: int(name.rsplit("_", 1)[1]))
    require(len(seed_methods) == 5, f"Exactly five fixed seed models required: {seed_methods}")
    require(seed_methods == [f"DGR_seed_{seed}" for seed in FIXED_MODEL_SEEDS],
            "Model seeds differ from the frozen five-seed protocol")
    methods = ["CCG", "Global_OOF", "kNN", "Plug_in_EIG", "Posterior_separation", "CCG_deploy"] + seed_methods
    require(all(name in files for name in methods), "Missing required trajectory file")
    m = len(methods)
    seed_columns = np.asarray([methods.index(name) for name in seed_methods])
    separation_column = methods.index("Posterior_separation")
    logq = []
    realized = []
    validations = []
    full_reference = None
    timings = []
    for method in methods:
        require(sha(files[method]) == completion_record["trajectory_metadata"][method]["npz_sha256"],
                f"Trajectory differs from evaluation completion record: {method}")
        trajectory = load(files[method])
        lq = np.asarray(trajectory["logq"], dtype=np.float64)
        require(lq.ndim == 3 and lq.shape[:2] == (n, 17), f"Wrong logq shape: {method}")
        require(np.isfinite(lq).all(), f"Nonfinite logq: {method}")
        require(np.allclose(np.exp(lq).sum(axis=2), 1, atol=2e-6), f"Unnormalized logq: {method}")
        actions = np.asarray(trajectory["actions"], dtype=int)
        require(actions.shape == (n, 16), f"Wrong action shape: {method}")
        require(((actions >= 0) & (actions < 41)).all(), f"Illegal channel: {method}")
        require(all(len(np.unique(row)) == 16 for row in actions), f"Repeated read: {method}")
        gains = np.asarray(trajectory["realized_gains"], dtype=np.float64)
        require(np.array_equal(trajectory["y"], y) and np.array_equal(trajectory["seed"], seeds),
                f"Trajectory source order differs from cohort: {method}")
        full = np.asarray(trajectory["full_logq"], dtype=np.float64)
        require(full.shape == (n, lq.shape[2]) and np.isfinite(full).all(), f"Bad full posterior: {method}")
        if full_reference is None:
            full_reference = full
        require(np.allclose(full, full_reference, rtol=1e-10, atol=1e-8),
                f"Full-acquisition diagnostic endpoint differs across methods: {method}")
        true_logq = lq[np.arange(n)[:, None], np.arange(17)[None, :], y[:, None]]
        error = float(np.max(np.abs(gains - np.diff(true_logq, axis=1))))
        require(error <= 1e-4, f"Realized gains do not match NLL changes: {method}: {error}")
        validations.append({"method": method, "gain_telescope_max_abs_error": error})
        meta_path = files[method].with_suffix(".json")
        if meta_path.exists():
            inputs[str(meta_path.resolve())] = sha(meta_path)
            timing = json.loads(meta_path.read_text(encoding="utf-8-sig"))
            timings.append({"method": method, "scoring_seconds": timing.get("scoring_seconds"),
                            "wall_seconds": timing.get("wall_seconds"),
                            "scoring_seconds_per_source": timing.get("scoring_seconds", 0) / n,
                            "resource_record": str(meta_path)})
        logq.append(lq)
        realized.append(gains)
    logq = np.stack(logq, axis=-1)  # [run, budget, class, method]
    require(np.allclose(logq[:, 0], logq[:, 0, :, :1], atol=1e-7), "Initial posterior differs across methods")
    correct = (np.argmax(logq, axis=2) == y[:, None, None]).astype(float) * 100
    nll = -logq[np.arange(n)[:, None], np.arange(17)[None, :], y[:, None], :]

    # Each descriptor has run-level values; class-balanced aggregation is applied
    # only after states and budgets have been averaged inside each source run.
    descriptors = []
    run_values = []

    def add(metric, scope, unit, higher, values, balanced, transform="identity", primary=False):
        valid = np.ones(m, dtype=bool)
        if metric in ("candidate_MSE", "candidate_RMSE"):
            valid[separation_column] = False
        require(values.shape == (n, m) and np.isfinite(values[:, valid]).all(), f"Bad values: {metric}/{scope}")
        descriptors.append({"metric": metric, "scope": scope, "unit": unit,
                            "higher_is_better": higher, "class_balanced": balanced,
                            "transform": transform, "primary": primary})
        run_values.append(values)

    for b in range(17):
        add("BAC", f"budget_{b}", "percent", True, correct[:, b], True)
        add("NLL", f"budget_{b}", "nats", False, nll[:, b], False)
    add("BAC_AUC", "budgets_0_1_2_4_8", "percent", True,
        trapezoid(correct[:, PRIMARY_BUDGETS], PRIMARY_BUDGETS) / 8, True, primary=True)
    add("BAC_AUC", "all_budgets_0_to_16", "percent", True,
        trapezoid(correct, np.arange(17)) / 16, True)
    add("NLL_AUC", "all_budgets_0_to_16", "nats", False,
        trapezoid(nll, np.arange(17)) / 16, False)
    full_correct = (np.argmax(full_reference, axis=1) == y).astype(float) * 100
    full_nll = -full_reference[np.arange(n), y]
    add("BAC", "full_41_channels", "percent", True,
        np.repeat(full_correct[:, None], m, axis=1), True)
    add("NLL", "full_41_channels", "nats", False,
        np.repeat(full_nll[:, None], m, axis=1), False)

    require(sha(evaluation / "shared_states.npz") == completion_record["shared_metadata"]["npz_sha256"],
            "Shared state array differs from evaluation completion record")
    shared = load(evaluation / "shared_states.npz")
    source_seeds = np.asarray(shared.get("seed", shared.get("source_seeds")))
    seed_map = {int(value): index for index, value in enumerate(seeds)}
    source = np.asarray([seed_map[int(value)] for value in source_seeds], dtype=int)
    require(np.array_equal(np.asarray(shared["y"]), y[source]), "Shared-state labels differ from source labels")
    require(np.array_equal(np.asarray(shared["source"]), source), "Shared-state source indices disagree with seed mapping")
    budgets = np.asarray(shared["budget"], dtype=int)
    mask = np.asarray(shared["mask"], dtype=bool)
    candidate = np.asarray(shared["candidate_mask"], dtype=bool)
    require(np.array_equal(mask.sum(axis=1), budgets), "State budgets do not match masks")
    require(np.array_equal(candidate, ~mask), "Candidate mask differs from unread-channel mask")
    require(candidate.sum(axis=1).min() > 0, "Shared state has no legal candidate")
    target = np.asarray(shared["Delta"], dtype=np.float64)
    shared_names = text_array(shared["method_names"])
    require(set(methods).issubset(set(shared_names)), "Shared-state methods incomplete")
    predictions = np.asarray(shared["scores"], dtype=np.float64)[:, :, [shared_names.index(k) for k in methods]]
    require(np.isfinite(target[candidate]).all() and np.isfinite(predictions[candidate]).all(),
            "Nonfinite legal shared-state gain or prediction")
    residual = np.where(candidate[:, :, None], predictions, 0) - np.where(candidate, target, 0)[:, :, None]
    state_mse = np.sum(residual**2, axis=1) / candidate.sum(axis=1)[:, None]
    chosen = np.argmax(np.where(candidate[:, :, None], predictions, -np.inf), axis=1)
    state_gain = target[np.arange(len(source))[:, None], chosen]
    state_mse[:, separation_column] = np.nan  # Non-gain score; MSE is undefined, not zero.
    if "selected_channels" in shared:
        saved_chosen = np.asarray(shared["selected_channels"])[:, [shared_names.index(k) for k in methods]]
        require(np.array_equal(saved_chosen, chosen), "Saved selected channels differ from score argmax")
    if "selected_realized_gain" in shared:
        saved_gain = np.asarray(shared["selected_realized_gain"])[:, [shared_names.index(k) for k in methods]]
        require(np.allclose(saved_gain, state_gain, rtol=1e-9, atol=1e-8), "Saved selected gains disagree with Delta")
    require(len(set(zip(source.tolist(), budgets.tolist()))) == len(source),
            "More than one shared state per run/budget: explicit state averaging protocol required")
    scope_masks = [("decision_t_lt_16", budgets < 16),
                   ("terminal_t_eq_16", budgets == 16),
                   ("all_sampled_budgets", np.ones(len(budgets), dtype=bool))]
    scope_masks.extend((f"budget_{b}", budgets == b) for b in np.unique(budgets))
    shared_scope_counts = {}
    for scope, take in scope_masks:
        require(take.any(), f"Empty shared scope: {scope}")
        cnt = np.bincount(source[take], minlength=n)
        require(np.all(cnt > 0) and np.all(cnt == cnt[0]), f"Shared budget coverage differs by run: {scope}")
        mse = np.zeros((n, m), dtype=float)
        gain = np.zeros((n, m), dtype=float)
        np.add.at(mse, source[take], state_mse[take])
        np.add.at(gain, source[take], state_gain[take])
        mse /= cnt[:, None]
        gain /= cnt[:, None]
        add("candidate_MSE", scope, "nats_squared", False, mse, True)
        add("candidate_RMSE", scope, "nats", False, mse, True, transform="sqrt")
        add("selected_realized_gain", scope, "nats", True, gain, True)
        shared_scope_counts[scope] = {"states": int(take.sum()), "sources": n,
                                     "budgets": np.unique(budgets[take]).tolist()}

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    blocks = [np.flatnonzero(y == label) for label in classes]
    bootstrap_indices = np.concatenate([rng.choice(block, size=(REPEATS, len(block)), replace=True)
                                        for block in blocks], axis=1)
    seed_indices = rng.integers(0, 5, size=(REPEATS, 5), dtype=np.int32)
    count_matrix = np.zeros((REPEATS, n), dtype=np.float64)
    np.add.at(count_matrix, (np.arange(REPEATS)[:, None], bootstrap_indices), 1)
    balanced_weights = np.zeros(n)
    for block in blocks:
        balanced_weights[block] = 1 / (len(classes) * len(block))
    ordinary_weights = np.full(n, 1 / n)
    raw = np.stack(run_values, axis=-1)  # run, original method, metric
    points = np.empty((m + 1, len(descriptors)))
    draws = np.empty((REPEATS, m + 1, len(descriptors)))
    nested_draws = np.empty_like(draws)
    for k, descriptor in enumerate(descriptors):
        weights = balanced_weights if descriptor["class_balanced"] else ordinary_weights
        point = weights @ raw[:, :, k]
        sampled = (count_matrix * weights[None, :]) @ raw[:, :, k]
        if descriptor["transform"] == "sqrt":
            point = np.sqrt(point)
            sampled = np.sqrt(sampled)
        points[:, k] = np.r_[point, point[seed_columns].mean()]
        draws[:, :m, k] = sampled
        draws[:, m, k] = sampled[:, seed_columns].mean(axis=1)
        nested_draws[:, :m, k] = sampled
        nested_draws[:, m, k] = np.take_along_axis(sampled[:, seed_columns], seed_indices, axis=1).mean(axis=1)
    all_methods = methods + [AGGREGATE]
    rows = []
    for k, descriptor in enumerate(descriptors):
        for j, method in enumerate(all_methods):
            if not np.isfinite(points[j, k]):
                continue
            low, high = ci(draws[:, j, k])
            nlow, nhigh = ci(nested_draws[:, j, k])
            rows.append({"cohort": args.cohort, "method": method, **descriptor,
                         "value": float(points[j, k]), "source_ci_low": low, "source_ci_high": high,
                         "seed_source_ci_low": nlow, "seed_source_ci_high": nhigh,
                         "between_seed_sd": float(points[seed_columns, k].std(ddof=1)) if method == AGGREGATE else None,
                         "n_sources": n, "n_classes": len(classes), "n_model_seeds": 5 if method == AGGREGATE else 1})
    comparisons = [("CCG", AGGREGATE), ("CCG", "Global_OOF"),
                   ("CCG", "kNN"), ("CCG", "Plug_in_EIG"),
                   ("CCG", "Posterior_separation"), ("CCG_deploy", "CCG"),
                   (AGGREGATE, "Global_OOF")]
    comparisons.extend(("CCG", method) for method in seed_methods)
    pairs = []
    for k, descriptor in enumerate(descriptors):
        for left, right in comparisons:
            a, b = all_methods.index(left), all_methods.index(right)
            if not (np.isfinite(points[a, k]) and np.isfinite(points[b, k])):
                continue
            delta = float(points[a, k] - points[b, k])
            low, high = ci(draws[:, a, k] - draws[:, b, k])
            nlow, nhigh = ci(nested_draws[:, a, k] - nested_draws[:, b, k])
            denominator = float(points[b, k])
            pairs.append({"cohort": args.cohort, "left": left, "right": right,
                          "metric": descriptor["metric"], "scope": descriptor["scope"],
                          "unit": "percentage_points" if descriptor["unit"] == "percent" else descriptor["unit"],
                          "higher_is_better": descriptor["higher_is_better"],
                          "primary_contrast": descriptor["primary"] and left == "CCG" and right == AGGREGATE,
                          "difference": delta, "source_ci_low": low, "source_ci_high": high,
                          "seed_source_ci_low": nlow, "seed_source_ci_high": nhigh,
                          "relative_difference_percent": 100 * delta / denominator if denominator != 0 else None})

    role = {"mode1_mag50": "Prespecified official TEP condition: Mode 1, 50% fault magnitude; frozen Mode 1/100% fitted models and references, no target adaptation.",
            "mode2_mag100": "Prespecified official TEP condition: Mode 2, 100% fault magnitude; frozen Mode 1/100% fitted models and references, no target adaptation."}[args.cohort]
    role += " New operating condition from the same simulation dataset, not a new real-world data source."
    protocol_path = root / "configs" / "protocol.json"
    inputs[str(protocol_path.resolve())] = sha(protocol_path)
    inputs[str(Path(__file__).resolve())] = sha(__file__)
    folder.mkdir(parents=True, exist_ok=False)
    write_csv(folder / "metrics.csv", rows)
    write_csv(folder / "paired_comparisons.csv", pairs)
    diagnostic_rows, calibration_rows = diagnostic_summary(
        shared, source, budgets, scope_masks, y, count_matrix, balanced_weights, args.cohort)
    write_csv(folder / "shared_diagnostics.csv", diagnostic_rows)
    write_csv(folder / "shared_calibration_bins.csv", calibration_rows)
    if timings:
        write_csv(folder / "inference_costs.csv", timings)
    np.savez_compressed(folder / "bootstrap_draws.npz", indices=bootstrap_indices.astype(np.int32),
                        model_seed_indices=seed_indices, seed=np.asarray(BOOTSTRAP_SEED),
                        source_seeds=seeds, y=y, method_names=np.asarray(all_methods),
                        metric_names=np.asarray([d["metric"] for d in descriptors]),
                        scopes=np.asarray([d["scope"] for d in descriptors]),
                        point_values=points, conditional_source_draws=draws,
                        seed_source_draws=nested_draws, original_run_metric_values=raw)
    np.savez_compressed(folder / "shared_state_diagnostics.npz", source=source, seed=source_seeds,
                        y=y[source], budget=budgets, method_names=np.asarray(methods),
                        candidate_mse=state_mse, selected_realized_gain=state_gain,
                        selected_candidate=chosen)
    dump(folder / "full_precision_results.json", {"metrics": rows, "paired_comparisons": pairs})
    summary = {"status": "PASS", "experiment": "COND-001", "cohort": args.cohort, "role": role,
               "n_sources": n, "class_counts": {str(c): int(k) for c, k in zip(classes, counts)},
               "methods": all_methods, "individual_seed_methods": seed_methods,
               "bootstrap": {"seed": BOOTSTRAP_SEED, "repeats": REPEATS,
                             "source_sampling": "paired, source-run resampling within class; common draws for every method and budget",
                             "seed_sampling": "five model IDs sampled with replacement, independent of the common source draw",
                             "interval": "pointwise percentile 95%; no simultaneous familywise adjustment"},
               "weighting": {"trajectory_BAC": "equal classes, equal source runs within class",
                             "trajectory_NLL": "equal source runs",
                             "shared_states": "equal classes, equal runs within class, equal sampled budgets within run, equal legal candidates within state",
                             "seed_mean": "mean of five individually evaluated metric values, not ensemble prediction",
                             "RMSE": "sqrt of class-balanced candidate MSE per model, followed by five-model metric mean"},
               "shared_scopes": shared_scope_counts, "validations": validations,
               "full_diagnostician_endpoint": {"channels": 41,
                    "BAC_percent": float(balanced_weights @ full_correct),
                    "NLL_nats": float(ordinary_weights @ full_nll),
                    "interpretation": "Frozen diagnostic model with all 41 channels; common endpoint, not a budget-matched acquisition policy"},
               "inference_costs": timings,
               "created_utc": datetime.now(timezone.utc).isoformat(), "inputs_sha256": inputs,
               "command": f"python scripts/analyze_conditions.py --root {root} --cohort {args.cohort}"}
    after = {path: sha(path) for path in inputs}
    require(inputs == after, "Input files changed during analysis")
    summary["inputs_unchanged"] = True
    dump(folder / "summary.json", summary)
    build_report(folder, summary, rows, pairs)
    dump(folder / "completion.json", {"status": "PASS", "created_utc": datetime.now(timezone.utc).isoformat(),
                                       "summary_sha256": sha(folder / "summary.json")})
    print(json.dumps({"status": "PASS", "cohort": args.cohort, "output": str(folder),
                      "sources": n, "methods": len(all_methods)}, ensure_ascii=False), flush=True)


def build_report(folder, summary, rows, pairs):
    criteria = [("BAC_AUC", "budgets_0_1_2_4_8"), ("BAC", "budget_8"),
                ("BAC", "budget_16"), ("NLL", "budget_8"), ("NLL", "budget_16"),
                ("BAC_AUC", "all_budgets_0_to_16"),
                ("candidate_MSE", "decision_t_lt_16"),
                ("selected_realized_gain", "decision_t_lt_16"),
                ("candidate_MSE", "terminal_t_eq_16")]
    lookup = {(r["method"], r["metric"], r["scope"]): r for r in rows}
    lines = [f"# COND-001 {summary['cohort']} 完整结果", "", summary["role"], "",
             "本报告不跨队列计算提升。低预算主要终点为预算 [0,1,2,4,8] 的 BAC 梯形面积除以8；单位为百分数。",
             "BAC差值为百分点。共享状态的候选MSE以nats²计，所选候选实际增益以nats计；后者不是oracle regret。",
             "五种随机种子逐一评价，均值是模型指标均值，未集成后验或选证分数。", "",
             "|方法|低预算BAC-AUC|BAC8|BAC16|NLL8|NLL16|完整BAC-AUC|候选MSE(t<16)|所选实际增益(t<16)|候选MSE(t=16)|",
             "|" + "---|" * 10]
    for method in summary["methods"]:
        lines.append("|" + method + "|" + "|".join((f"{lookup[(method, met, scope)]['value']:.9g}" if (method, met, scope) in lookup else "不适用")
                                                       for met, scope in criteria) + "|")
    lines += ["", "五个种子的指标标准差：", "",
              "|指标|范围|种子均值|种子SD|", "|---|---|---:|---:|"]
    for met, scope in criteria:
        row = lookup[(AGGREGATE, met, scope)]
        lines.append(f"|{met}|{scope}|{row['value']:.9g}|{row['between_seed_sd']:.9g}|")
    lines += ["", "|比较（左−右）|指标|范围|差值|固定5seed的源运行95%区间|seed/source双层95%区间|", "|---|---|---|---:|---|---|"]
    for row in pairs:
        if (row["metric"], row["scope"]) not in criteria or row["right"].startswith("DGR_seed_") and row["right"] != AGGREGATE:
            continue
        lines.append(f"|{row['left']} − {row['right']}|{row['metric']}|{row['scope']}|{row['difference']:.9g}|"
                     f"[{row['source_ci_low']:.9g}, {row['source_ci_high']:.9g}]|"
                     f"[{row['seed_source_ci_low']:.9g}, {row['seed_source_ci_high']:.9g}]|")
    primary = next(r for r in pairs if r["primary_contrast"])
    if primary["seed_source_ci_low"] > 0:
        statement = "该队列低预算BAC-AUC的配对双层区间支持CCG高于五seed学习式基线均值。"
    elif primary["seed_source_ci_high"] < 0:
        statement = "该队列低预算BAC-AUC的配对双层区间支持五seed学习式基线均值高于CCG。"
    else:
        statement = "该队列低预算BAC-AUC的配对双层区间跨零，未确认两者差异方向。"
    lines += ["", "主要终点判读：" + statement,
              "两条件完整报告，不按表现选择条件，不跨条件计算提升；各条件区间是边际95%区间，没有跨条件多重性校正。",
              "其余预算及共享状态结果为辅助分析；点区间不作为多重比较校正后的显著性结论。",
              "Posterior separation没有收益量纲，不报告其候选MSE/RMSE。",
              "t=16的候选估值单列，它不属于最多读取16次的实际决策范围。",
              "训练目标/收益估值改善与完整读取诊断改善分别解释，前者不自动证明后者。", "",
              f"冻结诊断器读取全部41通道：BAC={summary['full_diagnostician_endpoint']['BAC_percent']:.9g}%，NLL={summary['full_diagnostician_endpoint']['NLL_nats']:.9g} nats。该端点用于解释诊断器适配程度，不是同预算策略对照。",
              "共享状态校准和后验诊断见 shared_diagnostics.csv 与 shared_calibration_bins.csv；采用相同来源/类别平衡和配对来源抽样。",
              "全精度结果见 full_precision_results.json；全部逐预算、逐seed指标见 metrics.csv；配对差值见 paired_comparisons.csv；",
              "bootstrap_draws.npz 保存类内源运行抽样索引、独立模型种子索引、条件及双层统计抽样值和原始逐运行指标。", "",
              "复现命令：", "```bash", summary["command"], "```", ""]
    (folder / "RESULTS_zh.md").write_text("\n".join(lines), encoding="utf-8")


def diagnostic_summary(shared, source, budgets, scopes, y, bootstrap_counts, weights, cohort):
    """Post-hoc diagnostic calibration; no outcome is passed to acquisition."""
    lq = np.asarray(shared["logq"], dtype=np.float64)
    q = np.exp(lq)
    require(np.isfinite(lq).all() and np.allclose(q.sum(axis=1), 1, atol=2e-6),
            "Shared diagnostic posterior must be finite and normalized")
    labels = y[source]
    confidence = q.max(axis=1)
    correct = (q.argmax(axis=1) == labels).astype(float)
    states = np.column_stack([confidence, correct, confidence-correct,
                              -lq[np.arange(len(labels)), labels],
                              -(q*lq).sum(axis=1)/np.log(q.shape[1]),
                              (q*q).sum(axis=1)-2*q[np.arange(len(labels)), labels]+1])
    names = ["mean_max_q", "class_balanced_accuracy", "confidence_accuracy_gap",
             "class_balanced_NLL", "normalized_entropy", "Brier"]
    bins = np.minimum((confidence * 10).astype(int), 9)
    n = len(y)
    result, calibration = [], []
    for scope, take in scopes:
        counts = np.bincount(source[take], minlength=n)
        values = np.zeros((n, states.shape[1]), dtype=np.float64)
        np.add.at(values, source[take], states[take])
        values /= counts[:, None]
        point = weights @ values
        sampled = (bootstrap_counts * weights[None, :]) @ values
        for j, name in enumerate(names):
            low, high = ci(sampled[:, j])
            result.append({"cohort": cohort, "scope": scope, "diagnostic": name,
                           "value": float(point[j]), "ci_low": low, "ci_high": high,
                           "n_states": int(take.sum()), "n_sources": n,
                           "weighting": "equal classes, equal sources within class, equal sampled budgets within source"})
        mass = np.zeros((n, 10, 3), dtype=np.float64)
        for bin_index in range(10):
            hit = take & (bins == bin_index)
            np.add.at(mass[:, bin_index, 0], source[hit], 1.0)
            np.add.at(mass[:, bin_index, 1], source[hit], confidence[hit])
            np.add.at(mass[:, bin_index, 2], source[hit], correct[hit])
        mass /= counts[:, None, None]
        aggregate = np.einsum("n,nbc->bc", weights, mass)
        sampled_mass = ((bootstrap_counts*weights[None, :]) @ mass.reshape(n, -1)).reshape(-1, 10, 3)
        ece = float(np.abs(aggregate[:, 1] - aggregate[:, 2]).sum())
        low, high = ci(np.abs(sampled_mass[:, :, 1] - sampled_mass[:, :, 2]).sum(axis=1))
        result.append({"cohort": cohort, "scope": scope, "diagnostic": "ECE_10_equal_width_bins",
                       "value": ece, "ci_low": low, "ci_high": high,
                       "n_states": int(take.sum()), "n_sources": n,
                       "weighting": "equal classes, equal sources within class, equal sampled budgets within source"})
        for k in range(10):
            den = aggregate[k, 0]
            calibration.append({"cohort": cohort, "scope": scope, "bin_low": k/10,
                                "bin_high": (k+1)/10, "right_endpoint_inclusive": k == 9,
                                "weighted_mass": float(den),
                                "mean_confidence": float(aggregate[k, 1]/den) if den else None,
                                "accuracy": float(aggregate[k, 2]/den) if den else None,
                                "states": int(np.sum(take & (bins == k)))})
    return result, calibration


if __name__ == "__main__":
    main()
