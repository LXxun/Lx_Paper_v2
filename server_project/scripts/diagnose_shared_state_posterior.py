#!/usr/bin/env python3
"""Read-only associative diagnosis of already frozen SCM acquisition scores.

Reconstructs the locked k=40 standardized-neighbor class frequencies, then
compares those frequencies and the diagnostic posterior with the saved true
conditional class posterior. Does not fit a model, change a score or tune a
parameter. Observational associations are not isolated causal attributions.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform

import numpy as np

VERSION = "shared_state_posterior_diagnostics_v1"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 ** 2), b""):
            h.update(block)
    return h.hexdigest()


def safe(value):
    if isinstance(value, dict):
        return {str(k): safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return safe(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def dump(path, obj):
    Path(path).write_text(json.dumps(safe(obj), ensure_ascii=False, indent=2,
                                   allow_nan=False), encoding="utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_csv(path, rows):
    if not rows:
        return
    keys = list(rows[0])
    with Path(path).open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(safe(row) for row in rows)


def average_ranks(x):
    """Average ranks, matching Spearman's usual exact-tie convention."""
    order = np.argsort(x, kind="stable")
    sorted_x = x[order]
    ranks = np.empty(len(x), dtype=float)
    begin = 0
    while begin < len(x):
        end = begin + 1
        while end < len(x) and sorted_x[end] == sorted_x[begin]:
            end += 1
        ranks[order[begin:end]] = 0.5 * (begin + end - 1) + 1.0
        begin = end
    return ranks


def correlations(x, y):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    good = np.isfinite(x) & np.isfinite(y)
    x, y = x[good], y[good]
    result = {"n_states": len(x), "pearson": None, "spearman": None}
    if len(x) < 2:
        return result
    # Treat rounding-scale jitter as constant, avoiding meaningless ratios.
    tolerance_x = 8 * np.finfo(float).eps * max(1.0, float(np.max(np.abs(x))))
    tolerance_y = 8 * np.finfo(float).eps * max(1.0, float(np.max(np.abs(y))))
    if np.ptp(x) <= tolerance_x or np.ptp(y) <= tolerance_y:
        return result
    result["pearson"] = float(np.corrcoef(x, y)[0, 1])
    result["spearman"] = float(np.corrcoef(average_ranks(x), average_ranks(y))[0, 1])
    return result


def neighbor_class_frequencies(train_x, train_y, center, scale, observed, masks, n_classes, k=40):
    """Reproduce the frozen KNN neighborhood; no scoring/model computation."""
    if k != 40 or len(train_x) < k:
        raise ValueError("This diagnosis requires the frozen k=40 reference neighborhood")
    if not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("Invalid saved training scales")
    if not np.isfinite(observed[masks]).all() or not np.isnan(observed[~masks]).all():
        raise ValueError("Unread observations must remain NaN")
    x = (train_x - center) / scale
    obs = (observed - center) / scale
    probabilities = np.empty((len(observed), n_classes), dtype=float)
    neighbor_counts = np.empty(len(observed), dtype=int)
    for row in range(len(observed)):
        selected = masks[row]
        if not selected.any():
            indices = np.arange(len(train_x))
        else:
            difference = np.where(selected[None, :], np.nan_to_num(obs[row])[None, :] - x, 0.0)
            distances = np.square(difference).sum(axis=1) / selected.sum()
            indices = np.argsort(distances, kind="stable")[:k]
        probabilities[row] = np.bincount(train_y[indices], minlength=n_classes) / len(indices)
        neighbor_counts[row] = len(indices)
    return probabilities, neighbor_counts


def condition_diagnostics(seed, quality, bank, source, states, k, negative_tolerance, oracle_tolerance):
    logq, truth = states["logq"], states["true_conditional_class_posterior"]
    masks, observed = states["mask"], states["observed_x"]
    source_rows, labels = states["source_rows"], states["source_y"]
    oracle = states["oracle_gain"]
    n, classes = logq.shape
    if logq.shape != truth.shape or len(masks) != n:
        raise ValueError("Saved state arrays disagree in shape")
    if not np.array_equal(labels, source["y"][source_rows]):
        raise ValueError("Saved state/source labels are not aligned")
    if not np.isfinite(logq).all() or not np.isfinite(truth).all() or (truth < 0).any():
        raise ValueError("Invalid saved posterior")
    q = np.exp(logq)
    if not np.allclose(q.sum(axis=1), 1, rtol=1e-10, atol=1e-10):
        raise ValueError("Diagnostic posterior is not normalized")
    if not np.allclose(truth.sum(axis=1), 1, rtol=1e-10, atol=1e-10):
        raise ValueError("True conditional class posterior is not normalized")
    knn, counts = neighbor_class_frequencies(bank["train_x"], bank["train_y"],
        bank["comparison_train_mean"], bank["comparison_train_scale"], observed, masks, classes, k)
    tv_q = 0.5 * np.abs(q - truth).sum(axis=1)
    tv_knn = 0.5 * np.abs(knn - truth).sum(axis=1)
    tv_advantage = tv_q - tv_knn
    log_truth = np.zeros_like(truth)
    np.log(truth, out=log_truth, where=truth > 0)
    kl_truth_q = (truth * (log_truth - logq)).sum(axis=1)
    predicted = np.argmax(q, axis=1)
    confidence = q[np.arange(n), predicted]
    true_predicted_mass = truth[np.arange(n), predicted]
    overconfidence = confidence - true_predicted_mass
    correct = predicted == labels
    high_wrong = (confidence >= 0.8) & ~correct
    ccg_choice = np.argmax(states["score_ccg"], axis=1)
    knn_choice = np.argmax(states["score_knn_empirical_gain"], axis=1)
    if masks[np.arange(n), ccg_choice].any() or masks[np.arange(n), knn_choice].any():
        raise ValueError("A frozen method selected an observed channel")
    best = np.nanmax(oracle, axis=1)
    ccg_gain = oracle[np.arange(n), ccg_choice]
    knn_gain = oracle[np.arange(n), knn_choice]
    ccg_regret, knn_regret = best - ccg_gain, best - knn_gain
    gap = ccg_regret - knn_regret  # Positive means KNN chose the better evidence.
    same_choice = ccg_choice == knn_choice
    if not np.isfinite(oracle[~masks]).all() or not np.isfinite(gap).all():
        raise ValueError("Nonfinite candidate oracle gain")
    if not np.allclose(gap[same_choice], 0, rtol=0, atol=1e-12):
        raise ValueError("Identical choices have inconsistent saved oracle gains")
    state_records = []
    for row in range(n):
        record = {"graph_seed": seed, "quality": quality, "state": row,
            "source_run": int(source_rows[row]), "source_run_seed": int(source["run_seeds"][source_rows[row]]),
            "budget": int(masks[row].sum()), "known_class": int(labels[row]),
            "diagnostic_class": int(predicted[row]), "diagnostic_confidence": confidence[row],
            "diagnostic_correct": bool(correct[row]), "high_confidence_wrong": bool(high_wrong[row]),
            "true_mass_of_diagnostic_class": true_predicted_mass[row], "posterior_overconfidence_gap": overconfidence[row],
            "tv_diagnostic_to_truth": tv_q[row], "tv_knn_to_truth": tv_knn[row],
            "tv_advantage_knn": tv_advantage[row], "kl_truth_to_diagnostic": kl_truth_q[row],
            "neighbor_count": int(counts[row]), "ccg_selected_channel": int(ccg_choice[row]),
            "knn_selected_channel": int(knn_choice[row]), "same_selected_channel": bool(same_choice[row]),
            "ccg_selected_oracle_gain": ccg_gain[row], "knn_selected_oracle_gain": knn_gain[row],
            "ccg_regret": ccg_regret[row], "knn_regret": knn_regret[row], "regret_gap_ccg_minus_knn": gap[row]}
        for cls in range(classes):
            record[f"q_class_{cls}"] = q[row, cls]
            record[f"true_conditional_class_{cls}"] = truth[row, cls]
            record[f"knn_class_{cls}"] = knn[row, cls]
        state_records.append(record)
    strata = {"all": np.ones(n, dtype=bool), "high_confidence_wrong": high_wrong,
              "diagnostic_correct": correct, "diagnostic_wrong": ~correct,
              "diagnostic_wrong_below_0p8": ~correct & (confidence < 0.8)}
    strata.update({f"budget_{int(b)}": masks.sum(axis=1) == b for b in np.unique(masks.sum(axis=1))})
    total_signed_gap, total_absolute_gap = gap.sum(), np.abs(gap).sum()
    summaries, summary_rows = {}, []
    for name, chosen in strata.items():
        size = int(chosen.sum())
        source_ids = np.unique(source_rows[chosen])
        class_states = np.bincount(labels[chosen], minlength=classes)
        class_runs = np.bincount(source["y"][source_ids], minlength=classes)
        summary = {"n_states": size, "n_source_runs": len(source_ids), "known_class_state_counts": class_states,
                   "known_class_source_run_counts": class_runs,
                   "diagnostic_class_counts": np.bincount(predicted[chosen], minlength=classes)}
        mean = lambda values: float(np.mean(values[chosen])) if size else None
        summary.update({"mean_tv_diagnostic_to_truth": mean(tv_q), "mean_tv_knn_to_truth": mean(tv_knn),
            "mean_tv_advantage_knn": mean(tv_advantage), "mean_kl_truth_to_diagnostic": mean(kl_truth_q),
            "mean_posterior_overconfidence_gap": mean(overconfidence),
            "mean_diagnostic_confidence": mean(confidence), "mean_true_mass_of_diagnostic_class": mean(true_predicted_mass),
            "mean_ccg_regret": mean(ccg_regret), "mean_knn_regret": mean(knn_regret),
            "mean_regret_gap_ccg_minus_knn": mean(gap), "same_selection_rate": mean(same_choice),
            "different_selection_count": int(np.sum(chosen & ~same_choice)),
            "knn_closer_to_true_class_posterior_rate": mean(tv_knn < tv_q - 1e-12),
            "ccg_negative_gain_rate": mean(ccg_gain < -negative_tolerance),
            "knn_negative_gain_rate": mean(knn_gain < -negative_tolerance),
            "ccg_near_zero_gain_rate": mean(np.abs(ccg_gain) <= oracle_tolerance),
            "knn_near_zero_gain_rate": mean(np.abs(knn_gain) <= oracle_tolerance),
            "signed_gap_sum": float(gap[chosen].sum()),
            "gap_contribution_per_all_condition_states": float(gap[chosen].sum() / n),
            "fraction_of_total_signed_gap": float(gap[chosen].sum() / total_signed_gap)
                if abs(total_signed_gap) > 1e-12 else None,
            "fraction_of_total_absolute_state_gap": float(np.abs(gap[chosen]).sum() / total_absolute_gap)
                if total_absolute_gap > 1e-12 else None})
        associations = {
            "regret_gap_vs_diagnostic_tv": correlations(gap[chosen], tv_q[chosen]),
            "regret_gap_vs_knn_tv_advantage": correlations(gap[chosen], tv_advantage[chosen]),
            "regret_gap_vs_posterior_overconfidence": correlations(gap[chosen], overconfidence[chosen]),
            "regret_gap_vs_diagnostic_confidence": correlations(gap[chosen], confidence[chosen])}
        summary["associations"] = associations
        summaries[name] = summary
        flat = {"graph_seed": seed, "quality": quality, "stratum": name,
                **{key: value for key, value in summary.items() if not isinstance(value, (dict, np.ndarray))}}
        for cls in range(classes):
            flat[f"known_class_{cls}_state_count"] = int(class_states[cls])
            flat[f"known_class_{cls}_source_run_count"] = int(class_runs[cls])
        for association, values in associations.items():
            for statistic in ("pearson", "spearman"):
                flat[f"{association}_{statistic}"] = values[statistic]
        summary_rows.append(flat)
    checks = {"n_states": n, "n_source_runs": len(np.unique(source_rows)), "classes": classes,
        "saved_diagnostic_and_true_posteriors_normalized": True, "source_labels_aligned": True,
        "same_choice_has_zero_regret_gap": True, "unread_observations_remain_nan": True,
        "k40_only_on_nonempty_context": bool(np.all(counts[masks.any(axis=1)] == 40)),
        "all_reference_rows_on_empty_context": bool(np.all(counts[~masks.any(axis=1)] == len(bank["train_x"])))}
    return {"graph_seed": seed, "quality": quality, "checks": checks, "strata": summaries}, state_records, summary_rows


def fmt(value, digits=4):
    return "无定义" if value is None else f"{value:.{digits}f}"


def interpretation_report(conditions, output, source_hashes):
    lines = ["# 共享状态下的类别权重关联诊断", "",
        "本记录分析已冻结 SCM 结果中，当前诊断类别分布与局部经验类别分布的差异，及其与下一条证据选择的关系。"
        "没有重新训练、改动评分、重选参数或调整已保存的采集结果。", "",
        "TV 是分布总变差距离，越小越接近真实条件类别分布。regret 差定义为 CCG − KNN，正值表示该状态下 KNN 的选择更好。", "",
        "| 图种子 | 条件 | q→truth TV | KNN→truth TV | CCG−KNN regret | gap与q-TV Spearman | 选择相同率 |", "|---|---|---:|---:|---:|---:|---:|"]
    for condition in conditions:
        summary = condition["strata"]["all"]
        rho = summary["associations"]["regret_gap_vs_diagnostic_tv"]["spearman"]
        lines.append(f"| {condition['graph_seed']} | {condition['quality']} | {fmt(summary['mean_tv_diagnostic_to_truth'])} | "
                     f"{fmt(summary['mean_tv_knn_to_truth'])} | {fmt(summary['mean_regret_gap_ccg_minus_knn'], 6)} | "
                     f"{fmt(rho)} | {fmt(summary['same_selection_rate'])} |")
    lines += ["", "当前 CCG 在类内利用观测上下文修正经验收益，但外层类别质量仍由诊断 q 分配；KNN 使用同一已读上下文中的邻域类别频率。"
              "若错图条件下 q 的 TV 较大、KNN 的 TV 较小，且这种差异与正 regret 差共同出现，结果支持继续检查诊断类别权重的可靠性。"
              "各预算的分层关联已保存，能够检查整体关联是否主要来自预算变化。", "",
              "高置信错误子组按 max q ≥ 0.8 且预测类别不等于已知运行类别定义。该标签分层与 q 偏离真实条件后验是两个不同概念："
              "一次罕见类别实现也可能使合理概率预测出现标签错误。", ""]
    for condition in conditions:
        group = condition["strata"]["high_confidence_wrong"]
        lines.append(f"- 图 {condition['graph_seed']} / {condition['quality']}：高置信错误 {group['n_states']} 个状态、"
                     f"{group['n_source_runs']} 个独立来源运行；组内平均 regret 差 {fmt(group['mean_regret_gap_ccg_minus_knn'], 6)}；"
                     f"对全条件平均差的加权贡献 {fmt(group['gap_contribution_per_all_condition_states'], 6)}。")
    lines += ["", "上述结果是对冻结实验的关联诊断。CCG 与 KNN 同时存在 OOF/in-sample 似然、类内核与全类近邻、收缩方式等差别，"
              "当前关联不构成对类别权重单一因素的孤立因果证明。共享状态的多个观测来自同一运行，相关系数作为描述统计报告，"
              "不把状态当作独立运行给出显著性检验。", "",
              "完整结果见 `diagnosis.json`、`state_posterior_diagnostics.csv`、`stratum_diagnostics.csv`。"
              "源文件哈希见 `source_sha256.json`；报告保存全部条件与子组，包括零样本或零方差时的空值。", ""]
    (output / "关联诊断说明.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    experiment, output = args.experiment_dir.resolve(), args.output_dir.resolve()
    if experiment == output:
        raise ValueError("Diagnostic outputs need a separate directory")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Use a fresh output directory; source results remain untouched")
    config_path = experiment / "configuration_frozen_before_run.json"
    configuration = read_json(config_path)
    if configuration["knn_k"] != 40:
        raise ValueError("Expected the frozen k=40 experiment")
    files = [config_path]
    for seed in configuration["graph_seeds"]:
        directory = experiment / f"seed_{seed}"
        files.extend([directory / "training_and_models.npz", directory / "independent_state_sources.npz"])
        files.extend(directory / f"shared_states_{quality}.npz" for quality in ("clean", "perturbed"))
    source_hashes = {str(path.relative_to(experiment)).replace("\\", "/"):
                     {"sha256": sha(path), "bytes": path.stat().st_size} for path in files}
    conditions, all_states, all_strata = [], [], []
    for seed in configuration["graph_seeds"]:
        directory = experiment / f"seed_{seed}"
        with np.load(directory / "training_and_models.npz", allow_pickle=False) as z:
            bank = {key: z[key].copy() for key in
                    ("train_x", "train_y", "comparison_train_mean", "comparison_train_scale")}
        with np.load(directory / "independent_state_sources.npz", allow_pickle=False) as z:
            source = {key: z[key].copy() for key in ("y", "run_seeds")}
        for quality in ("clean", "perturbed"):
            with np.load(directory / f"shared_states_{quality}.npz", allow_pickle=False) as z:
                states = {key: z[key].copy() for key in ("logq", "true_conditional_class_posterior", "mask", "observed_x",
                    "source_rows", "source_y", "oracle_gain", "score_ccg", "score_knn_empirical_gain")}
            result, state_rows, stratum_rows = condition_diagnostics(seed, quality, bank, source, states,
                 configuration["knn_k"], configuration["negative_gain_tolerance"], configuration["oracle_tolerance_nats"])
            conditions.append(result)
            all_states.extend(state_rows)
            all_strata.extend(stratum_rows)
    for relative, expected in source_hashes.items():
        if sha(experiment / relative) != expected["sha256"]:
            raise RuntimeError("A source file changed during diagnosis: " + relative)
    output.mkdir(parents=True, exist_ok=True)
    dump(output / "source_sha256.json", {"experiment_root": str(experiment), "files": source_hashes,
                                          "source_unchanged_before_after": True})
    dump(output / "diagnosis.json", {"version": VERSION, "completed_utc": datetime.now(timezone.utc).isoformat(),
        "role": "post-hoc associative diagnosis of frozen shared-state scores; no model fitting or tuning",
        "gap_direction": "CCG regret minus KNN regret; positive favors KNN",
        "knn_k": 40, "neighborhood": "saved full-training mean/std; stable row-order ties; all references if S empty",
        "correlation_scope": "descriptive shared-state associations; no independent-state p-values",
        "source_hash_file": "source_sha256.json", "script_sha256": sha(__file__),
        "environment": {"python": platform.python_version(), "numpy": np.__version__}, "conditions": conditions})
    write_csv(output / "state_posterior_diagnostics.csv", all_states)
    write_csv(output / "stratum_diagnostics.csv", all_strata)
    interpretation_report(conditions, output, source_hashes)
    dump(output / "artifact_sha256.json", {path.name: sha(path) for path in sorted(output.iterdir()) if path.is_file()})
    print(json.dumps({"status": "completed", "conditions": len(conditions), "states": len(all_states),
                      "strata": len(all_strata), "output": str(output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
