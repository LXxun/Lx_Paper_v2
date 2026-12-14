#!/usr/bin/env python3
"""Read-only reproduction and figures for the frozen SCM outer-weight study.

Original metrics/intervals are checked from raw arrays and existing bootstrap
draws. A separately labelled post-hoc analysis decomposes centered candidate
score error; it neither refits a model nor changes the primary method.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np

METHODS = ("q", "neighbor", "half", "global", "temperature", "gate", "true_weight_probe")
BACKGROUND = "background_knn_full"
ALL_METHODS = METHODS + (BACKGROUND,)
PLOT_METHODS = ("q", "gate", "neighbor", "true_weight_probe")
LABELS = {"q": "Original q", "gate": "Reliability gate", "neighbor": "Neighbor weights",
          "true_weight_probe": "True-weight probe"}
COLORS = {"q": "#666666", "gate": "#0072B2", "neighbor": "#E69F00", "true_weight_probe": "#009E73"}
MARKERS = {"q": "o", "gate": "s", "neighbor": "^", "true_weight_probe": "D"}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def manifest(folder):
    return {p.relative_to(folder).as_posix(): {"sha256": sha(p), "bytes": p.stat().st_size}
            for p in sorted(folder.rglob("*")) if p.is_file()}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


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
    Path(path).write_text(json.dumps(safe(value), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def load(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key].copy() for key in archive.files}


def close(a, b, message):
    np.testing.assert_allclose(a, b, atol=2e-11, rtol=2e-10, err_msg=message)


def verify_tree(actual, expected, location=""):
    """Compare reconstructed scientific summaries, including null subgroup cells."""
    if isinstance(actual, dict):
        if actual.keys() != expected.keys():
            raise ValueError("Summary key mismatch: " + location)
        for key, value in actual.items():
            verify_tree(value, expected[key], location + "/" + key)
    elif actual is None or expected is None:
        if actual is not expected:
            raise ValueError("Undefined summary mismatch: " + location)
    else:
        close(actual, expected, location)


def recompute(arrays, source, negative_tolerance, probability_floor):
    mask, h, truth, logq = (arrays[k] for k in ("mask", "H", "true_conditional_class_posterior", "logq"))
    rows, labels, oracle = (arrays[k] for k in ("source_rows", "source_y", "oracle_gain"))
    n, d = mask.shape
    if mask.dtype != bool or h.shape != (n, logq.shape[1], d) or np.any(mask.all(axis=1)):
        raise ValueError("Invalid shared-state dimensions")
    np.testing.assert_array_equal(rows, source["source_rows"])
    np.testing.assert_array_equal(mask, source["masks"])
    np.testing.assert_array_equal(labels, source["y"][rows])
    np.testing.assert_array_equal(np.bincount(rows, minlength=len(source["y"])), 2)
    if not np.isnan(arrays["observed_x"][~mask]).all() or not np.isnan(oracle[mask]).all():
        raise ValueError("Hidden-value/oracle masking changed")
    np.testing.assert_array_equal(arrays["observed_x"][mask], source["x"][rows][mask])
    if not np.isfinite(h).all() or np.any(h[np.broadcast_to(mask[:, None, :], h.shape)] != 0):
        raise ValueError("Invalid H masking")
    close(np.exp(logq).sum(axis=1), 1, "q normalization")
    close(truth.sum(axis=1), 1, "true posterior normalization")
    values, scores = {}, {}
    for method in ALL_METHODS:
        score = arrays["score_v2_" + method]
        if score.shape != mask.shape or not np.isfinite(score[~mask]).all() or not np.isneginf(score[mask]).all():
            raise ValueError("Invalid score mask: " + method)
        scores[method] = score
        tv, kl = np.full(n, np.nan), np.full(n, np.nan)
        if method in METHODS:
            weight = arrays["weight_" + method]
            if weight.shape != truth.shape or not np.isfinite(weight).all() or np.any(weight < 0):
                raise ValueError("Invalid outer distribution: " + method)
            close(weight.sum(axis=1), 1, "weight normalization")
            close(np.einsum("bcd,bc->bd", h, weight)[~mask], score[~mask], "fixed H score " + method)
            tv = np.abs(weight - truth).sum(axis=1) / 2
            kl = np.maximum(0, np.sum(truth * (np.log(np.maximum(truth, probability_floor)) -
                                               np.log(np.maximum(weight, probability_floor))), axis=1))
        chosen = score.argmax(axis=1)
        gain = oracle[np.arange(n), chosen]
        error = np.where(mask, 0, score) - np.where(mask, 0, oracle)
        body = {"regret": np.nanmax(oracle, axis=1) - gain, "gain": gain,
                "candidate_mae": np.abs(error).sum(axis=1) / (~mask).sum(axis=1),
                "weight_tv": tv, "weight_kl": kl,
                "negative": (gain < -negative_tolerance).astype(float), "raw_negative": (gain < 0).astype(float),
                "near_zero": (np.abs(gain) <= negative_tolerance).astype(float),
                "alpha": arrays.get("alpha_" + method, np.full(n, np.nan)), "chosen_channel": chosen}
        for metric, value in body.items():
            close(value, arrays[f"metric_{method}__{metric}"], f"stored metric {method}/{metric}")
        values[method] = body
    close(arrays["weight_q"], np.exp(logq), "original q unchanged")
    close(arrays["weight_true_weight_probe"], truth, "probe uses true posterior")
    close(scores["q"][~mask], arrays["score_ccg"][~mask], "q reproduces original CCG")
    close(scores[BACKGROUND], arrays["score_knn_empirical_gain"], "complete kNN background unchanged")
    q = np.exp(logq)
    correct = q.argmax(axis=1) == labels
    alpha = arrays["alpha_gate"]
    strata = {"all": np.ones(n, bool), "diagnostic_correct": correct,
              "high_confidence_wrong": (~correct) & (q.max(axis=1) >= .8),
              "gate_alpha_low": alpha < 1/3, "gate_alpha_mid": (alpha >= 1/3) & (alpha < 2/3),
              "gate_alpha_high": alpha >= 2/3}
    strata.update({f"budget_{int(b)}": mask.sum(axis=1) == b for b in np.unique(mask.sum(axis=1))})
    summary = {}
    for name, selected in strata.items():
        item = {"states": int(selected.sum()), "source_runs": len(np.unique(rows[selected])), "methods": {}}
        for method, body in values.items():
            means = {}
            for key, value in body.items():
                if key != "chosen_channel":
                    valid = selected & np.isfinite(value)
                    means[key] = value[valid].mean() if valid.any() else None
            a = body["alpha"][selected & np.isfinite(body["alpha"])]
            means["alpha_quantiles_p10_p50_p90"] = np.quantile(a, [.1, .5, .9]) if len(a) else None
            item["methods"][method] = means
        summary[name] = item
    return values, summary


def verify_bootstrap(values, source, saved_draws, original):
    rows, labels = source["source_rows"], source["y"]
    sample = saved_draws["sampled_source_rows"]
    draws, n = sample.shape
    if draws != 2000 or n != len(labels) or original["draws"] != draws:
        raise ValueError("Unexpected frozen bootstrap dimensions")
    if not np.issubdtype(sample.dtype, np.integer) or np.any((sample < 0) | (sample >= n)):
        raise ValueError("Invalid frozen bootstrap indices")
    classes = np.unique(labels)
    clusters = [np.flatnonzero(rows == i) for i in range(n)]
    if any(len(ids) != 2 for ids in clusters):
        raise ValueError("Each sampled source run must retain both states")
    blocks, start = [], 0
    for c in classes:
        count = int(np.sum(labels == c))
        block = sample[:, start:start + count]
        if not np.all(labels[block] == c):
            raise ValueError("Frozen bootstrap is not class stratified")
        blocks.append(block)
        start += count
    absolute, points, distributions = {}, {}, {}
    for method, body in values.items():
        absolute[method] = {}
        for key in ("regret", "gain", "negative", "candidate_mae", "weight_tv", "weight_kl", "alpha"):
            if not np.isfinite(body[key]).all():
                continue
            means = np.array([body[key][ids].mean() for ids in clusters])
            point = np.mean([means[labels == c].mean() for c in classes])
            distribution = np.stack([means[ids].mean(axis=1) for ids in blocks]).mean(axis=0)
            close(distribution, saved_draws[f"{method}__{key}"], "saved bootstrap distribution")
            absolute[method][key] = {"mean": point, "ci95": np.percentile(distribution, [2.5, 97.5])}
            points[(method, key)], distributions[(method, key)] = point, distribution
    comparisons = {}
    for baseline in ("q", "global", "neighbor", "temperature"):
        comparisons[baseline] = {}
        for key in ("regret", "weight_tv"):
            diff = distributions[(baseline, key)] - distributions[("gate", key)]
            comparisons[baseline][key] = {"baseline_minus_gate": points[(baseline, key)] - points[("gate", key)],
                                          "ci95": np.percentile(diff, [2.5, 97.5])}
    verify_tree(absolute, original["absolute"], "bootstrap absolute")
    verify_tree(comparisons, original["comparisons"], "bootstrap comparisons")
    return {**original, "absolute": absolute, "comparisons": comparisons}


def centered_error_decomposition(arrays):
    """Post-hoc identity E=(r-pi)H + (pi H - oracle), within unread candidates."""
    mask, h, truth = arrays["mask"], arrays["H"], arrays["true_conditional_class_posterior"]
    valid, count = ~mask, (~mask).sum(axis=1)
    oracle = np.where(valid, arrays["oracle_gain"], 0)
    true_weight_score = np.einsum("bcd,bc->bd", h, truth)
    residual = np.where(valid, true_weight_score - oracle, 0)
    def center(x):
        return np.where(valid, x - (np.where(valid, x, 0).sum(axis=1) / count)[:, None], 0)
    b = center(residual)
    b_mse = (b ** 2).sum(axis=1) / count
    summary, state_records, candidate_records, saved = {}, [], [], {"centered_reference_residual": b}
    for method in METHODS:
        a_raw = np.einsum("bcd,bc->bd", h, arrays["weight_" + method] - truth)
        e_raw = np.where(valid, arrays["score_v2_" + method], 0) - oracle
        close((a_raw + residual)[valid], e_raw[valid], "uncentered decomposition " + method)
        a, e = center(a_raw), center(e_raw)
        close(a + b, e, "centered decomposition " + method)
        a_mse, e_mse = (a*a).sum(axis=1) / count, (e*e).sum(axis=1) / count
        cross = 2 * (a*b).sum(axis=1) / count
        close(e_mse, a_mse + b_mse + cross, "centered MSE identity " + method)
        if method == "true_weight_probe":
            close(a, 0, "true-weight probe weight error is zero")
        tv = .5 * np.abs(arrays["weight_" + method] - truth).sum(axis=1)
        summary[method] = {"weight_tv": tv.mean(), "centered_score_rmse": np.sqrt(e_mse.mean()),
            "centered_weight_term_rmse": np.sqrt(a_mse.mean()),
            "centered_reference_term_rmse": np.sqrt(b_mse.mean()),
            "centered_score_mse": e_mse.mean(), "centered_weight_term_mse": a_mse.mean(),
            "centered_reference_term_mse": b_mse.mean(), "mse_cross_term": cross.mean()}
        saved["centered_weight_term_" + method] = a
        saved["centered_score_error_" + method] = e
        for i in range(len(mask)):
            state_records.append({"state": i, "source_run": int(arrays["source_rows"][i]),
                "class": int(arrays["source_y"][i]), "budget": int(mask[i].sum()), "method": method,
                "weight_tv": tv[i], "centered_score_mse": e_mse[i], "centered_weight_term_mse": a_mse[i],
                "centered_reference_term_mse": b_mse[i], "mse_cross_term": cross[i]})
            for j in np.flatnonzero(valid[i]):
                candidate_records.append({"state": i, "source_run": int(arrays["source_rows"][i]),
                    "channel": int(j), "method": method, "centered_weight_term": a[i,j],
                    "centered_reference_term": b[i,j], "centered_score_error": e[i,j]})
    return summary, state_records, candidate_records, saved


def csv_file(path, records):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(safe(record) for record in records)


def save_figure(fig, path):
    fig.canvas.draw()
    fig.set_layout_engine("none")
    for extension in ("png", "pdf", "svg"):
        fig.savefig(path.with_suffix("." + extension), dpi=190, bbox_inches="tight", pad_inches=.15)


def plot(conditions, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    labels = [f"G{(int(c['graph_seed']) % 10)} / {c['quality']}" for c in conditions]
    fig, axes = plt.subplots(1, 2, figsize=(11, 6.4), sharey=True)
    # Reserve separate title/legend bands; no legend may cover a condition.
    fig.subplots_adjust(left=.14, right=.98, bottom=.16, top=.79, wspace=.25)
    y = np.arange(len(conditions))
    offsets = np.linspace(-.27, .27, len(PLOT_METHODS))
    for ax, metric, title, xlabel in zip(axes, ("weight_tv", "regret"),
            ("(a) Class-weight error", "(b) Evidence-selection loss"),
            ("Mean TV to true conditional class distribution", "Mean selection regret (nats)")):
        for offset, method in zip(offsets, PLOT_METHODS):
            x = [c["summary"]["all"]["methods"][method][metric] for c in conditions]
            ax.scatter(x, y + offset, marker=MARKERS[method], color=COLORS[method],
                       s=43, edgecolors="white", linewidths=.5, label=LABELS[method], clip_on=False, zorder=3)
        ax.set_title(title, loc="left", fontsize=12)
        ax.set_xlabel(xlabel + "\nLower is better")
        ax.set_yticks(y, labels)
        ax.set_xlim(left=0)
        ax.grid(axis="x", color=".9", linewidth=.7)
        for separator in np.arange(.5, len(conditions)-.5):
            ax.axhline(separator, color=".93", linewidth=.7)
    axes[0].set_ylim(len(conditions)-.5, -.5)
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="upper center", bbox_to_anchor=(.54, .925),
               ncol=4, fontsize=9, frameon=False)
    fig.suptitle("Frozen shared-state SCM: probability accuracy and action quality", fontsize=13, y=.985)
    save_figure(fig, out / "scm_weight_accuracy_and_regret")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8.4, 4.8), constrained_layout=True)
    for i, condition in enumerate(conditions):
        item = condition["bootstrap"]["comparisons"]["q"]["regret"]
        point, (low, high) = item["baseline_minus_gate"], item["ci95"]
        color = "#0072B2" if condition["quality"] == "clean" else "#D55E00"
        marker = "o" if condition["quality"] == "clean" else "s"
        ax.plot([low, high], [i, i], color=color, linewidth=1.6)
        ax.plot([low, high], [i, i], "|", color=color, markersize=7)
        ax.scatter([point], [i], marker=marker, color=color, s=42, zorder=3)
    ax.axvline(0, color=".35", linestyle="--", linewidth=1)
    ax.set_yticks(y, labels)
    ax.set_ylim(len(conditions)-.5, -.5)
    ax.set_xlabel("Selection-regret improvement: q minus gate (nats)\nPositive favors gate; negative favors original q")
    ax.set_title("Gate vs original q: paired 95% intervals", loc="left", fontsize=13)
    ax.grid(axis="x", color=".9", linewidth=.7)
    save_figure(fig, out / "scm_gate_vs_q_paired_regret")
    plt.close(fig)


def report(conditions, posthoc, path):
    n = len(conditions)
    tv_wins = sum(c["summary"]["all"]["methods"]["gate"]["weight_tv"] < c["summary"]["all"]["methods"]["q"]["weight_tv"] for c in conditions)
    regret_wins = sum(c["summary"]["all"]["methods"]["gate"]["regret"] < c["summary"]["all"]["methods"]["q"]["regret"] for c in conditions)
    probe_wins = sum(c["summary"]["all"]["methods"]["true_weight_probe"]["regret"] < c["summary"]["all"]["methods"]["q"]["regret"] for c in conditions)
    supported_wins = sum(c["bootstrap"]["comparisons"]["q"]["regret"]["ci95"][0] > 0 for c in conditions)
    supported_losses = sum(c["bootstrap"]["comparisons"]["q"]["regret"]["ci95"][1] < 0 for c in conditions)
    lines = ["# EXP-009 复算与解释", "", "## 原冻结实验", "",
        f"gate 相对 q 的类别权重 TV 在 {tv_wins}/{n} 个条件下降，但选择 regret 仅在 {regret_wins}/{n} 个条件下降。按原有配对 bootstrap，{supported_wins} 个条件的改善区间完全高于 0，{supported_losses} 个条件完全低于 0。这表明当前训练 NLL 门控能改善类别概率，却尚未稳定改善选证动作。", "",
        f"真实类别权重探针的 regret 在 {probe_wins}/{n} 个条件低于 q，支持继续研究外层权重的决策作用。探针仍使用同一估计 H，不能称为性能上界。所有结果来自复用的六个共享状态条件，不属于新增独立确认。", "",
        "| 图/条件 | q TV | gate TV | q regret | gate regret | q−gate regret [95% CI] |", "|---|---:|---:|---:|---:|---|"]
    for c in conditions:
        m, delta = c["summary"]["all"]["methods"], c["bootstrap"]["comparisons"]["q"]["regret"]
        lines.append(f"| {c['graph_seed']} / {c['quality']} | {m['q']['weight_tv']:.6f} | {m['gate']['weight_tv']:.6f} | {m['q']['regret']:.6f} | {m['gate']['regret']:.6f} | {delta['baseline_minus_gate']:+.6f} [{delta['ci95'][0]:+.6f}, {delta['ci95'][1]:+.6f}] |")
    lines += ["", "图 1（scm_weight_accuracy_and_regret）分别显示六条件的类别 TV 和动作 regret 均值，原始 q、预设 gate、纯邻域权重与真实权重探针均使用相同 H。图 2（scm_gate_vs_q_paired_regret）采用原实验保存的 2000 次按来源运行聚类、类别分层配对 bootstrap，正值表示 gate 改善；本报告未重新选参或重新抽样。完整其他对照和分层复算保存在 recomputed_summary.json。", "",
        "## 事后诊断：候选排序误差分解", "",
        "记真实条件类别分布为 π，候选真实收益为 g。固定 H 后有逐候选恒等式：E=rH−g=A+B，其中 A=(r−π)H 是外层权重项，B=πH−g 是当前真实条件 oracle 下的共同参考收益残差。对每状态的未读候选分别减去该项的候选均值，得到 Ẽ=Ã+B̃；候选排序不受共同平移影响。", "",
        "报告的中心化 RMSE 为 sqrt(mean_state mean_unread_candidate(error²))，不是逐状态 RMSE 的平均。MSE_E=MSE_A+MSE_B+2mean(ÃB̃) 已逐状态验证。B 对全部权重相同，真实权重探针的 A 为零。该分析是事后解释，不属于预设主指标，不用于选择方法；它描述候选间 log-score 收益误差，不能直接归因实际诊断轨迹的 BAC。", "",
        "| 图/条件 | 权重 | TV | 中心化总误差 RMSE | 权重项 RMSE | 共同参考残差 RMSE | MSE 交叉项 |", "|---|---|---:|---:|---:|---:|---:|"]
    for c in posthoc:
        for method in PLOT_METHODS:
            m = c["methods"][method]
            lines.append(f"| {c['graph_seed']} / {c['quality']} | {method} | {m['weight_tv']:.6f} | {m['centered_score_rmse']:.6f} | {m['centered_weight_term_rmse']:.6f} | {m['centered_reference_term_rmse']:.6f} | {m['mse_cross_term']:+.6e} |")
    lines += ["", "TV 只衡量类别概率距离；(r−π)H 同时取决于候选通道之间的类条件收益差异。概率误差缩小不保证该误差在关键候选方向上缩小，而权重项与参考残差之间还可能互相抵消。因此，概率更准不自动意味着选中通道的收益更高。中心化 RMSE 也不是 regret 的等价替代，动作最终取决于最大收益候选的相对次序。", "",
        "所有源文件在报告生成前后核验 SHA256。原始模型、拟合结果、实验摘要和 bootstrap 文件均保持原样。", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--check-only", action="store_true", help="Verify in memory without writing or plotting")
    args = parser.parse_args()
    source, out = args.source_dir.resolve(), args.output_dir.resolve()
    if source == out or source.is_relative_to(out) or out.is_relative_to(source):
        raise ValueError("Report directory must be disjoint from frozen source")
    if not args.check_only and out.exists() and any(out.iterdir()):
        raise FileExistsError("A fresh report directory is required")
    before = manifest(source)
    for key, value in read(source / "artifact_sha256.json").items():
        expected = value["sha256"] if isinstance(value, dict) else value
        if key not in before or before[key]["sha256"] != expected:
            raise ValueError("Frozen source manifest mismatch: " + key)
    config, original_top = read(source / "configuration_frozen_before_run.json"), read(source / "summary.json")
    original_index = {(int(c["graph_seed"]), c["quality"]): c for c in original_top["conditions"]}
    conditions, posthoc, rows, candidates, condition_arrays = [], [], [], [], {}
    for seed in config["graph_seeds"]:
        folder = source / f"seed_{seed}"
        state_source = load(folder / "original_state_sources.npz")
        for quality in config["qualities"]:
            arrays = load(folder / f"state_results_{quality}.npz")
            values, summary = recompute(arrays, state_source, config["negative_gain_tolerance"], config["kl_probability_floor"])
            verify_tree(summary, read(folder / f"summary_{quality}.json"), "condition summary")
            verify_tree(summary, original_index[(seed, quality)]["summary"], "combined summary")
            original_boot = read(folder / f"paired_run_bootstrap_{quality}.json")
            boot = verify_bootstrap(values, state_source, load(folder / f"bootstrap_draws_{quality}.npz"), original_boot)
            verify_tree(boot["absolute"], original_index[(seed, quality)]["bootstrap"]["absolute"], "combined intervals")
            verify_tree(boot["comparisons"], original_index[(seed, quality)]["bootstrap"]["comparisons"], "combined paired differences")
            conditions.append({"graph_seed": seed, "quality": quality, "summary": summary, "bootstrap": boot})
            decomposition, state_records, candidate_records, centered = centered_error_decomposition(arrays)
            posthoc.append({"graph_seed": seed, "quality": quality, "methods": decomposition})
            rows.extend({"graph_seed": seed, "quality": quality, **record} for record in state_records)
            candidates.extend({"graph_seed": seed, "quality": quality, **record} for record in candidate_records)
            condition_arrays[(seed, quality)] = {"mask": arrays["mask"], "source_rows": arrays["source_rows"], **centered}
    checks = {"conditions": len(conditions), "all_saved_state_metrics_reproduced": True,
              "all_summary_strata_reproduced": True, "original_bootstrap_draws_and_intervals_reproduced": True,
              "fixed_H_error_identity_verified_per_state_and_candidate": True,
              "posthoc_state_method_rows": len(rows), "posthoc_candidate_method_rows": len(candidates)}
    if args.check_only:
        checks["source_files_unchanged"] = before == manifest(source)
        if not checks["source_files_unchanged"]:
            raise RuntimeError("Source files changed during check")
        print(json.dumps(checks, ensure_ascii=False))
        return
    out.mkdir(parents=True, exist_ok=True)
    dump(out / "source_manifest_before.json", before)
    dump(out / "recomputed_summary.json", {"conditions": conditions})
    dump(out / "posthoc_centered_error_summary.json", {"analysis_status": "post-hoc explanatory diagnostic, no method selection", "conditions": posthoc})
    csv_file(out / "posthoc_centered_error_states.csv", rows)
    csv_file(out / "posthoc_centered_error_candidates.csv", candidates)
    for (seed, quality), arrays in condition_arrays.items():
        np.savez_compressed(out / f"posthoc_centered_errors_{seed}_{quality}.npz", **arrays)
    report(conditions, posthoc, out / "report_zh.md")
    plot(conditions, out)
    after = manifest(source)
    checks["source_files_unchanged"] = before == after
    dump(out / "source_manifest_after.json", after)
    dump(out / "checks.json", checks)
    if before != after:
        raise RuntimeError("Frozen source changed during reporting")
    dump(out / "completion.json", {"completed_utc": datetime.now(timezone.utc).isoformat(),
        "source_dir": str(source), "script_sha256": sha(__file__), "figure_count": 2, "checks_passed": True})
    dump(out / "artifact_sha256.json", manifest(out))
    print(json.dumps(checks, ensure_ascii=False))


if __name__ == "__main__":
    main()
