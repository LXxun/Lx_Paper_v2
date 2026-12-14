#!/usr/bin/env python3
"""Recompute shared-state SCM evidence from frozen arrays and render a report.

No model fitting or selection is performed. Source artifacts are read-only;
all numerical summaries and run-cluster intervals are recomputed from NPZs.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np

METHODS = ["ccg", "oof_global", "insample_contextual", "plugin_eig",
           "knn_empirical_gain", "posterior_mean_separation"]
LABELS = {"ccg": "CCG", "oof_global": "OOF global", "insample_contextual": "In-sample context",
          "plugin_eig": "Plug-in EIG", "knn_empirical_gain": "kNN empirical",
          "posterior_mean_separation": "Posterior separation"}
COLORS = dict(zip(METHODS, ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#777777"]))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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


def manifest(folder):
    return {p.relative_to(folder).as_posix(): {"sha256": sha(p), "bytes": p.stat().st_size}
            for p in sorted(folder.rglob("*")) if p.is_file()}


def load_npz(path):
    with np.load(path, allow_pickle=False) as handle:
        return {key: handle[key].copy() for key in handle.files}


def ranks(values):
    """Average ranks, including exact ties, without a SciPy dependency."""
    order = np.argsort(values, kind="stable")
    sorted_values = values[order]
    starts = np.r_[0, np.flatnonzero(sorted_values[1:] != sorted_values[:-1]) + 1]
    ends = np.r_[starts[1:], len(values)]
    result = np.empty(len(values), dtype=float)
    for start, end in zip(starts, ends):
        result[order[start:end]] = (start + end - 1) / 2 + 1
    return result


def recompute(states, sources, negative_tolerance, oracle_tolerance, budgets):
    masks, oracle, logq = states["mask"], states["oracle_gain"], states["logq"]
    rows, labels = states["source_rows"], states["source_y"]
    n, d = masks.shape
    if masks.dtype != bool or oracle.shape != (n, d) or logq.shape[0] != n:
        raise ValueError("Invalid shared-state shapes")
    np.testing.assert_array_equal(rows, sources["source_rows"])
    np.testing.assert_array_equal(masks, sources["masks"])
    np.testing.assert_array_equal(labels, sources["y"][rows])
    np.testing.assert_array_equal(np.bincount(rows, minlength=len(sources["y"])), 2)
    np.testing.assert_allclose(np.exp(logq).sum(axis=1), 1, atol=1e-12)
    np.testing.assert_allclose(states["true_conditional_class_posterior"].sum(axis=1), 1, atol=1e-12)
    if not np.isnan(states["observed_x"][~masks]).all() or not np.isnan(oracle[masks]).all():
        raise ValueError("Unread values or oracle mask convention changed")
    np.testing.assert_array_equal(states["observed_x"][masks], sources["x"][rows][masks])
    if not np.isfinite(oracle[~masks]).all() or not np.isfinite(logq).all():
        raise ValueError("Nonfinite oracle gains or diagnostic posterior")
    prediction = logq.argmax(axis=1)
    confidence = np.exp(logq).max(axis=1)
    wrong_confident = (confidence >= 0.8) & (prediction != labels)
    best = np.nanmax(oracle, axis=1)
    per_method, state_records = {}, []
    for method in METHODS:
        score = states["score_" + method]
        if score.shape != (n, d) or not np.isfinite(score[~masks]).all() or not np.isneginf(score[masks]).all():
            raise ValueError("Invalid candidate scores: " + method)
        chosen = score.argmax(axis=1)
        gain = oracle[np.arange(n), chosen]
        state_mae, state_mse, correlation = (np.full(n, np.nan) for _ in range(3))
        for row in range(n):
            valid = ~masks[row]
            a, b = ranks(score[row, valid]), ranks(oracle[row, valid])
            if np.std(a) > 0 and np.std(b) > 0:
                correlation[row] = np.corrcoef(a, b)[0, 1]
            if method != "posterior_mean_separation":
                error = score[row, valid] - oracle[row, valid]
                state_mae[row], state_mse[row] = np.abs(error).mean(), np.square(error).mean()
        values = {"regret": best - gain, "gain": gain, "negative": (gain < -negative_tolerance).astype(float),
                  "raw_negative": (gain < 0).astype(float), "near_zero": (np.abs(gain) <= oracle_tolerance).astype(float),
                  "mae": state_mae, "mse": state_mse, "spearman": correlation}
        per_method[method] = values
        for row in range(n):
            state_records.append({"state": row, "source_run": int(rows[row]), "method": method,
                "budget": int(masks[row].sum()), "class": int(labels[row]),
                "diagnostic_class": int(prediction[row]), "diagnostic_confidence": confidence[row],
                "high_confidence_wrong": bool(wrong_confident[row]), "chosen_channel": int(chosen[row]),
                **{key: value[row] for key, value in values.items()}})
    strata = {"all": np.ones(n, dtype=bool), "high_confidence_wrong": wrong_confident,
              "diagnostic_correct": prediction == labels}
    strata.update({f"budget_{b}": masks.sum(axis=1) == b for b in budgets})
    summaries = {}
    for name, selected in strata.items():
        summaries[name] = {"states": int(selected.sum()), "source_runs": int(len(np.unique(rows[selected]))), "methods": {}}
        for method, values in per_method.items():
            item = {}
            if selected.any():
                corr = values["spearman"][selected]
                item = {"mean_selection_regret": values["regret"][selected].mean(),
                    "mean_selected_oracle_gain": values["gain"][selected].mean(),
                    "negative_gain_selection_rate": values["negative"][selected].mean(),
                    "raw_negative_gain_selection_rate": values["raw_negative"][selected].mean(),
                    "near_zero_gain_selection_rate": values["near_zero"][selected].mean(),
                    "mean_rank_spearman": corr[np.isfinite(corr)].mean() if np.isfinite(corr).any() else None}
                if method != "posterior_mean_separation":
                    item.update({"state_equal_weight_candidate_mae": values["mae"][selected].mean(),
                                 "state_equal_weight_candidate_rmse": np.sqrt(values["mse"][selected].mean())})
            summaries[name]["methods"][method] = safe(item)
    return summaries, per_method, state_records


def intervals(per_method, source_rows, source_y, graph_seed, draws=2000):
    seed = int(np.random.SeedSequence([graph_seed, 310]).generate_state(1, dtype=np.uint64)[0])
    rng = np.random.default_rng(seed)
    clusters = [np.flatnonzero(source_rows == row) for row in range(len(source_y))]
    samples = [rng.choice(np.flatnonzero(source_y == c), size=(draws, np.sum(source_y == c)), replace=True)
               for c in np.unique(source_y)]
    def resample(values):
        means = np.array([values[ids].mean() for ids in clusters])
        return means, np.stack([means[ids].mean(axis=1) for ids in samples]).mean(axis=0)
    absolute, regrets, comparisons = {}, {}, {}
    for method, values in per_method.items():
        absolute[method] = {}
        for key in ("regret", "negative", "gain"):
            point, distribution = resample(values[key])
            absolute[method][key] = {"mean": float(point.mean()), "ci95": np.percentile(distribution, [2.5, 97.5]).tolist()}
            if key == "regret":
                regrets[method] = point, distribution
    for method in METHODS[1:]:
        comparisons[method] = {"mean_regret_reduction_baseline_minus_ccg": float((regrets[method][0] - regrets["ccg"][0]).mean()),
                               "percentile_95_ci": np.percentile(regrets[method][1] - regrets["ccg"][1], [2.5, 97.5]).tolist()}
    return {"seed": seed, "draws": draws, "unit": "paired source run retaining both states, stratified by class",
            "absolute": absolute, "comparisons": comparisons}


def verify_summary(recomputed, original):
    keys = ("mean_selection_regret", "mean_selected_oracle_gain", "negative_gain_selection_rate", "mean_rank_spearman",
            "state_equal_weight_candidate_mae", "state_equal_weight_candidate_rmse")
    for stratum, body in recomputed.items():
        if body["states"] != original[stratum]["states"] or body["source_runs"] != original[stratum]["source_runs"]:
            raise ValueError("Subgroup membership does not reproduce: " + stratum)
        for method, item in body["methods"].items():
            reference = original[stratum]["methods"][method]
            for key in keys:
                if key not in item:
                    continue
                if item[key] is None or reference[key] is None:
                    if item[key] != reference[key]:
                        raise ValueError("Undefined correlation mismatch")
                else:
                    np.testing.assert_allclose(item[key], reference[key], rtol=1e-11, atol=1e-11,
                                               err_msg=f"Summary differs: {stratum}/{method}/{key}")


def write_csv(path, rows):
    with Path(path).open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(safe(row) for row in rows)


def save_figure(fig, destination):
    # Freeze one resolved layout before switching PDF/SVG/PNG renderers.
    # Re-running constrained layout with each backend can move outside labels.
    fig.canvas.draw()
    if hasattr(fig, "set_layout_engine"):
        fig.set_layout_engine("none")
    else:
        fig.set_constrained_layout(False)
    for extension in ("pdf", "svg", "png"):
        fig.savefig(destination.with_suffix("." + extension), dpi=180, bbox_inches="tight", pad_inches=.14)


def plot_seed(out, seed, conditions, negative_tolerance):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(2, 2, figsize=(10.0, 7.2), constrained_layout=True)
    for col, quality in enumerate(("clean", "perturbed")):
        body = conditions[quality]
        for row, metric in enumerate(("regret", "negative")):
            ax = axes[row, col]
            scale = 100 if metric == "negative" else 1
            for index, method in enumerate(METHODS):
                item = body["bootstrap"]["absolute"][method][metric]
                center, (lo, hi) = item["mean"] * scale, np.array(item["ci95"]) * scale
                ax.barh(index, center, color=COLORS[method], height=0.62, edgecolor="black", linewidth=0.4)
                ax.plot([lo, hi], [index, index], color="black", linewidth=1)
                ax.plot([lo, hi], [index, index], "|", color="black", markersize=5)
            ax.set_yticks(np.arange(len(METHODS)), [LABELS[m] for m in METHODS])
            ax.invert_yaxis()
            maximum = max(conditions[q]["bootstrap"]["absolute"][m][metric]["ci95"][1]
                          for q in ("clean", "perturbed") for m in METHODS) * scale
            ax.set_xlim(0, max(5 if metric == "negative" else 0.01, maximum * 1.12))
            ax.set_xlabel("Selection regret (nats; lower is better)" if metric == "regret" else
                          f"Selected gain < -{negative_tolerance:g} nats (%)")
            ax.grid(axis="x", alpha=0.2)
            ax.set_axisbelow(True)
            if row == 0:
                ax.set_title(quality.capitalize())
    fig.suptitle(f"Shared-state mechanism validation | graph seed {seed}\n95% class-stratified source-run bootstrap intervals", fontsize=10)
    save_figure(fig, out / f"seed_{seed}_selection")
    plt.close(fig)
    # The same candidate IDs are used for every method and both qualities.
    valid_pairs = np.argwhere(~conditions["clean"]["states"]["mask"])
    rng = np.random.default_rng(np.random.SeedSequence([seed, 818]))
    selected = np.sort(rng.choice(len(valid_pairs), min(512, len(valid_pairs)), replace=False))
    pairs = valid_pairs[selected]
    dump(out / f"seed_{seed}_scatter_candidates.json", {"namespace": 818, "selection": "uniform without replacement, before reading gains",
         "candidate_count_full": len(valid_pairs), "selected_state_channel": pairs})
    for quality, body in conditions.items():
        states = body["states"]
        truth = states["oracle_gain"][pairs[:, 0], pairs[:, 1]]
        all_values = [truth] + [states["score_" + m][pairs[:, 0], pairs[:, 1]] for m in METHODS[:-1]]
        lower, upper = min(v.min() for v in all_values), max(v.max() for v in all_values)
        margin = max((upper - lower) * .05, .005)
        lower, upper = lower - margin, upper + margin
        # Fixed margins keep the two left-column y labels inside the canvas;
        # equal-aspect panels no longer trigger backend-dependent rearranging.
        fig, axes = plt.subplots(2, 3, figsize=(8.4, 5.6), constrained_layout=False)
        fig.subplots_adjust(left=.105, right=.975, bottom=.105, top=.94,
                            wspace=.60, hspace=.43)
        for ax, method in zip(axes.flat, METHODS[:-1]):
            predicted = states["score_" + method][pairs[:, 0], pairs[:, 1]]
            ax.scatter(truth, predicted, s=7, alpha=.38, color=COLORS[method], edgecolors="none")
            ax.plot([lower, upper], [lower, upper], "--", color="black", linewidth=.8)
            ax.set(xlim=(lower, upper), ylim=(lower, upper), xlabel="True conditional gain (nats)",
                   ylabel="Estimated gain (nats)", title=LABELS[method])
            ax.xaxis.set_major_locator(MaxNLocator(4))
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.set_aspect("equal", adjustable="box")
        axes.flat[-1].axis("off")
        axes.flat[-1].text(0, .9, f"{quality.capitalize()} | seed {seed}\n\nSame {len(pairs)} state/channel pairs\nfor all methods and qualities.\n\nDashed line: estimate = truth.\nFull range shown; no clipping.\nFull candidates retained in CSV.\n\nPosterior separation is omitted:\nits score is not in nats.",
                           va="top", fontsize=9, linespacing=1.5)
        save_figure(fig, out / f"seed_{seed}_{quality}_gain_scatter")
        plt.close(fig)


def report_markdown(config, results, comparison_rows, plots):
    negative = config["negative_gain_tolerance"]
    lines = ["# 共享诊断状态机制验证：实验卡", "", "本卡全部数值由冻结的共享状态 NPZ 重新计算；原始实验文件保持只读。",
             "", "## 研究问题与比较口径", "", "在相同已读通道、已读值和固定诊断后验下，哪种规则能更准确地估计下一通道的真实条件收益，并减少选错证据的损失？",
             "", "真实收益由生成机制的类别与幅度条件后验积分得到；更新概率仍使用固定 member 0 诊断器。每条独立运行产生两个预设状态，区间按运行聚类、按类别分层重采样 2,000 次。",
             "", f"主指标 regret = 最佳候选真实收益 − 所选候选真实收益，单位 nats，越低越好。主负收益率采用 G* < −{negative:g} nats；raw 符号率和数值近零比例另存完整表。",
             "", "## 各图与模型条件", "", "| 图种子 | 条件 | 方法 | Regret | 负收益率 | 所选真实收益 | 候选 MAE |",
             "|---|---|---|---:|---:|---:|---:|"]
    for item in results:
        for method in METHODS:
            row = item["summary"]["all"]["methods"][method]
            mae = row.get("state_equal_weight_candidate_mae")
            lines.append(f"| {item['graph_seed']} | {item['quality']} | {LABELS[method]} | {row['mean_selection_regret']:.6f} | {100*row['negative_gain_selection_rate']:.2f}% | {row['mean_selected_oracle_gain']:.6f} | {'—' if mae is None else f'{mae:.6f}'} |")
    lines += ["", "## CCG 的配对 regret 改善", "", "正值表示 CCG 比对照少损失这些 nats；区间跨零的比较保留点估计，不写成已确认优势。",
              "", "| 图种子 | 条件 | 对照 | 对照 − CCG | 95% 区间 |", "|---|---|---|---:|---|"]
    for row in comparison_rows:
        lines.append(f"| {row['graph_seed']} | {row['quality']} | {LABELS[row['comparator']]} | {row['regret_reduction']:+.6f} | [{row['ci_low']:+.6f}, {row['ci_high']:+.6f}] |")
    lines += ["", "## 可据此撰写的结论", ""]
    for method in METHODS[1:]:
        rows = [row for row in comparison_rows if row["comparator"] == method]
        positive = sum(row["regret_reduction"] > 0 for row in rows)
        supported = sum(row["ci_low"] > 0 for row in rows)
        opposite = sum(row["ci_high"] < 0 for row in rows)
        lines.append(f"- 相对 {LABELS[method]}：CCG 在 {positive}/{len(rows)} 个图/条件中点估计更好，{supported} 个区间完全为正，{opposite} 个完全为负；各条件结果均见上表。")
    lines += ["", "OOF global 与 CCG 的差异考察上下文加权；In-sample contextual 与 CCG 的差异考察交叉拟合。二者均针对同一固定诊断器和共享状态，不能把总效应全部归给某一个模块。",
              "", "高置信错误状态与预算分层结果完整保留在 recomputed_summary.json 和 summary_all_strata.csv。候选误差先在状态内平均再在状态间平均，未按候选数量重复加权。三个图分别报告，不把多个状态或模型条件写成独立系统重复。"]
    if plots:
        lines += ["", "## 图与记录", "", "各 selection 图展示同一图下 clean/perturbed 的 regret 和负收益率，误差线为运行聚类区间。散点使用固定种子选出的同一组候选；所有方法、两种条件共享候选编号，完整数据仍保留。"]
        for seed in config["graph_seeds"]:
            lines += ["", f"![图 {seed}：选择损失与负收益率](seed_{seed}_selection.png)"]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--skip-plots", action="store_true")
    args = parser.parse_args()
    source = args.source.resolve()
    original_manifest = manifest(source)
    for name, expected in read(source / "artifact_sha256.json").items():
        if name not in original_manifest or original_manifest[name]["sha256"] != expected:
            raise ValueError("Frozen experiment artifact hash mismatch: " + name)
    config = read(source / "configuration_frozen_before_run.json")
    completion = read(source / "completion.json")
    if completion["status"] != "completed" or config["methods"] != METHODS:
        raise ValueError("Incomplete experiment or changed method schema")
    for check in read(source / "checks.json"):
        for key in ("source_seeds_disjoint_from_fault_and_normal_training", "unread_observations_are_nan",
                    "all_unread_scores_and_oracle_gains_finite", "true_conditional_class_posteriors_normalized",
                    "oracle_and_plugin_numerical_audit_passed"):
            if not check[key]:
                raise ValueError("Original scientific check did not pass: " + key)
    output = args.out.resolve() if args.out else None
    if not args.check_only:
        if output is None or output == source or output.is_relative_to(source) or source.is_relative_to(output):
            raise ValueError("Use a separate report directory, outside the original experiment tree")
        if output.exists() and any(output.iterdir()):
            raise FileExistsError("Report destination must be new or empty")
        output.mkdir(parents=True, exist_ok=True)
    results, state_rows, summary_rows, candidate_rows, comparison_rows, plot_data = [], [], [], [], [], {}
    for seed in config["graph_seeds"]:
        directory = source / f"seed_{seed}"
        sources = load_npz(directory / "independent_state_sources.npz")
        np.testing.assert_array_equal(np.bincount(sources["y"]), config["state_runs_per_class"])
        plot_data[seed] = {}
        for quality in ("clean", "perturbed"):
            states = load_npz(directory / f"shared_states_{quality}.npz")
            summary, per_method, records = recompute(states, sources, config["negative_gain_tolerance"], config["oracle_tolerance_nats"], config["budgets"])
            verify_summary(summary, read(directory / f"summary_{quality}.json"))
            ci = intervals(per_method, states["source_rows"], sources["y"], seed)
            original_ci = read(directory / f"paired_run_bootstrap_{quality}.json")
            for method, row in ci["comparisons"].items():
                for key, value in row.items():
                    np.testing.assert_allclose(value, original_ci["comparisons"][method][key], rtol=1e-10, atol=1e-12)
                comparison_rows.append({"graph_seed": seed, "quality": quality, "comparator": method,
                    "regret_reduction": row["mean_regret_reduction_baseline_minus_ccg"],
                    "ci_low": row["percentile_95_ci"][0], "ci_high": row["percentile_95_ci"][1]})
            results.append({"graph_seed": seed, "quality": quality, "summary": summary, "bootstrap": ci})
            state_rows.extend({"graph_seed": seed, "quality": quality, **row} for row in records)
            for stratum, body in summary.items():
                for method, row in body["methods"].items():
                    summary_rows.append({"graph_seed": seed, "quality": quality, "stratum": stratum, "method": method,
                        "states": body["states"], "source_runs": body["source_runs"], **{key: row.get(key) for key in
                         ("mean_selection_regret", "mean_selected_oracle_gain", "negative_gain_selection_rate", "raw_negative_gain_selection_rate",
                          "near_zero_gain_selection_rate", "mean_rank_spearman", "state_equal_weight_candidate_mae", "state_equal_weight_candidate_rmse")}})
            for state, channel in np.argwhere(~states["mask"]):
                candidate_rows.append({"graph_seed": seed, "quality": quality, "state": state, "source_run": states["source_rows"][state],
                    "budget": states["mask"][state].sum(), "channel": channel, "oracle_gain": states["oracle_gain"][state, channel],
                    **{method: states["score_" + method][state, channel] for method in METHODS}})
            plot_data[seed][quality] = {"states": states, "bootstrap": ci}
    if len(results) != completion["conditions"] or len(candidate_rows) != completion["candidate_rows"]:
        raise ValueError("Completed condition/candidate counts do not reproduce")
    if manifest(source) != original_manifest:
        raise RuntimeError("Source files changed during report computation")
    checks = {"original_summary_reproduced_from_npz": True, "original_paired_bootstrap_reproduced": True,
              "sources_unchanged": True, "conditions": len(results), "state_method_rows": len(state_rows), "candidate_rows": len(candidate_rows)}
    if args.check_only:
        print(json.dumps(checks, indent=2))
        return
    dump(output / "source_manifest_sha256.json", original_manifest)
    dump(output / "recomputed_summary.json", results)
    dump(output / "checks.json", checks)
    write_csv(output / "summary_all_strata.csv", summary_rows)
    write_csv(output / "paired_regret_comparisons.csv", comparison_rows)
    write_csv(output / "state_method_metrics_recomputed.csv", state_rows)
    write_csv(output / "candidate_gains_recomputed.csv", candidate_rows)
    if not args.skip_plots:
        for seed, conditions in plot_data.items():
            plot_seed(output, seed, conditions, config["negative_gain_tolerance"])
    (output / "实验卡.md").write_text(report_markdown(config, results, comparison_rows, not args.skip_plots), encoding="utf-8")
    if manifest(source) != original_manifest:
        raise RuntimeError("Source files changed during figure rendering")
    dump(output / "report_provenance.json", {"created_utc": datetime.now(timezone.utc).isoformat(),
         "source": str(source), "script_sha256": sha(__file__), "numpy": np.__version__, "plots_rendered": not args.skip_plots,
         "scope": "independent read-only recalculation; no model fitting, no parameter selection"})
    dump(output / "report_manifest_sha256.json", manifest(output))
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
