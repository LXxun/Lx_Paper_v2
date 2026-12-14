#!/usr/bin/env python3
"""Fixed tau=0 stopping versus fixed and matched-mean-cost budget policies.

No fitting or threshold selection. Mixture metrics are exact expectations over
budget randomization, not metrics of an ensemble of predictive probabilities.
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

VERSION = "stopping_matched_cost_v1"
SEED = 20261118
REPEATS = 2000
METHODS = ["ccg", "posterior_mean_separation", "knn_empirical_gain"]
FIXED = [12, 13, 14, 16]
LABELS = {"ccg": "CCG", "posterior_mean_separation": "原后验", "knn_empirical_gain": "kNN"}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1024 ** 2), b""):
            h.update(b)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def fingerprint(path):
    path = Path(path).resolve()
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha(path)}


def load_set(directory):
    directory = Path(directory).resolve()
    if not (directory / "ccg.npz").exists() and (directory / "test/ccg.npz").exists():
        directory /= "test"
    rolls, sources = {}, []
    for method in METHODS:
        path = directory / (method + ".npz")
        sources.append(fingerprint(path))
        with np.load(path, allow_pickle=False) as z:
            roll = {k: z[k].copy() for k in ["logp_states_0_to_16", "maxgain", "ys", "original_rows", "realized_selected_gains"]}
        lp, y = roll["logp_states_0_to_16"], roll["ys"]
        if lp.shape != (len(y), 17, 28) or roll["maxgain"].shape != (len(y), 16):
            raise ValueError("Invalid 28-class trajectory: " + str(path))
        if not np.array_equal(np.unique(y), np.arange(28)):
            raise ValueError("Dataset must cover all 28 classes: " + str(path))
        if not np.isfinite(lp).all() or not np.isfinite(roll["maxgain"]).all():
            raise ValueError("Nonfinite trajectory: " + str(path))
        true_logp = lp[np.arange(len(y))[:, None], np.arange(17)[None, :], y[:, None]]
        np.testing.assert_allclose(np.diff(true_logp, axis=1), roll["realized_selected_gains"], rtol=1e-11, atol=1e-11)
        roll["correct"] = (np.argmax(lp, axis=2) == y[:, None]).astype(float)
        roll["nll"] = -true_logp
        if rolls:
            np.testing.assert_array_equal(y, rolls["ccg"]["ys"])
            np.testing.assert_array_equal(roll["original_rows"], rolls["ccg"]["original_rows"])
        rolls[method] = roll
    ccg = rolls["ccg"]
    conditions = ccg["maxgain"][:, 1:16] <= 0
    stop = np.where(conditions.any(axis=1), conditions.argmax(axis=1) + 1, 16).astype(np.int16)
    at = np.arange(len(stop))
    stop_values = {"bac": ccg["correct"][at, stop], "nll": ccg["nll"][at, stop], "cost": stop.astype(float)}
    checks = {"logp_step_matches_acquired_count": True, "realized_gain_alignment_passed": True,
              "same_run_order_for_all_methods": True, "stopping_probe_reproduced": None}
    probe = directory / "stopping_probe.json"
    if probe.exists():
        sources.append(fingerprint(probe)); previous = read(probe)
        np.testing.assert_array_equal(stop, previous["stop_budgets"])
        m = point_metrics(stop_values, ccg["ys"])
        np.testing.assert_allclose([m["bac"], m["nll"], m["cost"]],
            [previous["metrics"]["balanced_accuracy_observed_classes"], previous["metrics"]["nll_all_28_classes"], previous["budget_mean"]],
            rtol=1e-11, atol=1e-11)
        checks["stopping_probe_reproduced"] = True
    return {"directory": str(directory), "rolls": rolls, "stop_values": stop_values,
            "ys": ccg["ys"], "original_rows": ccg["original_rows"], "sources": sources, "checks": checks}


def point_metrics(values, y):
    return {"bac": float(np.mean([values["bac"][y == c].mean() for c in np.unique(y)])),
            "nll": float(values["nll"].mean()), "cost": float(values["cost"].mean())}


def mixture(mean):
    low, high = int(np.floor(mean)), int(np.ceil(mean))
    if not 1 <= low <= high <= 16:
        raise ValueError("Mixture mean outside the observed stopping range")
    return {"low_budget": low, "high_budget": high, "high_probability": float(mean - low), "expected_cost": float(mean)}


def mixed_values(roll, specification):
    a, b, p = (specification[k] for k in ("low_budget", "high_budget", "high_probability"))
    return {"bac": (1 - p) * roll["correct"][:, a] + p * roll["correct"][:, b],
            "nll": (1 - p) * roll["nll"][:, a] + p * roll["nll"][:, b],
            "cost": np.full(len(roll["ys"]), (1 - p) * a + p * b)}


def bootstrap_indices(y):
    rng = np.random.default_rng(SEED)
    groups = [np.flatnonzero(y == c) for c in np.unique(y)]
    samples = np.concatenate([rng.choice(g, size=(REPEATS, len(g)), replace=True) for g in groups], axis=1)
    edges = np.concatenate([[0], np.cumsum([len(g) for g in groups])])
    return samples, edges


def aggregate_samples(correct, nll, cost, edges):
    return {"bac": np.mean(np.stack([correct[:, a:b].mean(axis=1) for a, b in zip(edges[:-1], edges[1:])]), axis=0),
            "nll": nll.mean(axis=1), "cost": cost.mean(axis=1)}


def sampled_metrics(values, samples, edges):
    return aggregate_samples(values["bac"][samples], values["nll"][samples], values["cost"][samples], edges)


def accounting_bootstrap(roll, stop_cost_draws, samples, edges):
    # Recompute only the mean cost and its budget mixture in each paired draw.
    low, high = np.floor(stop_cost_draws).astype(int), np.ceil(stop_cost_draws).astype(int)
    p = (stop_cost_draws - low)[:, None]
    a, b = low[:, None], high[:, None]
    correct = (1 - p) * roll["correct"][samples, a] + p * roll["correct"][samples, b]
    nll = (1 - p) * roll["nll"][samples, a] + p * roll["nll"][samples, b]
    result = aggregate_samples(correct, nll, np.broadcast_to(stop_cost_draws[:, None], samples.shape), edges)
    # The exact matching identity is enforced, avoiding summation-roundoff noise.
    np.testing.assert_allclose(result["cost"], stop_cost_draws, rtol=0, atol=1e-12)
    result["cost"] = stop_cost_draws.copy()
    return result


def summarize_dataset(name, dataset, frozen_mix):
    y = dataset["ys"]
    samples, edges = bootstrap_indices(y)
    stop_values = dataset["stop_values"]
    stop_point = point_metrics(stop_values, y)
    stop_draws = sampled_metrics(stop_values, samples, edges)
    exact_mix = mixture(stop_point["cost"])
    policies = [("ccg_tau0", "ccg", "tau0", None, stop_values)]
    for method in METHODS:
        roll = dataset["rolls"][method]
        for budget in FIXED:
            spec = mixture(float(budget))
            policies.append((f"{method}_fixed{budget}", method, "fixed_budget", spec, mixed_values(roll, spec)))
        policies.append((f"{method}_validation_locked_mix", method, "validation_locked_mix", frozen_mix, mixed_values(roll, frozen_mix)))
        policies.append((f"{method}_cost_accounting_mix", method, "transductive_cost_accounting", exact_mix, mixed_values(roll, exact_mix)))
    rows, per_run, distributions = [], [], {}
    for policy, method, kind, spec, values in policies:
        point = point_metrics(values, y)
        draws = accounting_bootstrap(dataset["rolls"][method], stop_draws["cost"], samples, edges) if kind == "transductive_cost_accounting" else sampled_metrics(values, samples, edges)
        row = {"dataset": name, "policy": policy, "order_method": method, "policy_kind": kind, "n": len(y),
               "low_budget": spec["low_budget"] if spec else None, "high_budget": spec["high_budget"] if spec else None,
               "high_probability": spec["high_probability"] if spec else None}
        for metric in ("bac", "nll", "cost"):
            delta = stop_point[metric] - point[metric]
            difference = stop_draws[metric] - draws[metric]
            if kind == "transductive_cost_accounting" and metric == "cost":
                np.testing.assert_allclose(delta, 0, rtol=0, atol=1e-12)
                delta = 0.0
            ci, dci = np.percentile(draws[metric], [2.5, 97.5]), np.percentile(difference, [2.5, 97.5])
            row.update({metric: point[metric], metric + "_ci_low": float(ci[0]), metric + "_ci_high": float(ci[1]),
                        "stop_minus_" + metric: float(delta), "stop_minus_" + metric + "_ci_low": float(dci[0]),
                        "stop_minus_" + metric + "_ci_high": float(dci[1])})
            distributions[policy + "__" + metric] = draws[metric]
            distributions[policy + "__stop_minus_" + metric] = difference
        rows.append(row)
        for i in range(len(y)):
            per_run.append({"dataset": name, "array_row": int(dataset["original_rows"][i]), "fault_id": int(y[i]) + 1,
                            "policy": policy, "policy_kind": kind, "correct_probability": float(values["bac"][i]),
                            "expected_nll": float(values["nll"][i]), "expected_acquired_channels": float(values["cost"][i])})
    distributions["resampled_original_row_indices"] = dataset["original_rows"][samples]
    return rows, per_run, distributions, exact_mix


def csv_write(path, rows):
    with Path(path).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def report(summary):
    mix = summary["validation_cost_lock"]["mixture"]
    lines = ["# 固定停止规则与同平均读取成本比较", "",
             f"版本：{VERSION}；生成时间：{summary['generated_utc']}。所有规则预先固定，没有阈值选优。", "",
             f"旧 validation 的平均停止成本为 {mix['expected_cost']:.6f}。由此锁定 {mix['low_budget']}/{mix['high_budget']} 通道混合，高预算概率 {mix['high_probability']:.8f}。该混合用于所有评估集，不根据测试或确认标签修改。",
             "随机预算的 BAC、NLL 均使用逐运行精确期望；不抽预算随机种子，也不融合预测概率。固定策略的比较仍需同时查看实际成本差。", "",
             "成本核算型混合只根据当前集合的停止平均成本生成，单独标为 transductive accounting；每次 bootstrap 也只由重采样成本重算混合。这是精确等成本的描述性比较，不是 validation 锁定的部署策略。", ""]
    for name, rows in summary["results"].items():
        stop = next(r for r in rows if r["policy_kind"] == "tau0")
        lines += [f"## {name}", "", f"τ=0：平均读取 **{stop['cost']:.4f}**，BAC **{100*stop['bac']:.3f}%**，NLL **{stop['nll']:.6f}**。", "",
                  "主比较保持 CCG 的通道顺序一致；Δ 均为停止减对照，BAC 为百分点，NLL 为 nats，成本为通道数。", "",
                  "| CCG 对照 | 平均成本 | BAC (%) | NLL | ΔBAC [95% CI] | ΔNLL [95% CI] | Δ成本 [95% CI] |",
                  "|---|---:|---:|---:|---|---|---|"]
        for r in rows:
            if r["order_method"] != "ccg" or r["policy_kind"] == "tau0":
                continue
            title = {"fixed_budget": f"固定 {r['low_budget']}", "validation_locked_mix": "validation 锁定混合",
                     "transductive_cost_accounting": "精确等成本核算混合"}[r["policy_kind"]]
            def interval(metric, factor=1):
                return f"{factor*r['stop_minus_'+metric]:+.4f} [{factor*r['stop_minus_'+metric+'_ci_low']:+.4f}, {factor*r['stop_minus_'+metric+'_ci_high']:+.4f}]"
            lines.append(f"| {title} | {r['cost']:.4f} | {100*r['bac']:.3f} | {r['nll']:.6f} | {interval('bac',100)} | {interval('nll')} | {interval('cost')} |")
        lines += ["", "辅助对照使用相同预算混合，但分别沿原后验、kNN 的既有排序获取：", "",
                  "| 排序 | 混合类型 | 平均成本 | BAC (%) | NLL | ΔBAC (百分点) | ΔNLL |", "|---|---|---:|---:|---:|---:|---:|"]
        for r in rows:
            if r["order_method"] == "ccg" or r["policy_kind"] not in ("validation_locked_mix", "transductive_cost_accounting"):
                continue
            lines.append(f"| {LABELS[r['order_method']]} | {r['policy_kind']} | {r['cost']:.4f} | {100*r['bac']:.3f} | {r['nll']:.6f} | {100*r['stop_minus_bac']:+.4f} | {r['stop_minus_nll']:+.6f} |")
        lines.append("")
    lines += ["## 记录与解释", "",
              "区间由固定种子 20261118 的 2000 次按故障类配对运行重采样得到。它描述固定模型和划分下的运行不确定性；随机预算策略使用其精确期望，因此不叠加一次有限预算抽签的额外方差。旧 validation 结果仅作描述性复核。",
              "- comparison.csv / summary.json：所有预定对照、策略指标、成本与差值区间。",
              "- per_run_expected_metrics.csv：逐运行正确概率、期望 NLL 和成本。",
              "- bootstrap_*.npz：完整配对重采样指标、差值及原运行行号。",
              "- validation_cost_lock.json：仅由旧 validation 成本确定的混合参数。",
              "- source_manifest.json：所有读取来源的绝对路径和 SHA256。", "",
              "结果同时保留停止优于和弱于固定预算的情况。关于实例预算分配是否有效，以同 CCG 排序、同平均成本的比较为主要依据。", ""]
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment-dir", required=True)
    p.add_argument("--confirmation-dir", action="append", default=[], help="Directory or LABEL=directory; repeatable")
    p.add_argument("--output-dir")
    p.add_argument("--protocol-file")
    p.add_argument("--check-only", action="store_true", help="Read-only in-memory execution; writes no files")
    args = p.parse_args()
    source = Path(args.experiment_dir).resolve()
    datasets = {"validation": load_set(source / "validation"), "test": load_set(source / "test")}
    for i, item in enumerate(args.confirmation_dir):
        label, directory = item.split("=", 1) if "=" in item else (f"confirmation_{i+1}", item)
        if label in datasets or not label or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in label):
            raise ValueError("Confirmation labels must be unique alphanumeric names")
        datasets[label] = load_set(directory)
    sources = [r for dataset in datasets.values() for r in dataset["sources"]]
    if args.protocol_file:
        sources.append(fingerprint(args.protocol_file))
    frozen_mix = mixture(float(datasets["validation"]["stop_values"]["cost"].mean()))
    cost_lock = {"version": VERSION, "source": "old validation tau0 costs only", "mixture": frozen_mix,
                 "validation_sources": datasets["validation"]["sources"], "threshold": 0.0, "minimum_budget": 1, "maximum_budget": 16}
    results, all_rows, all_cases, bootstraps, accountings = {}, [], [], {}, {}
    for name, dataset in datasets.items():
        rows, cases, draws, accounting = summarize_dataset(name, dataset, frozen_mix)
        results[name] = rows; all_rows.extend(rows); all_cases.extend(cases)
        bootstraps[name], accountings[name] = draws, accounting
    summary = {"version": VERSION, "generated_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
               "script_sha256": sha(__file__), "environment": {"python": platform.python_version(), "numpy": np.__version__},
               "validation_cost_lock": cost_lock, "accounting_mixtures": accountings,
               "bootstrap": {"seed": SEED, "repeats": REPEATS, "unit": "paired run, stratified by fault class",
                    "interval": "95% percentile", "locked_mixture_weights": "constant across resamples",
                    "accounting_mixture_weights": "recomputed from stop costs only within each resample"},
               "metric_units": {"bac": "fraction", "nll": "nats", "cost": "channels", "difference": "stop minus comparator"},
               "dataset_checks": {name: d["checks"] for name, d in datasets.items()}, "results": results,
               "source_paths": {name: d["directory"] for name, d in datasets.items()}}
    for original in sources:
        if fingerprint(original["path"]) != original:
            raise RuntimeError("A source changed while computing: " + original["path"])
    if args.check_only:
        print(json.dumps({"status": "read_only_checks_passed", "locked_mixture": frozen_mix,
              "datasets": {name: {"n": len(d["ys"]), **d["checks"]} for name, d in datasets.items()},
              "result_rows": len(all_rows), "per_run_rows": len(all_cases)}, ensure_ascii=False))
        return
    if not args.output_dir:
        p.error("--output-dir is required unless --check-only is used")
    out = Path(args.output_dir).resolve()
    if any(out == Path(d["directory"]) or out.is_relative_to(Path(d["directory"])) for d in datasets.values()) or out == source:
        raise ValueError("Output must be separate from all source result directories")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Use a fresh output directory")
    out.mkdir(parents=True, exist_ok=True)
    dump(out / "summary.json", summary); dump(out / "validation_cost_lock.json", cost_lock)
    csv_write(out / "comparison.csv", all_rows); csv_write(out / "per_run_expected_metrics.csv", all_cases)
    for name, draws in bootstraps.items():
        np.savez_compressed(out / ("bootstrap_" + name + ".npz"), **draws)
    (out / "report_zh.md").write_text(report(summary), encoding="utf-8")
    dump(out / "source_manifest.json", {"source_unchanged_after_analysis": True, "files": sources})
    dump(out / "report_manifest.json", {"version": VERSION, "script_sha256": sha(__file__),
         "files": {q.name: {"bytes": q.stat().st_size, "sha256": sha(q)} for q in sorted(out.iterdir()) if q.is_file()}})
    print(json.dumps({"status": "completed", "output_dir": str(out), "datasets": list(datasets), "result_rows": len(all_rows)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
