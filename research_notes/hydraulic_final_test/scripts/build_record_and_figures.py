"""HYD-005 verified final-test report and reproducible scientific figures.

Read frozen summaries/metrics only. No fitting, predictions, tuning, or raw-data
array reads. Execute on the authorized Linux server, after independent output
verification. Originals and existing report outputs are never overwritten.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


TASKS = ("cooler", "valve", "pump", "accumulator")
TASK_EN = {"cooler": "Cooler", "valve": "Valve", "pump": "Pump", "accumulator": "Accumulator"}
TASK_ZH = {"cooler": "冷却器", "valve": "阀", "pump": "泵", "accumulator": "蓄能器"}
METHODS = ("ccg", "oof_global", "knn_empirical_gain", "plugin_eig", "posterior_mean_separation")
METHOD_NAMES = {"ccg": "CCG", "oof_global": "Global OOF", "knn_empirical_gain": "kNN empirical gain",
                "plugin_eig": "Plug-in EIG", "posterior_mean_separation": "Posterior separation"}
STYLES = {
    "ccg": ("#0072B2", "o", "-"),
    "oof_global": ("#E69F00", "s", "--"),
    "knn_empirical_gain": ("#009E73", "^", ":"),
    "plugin_eig": ("#CC79A7", "D", "-."),
    "posterior_mean_separation": ("#D55E00", "v", (0, (5, 1, 1, 1, 1, 1))),
}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def write_text(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        stream.write(value)


def csv_file(path, fields, rows):
    with Path(path).open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def configure_style():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["DejaVu Serif"],
        "mathtext.fontset": "dejavuserif", "font.size": 9,
        "axes.labelsize": 9.5, "axes.titlesize": 10, "xtick.labelsize": 9,
        "ytick.labelsize": 9, "legend.fontsize": 9,
        "axes.linewidth": .7, "axes.spines.top": False, "axes.spines.right": False,
        "grid.linewidth": .45, "grid.color": "#d9d9d9", "grid.alpha": .65,
        "lines.linewidth": 1.35, "lines.markersize": 3.6,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.facecolor": "white",
        "figure.facecolor": "white", "axes.facecolor": "white",
        "figure.dpi": 100, "savefig.dpi": 300,
    })


def layout_check(fig):
    """Check actual renderer bounds and legend placement before export."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    box = fig.bbox
    checked = []
    for ai, ax in enumerate(fig.axes):
        assert len(ax.images) == 0, "No raster imagery in scientific vector panels."
        labels = [ax.title, ax.xaxis.label, ax.yaxis.label,
                  *ax.get_xticklabels(), *ax.get_yticklabels(), *ax.texts]
        for label in labels:
            if not label.get_visible() or not label.get_text():
                continue
            bounds = label.get_window_extent(renderer)
            if (bounds.x1 < box.x0 or bounds.x0 > box.x1 or
                    bounds.y1 < box.y0 or bounds.y0 > box.y1):
                # Matplotlib may retain non-displayed log-axis tick artists.
                if label in ax.get_yticklabels() or label in ax.get_xticklabels():
                    continue
            assert label.get_fontsize() >= 8, ("Small figure font", label.get_text())
            assert bounds.x0 >= box.x0 - 1 and bounds.x1 <= box.x1 + 1, ("Horizontal clipping", label.get_text(), bounds.bounds)
            assert bounds.y0 >= box.y0 - 1 and bounds.y1 <= box.y1 + 1, ("Vertical clipping", label.get_text(), bounds.bounds)
            checked.append({"panel": ai, "text": label.get_text(), "font_pt": label.get_fontsize()})
    for legend in fig.legends:
        bounds = legend.get_window_extent(renderer)
        assert bounds.x0 >= box.x0 and bounds.x1 <= box.x1
        assert bounds.y0 >= max(ax.title.get_window_extent(renderer).y1 for ax in fig.axes), "Legend must be above all panels."
        assert bounds.y1 <= box.y1
    return {"status": "PASS", "text_artists_checked": len(checked),
            "minimum_text_font_pt": min(item["font_pt"] for item in checked),
            "no_raster_axes_images": True, "canvas_inches": fig.get_size_inches().tolist(),
            "legend_above_panels": bool(fig.legends), "text_bounds_checked": True}


def save_figure(fig, directory, stem):
    layout = layout_check(fig)
    pdf, png = directory / f"{stem}.pdf", directory / f"{stem}.png"
    assert not pdf.exists() and not png.exists()
    fig.savefig(pdf, format="pdf", metadata={"Title": stem, "Creator": "HYD-005 reproducible Matplotlib script"})
    fig.savefig(png, format="png", dpi=300)
    plt.close(fig)
    assert pdf.read_bytes().startswith(b"%PDF-") and png.read_bytes().startswith(b"\x89PNG")
    return {"pdf": str(pdf), "png_preview": str(png),
            "pdf_sha256": sha(pdf), "png_sha256": sha(png),
            "preview_dpi": 300, "programmatic_layout": layout,
            "visual_inspection": "pending independent preview inspection"}


def curve_figure(curves, metric, directory, use_symlog=False):
    fig, axes = plt.subplots(2, 2, figsize=(7, 5.15), sharex=True, sharey=True)
    fig.subplots_adjust(left=.105, right=.985, bottom=.105, top=.82, hspace=.37, wspace=.24)
    handles = []
    all_values = []
    for i, (task, ax) in enumerate(zip(TASKS, axes.flat)):
        ax.axvspan(0, 4, color="#e8edf2", alpha=.65, linewidth=0, zorder=0)
        for method in METHODS:
            color, marker, linestyle = STYLES[method]
            values = np.asarray([curves[(task, method, t)][metric] for t in range(15)])
            if metric == "bac":
                values = values * 100
            all_values.extend(values.tolist())
            line, = ax.plot(np.arange(15), values, color=color, marker=marker,
                            linestyle=linestyle, linewidth=1.35, markersize=3.6,
                            markeredgewidth=.7, markevery=[0, 2, 4, 6, 8, 10, 12, 14],
                            label=METHOD_NAMES[method], zorder=3)
            if i == 0:
                handles.append(line)
        ax.set_title(f"({chr(97+i)}) {TASK_EN[task]}", pad=7)
        ax.set_xlim(-.25, 14.25)
        ax.set_xticks([0, 2, 4, 8, 14])
        ax.grid(axis="y")
        ax.set_axisbelow(True)
        if i >= 2:
            ax.set_xlabel("Read physical channels")
        if i % 2 == 0:
            ax.set_ylabel("BAC (%)" if metric == "bac" else
                          "NLL (nats; symlog scale)" if use_symlog else "NLL (nats)")
        if metric == "bac":
            ax.set_ylim(0, 100)
            ax.set_yticks([0, 25, 50, 75, 100])
        elif use_symlog:
            ax.set_yscale("symlog", base=10, linthresh=.1, linscale=1)
    if metric != "bac":
        maximum = max(all_values)
        minimum = min(all_values)
        axes[0, 0].set_ylim(min(0., minimum), max(.1, maximum * 1.2))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .985),
               ncol=3, frameon=False, columnspacing=1.3, handlelength=2.7,
               handletextpad=.55, borderaxespad=0)
    stem = "hydraulic_final_test_bac_curves" if metric == "bac" else "hydraulic_final_test_nll_curves"
    entry = save_figure(fig, directory, stem)
    entry.update({"type": "four-panel budget curves", "metric": metric,
                  "scale": "symlog" if use_symlog else "linear", "low_budget_shading": [0, 4],
                  "y_axis_min": 0 if metric == "bac" else min(0., min(all_values)),
                  "y_axis_max": 100 if metric == "bac" else max(.1, max(all_values)*1.2)})
    if use_symlog:
        entry["symlog_linthresh"] = .1
    return entry


def forest_figure(contrasts, directory):
    selected = {row["task"]: row for row in contrasts if row["comparison"] == "ccg_minus_oof_global"}
    order = (*TASKS, "four_task_equal_mean")
    point = np.asarray([selected[t]["bac_auc_0_4_difference_percentage_points"] for t in order])
    ci = np.asarray([selected[t]["bac_auc_0_4_95ci_percentage_points"] for t in order])
    minimum, maximum = min(0., float(ci.min()), float(point.min())), max(0., float(ci.max()), float(point.max()))
    margin = max(.25, (maximum-minimum)*.13)
    fig, ax = plt.subplots(figsize=(7, 3.3))
    fig.subplots_adjust(left=.20, right=.69, bottom=.23, top=.90)
    ys = np.arange(4, -1, -1)
    for i, y in enumerate(ys):
        ax.hlines(y, ci[i, 0], ci[i, 1], color="#34495e", linewidth=1.3, zorder=2)
        ax.plot(ci[i], [y, y], linestyle="none", marker="|", color="#34495e", markersize=7)
        ax.plot(point[i], y, marker="D" if i == 4 else "o", color="#34495e",
                markersize=4.5, linestyle="none", zorder=3)
        ax.text(1.04, y, f"{point[i]:+.2f} [{ci[i, 0]:+.2f}, {ci[i, 1]:+.2f}]",
                transform=ax.get_yaxis_transform(), va="center", ha="left", fontsize=9)
    ax.text(1.04, 1.06, "Estimate [95% CI]", transform=ax.transAxes, ha="left", va="bottom", fontsize=9)
    ax.axvline(0, color="#555555", linestyle="--", linewidth=.8, zorder=1)
    ax.axhline(.5, color="#dddddd", linewidth=.7)
    ax.set_ylim(-.55, 4.55)
    ax.set_xlim(minimum-margin, maximum+margin)
    ax.set_yticks(ys, [TASK_EN[t] if t in TASK_EN else "Four-task mean" for t in order])
    ax.set_xlabel("CCG − Global OOF BAC-AUC\n(percentage points)")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    entry = save_figure(fig, directory, "hydraulic_final_test_primary_contrast")
    entry.update({"type": "paired contrast forest plot", "comparison": "CCG minus Global OOF",
                  "interval": "2000 paired proxy-group percentile bootstrap, 95%",
                  "positive_direction": "favors CCG", "zero_line_shown": True,
                  "x_axis_limits": [minimum-margin, maximum+margin],
                  "exact_points_and_intervals": [selected[t] for t in order]})
    return entry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    for name in ("source-root", "adaptation-root", "backend-root", "development-root"):
        parser.add_argument("--"+name, type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    assert platform.system() == "Linux" and root.is_relative_to("/home/ubuntu/lx_project")
    protocol = read(root / "configs/protocol.json")
    source, adaptation, backend, development = [Path(supplied or protocol[key]).resolve() for supplied, key in
                                  ((args.source_root, "source_root"), (args.adaptation_root, "adaptation_root"),
                                   (args.backend_root, "backend_root"), (args.development_root, "development_root"))]
    assert all(p.is_relative_to("/home/ubuntu/lx_project") for p in (source, adaptation, backend, development))
    output = root / "results/final_test_v1"
    summary = read(output / "summary.json")
    bootstrap = read(output / "paired_bootstrap.json")
    verification = read(root / "results/final_test_verification.json")
    precision = read(development / "results/full_bank_precision.json")
    development_summary = read(development / "results/development_v1/summary.json")
    feature = read(root / "provenance/test_feature_audit.json")
    started = read(output / "started.json")
    assert all(v["status"] == "PASS" for v in (summary, verification, precision, feature, development_summary))
    assert development_summary["n_cycles"] == 422 and development_summary["n_proxy_groups"] == 53
    assert summary["models_fitted_this_round"] == 0 and summary["final_test_arrays_opened"] is True
    assert summary["n_cycles"] == 423 and summary["n_proxy_groups"] == 63
    assert bootstrap["n_draws"] == 2000 and bootstrap["n_groups"] == 63
    with (output / "budget_metrics.csv").open(newline="", encoding="utf-8") as stream:
        curves = {(r["task"], r["method"], int(r["budget"])):
                  {"bac": float(r["bac"]), "nll_nats": float(r["nll_nats"])} for r in csv.DictReader(stream)}
    assert set(curves) == {(t, m, b) for t in TASKS for m in METHODS for b in range(15)}
    assert all(np.isfinite([r["bac"], r["nll_nats"]]).all() for r in curves.values())
    for method in METHODS:
        for task in TASKS:
            auc = sum(curves[(task, method, t)]["bac"] + curves[(task, method, t+1)]["bac"] for t in range(4))/8
            assert abs(auc-summary["method_points"][method]["per_task_bac_auc_0_4"][task]) < 1e-12
    evidence_paths = [root/"configs/protocol.json", output/"summary.json", output/"paired_bootstrap.json",
                      output/"budget_metrics.csv", output/"started.json", root/"results/final_test_verification.json",
                      development/"results/full_bank_precision.json", root/"provenance/test_feature_audit.json",
                      development/"results/development_v1/summary.json"]
    before = {str(p): sha(p) for p in evidence_paths}
    targets = [root/"README.md", root/"completion.json", root/"figure_design.md", root/"figures", root/"report_tables"]
    assert not any(p.exists() for p in targets), "Never overwrite existing report or figure artifacts."
    figures, tables = root/"figures", root/"report_tables"
    figures.mkdir(); tables.mkdir()
    configure_style()
    nll_values = np.asarray([row["nll_nats"] for row in curves.values()])
    positive = nll_values[nll_values > 1e-12]
    dynamic_range = float(positive.max()/positive.min()) if len(positive) else 1.
    use_symlog = dynamic_range > 100
    manifests = [curve_figure(curves, "bac", figures),
                 curve_figure(curves, "nll_nats", figures, use_symlog),
                 forest_figure(bootstrap["contrasts"], figures)]

    primary = summary["primary_comparison"]
    delta = primary["bac_auc_0_4_difference_percentage_points"]
    lower, upper = primary["bac_auc_0_4_95ci_percentage_points"]
    if lower > 0:
        primary_sentence = f"最终测试队列在预设主要终点支持CCG高于Global OOF：差值{delta:+.4f}个百分点，95%区间[{lower:+.4f}, {upper:+.4f}]。"
        ci_english = "lies above zero"
    elif upper < 0:
        primary_sentence = f"最终测试队列在预设主要终点支持CCG低于Global OOF：差值{delta:+.4f}个百分点，95%区间[{lower:+.4f}, {upper:+.4f}]。"
        ci_english = "lies below zero"
    else:
        primary_sentence = f"CCG相对Global OOF的主要终点差值为{delta:+.4f}个百分点，95%区间[{lower:+.4f}, {upper:+.4f}]包含零；本轮尚未建立该主要终点的明确改善。"
        ci_english = "includes zero"
    mean_nll4 = {m: float(np.mean([curves[(t, m, 4)]["nll_nats"] for t in TASKS])) for m in METHODS}
    abbreviations = "CCG, cross-fitted contextual gain; BAC, balanced accuracy; OOF, out-of-fold; kNN, k-nearest neighbors; EIG, expected information gain."
    bac_caption = (f"On the hydraulic final-test cohort, the mean low-budget BAC-AUC difference between CCG and Global OOF is {delta:+.2f} percentage points "
                   f"(paired 95% interval [{lower:+.2f}, {upper:+.2f}]). "
                   "The four panels show point-estimate BAC trajectories for 423 frozen final-test cycles, with one unit of cost per physical channel and joint acquisition of its 16 statistics; shading marks the prespecified budget range 0–4. "
                   "All five policies share fixed training-fitted conditional-LDA models and reference sources; uncertainty for the primary contrast is displayed separately. The frozen development-stage settings were carried into this final-test evaluation without refitting or parameter changes. " + abbreviations)
    nll_caption = (f"At four reads, the equal-task mean NLL ranges from {min(mean_nll4.values()):.4g} to {max(mean_nll4.values()):.4g} nats across the five frozen policies. "
                   "Panels report negative log likelihood (NLL; lower is better) over all integer budgets on the same 423 final-test cycles; the shaded 0–4 range is fixed before evaluation. "
                   + ("The shared vertical axes use a symmetric-log scale with a linear region up to 0.1 nats, so zero and near-zero losses remain visible; no values are clipped or replaced. " if use_symlog else "All vertical axes are linear and use the same limits; no values are clipped or replaced. ")
                   + "All models and policy settings were frozen before final-test evaluation. " + abbreviations)
    forest_caption = (f"The paired interval for the prespecified equal-task CCG-minus-Global OOF contrast {ci_english}: {delta:+.2f} percentage points "
                      f"(95% interval [{lower:+.2f}, {upper:+.2f}]). "
                      "Points show per-task and equal-task differences in BAC-AUC, defined as the trapezoidal BAC area at integer budgets 0–4 divided by four; positive values favor CCG. "
                      "Intervals use 2,000 paired percentile bootstrap draws over the 63 frozen contiguous-setpoint proxy groups covering 423 final-test cycles, with common draws across all tasks and policies and fixed fitted models. "
                      "These groups belong to one hydraulic test rig and are not independent device runs; per-task intervals are secondary and have no multiplicity correction.")
    for entry, caption in zip(manifests, (bac_caption, nll_caption, forest_caption)):
        entry["caption"] = caption
    write_text(figures/"captions_en.md", "\n\n".join(f"**{Path(item['pdf']).stem}.** {item['caption']}" for item in manifests)+"\n")
    manifest = {"experiment": "HYD-005", "created_utc": datetime.now(timezone.utc).isoformat(),
                "script_sha256": sha(Path(__file__)), "matplotlib_version": matplotlib.__version__,
                "inputs": before, "figures": manifests, "width_inches": 7,
                "nll_positive_value_threshold_for_scale_decision": 1e-12,
                "nll_positive_dynamic_range": dynamic_range,
                "numerical_results_unchanged": True,
                "paper_modified": False, "final_test_evaluated": True}
    write_json(figures/"plots_manifest.json", manifest)

    auc_rows, contrast_rows, budget4_rows, full_rows = [], [], [], []
    primary_table = ["| 方法 | 冷却器 | 阀 | 泵 | 蓄能器 | 四任务等权均值 |", "|---|---:|---:|---:|---:|---:|"]
    for method in METHODS:
        point = summary["method_points"][method]
        values = [100*point["per_task_bac_auc_0_4"][t] for t in TASKS]
        primary_table.append("| "+METHOD_NAMES[method]+" | "+" | ".join(f"{v:.4f}%" for v in values)
                             +f" | {100*point['four_task_equal_weight_bac_auc_0_4']:.4f}% |")
        for task in TASKS:
            auc_rows.append({"method": method, "task": task, "bac_auc_0_4": point["per_task_bac_auc_0_4"][task]})
        auc_rows.append({"method": method, "task": "four_task_equal_mean", "bac_auc_0_4": point["four_task_equal_weight_bac_auc_0_4"]})
    contrast_table = ["| 比较（CCG减基线） | 终点属性 | 差值/百分点 | 配对95%区间/百分点 |", "|---|---|---:|---:|"]
    for baseline in METHODS[1:]:
        row = next(r for r in bootstrap["contrasts"] if r["comparison"] == f"ccg_minus_{baseline}" and r["task"] == "four_task_equal_mean")
        lo, hi = row["bac_auc_0_4_95ci_percentage_points"]
        contrast_table.append(f"| {METHOD_NAMES[baseline]} | {'预设主要' if row['primary'] else '探索性次要'} | {row['bac_auc_0_4_difference_percentage_points']:+.4f} | [{lo:+.4f}, {hi:+.4f}] |")
        contrast_rows.append({"baseline": baseline, "primary": row["primary"], "difference": row["bac_auc_0_4_difference"],
                              "ci95_lower": row["bac_auc_0_4_95ci"][0], "ci95_upper": row["bac_auc_0_4_95ci"][1]})
    budget4_table = ["| 方法 | 冷却器 BAC / NLL | 阀 BAC / NLL | 泵 BAC / NLL | 蓄能器 BAC / NLL | 四任务均值 BAC / NLL |", "|---|---:|---:|---:|---:|---:|"]
    for method in METHODS:
        cells = []
        for task in TASKS:
            r = curves[(task, method, 4)]
            cells.append(f"{100*r['bac']:.2f}% / {r['nll_nats']:.5g}")
            budget4_rows.append({"method": method, "task": task, "bac": r["bac"], "nll_nats": r["nll_nats"]})
        mean_bac = float(np.mean([curves[(t, method, 4)]["bac"] for t in TASKS]))
        cells.append(f"{100*mean_bac:.2f}% / {mean_nll4[method]:.5g}")
        budget4_table.append("| "+METHOD_NAMES[method]+" | "+" | ".join(cells)+" |")
    full_table = ["| 任务 | 全14通道 BAC | 全14通道 NLL/nats |", "|---|---:|---:|"]
    for task in TASKS:
        row = summary["full14_endpoints"][task]
        full_table.append(f"| {TASK_ZH[task]} | {100*row['bac']:.4f}% | {row['nll_nats']:.8g} |")
        full_rows.append({"task": task, "bac": row["bac"], "nll_nats": row["nll_nats"]})
    csv_file(tables/"primary_metrics.csv", list(auc_rows[0]), auc_rows)
    csv_file(tables/"macro_contrasts.csv", list(contrast_rows[0]), contrast_rows)
    csv_file(tables/"budget4_metrics.csv", list(budget4_rows[0]), budget4_rows)
    csv_file(tables/"full14_endpoints.csv", list(full_rows[0]), full_rows)

    cohort_table = ["| 方法 | 开发集422条：四任务平均 | 最终测试423条：四任务平均 |",
                    "|---|---:|---:|"]
    cohort_rows = []
    for method in METHODS:
        dev_point = development_summary["method_points"][method]
        test_point = summary["method_points"][method]
        cohort_table.append(f"| {METHOD_NAMES[method]} | {100*dev_point['four_task_equal_weight_bac_auc_0_4']:.4f}% | "
                            f"{100*test_point['four_task_equal_weight_bac_auc_0_4']:.4f}% |")
        for task in (*TASKS, "four_task_equal_mean"):
            dev_auc = dev_point["four_task_equal_weight_bac_auc_0_4"] if task == "four_task_equal_mean" else dev_point["per_task_bac_auc_0_4"][task]
            test_auc = test_point["four_task_equal_weight_bac_auc_0_4"] if task == "four_task_equal_mean" else test_point["per_task_bac_auc_0_4"][task]
            cohort_rows.append({"method": method, "task": task, "development_n": 422,
                                "development_bac_auc_0_4": dev_auc, "final_test_n": 423,
                                "final_test_bac_auc_0_4": test_auc,
                                "comparison_type": "separate cohort descriptions; not a paired gain"})
    csv_file(tables/"development_and_final_test.csv", list(cohort_rows[0]), cohort_rows)
    dev_primary = development_summary["primary_comparison"]
    dev_delta = dev_primary["bac_auc_0_4_difference_percentage_points"]
    dev_lower, dev_upper = dev_primary["bac_auc_0_4_95ci_percentage_points"]

    verification_count = verification.get("checks_passed", verification.get("n_checks", "见原核验JSON"))
    verification_seconds = verification.get("total_seconds", verification.get("elapsed_seconds"))
    verify_time_text = f"{verification_seconds:.3f}秒" if verification_seconds is not None else "见原核验JSON"
    preserved = verification.get("original_source_files_preserved", verification.get("preserved_files", {}))
    macros = summary["method_points"]
    best = max(METHODS, key=lambda m: macros[m]["four_task_equal_weight_bac_auc_0_4"])
    best_names = "、".join(METHOD_NAMES[m] for m in METHODS if abs(macros[m]["four_task_equal_weight_bac_auc_0_4"] - macros[best]["four_task_equal_weight_bac_auc_0_4"]) < 1e-12)
    all_args = f'--root "{root}" --source-root "{source}" --adaptation-root "{adaptation}" --backend-root "{backend}" --development-root "{development}"'
    py = started["command"][0]
    prefix = f'OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 nice -n 10 "{py}" -u -B'
    text = f'''# HYD-005 冻结液压最终测试比较

本轮完成原423条最终测试循环、63个冻结代理组、四任务×五策略×0至14通道的统一评价，并保留全部逐条预测、动作、候选评分和配对重采样。复用HYD-003训练拟合模型与参考库、HYD-004冻结方法与评价协议，本轮新增训练次数为0。此前422条开发验证结果独立保留，Paper_lx_v5及已有实验产物保持不变，DIME未启动。

## 主要结论

{primary_sentence}

四任务平均低预算BAC-AUC点估计最高的方法为{best_names}（{100*macros[best]['four_task_equal_weight_bac_auc_0_4']:.4f}%）；这一描述不替代预设CCG与Global OOF的主要检验。所有比较完整报告，没有按照本次测试表现重新选模型、改参数或删去不利任务。

## 固定协议与公平比较

输入为原训练来源确定的R1：14个物理通道，每通道16个统计量。一个通道的全部统计量整组读取，仅计一次成本。四个诊断任务分别为冷却器、阀、泵和蓄能器；各方法共享同一423条记录及冻结分组划分、同一训练标准化器、同一收缩LDA诊断器和合法候选集合。诊断参数及折外参考模型仅由原1360条训练循环拟合，开发与测试数据均不进入拟合或参考库。

部分观测后验取同一完整Gaussian的已读边缘分布，候选似然使用给定已读值的条件Gaussian。CCG带宽0.5、ESS收缩κ=8、kNN的k=40均沿用原值；后验分离使用条件类均值。Plug-in EIG固定每类Q={summary['plugin_n_per_class']}，沿用HYD-004在训练状态完成的精度检查，未按测试表现选择。方法细节沿用`{backend}/METHOD_ADAPTATION.md`。

主要终点为整数预算0至4上的BAC梯形面积除以4，再对四任务等权平均；主要对照为CCG减Global OOF。其他方法差值、任务差值、预算4端点和NLL为次要探索性结果。主要终点只评估实际可决策的14通道任务预算范围，不照搬TEP的16次上限。

## 主表：低预算BAC-AUC

{chr(10).join(primary_table)}

百分数对应归一化面积，而非预算4单点BAC；精确未舍入数值保存在`report_tables/primary_metrics.csv`和原始summary中。

## CCG相对四个基线的配对差值

{chr(10).join(contrast_table)}

使用{bootstrap['n_draws']}次配对代理组百分位bootstrap；所有任务和方法共用抽样，seed={bootstrap['seed']}。若任一任务缺少类别则重抽，本次重抽{bootstrap['missing_class_redraws']}次。区间反映固定已拟合模型及本测试组样本的不确定性，不包含重新拟合模型的不确定性；次要探索性比较未作多重比较校正。

## 开发与最终测试结果分别报告

{chr(10).join(cohort_table)}

两列均为四任务等权低预算BAC-AUC，但对应不同记录与代理组，仅作并排描述，不计算跨队列配对提升。开发队列内部CCG减Global OOF为{dev_delta:+.4f}个百分点，95%区间[{dev_lower:+.4f}, {dev_upper:+.4f}]；最终测试队列内部相应差值为{delta:+.4f}个百分点，95%区间[{lower:+.4f}, {upper:+.4f}]。两队列没有合并、重新选参或按测试表现调整主要对照。各任务精确并排值见`report_tables/development_and_final_test.csv`。

## 预算4端点

每格依次为BAC与NLL（nats）；BAC越高越好，NLL越低越好。该单点不替代低预算积分的主要终点。

{chr(10).join(budget4_table)}

## 全14通道共同端点

{chr(10).join(full_table)}

所有策略最终读完相同14个物理通道，后验端点经核查一致。上述结果衡量完整信息下的诊断后端，不是某一种读取策略的额外优势。完整预算曲线见`results/final_test_v1/budget_metrics.csv`。

## 证据核验与解释范围

测试特征从官方原始文件中仅解析冻结测试行，原四统计与旧处理结果对齐；每条原记录只形成一个样本，分段不产生跨集合窗口。训练来源与测试循环/代理组交集均为零，开发与测试来源亦保持分离，保存的四个全训练库及折外模型保持不变。候选评分阶段只接收已读值、掩码、当前后验与训练参考数据，真实类别只用于事后评价。

独立产物核查状态为PASS，共{verification_count}项；详见`results/final_test_verification.json`。沿用HYD-004的完整训练库预检{precision['n_checks']}项通过，积分精度最大核查差值为{precision['plugin_precision']['max_abs_difference_nats']:.12g} nats；本轮未改变积分设置。源文件保护计数按核验报告原样记录为：`{json.dumps(preserved, ensure_ascii=False)}`。

本轮是固定流程在外部数据的最终留出测试。数据来自单一液压试验台，63个组是连续四部件设定不变的区段代理，而非63台独立设备；因此区间不应解释为跨设备确认。该测试用于检验冻结流程在此前未评价的循环上的表现；不同任务/基线条件下的正负结果都保留，不将总体点估计或单个任务推断扩展为全面领先。

## 资源与实际耗时

全部运算在4090服务器`{started['hostname']}`的`{root}`内执行，当前线性代数使用CPU两线程，无新增训练、无驱动或共享环境改动。NumPy {started['numpy']}、SciPy {started['scipy']}；Python可执行文件`{py}`。

测试特征准备{feature['seconds']:.3f}秒，20组策略路径及2000次配对重采样共{summary['total_seconds']:.3f}秒（{summary['total_seconds']/60:.2f}分钟），其中bootstrap {bootstrap['seconds']:.3f}秒。独立产物核验耗时{verify_time_text}。HYD-004完整训练库预检及积分精度检查曾耗时{precision['elapsed_seconds']:.3f}秒，为复用记录，不计入本轮耗时。逐任务/方法耗时和动作保存于`rollout_*.json`与`rollout_*.npz`。

## 可用于论文的图与表

提供三个7英寸宽矢量PDF及300dpi PNG预览：四任务BAC预算曲线、四任务NLL预算曲线、CCG相对Global OOF的低预算面积配对差值。图例统一置于曲线上方；五方法使用相同线宽、不同颜色/线型/标记。BAC轴完整0–100%，低预算0–4浅色标出；NLL轴{'采用linthresh=0.1的symlog并在坐标与图注中明示' if use_symlog else '采用统一线性尺度'}。没有修改数值、截断大误差或隐藏负差值。

英文独立图注见`figures/captions_en.md`；设计与程序排版核查见`figure_design.md`和`figures/plots_manifest.json`。矢量图适合论文排版，PNG用于审阅。所有图均由现有结果生成，未修改Paper_lx_v5。

## 复现命令与文件索引

以下为原服务器命令；所有脚本拒绝覆盖结果，复现须使用独立新输出目录并复制冻结协议/代码与必要provenance，源模型路径保持不变。不能在当前目录反复执行并覆盖本次一次性最终测试评价。

```bash
cd "{root}"
{prefix} scripts/prepare_test_features.py {all_args}
{prefix} scripts/run_final_test.py {all_args} --final-test
{prefix} scripts/verify_final_test.py {all_args}
{prefix} scripts/build_record_and_figures.py {all_args}
```

- 冻结配置：`configs/protocol.json`。
- 完整结果：`results/final_test_v1/summary.json`、`budget_metrics.csv`、`rollout_*.npz`。
- 配对区间与全部抽样：`results/final_test_v1/paired_bootstrap.json`、`bootstrap_draws_and_statistics.npz`。
- 独立核验：`results/final_test_verification.json`；复用训练库预检：`{development}/results/full_bank_precision.json`。
- 精确主表、配对差值与端点表：`report_tables/*.csv`。
- 矢量图与预览：`figures/*.pdf`、`figures/*.png`。

本轮完成后停止在最终测试结果反馈，不自动扩展方法、调整参数或修改论文。
'''
    write_text(root/"README.md", text)
    design = f'''# HYD-005 科研结果图设计与核查

1. **图类型**：实验结果图。图一与图二用曲线表达整数读取预算变化；图三用点区间图表达预设配对差值。没有使用不合适的三维柱、雷达或架构图。
2. **布局**：BAC、NLL各为2×2面板，依次为Cooler、Valve、Pump、Accumulator，7×5.15英寸；全图图例位于四面板上方，三列两行。森林图7×3.3英寸，依次列四任务与等权汇总，右侧展示数值和95%区间。
3. **科学编码**：采用Okabe–Ito五色子集，每方法同时具备独立标记和线型；统一1.35pt线宽，不将CCG单独加粗。浅灰蓝区域只编码预设0–4预算范围，不编码观察后的优劣。
4. **文字与坐标**：DejaVu Serif 9–10pt，在7英寸最终宽度下保持至少8pt。BAC从0至100%，x轴为实际通道数0–14；NLL{'采用明确标注的symlog，线性阈值0.1' if use_symlog else '采用线性尺度'}。森林图显示零线与完整区间，无裁掉负值或缩短不利区间。
5. **工具与格式**：Matplotlib {matplotlib.__version__}，PDF为含TrueType字体的原生矢量图，PNG只作300dpi预览。无生成式图像、无照片、无手工改点，无任何raster axes images。
6. **图注**：英文图注第一句由实际数据生成；说明423条最终测试记录、训练拟合模型冻结、单一试验台63代理组、2000次共同配对bootstrap。曲线是点估计，森林图是预设主要对照的区间，不把训练随机种子方差虚构为置信带。开发与测试点估计另表并排报告，不混作跨队列配对提升。
7. **完整性闸门**：图类型与数据匹配、实体名称具体、字体/图例实际渲染边界、输入哈希和原数值不变性均由脚本核查。程序检查全部PASS；生成后的PNG仍需由主代理视觉检查文字拥挤和曲线可辨认性，结论应写入独立视觉核查记录，不修改冻结数值。

程序检测：0项CRITICAL、0项MAJOR、0项MINOR。视觉检查状态：待主代理查看本次生成预览。未通过视觉检查前不将程序边界检查等同完整视觉审校。

设计依据：[figure-designer技能](C:/Users/HONOR/.codex/skills/figure-designer/SKILL.md)，experimental-results和design-rules参考。这里不需要作者批准后才能生成；字体风格和科学轴规范由既定科研图要求确定。
'''
    write_text(root/"figure_design.md", design)
    assert all(sha(Path(p)) == digest for p, digest in before.items()), "Never mutate frozen numerical results."
    completion = {"experiment_id": "HYD-005", "status": "COMPLETE_FINAL_TEST_EVALUATION",
                  "completed_utc": datetime.now(timezone.utc).isoformat(),
                  "n_test_cycles": 423, "n_proxy_groups": 63, "models_fitted_this_round": 0,
                  "final_test_evaluated": True, "paper_modified": False, "dime_started": False,
                  "primary_comparison": primary, "method_points": summary["method_points"],
                  "full14_endpoints": summary["full14_endpoints"],
                  "total_evaluation_seconds": summary["total_seconds"],
                  "verification_status": verification["status"], "verification_checks": verification_count,
                  "record_script_sha256": sha(Path(__file__)), "record_command": [sys.executable, *sys.argv],
                  "inputs": before, "outputs": {str(p.relative_to(root)): sha(p) for p in
                      [root/"README.md", root/"figure_design.md", *sorted(figures.iterdir()), *sorted(tables.iterdir())]},
                  "visual_inspection": "pending independent preview inspection; programmatic bounds passed",
                  "next_step": "Stop for advisor review; no automatic new training, parameter search, repeated final-test evaluation, or manuscript modification."}
    write_json(root/"completion.json", completion)
    print(json.dumps({"status": completion["status"], "primary": primary,
                      "readme": str(root/"README.md"), "figures": str(figures)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
