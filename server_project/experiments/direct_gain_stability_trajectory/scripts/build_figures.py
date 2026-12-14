#!/usr/bin/env python3
"""DGR-004 figures from saved analysis products, without fitting or inference."""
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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

METHODS = ["CCG", "Global_OOF", "DGR_original", "DGR_seed_mean"]
LABELS = {"CCG": "CCG", "Global_OOF": "Global OOF", "DGR_original": "Original regression",
          "DGR_seed_mean": "Stable regression (5-seed mean)"}
STYLES = {"CCG": ("#D55E00", "s", "-"), "Global_OOF": ("#009E73", "^", "-."),
          "DGR_original": ("#777777", "D", ":"), "DGR_seed_mean": ("#0072B2", "o", "--")}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def one(rows, **match):
    take = [row for row in rows if all(row.get(key) == value for key, value in match.items())]
    if len(take) != 1:
        raise ValueError(f"Expected one figure row for {match}, found {len(take)}")
    return take[0]


def axes_style(ax, budget=True):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#555555")
    ax.tick_params(direction="out", length=3, width=.65, colors="#333333")
    ax.grid(axis="y", color="#E7E7E7", linewidth=.6, zorder=0)
    ax.set_axisbelow(True)
    if budget:
        ax.set_xticks([0, 1, 2, 4, 8, 12, 16])
        ax.set_xlim(-.35, 16.35)
        ax.set_xlabel("Read channels, $t$")


def export(fig, folder, stem):
    for extension in ("pdf", "svg", "png"):
        fig.savefig(folder / f"{stem}.{extension}", dpi=300, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--cohort", choices=("development", "evaluation", "fresh"), required=True)
    parser.add_argument("--selected-config", help="Optional frozen selected configuration ID, used only to filter training curves")
    args = parser.parse_args()
    root = args.root.resolve()
    if platform.system() != "Linux" or not root.resolve().is_relative_to(Path(__file__).resolve().parents[3]):
        raise RuntimeError("Figures must be prepared on the authorized Linux environment")
    analysis = root / "analysis" / args.cohort
    folder = analysis / "figures"
    if folder.exists():
        raise FileExistsError(f"Preserve existing figures: {folder}")
    paths = [analysis / name for name in ("metrics.csv", "paired_comparisons.csv", "summary.json", "completion.json")]
    before = {str(path): sha(path) for path in paths}
    before[str(Path(__file__).resolve())] = sha(__file__)
    metrics = read_csv(paths[0])
    paired = read_csv(paths[1])
    summary = json.loads(paths[2].read_text(encoding="utf-8"))
    if summary["status"] != "PASS":
        raise ValueError("Analysis is not complete")
    folder.mkdir(parents=True, exist_ok=False)
    plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"],
                         "font.size": 9, "axes.labelsize": 10, "axes.titlesize": 10.2,
                         "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
                         "legend.fontsize": 8.7, "lines.linewidth": 1.65,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"})
    values = {"cohort": args.cohort, "role": summary["role"], "source_count": summary["n_sources"], "figures": {}}
    captions = {}

    fig, axes = plt.subplots(1, 2, figsize=(7.3, 3.45))
    trajectory_values = []
    for ax, metric, title, ylabel in zip(axes, ["BAC", "NLL"],
            ["(a) Adaptive diagnosis", "(b) Diagnostic log loss"], ["BAC (%)", "NLL (nats)"]):
        for method in summary["individual_seed_methods"]:
            rows = [one(metrics, method=method, metric=metric, scope=f"budget_{b}") for b in range(17)]
            ax.plot(range(17), [float(row["value"]) for row in rows], color="#0072B2", alpha=.2, lw=.65, zorder=1)
        for method in METHODS:
            color, marker, linestyle = STYLES[method]
            rows = [one(metrics, method=method, metric=metric, scope=f"budget_{b}") for b in range(17)]
            val = np.asarray([float(row["value"]) for row in rows])
            prefix = "seed_source" if method == "DGR_seed_mean" else "source"
            low = np.asarray([float(row[f"{prefix}_ci_low"]) for row in rows])
            high = np.asarray([float(row[f"{prefix}_ci_high"]) for row in rows])
            ax.fill_between(range(17), low, high, color=color, alpha=.09, linewidth=0)
            ax.plot(range(17), val, color=color, marker=marker, linestyle=linestyle,
                    markersize=3.4, markevery=[0, 1, 2, 4, 8, 12, 16], label=LABELS[method], zorder=3)
            trajectory_values.extend(rows)
        axes_style(ax)
        ax.set_title(title, pad=9)
        ax.set_ylabel(ylabel)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, 1.01), ncol=2, frameon=False,
               columnspacing=1.7, handlelength=2.4)
    fig.subplots_adjust(left=.09, right=.985, bottom=.16, top=.77, wspace=.29)
    export(fig, folder, "adaptive_bac_nll")
    values["figures"]["adaptive_bac_nll"] = trajectory_values
    captions["adaptive_bac_nll"] = (
        f"Complete adaptive acquisition trajectories on {summary['n_sources']} source runs. "
        "Every policy starts from the same frozen diagnostic prior but subsequently visits its own observed states. "
        "The blue dashed line averages separately evaluated regressor metrics; thin blue lines are the five individual seeds. "
        "Shading shows pointwise 95% percentile intervals: class-stratified paired source-run resampling for fixed policies, "
        "and additional model-seed resampling for the stable-regression mean. BAC is class-balanced; NLL averages source runs. "
        + summary["role"])

    fig, ax = plt.subplots(figsize=(7.3, 3.0))
    comparisons = [("CCG", "DGR_seed_mean"), ("CCG", "Global_OOF"), ("CCG", "DGR_original")]
    pair_labels = ["CCG − stable regression", "CCG − Global OOF", "CCG − original regression"]
    paired_values = []
    for index, (left, right) in enumerate(comparisons):
        row = one(paired, left=left, right=right, metric="BAC_AUC", scope="budgets_0_1_2_4_8")
        value = float(row["difference"])
        color = ["#0072B2", "#009E73", "#777777"][index]
        if right == "DGR_seed_mean":
            lo, hi = float(row["seed_source_ci_low"]), float(row["seed_source_ci_high"])
            ax.hlines(index, lo, hi, color=color, lw=2.4, label="Source + model-seed 95% interval")
            ax.plot([lo, hi], [index, index], "|", color=color, markersize=8)
        lo, hi = float(row["source_ci_low"]), float(row["source_ci_high"])
        ax.hlines(index, lo, hi, color=color, lw=.9,
                  label="Fixed-model source 95% interval" if index == 0 else None)
        ax.plot([lo, hi], [index, index], "|", color=color, markersize=5)
        ax.scatter(value, index, s=26, marker="o", color=color, zorder=4)
        paired_values.append(row)
    axes_style(ax, budget=False)
    ax.axvline(0, color="#444444", lw=.8, ls="--")
    ax.set_yticks(range(3), pair_labels)
    ax.set_ylim(2.5, -.5)
    ax.set_xlabel("Low-budget BAC-AUC difference (percentage points)\nPositive favors CCG")
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.61, 1.01),
               frameon=False, ncol=1, handlelength=2.5)
    fig.subplots_adjust(left=.29, right=.97, bottom=.25, top=.76)
    export(fig, folder, "paired_low_budget_endpoint")
    values["figures"]["paired_low_budget_endpoint"] = paired_values
    captions["paired_low_budget_endpoint"] = (
        "CCG minus each comparator for BAC-AUC over read budgets [0,1,2,4,8], normalized by 8. "
        "Dots denote paired differences and horizontal intervals use the same 2000 class-stratified source-run draws. "
        "The stable-regression comparison additionally displays the interval obtained by resampling its five model seeds. "
        "Only CCG versus the stable-regression mean is the prespecified primary contrast. " + summary["role"])

    shared_budgets = sorted({int(row["scope"].split("_")[-1]) for row in metrics
                             if row["metric"] == "candidate_MSE" and row["scope"].startswith("budget_")
                             and int(row["scope"].split("_")[-1]) < 16})
    fig, axes = plt.subplots(1, 2, figsize=(7.3, 3.45))
    shared_values = []
    for ax, metric, title, ylabel in zip(axes, ["candidate_MSE", "selected_realized_gain"],
            ["(a) Candidate estimation", "(b) Candidate selection"],
            ["Candidate MSE (nats$^2$)", "Selected actual gain (nats)"]):
        for method in METHODS:
            color, marker, linestyle = STYLES[method]
            rows = [one(metrics, method=method, metric=metric, scope=f"budget_{b}") for b in shared_budgets]
            prefix = "seed_source" if method == "DGR_seed_mean" else "source"
            ax.fill_between(shared_budgets, [float(r[f"{prefix}_ci_low"]) for r in rows],
                            [float(r[f"{prefix}_ci_high"]) for r in rows], color=color, alpha=.09, linewidth=0)
            ax.plot(shared_budgets, [float(r["value"]) for r in rows], color=color, marker=marker,
                    linestyle=linestyle, markersize=3.6, label=LABELS[method])
            shared_values.extend(rows)
        axes_style(ax)
        ax.set_xticks(shared_budgets)
        ax.set_xlim(min(shared_budgets)-.3, max(shared_budgets)+.3)
        ax.set_title(title, pad=9)
        ax.set_ylabel(ylabel)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.5, 1.01),
               ncol=2, frameon=False, columnspacing=1.7, handlelength=2.4)
    fig.subplots_adjust(left=.09, right=.985, bottom=.16, top=.77, wspace=.31)
    export(fig, folder, "shared_state_gain")
    values["figures"]["shared_state_gain"] = shared_values
    captions["shared_state_gain"] = (
        "Gain estimation and selected actual gain on label-independent shared masks within the actual decision range t<16. "
        "All methods share diagnostic posteriors, candidate sets, and realized candidate outcomes. "
        "The value of an individual state averages its legal candidates for MSE; aggregated statistics balance fault classes and source runs. "
        "Lower MSE and higher selected actual gain are preferable. Shading uses the same interval convention as the trajectory figure. "
        "Selected actual gain is not oracle regret. Terminal t=16 estimation is retained separately in the full analysis tables. "
        + summary["role"])

    # Training curves are an optional rendering of already saved records. No fit,
    # checkpoint selection, loss normalization, or smoothing occurs here.
    curves = []
    for curve_path in sorted((root / "training" / "runs").glob("*/training_curve.json")):
        if args.selected_config and not curve_path.parent.name.startswith(args.selected_config + "_seed_"):
            continue
        record = json.loads(curve_path.read_text(encoding="utf-8-sig"))
        rows = record if isinstance(record, list) else record.get("history", record.get("curve", []))
        if not rows or not all(all(key in row for key in ("epoch", "train_mse", "dev_mse")) for row in rows):
            raise ValueError(f"Unsupported training-curve schema: {curve_path}")
        before[str(curve_path)] = sha(curve_path)
        curves.append((curve_path.parent.name, rows))
    if curves:
        fig, axes = plt.subplots(1, 2, figsize=(7.3, 3.5))
        cmap = plt.get_cmap("tab10")
        configs = sorted({name.rsplit("_seed_", 1)[0] for name, _ in curves})
        seen = set()
        for name, rows in curves:
            config = name.rsplit("_seed_", 1)[0]
            seed = name.rsplit("_seed_", 1)[-1]
            color = cmap((int(seed) - 2026112311) % 10) if len(configs) == 1 else cmap(configs.index(config))
            label = f"Seed {seed}" if len(configs) == 1 else config
            legend_label = label if label not in seen else None
            for ax, key in zip(axes, ["train_mse", "dev_mse"]):
                ax.plot([r["epoch"] for r in rows], [r[key] for r in rows], lw=1.1,
                        color=color, alpha=.8 if len(configs) == 1 else .45, label=legend_label)
            seen.add(label)
        for ax, title in zip(axes, ["(a) Training candidate MSE", "(b) Development candidate MSE"]):
            axes_style(ax, budget=False)
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Candidate MSE (nats$^2$)")
            ax.set_title(title, pad=9)
        fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.5, 1.01),
                   ncol=min(3, len(seen)), frameon=False, handlelength=2.1)
        fig.subplots_adjust(left=.10, right=.98, bottom=.16, top=.77, wspace=.31)
        export(fig, folder, "training_stability")
        values["figures"]["training_stability"] = [{"run": name, "records": rows} for name, rows in curves]
        captions["training_stability"] = (
            "Saved unsmoothed training and development candidate-MSE histories in original nats-squared units. "
            "Development outcomes inform early stopping and configuration selection; they are not independent confirmation. "
            + (f"Shown configuration: {args.selected_config}." if args.selected_config else "All available frozen-grid configurations are shown."))

    after = {path: sha(path) for path in before}
    if before != after:
        raise RuntimeError("Figure inputs changed while rendering")
    dump(folder / "figure_values.json", values)
    dump(folder / "captions.json", captions)
    dump(folder / "manifest.json", {"status": "PASS", "experiment": "DGR-004", "cohort": args.cohort,
                                     "created_utc": datetime.now(timezone.utc).isoformat(),
                                     "input_sha256": before, "inputs_unchanged": True,
                                     "figures": list(captions), "formats": ["pdf", "svg", "png"],
                                     "intervals": "pointwise percentile, no simultaneous adjustment",
                                     "selected_configuration": args.selected_config})
    print(json.dumps({"status": "PASS", "figures": str(folder), "figure_count": len(captions)}), flush=True)


if __name__ == "__main__":
    main()
