#!/usr/bin/env python3
"""COND-001 vector figures from frozen analysis; adapted from DGR-004 plotting.

This script performs no fitting, scoring, cohort selection, or parameter search.
Execute only on the project directory on Linux server.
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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COHORTS = ("mode1_mag50", "mode2_mag100")
TITLES = {"mode1_mag50": "Mode 1, 50% magnitude", "mode2_mag100": "Mode 2, 100% magnitude"}
METHODS = ["CCG", "Global_OOF", "kNN", "Plug_in_EIG", "Posterior_separation", "CCG_deploy", "DGR_seed_mean"]
LABELS = {"CCG": "CCG", "Global_OOF": "Global OOF", "kNN": "kNN empirical gain",
          "Plug_in_EIG": "Plug-in EIG", "Posterior_separation": "Posterior separation",
          "CCG_deploy": "CCG, deployment likelihood", "DGR_seed_mean": "Stable regression (5-seed mean)"}
STYLES = {"CCG": ("#0072B2", "o", "-"), "Global_OOF": ("#009E73", "^", "-."),
          "kNN": ("#D55E00", "s", "--"), "Plug_in_EIG": ("#CC79A7", "D", ":"),
          "Posterior_separation": ("#888888", "v", (0, (3, 1, 1, 1))),
          "CCG_deploy": ("#56B4E9", "P", (0, (5, 1))),
          "DGR_seed_mean": ("#222222", "X", (0, (2, 1)))}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def one(rows, **match):
    selected = [row for row in rows if all(row.get(key) == value for key, value in match.items())]
    if len(selected) != 1:
        raise ValueError(f"Expected one row for {match}, found {len(selected)}")
    return selected[0]


def style(ax, budgets=None):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#555555")
    ax.grid(axis="y", color="#E5E5E5", linewidth=.5)
    ax.set_axisbelow(True)
    ax.tick_params(direction="out", length=3, width=.6)
    if budgets is not None:
        ax.set_xticks([0, 2, 4, 8, 12, 16] if max(budgets) == 16 else budgets)
        ax.set_xlim(-.3, max(budgets)+.3)
        ax.set_xlabel("Read channels, $t$")


def export(fig, out, name):
    for extension in ("pdf", "svg", "png"):
        fig.savefig(out / f"{name}.{extension}", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=.12)
    plt.close(fig)


def interval(row, aggregate=False):
    prefix = "seed_source" if aggregate else "source"
    return float(row[f"{prefix}_ci_low"]), float(row[f"{prefix}_ci_high"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output-name", default="figures")
    args = parser.parse_args()
    root = args.root.resolve()
    if platform.system() != "Linux" or not root.resolve().is_relative_to(Path(__file__).resolve().parents[3]):
        raise RuntimeError("Numerical rendering must run on the authorized Linux environment")
    out = root / args.output_name
    if out.parent != root or out.exists():
        raise FileExistsError("Use a new, direct child figure directory; preserve existing products")
    inputs, tables, summaries = {}, {}, {}
    for cohort in COHORTS:
        folder = root / "analysis" / cohort
        for name in ("metrics.csv", "paired_comparisons.csv", "summary.json", "completion.json"):
            path = folder / name
            inputs[str(path)] = sha(path)
        summaries[cohort] = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        complete = json.loads((folder / "completion.json").read_text(encoding="utf-8"))
        if summaries[cohort]["status"] != "PASS" or complete["status"] != "PASS":
            raise ValueError(f"Incomplete analysis: {cohort}")
        tables[cohort] = (read_csv(folder / "metrics.csv"), read_csv(folder / "paired_comparisons.csv"))
    inputs[str(Path(__file__).resolve())] = sha(__file__)
    out.mkdir(parents=False, exist_ok=False)
    plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"],
                         "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9.5,
                         "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
                         "lines.linewidth": 1.4, "pdf.fonttype": 42, "ps.fonttype": 42,
                         "svg.fonttype": "none"})
    figure_values, captions = {}, {}
    common = ("Frozen Mode 1/100% models and reference libraries are applied without target adaptation. "
              "The two prespecified conditions are analyzed separately and are new conditions of the same official TEP simulator, "
              "not new real-world data sources. All intervals are pointwise percentile 95% intervals from 2,000 class-stratified "
              "paired source-run draws; regression-mean intervals additionally resample its five trained model seeds. ")

    for shared in (False, True):
        name = "shared_candidate_estimation_and_selection" if shared else "adaptive_diagnosis_curves"
        fig, axes = plt.subplots(2, 2, figsize=(7.5, 6.1))
        extracted = []
        budget_values = [0, 1, 2, 4, 8, 12] if shared else list(range(17))
        metric_names = ["candidate_MSE", "selected_realized_gain"] if shared else ["BAC", "NLL"]
        for r, cohort in enumerate(COHORTS):
            metrics, _ = tables[cohort]
            for c, metric in enumerate(metric_names):
                ax = axes[r, c]
                for method in METHODS:
                    if metric == "candidate_MSE" and method == "Posterior_separation":
                        continue
                    rows = [one(metrics, method=method, metric=metric, scope=f"budget_{b}") for b in budget_values]
                    color, marker, line = STYLES[method]
                    vals = [float(row["value"]) for row in rows]
                    limits = [interval(row, method == "DGR_seed_mean") for row in rows]
                    ax.fill_between(budget_values, [lo for lo, _ in limits], [hi for _, hi in limits],
                                    color=color, alpha=.06, linewidth=0)
                    ax.plot(budget_values, vals, color=color, linestyle=line, marker=marker,
                            markersize=3.4, markevery=None if shared else [0, 1, 2, 4, 8, 12, 16],
                            label=LABELS[method])
                    extracted.extend(rows)
                style(ax, budget_values)
                ax.set_title(f"({chr(97+2*r+c)}) {TITLES[cohort]}", pad=8)
                if metric == "candidate_MSE":
                    ax.set_yscale("log")
                    ax.set_ylabel("Candidate MSE (nats$^2$, log scale)\nLower is better")
                elif metric == "selected_realized_gain":
                    ax.set_ylabel("Selected actual gain (nats)\nHigher is better")
                    ax.axhline(0, color="#888888", lw=.6, zorder=0)
                elif metric == "BAC":
                    ax.set_ylabel("BAC (%)")
                else:
                    ax.set_ylabel("NLL (nats)")
        # Use the right panel's legend: it includes separation for shared gain.
        fig.legend(*axes[0, 1].get_legend_handles_labels(), loc="upper center",
                   bbox_to_anchor=(.5, 1.0), ncol=3, frameon=False, handlelength=2.6,
                   columnspacing=1.2)
        fig.subplots_adjust(left=.10, right=.985, bottom=.08, top=.835, hspace=.45, wspace=.34)
        export(fig, out, name)
        figure_values[name] = extracted
        captions[name] = (("Gain estimation and action value can respond differently to a change of operating condition. "
                           "The panels compare legal-candidate MSE and selected realized log-score gain on identical label-independent "
                           "shared masks at t<16; candidate MSE uses a logarithmic axis. Posterior separation has no gain units "
                           "and is included only in selected gain; terminal t=16 estimates remain in the tables. "
                           "These gains are realized outcomes, not conditional-oracle regret. ") if shared else
                          ("Acquisition policies are compared over the complete 16-read diagnostic trajectory in both prespecified conditions. "
                           "BAC balances the 28 fault classes; NLL averages source runs. "
                           "The regression curve averages five separately deployed models, not ensembled posteriors or action scores. ")) + common

    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.95), sharey=True)
    contrasts = [("CCG", "DGR_seed_mean"), ("CCG", "Global_OOF"), ("CCG", "kNN"),
                 ("CCG", "Plug_in_EIG"), ("CCG_deploy", "CCG")]
    contrast_labels = ["CCG − stable regression", "CCG − Global OOF", "CCG − kNN", "CCG − Plug-in EIG",
                       "Deployment CCG − CCG"]
    extracted = []
    for ax, cohort in zip(axes, COHORTS):
        _, pairs = tables[cohort]
        for index, (left, right) in enumerate(contrasts):
            row = one(pairs, left=left, right=right, metric="BAC_AUC", scope="budgets_0_1_2_4_8")
            value = float(row["difference"])
            color = "#0072B2" if index == 0 else ("#56B4E9" if left == "CCG_deploy" else "#555555")
            low, high = interval(row)
            ax.hlines(index, low, high, color=color, lw=1.1,
                      label="Fixed-model source 95% interval" if index == 0 else None)
            ax.plot([low, high], [index, index], "|", color=color, markersize=6)
            if right == "DGR_seed_mean":
                low, high = interval(row, True)
                ax.hlines(index+.10, low, high, color=color, lw=2.2,
                          label="Source + model-seed 95% interval")
                ax.plot([low, high], [index+.10, index+.10], "|", color=color, markersize=5)
            ax.plot(value, index, "o", color=color, markersize=4)
            extracted.append(row)
        style(ax)
        ax.axvline(0, color="#555555", lw=.8, ls="--")
        ax.set_yticks(range(len(contrasts)), contrast_labels)
        ax.set_ylim(len(contrasts)-.5, -.5)
        ax.set_xlabel("BAC-AUC difference (percentage points)\nPositive favors left method")
        ax.set_title(TITLES[cohort], pad=8)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.5, 1.0),
               ncol=1, frameon=False, handlelength=2.6)
    fig.subplots_adjust(left=.275, right=.985, bottom=.19, top=.80, wspace=.20)
    export(fig, out, "paired_low_budget_differences")
    figure_values["paired_low_budget_differences"] = extracted
    captions["paired_low_budget_differences"] = (
        "The prespecified low-budget comparisons retain both conditions irrespective of the observed direction. "
        "BAC-AUC is the trapezoidal integral over budgets [0,1,2,4,8], divided by 8; positive differences favor "
        "the left-named method. CCG versus stable regression is the primary comparison in each condition; the other "
        "comparisons explain strong-baseline and likelihood-backend behavior. " + common)

    fig, axes = plt.subplots(2, 2, figsize=(7.5, 5.6))
    extracted = []
    for r, cohort in enumerate(COHORTS):
        _, pairs = tables[cohort]
        for c, metric in enumerate(("BAC", "NLL")):
            ax = axes[r, c]
            rows = [one(pairs, left="CCG_deploy", right="CCG", metric=metric, scope=f"budget_{b}") for b in range(17)]
            limits = [interval(row) for row in rows]
            ax.fill_between(range(17), [lo for lo, _ in limits], [hi for _, hi in limits],
                            color="#0072B2", alpha=.15, label="Paired source 95% interval")
            ax.plot(range(17), [float(row["difference"]) for row in rows], color="#0072B2",
                    marker="o", markersize=3.2, markevery=[0, 1, 2, 4, 8, 12, 16],
                    label="Deployment-likelihood CCG − original CCG")
            ax.axhline(0, color="#555555", lw=.8, ls="--")
            style(ax, list(range(17)))
            ax.set_title(f"({chr(97+2*r+c)}) {TITLES[cohort]}", pad=8)
            ax.set_ylabel("BAC difference (percentage points)\nPositive favors deployment likelihood" if metric == "BAC" else
                          "NLL difference (nats)\nNegative favors deployment likelihood")
            extracted.extend(rows)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.5, 1.0),
               ncol=1, frameon=False, handlelength=2.6)
    fig.subplots_adjust(left=.11, right=.985, bottom=.09, top=.85, hspace=.48, wspace=.38)
    export(fig, out, "deployment_likelihood_trajectory_probe")
    figure_values["deployment_likelihood_trajectory_probe"] = extracted
    captions["deployment_likelihood_trajectory_probe"] = (
        "The fixed candidate-likelihood substitution is evaluated as an autonomous acquisition policy in both new conditions. "
        "Only reference candidate likelihoods change from OOF to deployment parameters; diagnostic parameters, reference rows, "
        "outer-weight, kernel, shrinkage, and tie-breaking rules remain fixed. Subsequent observed states and posteriors can diverge as policies "
        "select different channels. This compares the likelihood backends, not cross-fitting in isolation. " + common)
    after = {path: sha(path) for path in inputs}
    if inputs != after:
        raise RuntimeError("Figure inputs changed during rendering")
    dump(out / "figure_values.json", figure_values)
    dump(out / "captions.json", captions)
    (out / "CAPTIONS.md").write_text("\n\n".join(f"## {name}\n\n{text}" for name, text in captions.items())+"\n", encoding="utf-8")
    dump(out / "manifest.json", {"status": "PASS", "experiment": "COND-001",
        "created_utc": datetime.now(timezone.utc).isoformat(), "input_sha256": inputs,
        "inputs_unchanged": True, "figures": list(captions), "formats": ["pdf", "svg", "png"],
        "conditions": list(COHORTS), "comparison_scope": "within condition only; no condition selection",
        "command": f"python scripts/build_figures.py --root {root} --output-name {args.output_name}"})
    print(json.dumps({"status": "PASS", "figures": str(out), "count": len(captions)}), flush=True)


if __name__ == "__main__":
    main()
