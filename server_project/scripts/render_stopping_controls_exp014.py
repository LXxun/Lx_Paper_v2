#!/usr/bin/env python3
"""Render a separate EXP-014 B8 controls layout from frozen report CSV only.

No models, experiment outputs, intervals, or comparison choices are recomputed.
The original report and its scientific plotting script remain unchanged.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path


CONDITIONS = ("clean", "noise_005", "noise_010")
TITLES = ("Clean", "Input noise σ=0.05", "Input noise σ=0.10")
COMPARATORS = ("joint_raw_gain", "joint_confidence", "joint_gate_dev_hull",
               "joint_affine", "q_calibrated", "q_raw_gain")
LABELS = ("Raw joint gain family", "Joint confidence family", "Joint development-NLL hull",
          "Affine joint family", "Calibrated q family", "Raw q gain family")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def selected_rows(source):
    with source.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    selected = []
    for condition in CONDITIONS:
        for comparator in COMPARATORS:
            matches = [r for r in rows if r["condition"] == condition
                       and float(r["budget"]) == 8 and r["comparator"] == comparator]
            if len(matches) != 1:
                raise ValueError("Expected exactly one frozen B8 row: " + condition + "/" + comparator)
            record = matches[0]
            row = {"condition": condition, "comparator": comparator,
                   "comparison_id": record["comparison_id"], "budget": 8,
                   **{key: float(record[key]) for key in
                      ("target_cost", "nll_difference", "nll_low", "nll_high")}}
            if row["comparison_id"] != "joint_calibrated_B8_vs_" + comparator:
                raise ValueError("Unexpected target/comparator identity")
            if not (row["nll_low"] <= row["nll_high"] and 1 <= row["target_cost"] <= 16):
                raise ValueError("Invalid stored interval or target cost")
            selected.append(row)
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    source, output = args.source_csv.resolve(), args.output_dir.resolve()
    if not source.is_file() or output.exists() or source.parent == output or source.parent in output.parents:
        raise ValueError("Use an existing CSV and a fresh output directory outside the frozen report")
    before = sha(source)
    rows = selected_rows(source)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "svg.fonttype": "none", "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 3, figsize=(14.8, 5.2), sharey=True)
    for ax, condition, title in zip(axes, CONDITIONS, TITLES):
        panel = [r for r in rows if r["condition"] == condition]
        if len({r["target_cost"] for r in panel}) != 1:
            raise ValueError("Controls must share the same target cost within a condition")
        for index, row in enumerate(panel):
            primary = condition == "clean" and row["comparator"] == "joint_raw_gain"
            color = "#D55E00" if primary else "#0072B2"
            ax.hlines(index, row["nll_low"], row["nll_high"], color=color, linewidth=1.8)
            ax.scatter(row["nll_difference"], index, color=color, marker="*" if primary else "o",
                       s=110 if primary else 36, zorder=3)
        ax.axvline(0, color=".5", linestyle="--", linewidth=1)
        ax.set(title=title + f"\nTarget actual cost={panel[0]['target_cost']:.2f}",
               xlabel="Δ NLL: calibrated − matched comparator",
               yticks=range(len(COMPARATORS)), yticklabels=LABELS)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=4))
        ax.tick_params(axis="x", labelsize=9)
        ax.grid(axis="x", alpha=.15)
        ax.margins(x=.08)
    axes[0].invert_yaxis()
    fig.suptitle("B=8 target: cost-accounting controls and ablations\n"
                 "Negative favors calibration; star marks the sole primary endpoint; other intervals are pointwise 95%",
                 fontsize=12, y=.98)
    # Explicit horizontal whitespace keeps neighboring endpoint tick labels apart.
    fig.subplots_adjust(left=.205, right=.99, bottom=.17, top=.76, wspace=.32)
    output.mkdir(parents=True)
    basename = output / "budget8_matched_controls"
    for extension in ("png", "pdf", "svg"):
        fig.savefig(basename.with_suffix("." + extension), dpi=200, bbox_inches="tight", pad_inches=.18)
    plt.close(fig)
    if sha(source) != before:
        raise RuntimeError("Frozen source CSV changed during rendering")
    receipt = {"rendered_utc": datetime.now(timezone.utc).isoformat(),
               "source_csv": str(source), "source_sha256_before": before, "source_sha256_after": sha(source),
               "script_sha256": sha(Path(__file__)), "scientific_values_recomputed": False,
               "layout_only": True, "original_report_unchanged": True,
               "selected_rows": rows,
               "outputs": {p.name: {"sha256": sha(p), "bytes": p.stat().st_size}
                           for p in sorted(output.iterdir()) if p.is_file()}}
    (output / "render_receipt.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"rendered": True, "output_dir": str(output), "selected_rows": len(rows),
                      "source_sha256": before}, ensure_ascii=False))


if __name__ == "__main__":
    main()
