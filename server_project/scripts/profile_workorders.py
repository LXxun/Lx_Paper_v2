#!/usr/bin/env python3
"""Describe all native historical workorders; no generated labels or causal claims."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys


EXPECTED = {"saic": 23325, "baolong": 36515, "comac": 5067}
FIELDS = ("symptom", "process_text", "action_text", "cause_category", "result_text")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def inside(root, relative, exists=True):
    path = root
    require(not root.is_symlink(), "Project root must not be a symlink")
    for part in relative.split("/"):
        path = path / part
        require(not path.is_symlink() and not getattr(path, "is_junction", lambda: False)(),
                "Symlinks/junctions are not allowed")
    require(path.resolve().is_relative_to(root.resolve()), "Path escapes root")
    if exists:
        require(path.is_file(), "Missing input: " + relative)
    return path


def new_stats():
    return {"records": 0, "record_type_counts": Counter(), "date_status_counts": Counter(),
            "quality_flag_counts": Counter(), "empty_text_counts": Counter(),
            "field_status_counts": {name: Counter() for name in FIELDS},
            "source_field_available_counts": Counter(), "cause_category_counts": Counter(),
            "source_category_counts": Counter(), "validation_field_nonempty_counts": Counter(),
            "why_position_status_counts": defaultdict(Counter), "why_position_nonempty_counts": Counter(),
            "why1_symptom_both_nonempty": 0, "why1_equals_symptom_ignoring_whitespace": 0,
            "why1_repeat_flag_count": 0, "equipment_label_keys": set(),
            "recorded_date_min": None, "recorded_date_max": None}


def text(value):
    return "" if value is None else str(value).strip()


def add(stats, rec):
    stats["records"] += 1
    stats["record_type_counts"][rec["record_type"]] += 1
    stats["date_status_counts"][rec["date_status"]] += 1
    stats["quality_flag_counts"].update(rec["quality_flags"])
    for name in FIELDS:
        if not text(rec.get(name)):
            stats["empty_text_counts"][name] += 1
        status = rec["field_status"][name]
        stats["field_status_counts"][name][status["status"]] += 1
        if status["source_field_available"]:
            stats["source_field_available_counts"][name] += 1
    for name in ("cause_category", "source_category"):
        value = text(rec.get(name))
        if value:
            stats[name + "_counts"][value] += 1
    for name, value in rec.get("source_validation_fields", {}).items():
        if text(value):
            stats["validation_field_nonempty_counts"][name] += 1
    why = rec["why_original"]
    for position, value in enumerate(why, 1):
        if text(value):
            stats["why_position_nonempty_counts"][str(position)] += 1
    for position, status in enumerate(rec.get("why_status", []), 1):
        stats["why_position_status_counts"][str(position)][status["status"]] += 1
    symptom = text(rec["symptom"])
    why1 = text(why[0]) if why else ""
    if symptom and why1:
        stats["why1_symptom_both_nonempty"] += 1
        if re.sub(r"\s", "", symptom) == re.sub(r"\s", "", why1):
            stats["why1_equals_symptom_ignoring_whitespace"] += 1
    if "why1_repeats_symptom_whitespace_normalized" in rec["quality_flags"]:
        stats["why1_repeat_flag_count"] += 1
    if rec.get("equipment_key"):
        stats["equipment_label_keys"].add(rec["equipment_key"])
    if rec["date_status"] == "parsed" and rec.get("occurred_at"):
        value = rec["occurred_at"]
        stats["recorded_date_min"] = min(stats["recorded_date_min"] or value, value)
        stats["recorded_date_max"] = max(stats["recorded_date_max"] or value, value)


def final_stats(stats):
    result = {}
    for key, value in stats.items():
        if isinstance(value, set):
            result["distinct_equipment_label_keys"] = len(value)
        elif isinstance(value, Counter):
            result[key] = dict(sorted(value.items()))
        elif isinstance(value, dict):
            result[key] = {k: dict(sorted(v.items())) for k, v in sorted(value.items())}
        else:
            result[key] = value
    result["why1_repeat_fraction_among_nonempty_pairs"] = (
        stats["why1_equals_symptom_ignoring_whitespace"] / stats["why1_symptom_both_nonempty"]
        if stats["why1_symptom_both_nonempty"] else None)
    result["empty_text_counts"] = {name: stats["empty_text_counts"][name] for name in FIELDS}
    result["source_field_available_counts"] = {
        name: stats["source_field_available_counts"][name] for name in FIELDS}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).absolute().parents[1])
    args = parser.parse_args()
    root = args.root.absolute()
    source = inside(root, "data/real_workorders/records.jsonl")
    sha = hashlib.sha256()
    all_stats = new_stats()
    by_dataset = {name: new_stats() for name in EXPECTED}
    ids = set()
    with source.open("rb") as f:
        for raw_line in f:
            sha.update(raw_line)
            rec = json.loads(raw_line.decode("utf-8"))
            require(rec["record_id"] not in ids, "Repeated master ID")
            ids.add(rec["record_id"])
            require(rec["source_dataset"] in by_dataset, "Unexpected source dataset")
            add(all_stats, rec)
            add(by_dataset[rec["source_dataset"]], rec)
    require({name: value["records"] for name, value in by_dataset.items()} == EXPECTED,
            "Incomplete or unexpected dataset; expected all 64907 records")
    for stats in [all_stats, *by_dataset.values()]:
        require(stats["why1_repeat_flag_count"] == stats["why1_equals_symptom_ignoring_whitespace"],
                "Why1 copy statistic differs from the existing quality flag")
    profile = {
        "schema_version": "native_workorder_auxiliary_profile_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": "data/real_workorders/records.jsonl", "source_sha256": sha.hexdigest(),
        "scope": "Auxiliary descriptive analysis for the SCI study; all 64907 native records, without generated facts or training targets.",
        "interpretation": [
            "Record counts are not counts of independent physical failures. Aggregate records remain aggregate records.",
            "Blank fields mean not recorded in the mapped field; availability counts separate absent source columns from recorded empty values.",
            "Historical cause_category and Why fields are author-recorded text, not independently verified physical root-cause labels.",
            "Source_category is retained separately because it is a business category, not interchangeable with cause_category.",
            "All flag and validation-field counts describe existing text or recording, not successful execution, test outcomes, or causal validity.",
            "Why1 copying is exact equality after removing Unicode whitespace, with both fields nonempty; denominator is explicitly reported.",
            "Dates are source-recorded parsed dates; incomplete dates are not imputed. Equipment keys are labels, not resolved physical assets."
        ],
        "overall": final_stats(all_stats),
        "by_dataset": {name: final_stats(value) for name, value in by_dataset.items()},
    }
    output = inside(root, "outputs/workorder_profile.json", exists=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(profile, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "records": len(ids),
                      "by_dataset": EXPECTED, "source_sha256": sha.hexdigest()}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as error:
        print(type(error).__name__ + ": " + str(error), file=sys.stderr)
        sys.exit(1)
