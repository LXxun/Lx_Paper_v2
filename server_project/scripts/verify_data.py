#!/usr/bin/env python3
"""Verify the transferred research subset; Python standard library only.

Original workbook bytes and source-cell coordinates are verified for provenance.
This does not reinterpret historical records as verified causal ground truth.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import sys
import time


EXPECTED = {"saic": 23325, "baolong": 36515, "comac": 5067}
DATA = "data/real_workorders/"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def safe_path(root, relative, must_exist=True):
    check(isinstance(relative, str) and relative, "Empty/non-string relative path")
    p = PurePosixPath(relative)
    check(not p.is_absolute() and "\\" not in relative and ":" not in relative,
          "Unsafe relative path: " + relative)
    check(all(part not in ("", ".", "..") for part in relative.split("/")),
          "Unsafe path component: " + relative)
    current = root
    check(not root.is_symlink(), "Project root is a symlink")
    for part in p.parts:
        current = current / part
        check(not current.is_symlink(), "Symlink forbidden: " + relative)
        check(not getattr(current, "is_junction", lambda: False)(),
              "Directory junction forbidden: " + relative)
    check(current.resolve().is_relative_to(root.resolve()), "Path escapes project root")
    if must_exist:
        check(current.is_file(), "Missing/non-file: " + relative)
    return current


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def rows(path):
    with path.open(encoding="utf-8") as f:
        for line_number, line in enumerate(f, 1):
            check(bool(line.strip()), f"Blank JSONL line: {path.name}:{line_number}")
            item = json.loads(line)
            check(isinstance(item, dict), f"Non-object JSONL row: {path.name}:{line_number}")
            yield item


def source_text(value):
    if value is None:
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip()


def verify(root, report):
    report["stage"] = "transfer_hashes"
    manifest = read_json(safe_path(root, "docs/transfer_manifest.json"))
    entries = manifest["files"]
    check(isinstance(entries, list) and entries, "Empty transfer manifest")
    transferred = {}
    total_bytes = 0
    for item in entries:
        rel = item["path"]
        check(rel not in transferred, "Duplicate transfer path: " + rel)
        check(rel != "docs/transfer_manifest.json", "Manifest must not list itself")
        check(isinstance(item["bytes"], int) and item["bytes"] >= 0, "Invalid byte count")
        check(re.fullmatch(r"[0-9a-f]{64}", item["sha256"]) is not None, "Invalid SHA256")
        path = safe_path(root, rel)
        check(path.stat().st_size == item["bytes"], "Size mismatch: " + rel)
        check(sha256(path) == item["sha256"], "SHA256 mismatch: " + rel)
        transferred[rel] = item
        total_bytes += item["bytes"]
    required = ["records.jsonl", "source_rows.jsonl", "source_manifest.json",
                "source_asset_map.json", "quality_flags.jsonl", "clauses.jsonl",
                "projection_variants.jsonl", "summary.json", "validation.json"]
    check(all(DATA + name in transferred for name in required),
          "Required maintenance files missing from transfer manifest")
    report["checks"]["all_transferred_sizes_and_sha256"] = True
    report["transferred_files"] = len(transferred)
    report["transferred_bytes"] = total_bytes

    report["stage"] = "source_workbooks"
    source_manifest = read_json(safe_path(root, DATA + "source_manifest.json"))
    check(len(source_manifest) == 18, "Expected 18 source workbook manifest entries")
    sources = {x["source_file"]: x for x in source_manifest}
    check(len(sources) == 18, "Duplicate source workbook path")
    assets = read_json(safe_path(root, DATA + "source_asset_map.json"))["files"]
    check(len(assets) == 18, "Expected 18 source workbook mappings")
    mapped = {}
    for asset in assets:
        source = asset["source_file"]
        check(source in sources and source not in mapped, "Missing/duplicate source mapping")
        check(asset["sha256"] == sources[source]["sha256"], "Source workbook SHA mismatch")
        rel = asset["server_path"]
        extension = PurePosixPath(source).suffix.lower()
        check(rel == "data/source_workbooks/" + asset["sha256"] + extension,
              "Unexpected source workbook location")
        check(rel in transferred, "Source workbook absent from transfer manifest")
        check(transferred[rel]["sha256"] == asset["sha256"] and
              transferred[rel]["bytes"] == asset["bytes"], "Workbook map does not match transfer")
        mapped[source] = asset
    check(set(mapped) == set(sources), "Source map is incomplete")
    workbook_dir = safe_path(root, "data/source_workbooks", must_exist=False)
    actual_workbooks = {p.relative_to(root).as_posix() for p in workbook_dir.iterdir()}
    check(actual_workbooks == {x["server_path"] for x in assets},
          "Unexpected/missing item in source_workbooks")
    report["checks"]["all_18_source_workbooks_mapped_and_hashed"] = True

    def verify_location(row):
        source = row["source_file"]
        check(source in sources, "Unknown original workbook path")
        sheets = {x["name"] for x in sources[source]["sheets"]}
        check(row["source_sheet"] in sheets, "Unknown source worksheet")
        check(type(row["source_row"]) is int and row["source_row"] > 0,
              "Invalid original Excel row")

    report["stage"] = "master_records"
    records = {}
    counts = Counter()
    for rec in rows(safe_path(root, DATA + "records.jsonl")):
        rid = rec["record_id"]
        check(rid not in records, "Duplicate master ID: " + rid)
        dataset = rec["source_dataset"]
        check(dataset in EXPECTED, "Unexpected source dataset")
        check(len(rec["raw_fields"]) == {"saic": 78, "baolong": 14, "comac": 10}[dataset],
              "Wrong original field count: " + rid)
        verify_location(rec)
        records[rid] = rec
        counts[dataset] += 1
    check(dict(counts) == EXPECTED, "Main record counts do not match expected datasets")
    report["records"] = len(records)
    report["by_dataset"] = dict(counts)
    report["checks"]["64907_unique_master_ids_and_source_coordinates"] = True

    report["stage"] = "projection_variants"
    variants = {}
    for rec in rows(safe_path(root, DATA + "projection_variants.jsonl")):
        rid = rec["record_id"]
        check(rid not in variants and rid not in records, "Duplicate projection variant ID")
        verify_location(rec)
        check(len(rec["raw_fields"]) == 6, "Projection variant should retain six source fields")
        for candidate in rec["possible_primary_records"]:
            check(candidate["record_id"] in records, "Missing candidate primary record")
            original = records[candidate["record_id"]]["raw_fields"]
            differences = [key for key, value in rec["raw_fields"].items()
                           if source_text(value) != source_text(original.get(key))]
            check(differences == [candidate["differing_field"]],
                  "Projection candidate is not an exact five-of-six match")
            field = candidate["differing_field"]
            check(candidate["primary_value"] == original[field] and
                  candidate["projection_value"] == rec["raw_fields"][field],
                  "Projection alternative values changed")
        variants[rid] = rec
    check(len(variants) == 10, "Expected 10 preserved projection variants")

    report["stage"] = "source_rows"
    primary = Counter()
    source_ids = set()
    variant_links = set()
    relation_counts = Counter()
    for entry in rows(safe_path(root, DATA + "source_rows.jsonl")):
        sid = entry["source_row_id"]
        check(sid not in source_ids, "Duplicate source row ID")
        source_ids.add(sid)
        verify_location(entry)
        check(entry["source_file_sha256"] == mapped[entry["source_file"]]["sha256"],
              "Source-row workbook SHA mismatch")
        relation = entry["relation"]
        check(relation in {"canonical_source_row", "exact_raw_fields_copy",
                           "six_field_projection", "projection_variant"}, "Unknown source relation")
        relation_counts[relation] += 1
        ids = entry["record_ids"]
        check(len(ids) == len(set(ids)), "Repeated master link within one source row")
        if relation == "projection_variant":
            check(not ids, "Unmatched variant must not be merged into master records")
            variant_id = entry["variant_record_id"]
            check(variant_id in variants, "Missing preserved alternative projection")
            variant = variants[variant_id]
            check(entry["raw_fields"] == variant["raw_fields"], "Projection raw values changed")
            check(all(entry[k] == variant[k] for k in ("source_file", "source_sheet", "source_row")),
                  "Projection source coordinates changed")
            check(variant_id not in variant_links, "Duplicate variant source link")
            variant_links.add(variant_id)
        else:
            check(bool(ids), "Non-variant source row missing primary links")
        for rid in ids:
            check(rid in records, "Source row links to nonexistent primary record")
            rec = records[rid]
            check(entry["source_dataset"] == rec["source_dataset"], "Cross-dataset source link")
            if relation in {"canonical_source_row", "exact_raw_fields_copy"}:
                check(entry["raw_fields"] == rec["raw_fields"], "Exact-copy raw fields differ")
            elif relation == "six_field_projection":
                check(len(entry["raw_fields"]) == 6 and all(
                    source_text(v) == source_text(rec["raw_fields"].get(k))
                    for k, v in entry["raw_fields"].items()), "Six-field projection differs")
            if relation == "canonical_source_row":
                check(all(entry[k] == rec[k] for k in ("source_file", "source_sheet", "source_row")),
                      "Primary original coordinates differ")
                primary[rid] += 1
    check(len(source_ids) == 84407, "Expected 84407 original source rows")
    check(set(primary) == set(records) and all(n == 1 for n in primary.values()),
          "Every master record must have exactly one primary source row")
    check(variant_links == set(variants), "Not all alternative projections are source-linked")
    report["source_rows"] = len(source_ids)
    report["source_relation_counts"] = dict(relation_counts)
    report["projection_variants"] = len(variants)
    report["checks"]["all_source_and_projection_links_preserved"] = True

    report["stage"] = "quality_flags"
    quality_ids = set()
    for entry in rows(safe_path(root, DATA + "quality_flags.jsonl")):
        rid = entry["record_id"]
        check(rid in records and rid not in quality_ids, "Invalid/duplicate quality row")
        quality_ids.add(rid)
        check(all(entry[k] == records[rid][k] for k in ("quality_flags", "date_status", "field_status")),
              "Quality view differs from authoritative record")
    check(quality_ids == set(records), "Quality view does not cover every master record")
    report["checks"]["all_quality_flags_match_master"] = True

    report["stage"] = "clause_spans"
    clause_ids = set()
    for clause in rows(safe_path(root, DATA + "clauses.jsonl")):
        cid = clause["clause_id"]
        check(cid not in clause_ids, "Duplicate clause ID")
        clause_ids.add(cid)
        check(clause["record_id"] in records, "Clause links to missing primary record")
        rec = records[clause["record_id"]]
        raw = rec["raw_fields"][clause["source_field"]]
        start, end = clause["span_start"], clause["span_end"]
        check(isinstance(raw, str) and type(start) is int and type(end) is int and
              0 <= start <= end <= len(raw), "Invalid source-text span")
        check(raw[start:end] == clause["text"], "Clause text cannot be recovered from original span")
        check(all(clause[k] == rec[k] for k in
                  ("source_dataset", "source_file", "source_sheet", "source_row")),
              "Clause source coordinates changed")
    check(len(clause_ids) == 244196, "Expected 244196 literal source clauses")
    report["clauses"] = len(clause_ids)
    report["checks"]["all_244196_clause_spans_exact"] = True
    report["stage"] = "complete"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).absolute().parents[1])
    args = parser.parse_args()
    root = args.root.absolute()
    start = time.monotonic()
    report = {"passed": False, "schema_version": "server_workorders_verification_v1",
              "checked_at_utc": datetime.now(timezone.utc).isoformat(), "checks": {},
              "scope": "Transfer bytes, complete native workorder records, source mappings, quality and literal spans; not semantic or causal ground-truth verification."}
    try:
        check(root.is_dir() and not root.is_symlink(), "Invalid/symlink project root")
        verify(root, report)
        report["passed"] = True
    except Exception as error:
        report["error"] = type(error).__name__ + ": " + str(error)
    report["elapsed_seconds"] = round(time.monotonic() - start, 3)
    try:
        output = safe_path(root, "outputs/data_verification.json", must_exist=False)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except Exception as error:
        report["passed"] = False
        report["report_write_error"] = type(error).__name__ + ": " + str(error)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
