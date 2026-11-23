#!/usr/bin/env python3
"""Archive completed EXP-014 outputs, new raw windows and all immutable inputs.

Run after experiment, report, extraction and log writers finish. Redirect this
packager's log outside all bundled trees. No source, prior ZIP or experiment is
modified; HTTP caches are excluded. Requires only the Python standard library.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import zipfile

from package_decision_exp013 import (CHUNK, Payload, include_python_dependencies,
                                    project_directory, read_json, sha)

VERSION = "stopping_exp014_bundle_v1"
OUTPUT_RELATIVE = "outputs/reliability_stopping_exp014"
DATA_RELATIVE = "data/tep/mode1_confirmation_exp014"
ARCHIVE_RELATIVE = "outputs/reliability_stopping_exp014_bundle.zip"


def verify_new_windows(payload, directory):
    manifest = payload.add(directory / "run_manifest.jsonl")
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    expected = {(c, r) for c in range(1, 29) for r in range(121, 141)}
    by_identity = {(int(row["fault_id"]), int(row["run_id"])): row for row in rows}
    if len(rows) != 560 or set(by_identity) != expected:
        raise ValueError("New TEP manifest must account for exactly Run121-140 of all 28 faults")
    included, excluded = [], []
    for row in rows:
        if row["status"] == "included":
            relative = Path(row["npz_file"])
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("Unsafe raw-window NPZ path")
            included.append(payload.add(directory / relative, row["npz_sha256"]))
        elif row["status"] == "excluded":
            excluded.append(row)
        else:
            raise ValueError("An extraction request is unfinished")
    npzs = set((directory / "runs").rglob("*.npz"))
    if len(set(included)) != len(included) or npzs != set(included):
        raise ValueError("Per-run NPZ inventory differs from included requests")
    per_run_json = list((directory / "runs").glob("*.json"))
    identities = set()
    for path in per_run_json:
        row = read_json(payload.add(path))
        identity = int(row["fault_id"]), int(row["run_id"])
        if identity in identities or identity not in expected or row != by_identity[identity]:
            raise ValueError("Per-run metadata and aggregate manifest differ")
        identities.add(identity)
    if identities != expected or len(per_run_json) != 560:
        raise ValueError("Expected 560 individual request metadata JSON files")
    extraction = read_json(payload.add(directory / "extraction_summary.json"))
    if extraction["included"] != len(included) or extraction["excluded"] != len(excluded):
        raise ValueError("Extraction completion counts differ from the manifest")
    if any(not any(r["status"] == "included" and int(r["fault_id"]) == cls for r in rows) for cls in range(1, 29)):
        raise ValueError("At least one requested fault has no included confirmation run")
    return {"requested": 560, "included": len(included), "excluded": len(excluded), "metadata_files": len(per_run_json)}


def collect(project):
    project = Path(project).resolve(strict=True)
    tree = project_directory(project, OUTPUT_RELATIVE)
    experiment = project_directory(project, tree / "experiment")
    report = project_directory(project, tree / "report")
    data = project_directory(project, DATA_RELATIVE)
    payload = Payload(project)
    complete = read_json(payload.add(experiment / "completion.json"))
    report_complete = read_json(payload.add(report / "completion.json"))
    if (complete.get("status") != "completed" or complete.get("phase") != "evaluate"
            or not report_complete.get("checks_passed")):
        raise ValueError("Experiment and independent report must be completed before packaging")
    if project_directory(project, report_complete["source_dir"]) != experiment:
        raise ValueError("Report was generated from a different experiment")
    source = read_json(payload.add(experiment / "source_manifest_after.json"))
    if not source.get("source_unchanged"):
        raise ValueError("Experiment source immutability verification did not pass")
    source_count = payload.records(source["files"])
    if source_count != complete["source_files"]:
        raise ValueError("Completed experiment source count differs from its source manifest")
    freeze_path = payload.add(tree / "frozen_before_new_data.json")
    freeze = read_json(freeze_path)
    payload.records(freeze["files"])
    if not any(Path(row["path"]).resolve() == freeze_path and row["sha256"] == sha(freeze_path) for row in source["files"]):
        raise ValueError("The experiment source manifest does not preserve the original generation lock")
    protocol_copy = payload.add(experiment / "protocol_frozen_before_run.md", freeze["protocol_sha256"])
    stop_lock_path = payload.add(experiment / "stopping_lock_before_evaluation.json")
    stop_lock = read_json(stop_lock_path)
    if (not stop_lock["all_calibration_and_policies_finished"] or stop_lock["evaluation_arrays_loaded"]
            or stop_lock["development_runs"] != 278 or len(stop_lock["models"]) != 3
            or len(stop_lock["families"]) != 7 or tuple(stop_lock["budgets"]) != (1, 4, 8, 12, 14, 16)):
        raise ValueError("Stopping model/policy lock is incomplete or differs from the frozen development design")
    payload.mapping(stop_lock["artifact_sha256"], experiment)
    payload.records([{"path": path, "sha256": digest} for path, digest in stop_lock["source_sha256"].items()])

    # Preserve the full frozen fit chain, not only seven deployment JSON pairs.
    prior = project_directory(project, "outputs/reliability_decision_exp012/experiment")
    fit_lock_path = payload.add(prior / "fit_lock_before_evaluation.json")
    fit_lock = read_json(fit_lock_path)
    if (fit_lock["training_conditions"] != 7 or len(fit_lock["artifact_sha256"]) != 42
            or not fit_lock["all_training_models_finished_before_evaluation"] or fit_lock["evaluation_arrays_loaded"]):
        raise ValueError("Original seven-condition, 42-artifact fit lock is invalid")
    payload.mapping(fit_lock["artifact_sha256"], prior)
    payload.records([{"path": path, "sha256": digest} for path, digest in fit_lock["source_sha256"].items()])

    payload.relative_manifest(experiment / "artifact_sha256.json", experiment)
    # The independent EXP-014 report freezes its input manifests and completion
    # hashes, but does not emit an output artifact manifest. Its complete output
    # tree is hashed below and verified again before/after ZIP creation.
    report_artifacts = report / "artifact_sha256.json"
    if report_artifacts.exists():
        payload.relative_manifest(report_artifacts, report)
    before = read_json(payload.add(report / "source_manifest_before.json"))
    after = read_json(payload.add(report / "source_manifest_after.json"))
    if before != after or set(after) != {"experiment", "external"}:
        raise ValueError("Independent report before/after source manifests differ")
    payload.mapping(after["experiment"], experiment)
    external = [{"path": path, **entry} for path, entry in after["external"].items()]
    payload.records(external)
    extra_external = report / "external_source_manifest.json"
    if extra_external.exists():
        extra = read_json(payload.add(extra_external))["files"]
        payload.records(extra)
        if {row["path"]: {"sha256": row["sha256"], "bytes": row["bytes"]} for row in extra} != after["external"]:
            raise ValueError("Independent report external-source representations differ")
    inventory = verify_new_windows(payload, data)

    script = Path(__file__).resolve(strict=True)
    scripts = script.parent
    report_script = scripts / "summarize_stopping_exp014.py"
    helper = scripts / "summarize_decision_exp012.py"
    payload.add(report_script, report_complete["script_sha256"])
    payload.add(helper, report_complete["helper_sha256"])
    initial_code = [script, report_script, helper, scripts / "run_stopping_exp014.py",
                    scripts / "reliability_stopping_core.py", scripts / "tep_window_subset.py"]
    initial_code += [path for name in ("test_stopping_core.py", "test_stopping_exp014.py", "test_stopping_driver.py")
                     if (path := scripts / name).is_file()]
    dependencies = include_python_dependencies(payload, initial_code)
    trees = [tree, data]
    docs = project / "docs/reliability_stopping_exp014"
    if docs.exists():
        trees.append(project_directory(project, docs))
    for folder in trees:
        payload.tree(folder)
    payload.verify_unchanged()
    metadata = {"experiment_source_files": source_count, "report_experiment_source_files": len(after["experiment"]),
        "report_external_source_files": len(external), "root_freeze_source_files": len(freeze["files"]),
        "root_generation_lock_sha256": sha(freeze_path), "protocol_sha256": sha(protocol_copy),
        "stopping_lock_sha256": sha(stop_lock_path), "stopping_lock_artifacts": len(stop_lock["artifact_sha256"]),
        "prior_fit_lock_sha256": sha(fit_lock_path), "prior_fit_artifacts": 42,
        "experiment_completed_utc": complete.get("completed_utc"), "report_completed_utc": report_complete.get("completed_utc"),
        "report_script_sha256": report_complete["script_sha256"], "report_helper_sha256": report_complete["helper_sha256"],
        "package_script_sha256": sha(script), "python_dependency_files": dependencies,
        "tep_inventory": inventory, "watched_tree_paths": [str(path) for path in trees]}
    return payload, metadata, trees


def write_bundle(project, payload, metadata, trees):
    project = Path(project).resolve(strict=True)
    archive = project / ARCHIVE_RELATIVE
    partial = archive.with_name(archive.name + ".partial")
    if archive.exists() or partial.exists():
        raise FileExistsError("Refusing to overwrite an EXP-014 ZIP or partial ZIP")
    if not archive.parent.resolve(strict=True).is_relative_to(project):
        raise ValueError("Archive destination escapes the named project")
    files = [payload.files[key] for key in sorted(payload.files)]
    if "bundle_manifest.json" in payload.files:
        raise ValueError("A payload member uses the reserved root manifest name")
    manifest = {"version": VERSION, "created_utc": datetime.now(timezone.utc).isoformat(), "project_root": str(project),
        "purpose": "Complete EXP-014 development, frozen stop policies, independent confirmation and report with all immutable inputs",
        "file_count": len(files), "payload_bytes": sum(row["bytes"] for row in files),
        "http_range_caches_included": False, "excluded_cache_directories": sorted(payload.excluded_cache_directories),
        "manifest_self_hash_excluded": True, "verification": metadata, "files": files}
    encoded = (json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    with zipfile.ZipFile(partial, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True) as archive_writer:
        for row in files:
            digest, size = hashlib.sha256(), 0
            with Path(row["server_path"]).open("rb") as source, archive_writer.open(row["archive_path"], "w", force_zip64=True) as target:
                for block in iter(lambda: source.read(CHUNK), b""):
                    target.write(block)
                    digest.update(block)
                    size += len(block)
            if digest.hexdigest() != row["sha256"] or size != row["bytes"]:
                raise RuntimeError("Input changed during archive writing: " + row["server_path"])
        archive_writer.writestr("bundle_manifest.json", encoded)
    with zipfile.ZipFile(partial, "r") as reader:
        expected = {row["archive_path"] for row in files} | {"bundle_manifest.json"}
        if len(reader.namelist()) != len(expected) or set(reader.namelist()) != expected:
            raise RuntimeError("Archive has duplicate, missing or unexpected member names")
        if reader.read("bundle_manifest.json") != encoded:
            raise RuntimeError("Archive root manifest differs from the intended manifest")
        for row in files:
            digest, size = hashlib.sha256(), 0
            with reader.open(row["archive_path"]) as member:
                for block in iter(lambda: member.read(CHUNK), b""):
                    digest.update(block)
                    size += len(block)
            if digest.hexdigest() != row["sha256"] or size != row["bytes"]:
                raise RuntimeError("Archived member hash/size verification failed: " + row["archive_path"])
    payload.verify_unchanged()
    before = set(payload.files)
    for folder in trees:
        payload.tree(folder)
    if set(payload.files) != before:
        raise RuntimeError("A data/report/log writer created files while packaging")
    os.link(partial, archive)
    partial.unlink()
    return {"status": "completed", "archive": str(archive), "sha256": sha(archive), "bytes": archive.stat().st_size,
        "payload_files": len(files), "zip_members": len(files) + 1, "all_payload_members_verified": True,
        "all_inputs_unchanged": True, "http_range_caches_included": False,
        "experiment_sources": metadata["experiment_source_files"], "report_external_sources": metadata["report_external_source_files"],
        "tep_inventory": metadata["tep_inventory"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    args = parser.parse_args()
    project = args.project_root.resolve(strict=True)
    archive = project / ARCHIVE_RELATIVE
    if archive.exists() or archive.with_name(archive.name + ".partial").exists():
        raise FileExistsError("An EXP-014 archive or partial archive already exists")
    payload, metadata, trees = collect(project)
    print(json.dumps(write_bundle(project, payload, metadata, trees), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(json.dumps({"status": "failed", "error_type": type(error).__name__, "error": str(error),
            "note": "No existing input or ZIP was overwritten; a new .partial may remain for inspection."}, ensure_ascii=False), file=sys.stderr)
        raise
