#!/usr/bin/env python3
"""Archive completed EXP-013 data, results, report, frozen inputs and code.

Standard library only; no experiment or source is modified. Run after all data,
experiment, report and log writers finish. Redirect this program's own output
outside outputs/reliability_decision_exp013 and its other bundled input trees.
HTTP range caches and Python bytecode caches are not bundle inputs.
"""
from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import zipfile

from package_decision_exp012 import CHUNK, Payload as BasePayload, read_json, sha

VERSION = "decision_exp013_bundle_v1"
OUTPUT_RELATIVE = "outputs/reliability_decision_exp013"
DATA_RELATIVE = "data/tep/mode1_confirmation_exp013"
ARCHIVE_RELATIVE = "outputs/reliability_decision_exp013_bundle.zip"


def cache_directory(name):
    value = name.lower()
    return value == "__pycache__" or "cache" in value


class Payload(BasePayload):
    def __init__(self, project):
        super().__init__(project)
        self.excluded_cache_directories = set()

    def confined(self, path):
        resolved = super().confined(path)
        if any(cache_directory(part) for part in resolved.relative_to(self.project).parts[:-1]):
            raise ValueError("A manifest explicitly references a cache input: " + str(path))
        return resolved

    def tree(self, folder):
        folder = Path(folder).resolve(strict=True)
        if folder == self.project or not folder.is_relative_to(self.project):
            raise ValueError("Bundle tree is outside the named project or equals its root")
        for directory, names, files in os.walk(folder, followlinks=False):
            for name in names:
                child = Path(directory) / name
                if child.is_symlink():
                    raise ValueError("Symbolic directory in bundle tree: " + str(child))
                if cache_directory(name):
                    self.excluded_cache_directories.add(child.relative_to(self.project).as_posix())
            names[:] = sorted(name for name in names if not cache_directory(name))
            for name in sorted(files):
                self.add(Path(directory) / name)

    def records(self, entries):
        if not isinstance(entries, list):
            raise ValueError("Expected a list of immutable source records")
        seen = set()
        for entry in entries:
            path = self.add(entry["path"], entry["sha256"], entry.get("bytes"))
            if path in seen:
                raise ValueError("Duplicate source record: " + str(path))
            seen.add(path)
        return len(seen)

    def mapping(self, entries, base):
        """Validate a relative-path map without writing or changing a manifest."""
        if not isinstance(entries, dict):
            raise ValueError("Expected an artifact hash mapping")
        base = Path(base).resolve(strict=True)
        for name, item in entries.items():
            relative = Path(name)
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("Unsafe relative artifact path: " + name)
            target = (base / relative).resolve(strict=True)
            if not target.is_relative_to(base):
                raise ValueError("Artifact path escapes its recorded base")
            self.add(target, item["sha256"] if isinstance(item, dict) else item,
                     item.get("bytes") if isinstance(item, dict) else None)


def project_directory(project, value):
    path = Path(value)
    if not path.is_absolute():
        path = project / path
    resolved = path.resolve(strict=True)
    if resolved == project or not resolved.is_relative_to(project) or not resolved.is_dir():
        raise ValueError("Expected a directory inside the named project: " + str(path))
    current = project
    for part in path.absolute().relative_to(project).parts:
        current /= part
        if current.is_symlink():
            raise ValueError("Symbolic input directory: " + str(path))
    return resolved


def include_python_dependencies(payload, initial):
    """Parse local imports without importing scientific code or running it."""
    pending, seen = [Path(path) for path in initial], set()
    while pending:
        script = payload.add(pending.pop())
        if script in seen:
            continue
        seen.add(script)
        syntax = ast.parse(script.read_text(encoding="utf-8-sig"), filename=str(script))
        modules = []
        for node in ast.walk(syntax):
            if isinstance(node, ast.Import):
                modules.extend(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                modules.append(node.module.split(".")[0])
        for module in modules:
            local = script.parent / (module + ".py")
            if local.is_file() and local not in seen:
                pending.append(local)
    return sorted(path.relative_to(payload.project).as_posix() for path in seen)


def verify_new_tep_inventory(payload, directory, completed_runs):
    manifest_path = payload.add(directory / "run_manifest.jsonl")
    records = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    identities = [(int(row["fault_id"]), int(row["run_id"])) for row in records]
    expected = {(c, r) for c in range(1, 29) for r in range(101, 121)}
    if len(records) != 560 or len(set(identities)) != 560 or set(identities) != expected:
        raise ValueError("New TEP manifest does not account for the fixed 560 requests")
    included, excluded = [], []
    for row in records:
        if row["status"] == "included":
            relative = Path(row["npz_file"])
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("Unsafe TEP NPZ path")
            included.append(payload.add(directory / relative, row["npz_sha256"]))
        elif row["status"] == "excluded":
            excluded.append(row)
        else:
            raise ValueError("Unfinished TEP request in provenance manifest")
    all_npz = set((directory / "runs").rglob("*.npz"))
    if len(included) != completed_runs or set(included) != all_npz or len(set(included)) != len(included):
        raise ValueError("TEP NPZ inventory differs from completed included requests")
    metadata = list((directory / "runs").glob("*.json"))
    if len(metadata) != 560:
        raise ValueError("Expected one TEP metadata JSON for each of the 560 requests")
    seen_metadata = set()
    for path in metadata:
        row = read_json(payload.add(path))
        identity = int(row["fault_id"]), int(row["run_id"])
        if identity in seen_metadata or identity not in expected:
            raise ValueError("Duplicate/unexpected TEP per-run metadata")
        seen_metadata.add(identity)
        if row != records[identities.index(identity)]:
            raise ValueError("Per-run TEP metadata differs from aggregate request manifest")
    return {"requested": len(records), "included": len(included), "excluded": len(excluded),
            "per_run_metadata": len(metadata)}


def collect(project):
    project = Path(project).resolve(strict=True)
    tree = project_directory(project, OUTPUT_RELATIVE)
    experiment = project_directory(project, tree / "experiment")
    report = project_directory(project, tree / "report")
    data = project_directory(project, DATA_RELATIVE)
    payload = Payload(project)
    completion = read_json(payload.add(experiment / "completion.json"))
    report_completion = read_json(payload.add(report / "completion.json"))
    if completion.get("status") != "completed" or not report_completion.get("checks_passed"):
        raise ValueError("EXP-013 experiment and independent report must both be complete")
    if project_directory(project, report_completion["source_dir"]) != experiment:
        raise ValueError("Independent report refers to a different experiment")
    if completion.get("scope") != "independent_run_confirmation":
        raise ValueError("Unexpected experiment scope")
    verified = read_json(payload.add(experiment / "scm_generation_verified.json"))
    if not verified.get("passed") or not verified.get("source_manifest_unchanged"):
        raise ValueError("SCM generation was not successfully verified by the driver")
    generator = project_directory(project, verified["generator_directory"])
    if not generator.is_relative_to(tree):
        raise ValueError("New SCM sources must be inside the EXP-013 output tree")
    generated = read_json(payload.add(generator / "completion.json"))
    if (generated.get("status") != "completed" or not generated.get("all_inputs_unchanged")
            or not generated.get("all_seed_independence_checks_passed") or generated.get("models_fitted") != 0
            or generated.get("method_scores_computed") is not False or len(generated["conditions"]) != 6):
        raise ValueError("SCM generator completion does not satisfy the frozen design")
    config = read_json(payload.add(experiment / "configuration_frozen_before_run.json"))
    if "tep_source_dir" in config and project_directory(project, config["tep_source_dir"]) != data:
        raise ValueError("Driver references a different new TEP data directory")
    if "scm_source_dir" in config and project_directory(project, config["scm_source_dir"]) != generator:
        raise ValueError("Driver references a different SCM generation directory")

    sources = read_json(payload.add(experiment / "source_manifest_after.json"))
    if not sources.get("source_unchanged"):
        raise ValueError("Experiment sources changed during evaluation")
    source_count = payload.records(sources["files"])
    if source_count != completion["source_files"]:
        raise ValueError("Completed experiment source count does not match its manifest")
    generation_before = read_json(payload.add(generator / "generation_manifest_before.json"))
    generation_after = read_json(payload.add(generator / "source_manifest_after.json"))
    if (not generation_after.get("all_inputs_unchanged") or generation_before["files"] != generation_after["files"]):
        raise ValueError("Generator input before/after manifests differ")
    generator_count = payload.records(generation_after["files"])

    freeze = tree / "frozen_before_new_data.json"
    frozen = read_json(payload.add(freeze))
    freeze_sha = sha(freeze)
    if (freeze_sha != config["generation_lock_sha256"] or freeze_sha != verified["generation_lock_sha256"]
            or freeze_sha != generation_before["root_freeze_lock_sha256"]
            or sha(experiment / "before_generation_lock.json") != freeze_sha):
        raise ValueError("Generation/experiment locks differ from the root before-new-data lock")
    payload.records(frozen["files"])
    if (sha(experiment / "protocol_frozen_before_run.md") != frozen["protocol_sha256"]
            or sha(generator / "protocol_frozen_before_run.md") != frozen["protocol_sha256"]):
        raise ValueError("Bundled protocols differ from the root freeze")
    prior = project_directory(project, "outputs/reliability_decision_exp012/experiment")
    prior_lock_path = payload.add(prior / "fit_lock_before_evaluation.json")
    prior_lock = read_json(prior_lock_path)
    if (prior_lock["training_conditions"] != 7 or len(prior_lock["artifact_sha256"]) != 42
            or not prior_lock["all_training_models_finished_before_evaluation"] or prior_lock["evaluation_arrays_loaded"]):
        raise ValueError("The original seven-condition/42-artifact fit lock is invalid")
    payload.mapping(prior_lock["artifact_sha256"], prior)
    payload.records([{"path": path, "sha256": digest} for path, digest in prior_lock["source_sha256"].items()])
    current_model_lock = read_json(payload.add(experiment / "frozen_models_before_evaluation.json"))
    if current_model_lock["prior_fit_lock_sha256"] != sha(prior_lock_path):
        raise ValueError("The driver used a different prior fit lock")

    for folder in (experiment, generator, report):
        payload.relative_manifest(folder / "artifact_sha256.json", folder)
    before = read_json(payload.add(report / "source_manifest_before.json"))
    after = read_json(payload.add(report / "source_manifest_after.json"))
    if before != after or set(after) != {"experiment", "scm_generation", "external"}:
        raise ValueError("Report before/after source manifests differ or have unexpected sections")
    payload.mapping(after["experiment"], experiment)
    payload.mapping(after["scm_generation"], generator)
    external = [{"path": path, **entry} for path, entry in after["external"].items()]
    payload.records(external)
    optional_external = report / "external_source_manifest.json"
    if optional_external.exists():
        extra = read_json(payload.add(optional_external))["files"]
        payload.records(extra)
        if {row["path"]: {"sha256": row["sha256"], "bytes": row["bytes"]} for row in extra} != after["external"]:
            raise ValueError("Report external-source manifest representations differ")

    tep_inventory = verify_new_tep_inventory(payload, data, completion["tep"]["runs"])
    script = Path(__file__).resolve(strict=True)
    script_dir = script.parent
    report_script = script_dir / "summarize_decision_exp013.py"
    helper = script_dir / "summarize_decision_exp012.py"
    payload.add(report_script, report_completion["script_sha256"])
    payload.add(helper, report_completion["independent_helper_sha256"])
    python_dependencies = include_python_dependencies(payload, [script, report_script, helper] + [
        script_dir / name for name in ("run_decision_exp013.py", "generate_decision_exp013_scm.py",
            "test_decision_exp013.py", "test_decision_exp013_scm.py", "tep_window_subset.py")])
    trees = [tree, data]
    docs = project / "docs/reliability_confirmation_exp013"
    if docs.exists():
        trees.append(project_directory(project, docs))
    for folder in trees:
        payload.tree(folder)
    payload.verify_unchanged()
    metadata = {"experiment_source_files": source_count, "generator_source_files": generator_count,
                "report_experiment_source_files": len(after["experiment"]),
                "report_generator_source_files": len(after["scm_generation"]), "report_external_source_files": len(external),
                "root_freeze_source_files": len(frozen["files"]), "prior_fit_artifacts": 42,
                "root_generation_lock_sha256": freeze_sha, "prior_fit_lock_sha256": sha(prior_lock_path),
                "experiment_completed_utc": completion.get("completed_utc"),
                "generator_completed_utc": generated.get("completed_utc"),
                "report_completed_utc": report_completion.get("completed_utc"),
                "report_script_sha256": report_completion["script_sha256"],
                "report_helper_sha256": report_completion["independent_helper_sha256"],
                "package_script_sha256": sha(script), "python_dependency_files": python_dependencies,
                "tep_inventory": tep_inventory, "watched_tree_paths": [str(path) for path in trees]}
    return payload, metadata, trees


def write_bundle(project, payload, metadata, trees):
    project = Path(project).resolve(strict=True)
    archive = project / ARCHIVE_RELATIVE
    partial = archive.with_name(archive.name + ".partial")
    if archive.exists() or partial.exists():
        raise FileExistsError("Refusing to replace an existing EXP-013 ZIP or partial ZIP")
    if not archive.parent.resolve(strict=True).is_relative_to(project):
        raise ValueError("Archive destination escapes the named project")
    files = [payload.files[name] for name in sorted(payload.files)]
    if "bundle_manifest.json" in payload.files:
        raise ValueError("Reserved bundle manifest member name is already in the payload")
    manifest = {"version": VERSION, "created_utc": datetime.now(timezone.utc).isoformat(),
        "project_root": str(project), "purpose": "Complete EXP-013 independent-run confirmation, raw windows/trajectories, immutable inputs and report; no experiments rerun",
        "file_count": len(files), "payload_bytes": sum(row["bytes"] for row in files),
        "excluded_cache_directories": sorted(payload.excluded_cache_directories),
        "http_range_caches_included": False, "manifest_self_hash_excluded": True,
        "manifest_note": "Every payload member is listed; bundle_manifest.json cannot recursively list its own SHA256.",
        "verification": metadata, "files": files}
    manifest_bytes = (json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    with zipfile.ZipFile(partial, mode="x", compression=zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True) as bundle:
        for row in files:
            digest, size = hashlib.sha256(), 0
            with Path(row["server_path"]).open("rb") as source, bundle.open(row["archive_path"], "w", force_zip64=True) as target:
                for block in iter(lambda: source.read(CHUNK), b""):
                    target.write(block)
                    digest.update(block)
                    size += len(block)
            if digest.hexdigest() != row["sha256"] or size != row["bytes"]:
                raise RuntimeError("Input changed during ZIP writing: " + row["server_path"])
        bundle.writestr("bundle_manifest.json", manifest_bytes)
    with zipfile.ZipFile(partial, "r") as bundle:
        expected = {row["archive_path"] for row in files} | {"bundle_manifest.json"}
        if len(bundle.namelist()) != len(expected) or set(bundle.namelist()) != expected:
            raise RuntimeError("ZIP has missing, unexpected or duplicate members")
        if bundle.read("bundle_manifest.json") != manifest_bytes:
            raise RuntimeError("ZIP root manifest differs from the planned manifest")
        for row in files:
            digest, size = hashlib.sha256(), 0
            with bundle.open(row["archive_path"]) as member:
                for block in iter(lambda: member.read(CHUNK), b""):
                    digest.update(block)
                    size += len(block)
            if digest.hexdigest() != row["sha256"] or size != row["bytes"]:
                raise RuntimeError("ZIP member hash/size mismatch: " + row["archive_path"])
    payload.verify_unchanged()
    before = set(payload.files)
    for folder in trees:
        payload.tree(folder)
    if set(payload.files) != before:
        raise RuntimeError("New data/report/log files appeared during packaging; wait for writers to finish")
    os.link(partial, archive)  # Atomic, exclusive publication; never overwrite.
    partial.unlink()
    return {"status": "completed", "archive": str(archive), "sha256": sha(archive), "bytes": archive.stat().st_size,
        "payload_files": len(files), "zip_members": len(files) + 1, "all_payload_members_verified": True,
        "all_inputs_unchanged": True, "http_range_caches_included": False,
        "experiment_sources": metadata["experiment_source_files"], "generator_sources": metadata["generator_source_files"],
        "report_external_sources": metadata["report_external_source_files"], "tep_inventory": metadata["tep_inventory"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    args = parser.parse_args()
    project = args.project_root.resolve(strict=True)
    destination = project / ARCHIVE_RELATIVE
    if destination.exists() or destination.with_name(destination.name + ".partial").exists():
        raise FileExistsError("An EXP-013 archive or partial archive already exists")
    payload, metadata, trees = collect(project)
    print(json.dumps(write_bundle(project, payload, metadata, trees), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(json.dumps({"status": "failed", "error_type": type(error).__name__, "error": str(error),
            "note": "No existing input or ZIP was overwritten; a newly created .partial may remain for inspection."}, ensure_ascii=False), file=sys.stderr)
        raise
