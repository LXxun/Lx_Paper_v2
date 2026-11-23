#!/usr/bin/env python3
"""Package completed EXP-012 results and their verified inputs, standard library only.

This program does not change experiments, reports, sources, or existing ZIPs.
Run after reporting and log writers finish. Redirect packer output outside the
experiment tree so its own live log cannot become a changing bundle input.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import stat
import sys
import zipfile

VERSION = "decision_exp012_bundle_v1"
EXPECTED_SOURCE_COUNT = 313
CHUNK = 1024 ** 2


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


class Payload:
    def __init__(self, project):
        self.project = Path(project).resolve(strict=True)
        self.files = {}

    def confined(self, path):
        path = Path(path)
        if not path.is_absolute():
            path = self.project / path
        resolved = path.resolve(strict=True)
        if resolved == self.project or not resolved.is_relative_to(self.project):
            raise ValueError("Input escapes the named project: " + str(path))
        if "__pycache__" in path.parts or "__pycache__" in resolved.parts:
            raise ValueError("A manifest explicitly references an excluded __pycache__ file")
        # Preserve exact project-relative names; reject aliasing through links.
        relative = path.absolute().relative_to(self.project)
        current = self.project
        for part in relative.parts:
            current /= part
            if current.is_symlink():
                raise ValueError("Symbolic links are not bundle inputs: " + str(path))
        if not resolved.is_file() or not stat.S_ISREG(resolved.stat().st_mode):
            raise ValueError("Bundle input is not a regular file: " + str(path))
        return resolved

    def add(self, path, expected_sha=None, expected_bytes=None):
        path = self.confined(path)
        size, digest = path.stat().st_size, sha(path)
        if expected_sha is not None and digest != expected_sha:
            raise ValueError("Input SHA256 mismatch: " + str(path))
        if expected_bytes is not None and size != expected_bytes:
            raise ValueError("Input byte count mismatch: " + str(path))
        archive_path = path.relative_to(self.project).as_posix()
        row = {"archive_path": archive_path, "server_path": str(path), "sha256": digest, "bytes": size}
        if archive_path in self.files and self.files[archive_path] != row:
            raise RuntimeError("Input changed while collecting payload: " + str(path))
        self.files[archive_path] = row
        return path

    def tree(self, folder):
        folder = Path(folder).resolve(strict=True)
        if not folder.is_relative_to(self.project):
            raise ValueError("Output tree is outside the project")
        for directory, names, files in os.walk(folder, followlinks=False):
            names[:] = sorted(name for name in names if name != "__pycache__")
            for name in names:
                if (Path(directory) / name).is_symlink():
                    raise ValueError("Symbolic directory in output tree: " + str(Path(directory) / name))
            for name in sorted(files):
                self.add(Path(directory) / name)

    def relative_manifest(self, manifest_path, base):
        """Verify a path -> SHA or path -> {sha256,bytes} artifact manifest."""
        manifest = read_json(self.add(manifest_path))
        if not isinstance(manifest, dict):
            raise ValueError("Expected a relative artifact/source manifest")
        base = Path(base).resolve(strict=True)
        for name, item in manifest.items():
            relative = Path(name)
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("Unsafe relative manifest member: " + name)
            target = (base / relative).resolve(strict=True)
            if not target.is_relative_to(base):
                raise ValueError("Manifest member escapes its recorded base")
            digest = item["sha256"] if isinstance(item, dict) else item
            size = item.get("bytes") if isinstance(item, dict) else None
            self.add(target, digest, size)
        return manifest

    def verify_unchanged(self):
        for row in list(self.files.values()):
            self.add(row["server_path"], row["sha256"], row["bytes"])


def collect(project):
    project = Path(project).resolve(strict=True)
    tree = project / "outputs/reliability_decision_exp012"
    experiment, report = tree / "experiment", tree / "report"
    payload = Payload(project)
    experiment_completion = read_json(payload.add(experiment / "completion.json"))
    report_completion = read_json(payload.add(report / "completion.json"))
    if experiment_completion.get("status") != "completed" or not report_completion.get("checks_passed"):
        raise ValueError("Experiment and report must both be complete before packaging")
    recorded_source = Path(report_completion["source_dir"]).resolve(strict=True)
    if recorded_source != experiment.resolve(strict=True):
        raise ValueError("Report refers to a different experiment")

    original = read_json(payload.add(experiment / "source_manifest_after.json"))
    if not original.get("source_unchanged"):
        raise ValueError("Experiment input immutability check did not pass")
    entries = original["files"]
    if len(entries) != EXPECTED_SOURCE_COUNT or experiment_completion.get("source_files") != len(entries):
        raise ValueError("Expected all 313 frozen experiment sources")
    seen_sources = set()
    for row in entries:
        source = payload.add(row["path"], row["sha256"], row["bytes"])
        if source in seen_sources:
            raise ValueError("Duplicated entry in experiment source manifest")
        seen_sources.add(source)

    payload.relative_manifest(experiment / "artifact_sha256.json", experiment)
    payload.relative_manifest(report / "artifact_sha256.json", report)
    before = payload.relative_manifest(report / "source_manifest_before.json", recorded_source)
    after = payload.relative_manifest(report / "source_manifest_after.json", recorded_source)
    if before != after:
        raise ValueError("Report input before/after manifests differ")

    lock = read_json(payload.add(experiment / "fit_lock_before_evaluation.json"))
    if not lock.get("all_training_models_finished_before_evaluation") or lock.get("evaluation_arrays_loaded"):
        raise ValueError("Invalid global fit-before-evaluation lock")
    if sha(experiment / "fit_lock_before_evaluation.json") != experiment_completion["fit_lock_sha256"]:
        raise ValueError("The completed experiment fit lock has changed")
    for name, digest in lock["artifact_sha256"].items():
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Unsafe fit-lock artifact path")
        payload.add(experiment / relative, digest)

    script = Path(__file__).resolve(strict=True)
    payload.add(script)
    report_script = script.with_name("summarize_decision_exp012.py")
    payload.add(report_script, report_completion["script_sha256"])
    payload.tree(tree)
    payload.verify_unchanged()
    metadata = {"experiment_source_files": len(entries), "report_source_files": len(after),
                "experiment_completed_utc": experiment_completion.get("completed_utc"),
                "report_completed_utc": report_completion.get("completed_utc"),
                "fit_lock_sha256": experiment_completion["fit_lock_sha256"],
                "report_script_sha256": report_completion["script_sha256"], "package_script_sha256": sha(script)}
    return payload, metadata, tree


def write_bundle(project, payload, metadata, output_tree):
    project = Path(project).resolve(strict=True)
    archive = project / "outputs/reliability_decision_exp012_bundle.zip"
    partial = archive.with_name(archive.name + ".partial")
    if archive.exists() or partial.exists():
        raise FileExistsError("Refusing to overwrite existing ZIP or partial ZIP: " + str(archive))
    if not archive.parent.resolve(strict=True).is_relative_to(project):
        raise ValueError("Archive destination escapes project")
    files = [payload.files[name] for name in sorted(payload.files)]
    manifest = {"version": VERSION, "created_utc": datetime.now(timezone.utc).isoformat(),
        "project_root": str(project), "output_tree": str(output_tree),
        "purpose": "Complete EXP-012 development experiment, independent report, and immutable inputs; no experiments rerun",
        "file_count": len(files), "payload_bytes": sum(row["bytes"] for row in files),
        "excluded_directory_names": ["__pycache__"],
        "manifest_self_hash_excluded": True,
        "manifest_note": "Every payload member is listed; bundle_manifest.json cannot recursively contain its own SHA256.",
        "verification": metadata, "files": files}
    manifest_bytes = (json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    # The partial file is created exclusively. An incomplete attempt remains
    # visibly partial for inspection; it never acquires the final ZIP name.
    with zipfile.ZipFile(partial, mode="x", compression=zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True) as bundle:
        for row in files:
            digest, size = hashlib.sha256(), 0
            with Path(row["server_path"]).open("rb") as source, bundle.open(row["archive_path"], mode="w", force_zip64=True) as target:
                for block in iter(lambda: source.read(CHUNK), b""):
                    target.write(block)
                    digest.update(block)
                    size += len(block)
            if size != row["bytes"] or digest.hexdigest() != row["sha256"]:
                raise RuntimeError("Input changed while being archived: " + row["server_path"])
        bundle.writestr("bundle_manifest.json", manifest_bytes)
    with zipfile.ZipFile(partial, mode="r") as bundle:
        expected_names = {row["archive_path"] for row in files} | {"bundle_manifest.json"}
        if set(bundle.namelist()) != expected_names or len(bundle.namelist()) != len(expected_names):
            raise RuntimeError("ZIP member list is incomplete or contains duplicates")
        if bundle.read("bundle_manifest.json") != manifest_bytes:
            raise RuntimeError("ZIP manifest does not match the intended manifest")
        for row in files:
            digest, size = hashlib.sha256(), 0
            with bundle.open(row["archive_path"], mode="r") as member:
                for block in iter(lambda: member.read(CHUNK), b""):
                    digest.update(block)
                    size += len(block)
            if size != row["bytes"] or digest.hexdigest() != row["sha256"]:
                raise RuntimeError("ZIP member verification failed: " + row["archive_path"])
    payload.verify_unchanged()
    # Refuse silent omission if a log/report appeared during packaging.
    before = set(payload.files)
    payload.tree(output_tree)
    if set(payload.files) != before:
        raise RuntimeError("New output files appeared during packaging; wait for writers to finish")
    # Hard-link publication is atomic and cannot replace an existing target.
    # Both paths are in the same project outputs directory on the server.
    os.link(partial, archive)
    partial.unlink()
    return {"status": "completed", "archive": str(archive), "sha256": sha(archive), "bytes": archive.stat().st_size,
            "payload_files": len(files), "zip_members": len(files) + 1,
            "experiment_sources": metadata["experiment_source_files"], "report_sources": metadata["report_source_files"],
            "all_payload_members_verified": True, "all_inputs_unchanged": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    args = parser.parse_args()
    project = args.project_root.resolve(strict=True)
    destination = project / "outputs/reliability_decision_exp012_bundle.zip"
    if destination.exists() or destination.with_name(destination.name + ".partial").exists():
        raise FileExistsError("An EXP-012 bundle or partial bundle already exists")
    payload, metadata, output_tree = collect(project)
    print(json.dumps(write_bundle(project, payload, metadata, output_tree), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(json.dumps({"status": "failed", "error_type": type(error).__name__, "error": str(error),
                          "note": "Existing inputs/ZIPs were not overwritten. A newly created .partial may remain."}, ensure_ascii=False), file=sys.stderr)
        raise
