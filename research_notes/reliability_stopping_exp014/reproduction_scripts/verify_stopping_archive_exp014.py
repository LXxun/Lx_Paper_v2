#!/usr/bin/env python3
"""Verify the EXP-014 server receipt and safely unpack its immutable bundle.

Existing snapshot files are only reused after matching their declared hashes;
nothing is overwritten. A mismatch stops before extraction. The source receipt
and optional report preview are read-only. Standard library only.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import sys
import zipfile

VERSION = "verify_stopping_archive_exp014_v1"
BUNDLE_VERSION = "stopping_exp014_bundle_v1"
REPORT_PREFIX = "outputs/reliability_stopping_exp014/report/"
MANIFEST_NAME = "bundle_manifest.json"
CHUNK = 1024 ** 2
RESERVED = {"CON", "PRN", "AUX", "NUL"} | {f"{prefix}{number}" for prefix in ("COM", "LPT") for number in range(1, 10)}


def digest_file(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def digest_stream(handle, expected_size=None):
    digest, size = hashlib.sha256(), 0
    for block in iter(lambda: handle.read(CHUNK), b""):
        size += len(block)
        if expected_size is not None and size > expected_size:
            raise ValueError("Member expands beyond its declared byte count")
        digest.update(block)
    return digest.hexdigest(), size


def valid_hash(value):
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-fA-F]{64}", value) is None:
        raise ValueError("Expected a SHA256 hexadecimal digest")
    return value.lower()


def valid_bytes(value):
    if type(value) is not int or value < 0:
        raise ValueError("Expected a nonnegative integer byte count")
    return value


def safe_relative(name):
    if not isinstance(name, str) or not name or "\\" in name or ":" in name or "\x00" in name:
        raise ValueError("Unsafe archive member name: " + repr(name))
    relative = PurePosixPath(name)
    if relative.is_absolute() or relative.as_posix() != name or any(part in ("", ".", "..") for part in relative.parts):
        raise ValueError("Noncanonical or escaping archive member: " + name)
    for part in relative.parts:
        if part[-1:] in (".", " ") or part.split(".", 1)[0].upper() in RESERVED:
            raise ValueError("Unsafe Windows path component: " + name)
        if any(ord(character) < 32 or character in '<>"|?*' for character in part):
            raise ValueError("Unsupported Windows path component: " + name)
    return relative


def is_link(path):
    return path.is_symlink() or bool(getattr(path, "is_junction", lambda: False)())


def register_case_prefixes(name, prefixes):
    """Reject directory spelling aliases before Windows can merge them."""
    parts = safe_relative(name).parts
    for index in range(1, len(parts) + 1):
        prefix = "/".join(parts[:index])
        previous = prefixes.setdefault(prefix.casefold(), prefix)
        if previous != prefix:
            raise ValueError("Case-insensitive directory/member alias: " + prefix)


def no_link_ancestors(path):
    path = Path(os.path.abspath(path))
    for ancestor in [*reversed(path.parents), path]:
        if is_link(ancestor):
            raise ValueError("Snapshot/preview path traverses a symbolic link or junction: " + str(ancestor))
    return path


def inventory(folder):
    """List regular files only, refusing links and Windows path aliases."""
    folder = no_link_ancestors(folder)
    if not folder.exists():
        return {}
    if not folder.is_dir():
        raise ValueError("Expected a directory: " + str(folder))
    result, folded, prefixes = {}, set(), {}
    for directory, directories, files in os.walk(folder, followlinks=False):
        for name in directories:
            path = Path(directory) / name
            if is_link(path):
                raise ValueError("Linked directory in snapshot/preview: " + str(path))
            register_case_prefixes(path.relative_to(folder).as_posix(), prefixes)
        for name in files:
            path = Path(directory) / name
            relative = path.relative_to(folder).as_posix()
            register_case_prefixes(relative, prefixes)
            if is_link(path) or not stat.S_ISREG(path.stat().st_mode):
                raise ValueError("Snapshot/preview input is not a regular file: " + str(path))
            if relative.casefold() in folded:
                raise ValueError("Case-insensitive duplicate snapshot path: " + relative)
            folded.add(relative.casefold())
            result[relative] = path
    return result


def member_target(snapshot, name):
    relative = safe_relative(name)
    target = no_link_ancestors(snapshot.joinpath(*relative.parts))
    if not target.resolve().is_relative_to(snapshot.resolve()):
        raise ValueError("Member target escapes the snapshot directory")
    return target


def verify_file(path, digest, size):
    if is_link(path) or not path.is_file() or not stat.S_ISREG(path.stat().st_mode):
        raise ValueError("Expected a regular immutable file: " + str(path))
    if path.stat().st_size != size or digest_file(path) != digest:
        raise ValueError("Existing/extracted file does not match the bundle; not overwritten: " + str(path))


def receipt_expectation(receipt):
    if receipt.get("status") not in ("completed", "passed"):
        raise ValueError("Server/verification receipt is not successful")
    digest = valid_hash(receipt.get("sha256", receipt.get("archive_sha256")))
    size = valid_bytes(receipt.get("bytes", receipt.get("archive_bytes")))
    for key in ("all_payload_members_verified", "all_inputs_unchanged"):
        if key in receipt and receipt[key] is not True:
            raise ValueError("Receipt failed required check: " + key)
    return digest, size


def validate_manifest(bundle, receipt):
    infos = bundle.infolist()
    names = [info.filename for info in infos]
    if len(names) != len(set(names)) or len(names) != len(set(name.casefold() for name in names)):
        raise ValueError("ZIP contains duplicate or case-alias member names")
    prefixes = {}
    for info in infos:
        register_case_prefixes(info.filename, prefixes)
        file_type = stat.S_IFMT(info.external_attr >> 16)
        if info.is_dir() or file_type not in (0, stat.S_IFREG) or info.flag_bits & 1:
            raise ValueError("ZIP member is a directory, link, special file or encrypted: " + info.filename)
    if MANIFEST_NAME not in names:
        raise ValueError("ZIP has no root bundle manifest")
    encoded = bundle.read(MANIFEST_NAME)
    manifest = json.loads(encoded.decode("utf-8"))
    if manifest.get("version") != BUNDLE_VERSION:
        raise ValueError("Not an EXP-014 bundle of the expected version")
    rows = manifest["files"]
    if not isinstance(rows, list) or manifest["file_count"] != len(rows):
        raise ValueError("Bundle payload count differs from its manifest")
    root = PurePosixPath(manifest["project_root"])
    if not root.is_absolute() or ".." in root.parts:
        raise ValueError("Invalid server project root in manifest")
    expected = {}
    for row in rows:
        name = row["archive_path"]
        relative = safe_relative(name)
        if name == MANIFEST_NAME or name in expected:
            raise ValueError("Duplicate/reserved manifest payload member")
        if row["server_path"] != (root / relative).as_posix():
            raise ValueError("Server provenance path does not match its archive-relative path: " + name)
        expected[name] = {"sha256": valid_hash(row["sha256"]), "bytes": valid_bytes(row["bytes"])}
    if len(expected) != len({name.casefold() for name in expected}):
        raise ValueError("Manifest paths collide on a case-insensitive filesystem")
    expected[MANIFEST_NAME] = {"sha256": hashlib.sha256(encoded).hexdigest(), "bytes": len(encoded)}
    if set(names) != set(expected) or len(names) != len(rows) + 1:
        raise ValueError("ZIP member list is not exactly the complete manifest payload")
    # No file can simultaneously be a parent directory of another member.
    folded = {name.casefold() for name in expected}
    for name in expected:
        if any(parent.as_posix().casefold() in folded for parent in PurePosixPath(name).parents if parent.as_posix() != "."):
            raise ValueError("A manifest file is used as another member's parent directory")
    total_bytes = sum(row["bytes"] for row in rows)
    if manifest["payload_bytes"] != total_bytes:
        raise ValueError("Manifest payload byte total differs from member totals")
    if "payload_files" in receipt and receipt["payload_files"] != len(rows):
        raise ValueError("Server receipt payload count differs from ZIP")
    if "zip_members" in receipt and receipt["zip_members"] != len(names):
        raise ValueError("Server receipt member count differs from ZIP")
    for info in infos:
        if info.file_size != expected[info.filename]["bytes"]:
            raise ValueError("ZIP metadata and manifest byte counts differ: " + info.filename)
    return manifest, expected


def verify_preview(preview, expected, snapshot):
    files = inventory(preview)
    report = {name[len(REPORT_PREFIX):]: item for name, item in expected.items() if name.startswith(REPORT_PREFIX)}
    if not report or set(files) != set(report):
        raise ValueError("Report preview file list differs from the archived report")
    for name, path in files.items():
        item = report[name]
        verify_file(path, item["sha256"], item["bytes"])
        verify_file(member_target(snapshot, REPORT_PREFIX + name), item["sha256"], item["bytes"])
    return {"path": str(preview), "files": len(files), "all_preview_files_identical_to_snapshot_report": True}


def verify_and_extract(archive, receipt_path, snapshot, preview=None):
    archive, receipt_path = Path(archive).resolve(strict=True), Path(receipt_path).resolve(strict=True)
    snapshot = no_link_ancestors(snapshot)
    if archive.is_relative_to(snapshot) or receipt_path.is_relative_to(snapshot):
        raise ValueError("Archive and server receipt must remain outside the snapshot")
    if preview is not None:
        preview = no_link_ancestors(preview)
        if not preview.is_dir() or preview.is_relative_to(snapshot) or snapshot.is_relative_to(preview):
            raise ValueError("Existing report preview must be disjoint from the snapshot")
    receipt_bytes = receipt_path.read_bytes()
    receipt_sha = hashlib.sha256(receipt_bytes).hexdigest()
    receipt = json.loads(receipt_bytes.decode("utf-8-sig"))
    expected_archive_sha, expected_archive_bytes = receipt_expectation(receipt)
    if archive.stat().st_size != expected_archive_bytes or digest_file(archive) != expected_archive_sha:
        raise ValueError("Downloaded archive SHA256/byte count differs from the supplied server receipt")
    with zipfile.ZipFile(archive, "r") as bundle:
        manifest, expected = validate_manifest(bundle, receipt)
        # Verify all ZIP bytes and all existing local files before any writes.
        for name, item in expected.items():
            with bundle.open(name) as member:
                digest, size = digest_stream(member, item["bytes"])
            if digest != item["sha256"] or size != item["bytes"]:
                raise ValueError("ZIP member SHA256/byte count mismatch: " + name)
        existing = inventory(snapshot)
        if not set(existing).issubset(expected):
            raise ValueError("Existing snapshot contains unexpected files: " + repr(sorted(set(existing) - set(expected))))
        for name, path in existing.items():
            verify_file(path, expected[name]["sha256"], expected[name]["bytes"])
        # Check all target names before writing, including existing empty dirs.
        for name in expected:
            target = member_target(snapshot, name)
            if target.exists() and not target.is_file():
                raise ValueError("Snapshot member target is already a directory: " + str(target))
        snapshot.mkdir(parents=True, exist_ok=True)
        created = 0
        for name, item in expected.items():
            target = member_target(snapshot, name)
            if target.exists():
                verify_file(target, item["sha256"], item["bytes"])
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            target = member_target(snapshot, name)
            digest, size = hashlib.sha256(), 0
            with bundle.open(name) as source, target.open("xb") as destination:
                for block in iter(lambda: source.read(CHUNK), b""):
                    destination.write(block)
                    digest.update(block)
                    size += len(block)
                    if size > item["bytes"]:
                        raise RuntimeError("Member expanded beyond verified size while extracting")
            if digest.hexdigest() != item["sha256"] or size != item["bytes"]:
                raise RuntimeError("Extracted byte stream differs from preverified bundle member: " + name)
            created += 1
    extracted = inventory(snapshot)
    if set(extracted) != set(expected):
        raise RuntimeError("Final snapshot file list differs from the complete bundle")
    for name, path in extracted.items():
        verify_file(path, expected[name]["sha256"], expected[name]["bytes"])
    preview_result = verify_preview(preview, expected, snapshot) if preview is not None else None
    if digest_file(archive) != expected_archive_sha or archive.stat().st_size != expected_archive_bytes:
        raise RuntimeError("Archive changed during verification/extraction")
    if receipt_path.read_bytes() != receipt_bytes:
        raise RuntimeError("The server receipt changed during verification/extraction")
    return {"status": "passed", "version": VERSION, "verified_utc": datetime.now(timezone.utc).isoformat(),
        "archive": str(archive), "archive_sha256": expected_archive_sha, "archive_bytes": expected_archive_bytes,
        "server_receipt": str(receipt_path), "server_receipt_sha256": receipt_sha, "snapshot_dir": str(snapshot),
        "bundle_manifest_sha256": expected[MANIFEST_NAME]["sha256"], "payload_files": manifest["file_count"],
        "snapshot_files_including_manifest": len(expected), "reused_existing_files": len(existing), "newly_extracted_files": created,
        "all_zip_and_extracted_payload_hashes_verified": True, "all_archive_paths_verified_safe": True,
        "archive_and_server_receipt_unchanged": True, "existing_snapshot_files_overwritten": 0,
        "report_preview": preview_result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--receipt", required=True, type=Path, help="Read-only server packaging receipt JSON")
    parser.add_argument("--snapshot-dir", required=True, type=Path)
    parser.add_argument("--report-preview", type=Path)
    parser.add_argument("--verification-output", type=Path, help="Optional NEW JSON output outside snapshot/preview; never overwrite")
    args = parser.parse_args()
    output = None
    if args.verification_output is not None:
        output = no_link_ancestors(args.verification_output)
        snapshot = no_link_ancestors(args.snapshot_dir)
        if output.exists() or output.is_relative_to(snapshot):
            raise ValueError("Verification output must be a new file outside the snapshot")
        if args.report_preview and output.is_relative_to(no_link_ancestors(args.report_preview)):
            raise ValueError("Verification output must be outside the report preview")
    result = verify_and_extract(args.archive, args.receipt, args.snapshot_dir, args.report_preview)
    encoded = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        no_link_ancestors(output)
        with output.open("x", encoding="utf-8") as handle:
            handle.write(encoded)
    print(encoded, end="", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(json.dumps({"status": "failed", "error_type": type(error).__name__, "error": str(error),
            "note": "No existing snapshot file or receipt was overwritten; inspect any newly extracted partial file before retrying."}, ensure_ascii=False), file=sys.stderr)
        raise
