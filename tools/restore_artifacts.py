#!/usr/bin/env python3
"""Check or restore local result files without network access or deserialization."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import sys
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]
BLOCK = 1024 * 1024


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(BLOCK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_target(root, relative):
    """Only accept portable paths below the selected root, without filesystem links."""
    require(isinstance(relative, str) and relative, "Missing relative path")
    path = root
    for part in relative.split("/"):
        require(re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", part)
                and not part.endswith(".")
                and not re.fullmatch(r"CON|PRN|AUX|NUL|COM\d|LPT\d", part.split(".")[0], re.I),
                "Invalid path component")
        path = path / part
        try:
            info = path.lstat()
        except FileNotFoundError:
            continue
        require(not stat.S_ISLNK(info.st_mode) and not getattr(info, "st_file_attributes", 0) & 0x400,
                "Links and reparse points are forbidden")
    require(root in path.resolve(strict=False).parents, "Path escapes selected root")
    return path


def digest_ok(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value)


def size_ok(value):
    return type(value) is int and value >= 0


def totals(files, assets):
    sizes = {item["sha256"]: item["bytes"] for item in files}
    return dict(logical_file_count=len(files), unique_objects=len(sizes),
                logical_bytes=sum(item["bytes"] for item in files),
                unique_object_bytes=sum(sizes.values()),
                archive_bytes=sum(asset["bytes"] for asset in assets))


def load_manifest(path, root):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    files, assets = data["files"], data["assets"]
    require(data["version"] == 2 and isinstance(files, list) and files
            and isinstance(assets, list) and assets, "Invalid manifest")
    names, objects, destinations = set(), set(), set()
    index = {}
    for asset in assets:
        name, digests = asset["name"], asset["objects"]
        require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*\.tar\.gz", name)
                and name.casefold() not in names, "Invalid or duplicate archive name")
        names.add(name.casefold())
        require(size_ok(asset["bytes"]) and digest_ok(asset["sha256"]), "Invalid archive metadata")
        require(isinstance(digests, list) and digests and all(map(digest_ok, digests))
                and len(set(digests)) == len(digests) and objects.isdisjoint(digests),
                "Invalid or duplicate object")
        objects.update(digests)
        index[name] = {}
        for digest, size in asset.get("verify_only", {}).items():
            require(digest in digests and size_ok(size), "Invalid verification-only object")
            index[name][digest] = (size, [])
    for item in files:
        relative, digest, size = item["path"], item["sha256"], item["bytes"]
        target = safe_target(root, relative)
        require(relative.startswith(("server_project/experiments/", "server_project/outputs/"))
                and target.suffix in {".npy", ".npz", ".pt"}, "Invalid result path")
        require(relative.casefold() not in destinations, "Duplicate result path")
        destinations.add(relative.casefold())
        require(digest_ok(digest) and size_ok(size) and item["object"] == "objects/" + digest,
                "Invalid result metadata")
        mapping = index[item["asset"]]
        if digest in mapping:
            require(mapping[digest][0] == size and mapping[digest][1], "Conflicting object metadata")
        mapping.setdefault(digest, (size, []))[1].append(item)
    for asset in assets:
        require(set(asset["objects"]) == set(index[asset["name"]]), "Archive mapping mismatch")
    require(all(data[k] == v for k, v in totals(files, assets).items()), "Inconsistent manifest totals")
    return data, index


def matches(path, item):
    return path.is_file() and path.stat().st_size == item["bytes"] and sha256(path) == item["sha256"]


def missing_files(root, files):
    missing = set()
    for item in files:
        path = safe_target(root, item["path"])
        if not path.exists():
            missing.add(item["path"])
        else:
            require(matches(path, item), "Conflicting file " + item["path"])
    return missing


def install(stream, root, item):
    """Publish a verified file atomically without overwriting an existing destination."""
    dest = safe_target(root, item["path"])
    dest.parent.mkdir(parents=True, exist_ok=True)
    safe_target(root, item["path"])
    fd, name = tempfile.mkstemp(dir=dest.parent, prefix=".restore-")
    try:
        with os.fdopen(fd, "wb") as output:
            stream.seek(0)
            shutil.copyfileobj(stream, output, BLOCK)
        require(matches(Path(name), item), "Copy verification failed")
        safe_target(root, item["path"])
        os.link(name, dest)
    finally:
        Path(name).unlink(missing_ok=True)


def check_archive(path, asset, mapping, root=None, missing=()):
    """Hash every member. Only requested objects can enter a staging file."""
    require(matches(path, asset), "Archive missing or corrupt " + asset["name"])
    seen = set()
    with tarfile.open(path, "r|gz") as archive:
        for member in archive:
            require(member.type in (tarfile.REGTYPE, tarfile.AREGTYPE) and member.sparse is None
                    and re.fullmatch(r"objects/[0-9a-f]{64}", member.name), "Unexpected tar member")
            key = member.name[8:]
            require(key in mapping and key not in seen, "Unknown or duplicate tar member")
            seen.add(key)
            size, targets = mapping[key]
            require(member.size == size, "Member size mismatch")
            selected = [item for item in targets if item["path"] in missing]
            digest = hashlib.sha256()
            count = 0
            with archive.extractfile(member) as source:
                stage = None
                try:
                    if selected:
                        stage = tempfile.TemporaryFile(dir=root)
                    for block in iter(lambda: source.read(BLOCK), b""):
                        count += len(block)
                        require(count <= size, "Oversized member")
                        digest.update(block)
                        if stage:
                            stage.write(block)
                    require(count == size and digest.hexdigest() == key, "Member checksum mismatch")
                    for item in selected:
                        install(stage, root, item)
                finally:
                    if stage:
                        stage.close()
    require(seen == set(mapping), "Missing archive member")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--cache-dir", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verify-only", action="store_true", help="Check installed files")
    mode.add_argument("--check-archives", action="store_true", help="Check all archives without writing")
    mode.add_argument("--from-cache", action="store_true", help="Install missing results from local archives")
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    require(root.is_dir(), "Expected a project directory")
    data, index = load_manifest(args.manifest or root / "artifacts/manifest.json", root)
    files = data["files"]
    if args.verify_only:
        count = len(missing_files(root, files))
        print(json.dumps(dict(verified=len(files) - count, missing=count)))
        return int(bool(count))
    missing = set() if args.check_archives else missing_files(root, files)
    cache = (args.cache_dir or root / "artifacts/cache").resolve()
    used = 0
    for asset in data["assets"]:
        mapping = index[asset["name"]]
        if args.check_archives or any(f["path"] in missing for _, rows in mapping.values() for f in rows):
            check_archive(safe_target(cache, asset["name"]), asset, mapping, root, missing)
            used += 1
    if args.from_cache:
        require(not missing_files(root, files), "Incomplete restore")
    print(json.dumps(dict(archives_verified=used, restored=len(missing))))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, TypeError, AttributeError, EOFError, tarfile.TarError) as exc:
        sys.exit("Artifact check failed. " + str(exc))
