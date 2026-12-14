#!/usr/bin/env python3
"""Check the review distribution without loading model files or using a network."""
import hashlib
import json
from pathlib import Path, PurePosixPath
import sys


def main():
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / "artifacts" / "review_files.json").read_text(encoding="utf-8"))
    failures = []
    for name, expected in manifest.items():
        p = PurePosixPath(name)
        if p.is_absolute() or ".." in p.parts or "\\" in name or ":" in name:
            raise ValueError("Unexpected file name")
        file = root.joinpath(*p.parts)
        if not file.resolve().is_relative_to(root) or file.is_symlink() or not file.is_file():
            failures.append(name)
            continue
        digest = hashlib.sha256()
        with file.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            failures.append(name)
    for name in failures:
        print(f"Missing or changed file: {name}", file=sys.stderr)
    print(f"Verified {len(manifest) - len(failures)} of {len(manifest)} review files.")
    return int(bool(failures))


if __name__ == "__main__":
    sys.exit(main())
