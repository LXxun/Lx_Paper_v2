#!/usr/bin/env python3
"""Repackage verified local results into a new directory, using only mapped files."""
import argparse
import gzip
import json
from pathlib import Path
import sys
import tarfile

sys.dont_write_bytecode = True
from restore_artifacts import (ROOT, check_archive, load_manifest, missing_files,
                               require, safe_target, sha256, totals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory outside the project")
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    out = args.output_dir.resolve()
    require(out != root and root not in out.parents and not out.exists(), "Choose a new external directory")
    data, index = load_manifest(args.manifest or root / "artifacts/manifest.json", root)
    files, assets = data["files"], []
    missing = missing_files(root, files)
    require(not missing, f"Missing {len(missing)} required files")
    out.mkdir(parents=True, exist_ok=False)
    for source in data["assets"]:
        mapping = {k: v for k, v in index[source["name"]].items() if v[1]}
        if not mapping:
            continue
        name = f"results-{len(assets)+1:03d}.tar.gz"
        path = out / name
        with path.open("xb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw,
                                                  compresslevel=3, mtime=0) as compressed:
            with tarfile.open(fileobj=compressed, mode="w|", format=tarfile.USTAR_FORMAT) as archive:
                for digest, (size, rows) in sorted(mapping.items()):
                    info = tarfile.TarInfo("objects/" + digest)
                    info.size = size
                    with safe_target(root, rows[0]["path"]).open("rb") as stream:
                        archive.addfile(info, stream)
                    for row in rows:
                        row["asset"] = name
        asset = dict(name=name, sha256=sha256(path), bytes=path.stat().st_size, objects=sorted(mapping))
        check_archive(path, asset, mapping)
        assets.append(asset)
    counts = totals(files, assets)
    result = dict(version=2, files=files, assets=assets, **counts)
    with (out / "manifest.json").open("x", encoding="utf-8", newline="\n") as target:
        json.dump(result, target, indent=2)
        target.write("\n")
    with (out / "SHA256SUMS").open("x", encoding="ascii", newline="\n") as target:
        for asset in assets:
            target.write(f"{asset['sha256']}  {asset['name']}\n")
    print(json.dumps(dict(archives=len(assets), **counts)))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, AttributeError, EOFError, tarfile.TarError) as exc:
        sys.exit("Packaging failed. " + str(exc))
