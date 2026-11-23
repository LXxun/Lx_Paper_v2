# Complete saved results and model artifacts

Git contains the browseable experiment code, configurations, logs, CSV/JSON statistics, figures, and the editable v9 paper. Larger binary prediction, bootstrap, and model artifacts are stored as assets of this same **private repository's Release**, rather than as ordinary Git blobs.

`manifest.json` is the authoritative path map. It records the repository and Release tag, each archive's size and SHA256, and each restored file's original repository-relative destination, size, content hash, and archive object. Identical content is stored once under `objects/<SHA256>` and can restore several recorded paths. `SHA256SUMS` provides the archive checksums separately.

## Restore after cloning

Use Python 3.10 or later. Online downloads require `requests`:

```sh
python -m pip install requests
python tools/restore_artifacts.py
python tools/restore_artifacts.py --verify-only
```

The downloader uses the `GH_TOKEN` environment variable if set. Otherwise it reads the existing GitHub credential through `git credential fill` with interactive prompts disabled. A token needs read access to this private repository and its Releases. To use another environment variable, supply `--token-env VARIABLE_NAME`. Credentials are used in memory, are never written to the repository or cache, and are not printed. Do not place credentials in configuration files, command examples, or Git commits.

Online requests verify that the named GitHub repository is private. Archives are obtained through the GitHub Release asset API; redirects must remain HTTPS on GitHub or GitHub media hosts, and Authorization is removed when the host changes. Archive sizes and SHA256 hashes are checked before restoration.

The default archive cache is `artifacts/cache/`, which is ignored by Git. A different location can be selected with `--cache-dir PATH`. If the archives have already been copied into a cache, restore without network access or credentials:

```sh
python tools/restore_artifacts.py --from-cache --cache-dir /path/to/verified-cache
```

`--verify-only` only reads the manifest and restored files. It makes no network requests and does not create a cache. `--root PATH` selects another destination project root; `--manifest PATH` optionally selects a manifest explicitly. The usual clone workflow needs neither option.

## Preservation and safety

- Existing files with the expected size and SHA256 are left unchanged. A differing existing file causes an error; the tool does not overwrite it.
- Tar members are processed manually as regular content-addressed objects. Symlinks, traversal paths, duplicate objects, and unexpected members are rejected. Existing symlinks or reparse points in destination paths are also rejected.
- Every object and final restored file is verified. Models, NumPy objects, and pickles are never loaded or executed by the restore tool.
- A cache file with the wrong size or hash is refused. Inspect or move that cache file yourself before retrying; the tool does not silently replace it.

## Scope of the uploaded results

Raw datasets and prepared sensor-observation arrays are omitted. Mixed output containers were field-audited: raw or standardized sensor-input fields were removed only from upload copies, while saved probabilities, candidate scores, realized gains, labels, source identifiers, masks, fitted parameters, bootstrap statistics, and seven derived gate descriptors were retained. Retained NumPy entries were checked byte-for-byte against the original results; no experiments or statistics were rerun for packaging.

Read `provenance/local_field_audit.json`, `provenance/local_copy_manifest.json`, and `provenance/DATA_EXCLUSION.md` for the local upload transformations, together with the server-specific audit and package manifests under `provenance/`. Historical experiment manifests describe the untouched originals; upload-specific manifests describe the filtered copies.

Restoring the Release recovers all binary result/model files listed in `manifest.json`. Training or acquisition reruns still require obtaining and preparing the original datasets with the archived scripts. Existing ignored binary files in an author's working copy are not deleted by this workflow.
