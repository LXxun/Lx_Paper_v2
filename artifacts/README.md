# Optional local results

The source package includes a manifest and checksums. It omits the binary results and model files. The seven optional local archives may be unavailable. Both tools work entirely offline with Python 3.10 or later and its standard library. They never load a model or deserialize an array.

Run these commands from the project root. Replace 'CACHE' with the directory holding the seven files named in 'SHA256SUMS'. Use a trusted manifest and keep the input directories unchanged while the commands run.

    python tools/restore_artifacts.py --verify-only
    python tools/restore_artifacts.py --check-archives --cache-dir CACHE
    python tools/restore_artifacts.py --from-cache --cache-dir CACHE
    python tools/restore_artifacts.py --verify-only

The first check counts installed files and returns a nonzero exit code if any are absent or differ. The archive check reads every archive and verifies the size and SHA-256 of each archive and each member without installing anything. Restoration uses only archives needed for missing files. It refuses conflicting files, linked destinations and unrecognized archive members. It installs each verified file without overwriting existing results. An interrupted restore can be repeated.

The manifest maps 738 distinct objects to 779 paths under 'server_project/'. Fourteen additional objects have no destination. The 'verify_only' entries specify their hashes and sizes so the reader can validate them in memory and discard their contents. The archives do not replace the raw datasets needed to rerun experiments.

## Create an independent local package

After all results pass verification, choose a new output directory outside the project. The builder reads only the listed files and verifies the new archives. It writes their own manifest and 'SHA256SUMS' alongside them. It omits the 14 unmapped objects.

    python tools/build_release_artifacts.py --output-dir ../local-results
    python tools/restore_artifacts.py --check-archives --manifest ../local-results/manifest.json --cache-dir ../local-results

To restore that package into an existing empty directory, use the new manifest and cache together.

    python tools/restore_artifacts.py --from-cache --root DESTINATION --manifest ../local-results/manifest.json --cache-dir ../local-results
