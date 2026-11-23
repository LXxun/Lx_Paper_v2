# Local result-field audit and data exclusion

This repository stores experiment code, configurations, saved results, model parameters, and manuscript artifacts. Raw datasets and prepared sensor-input arrays are outside the selected upload scope.

`local_field_audit.json` records each field decision for 175 NPZ containers, one boolean-mask NPY file, and six PyTorch model checkpoints. The eight manuscript ZIP files were inspected and contain no array containers or nested archives. PyTorch checkpoints were inspected through pickle opcodes and storage metadata without unpickling or executing checkpoint code.

Thirty-one NPZ upload copies omit 39 fields named `X`, `raw`, `observed`, `observed_x`, or `observed_values`. Those fields contain raw or standardized sensor observations. Predictions, q/logq, candidate scores, Delta/realized gains, labels, source identifiers, masks, fitted model parameters, bootstrap statistics, and the seven derived gate descriptors are retained. The retained `.npy` entries have exactly the same bytes and SHA256 as the entries in the original containers. No experimental results were recomputed.

Original experimental files remain unchanged. Original upload containers are also preserved outside the Git repository at the workspace-relative path `outputs/github_archive_prep/local_mixed_quarantine/`. `local_copy_manifest.json` links original source hashes to filtered upload hashes and identifies every omitted field.

The filtered artifacts support inspection and reanalysis of saved outputs. Re-running acquisition, training, or preprocessing requires obtaining and preparing the original datasets with the archived code. In particular, a filtered model package no longer contains its complete reference observations. Historical experiment manifests describe the original artifacts; these upload-specific manifests document the packaging transformation.
