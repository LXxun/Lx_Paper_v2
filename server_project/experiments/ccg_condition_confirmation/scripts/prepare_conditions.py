#!/usr/bin/env python3
"""COND-001 independent source/window audit and native-unit cohort preparation.

No fitting, scaling, scoring, or label-dependent feature construction occurs here.
Run only on the authorized server. All pre-existing products remain unchanged.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import numpy as np

CONDITIONS = {"mode1_mag50": (1, 50), "mode2_mag100": (2, 100)}
PREFIX = Path("/home/ubuntu/lx_project")


def require(value, message):
    if not bool(value):
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def records(path):
    return [json.loads(row) for row in Path(path).read_text(encoding="utf-8-sig").splitlines() if row.strip()]


def load(path):
    with np.load(path, allow_pickle=False) as item:
        return {key: item[key].copy() for key in item.files}


def write_json(path, obj):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(obj, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def identity(row):
    return int(row["fault_id"]), int(row["run_id"]), int(row["seed"]), str(row["source_path"])


def reject_network_exclusion(record):
    """Temporary transport failures must not define which source is eligible."""
    if isinstance(record, dict):
        if "type" in record and "message" in record:
            kind = str(record["type"]).lower()
            message = str(record["message"]).lower()
            require(not any(token in kind for token in ("httperror", "urlerror", "timeouterror", "connectionerror", "remotedisconnected", "sslerror")) and
                    not any(token in message for token in ("timed out", "connection reset", "connection refused", "urlopen error", "http error")),
                    "Transient network/transport failure cannot become a metadata source exclusion")
        for value in record.values():
            reject_network_exclusion(value)
    elif isinstance(record, list):
        for value in record:
            reject_network_exclusion(value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, required=True)
    args = parser.parse_args()
    root, project = args.root.resolve(), args.project_root.resolve()
    require(platform.system() == "Linux" and root.is_relative_to(PREFIX) and project.is_relative_to(PREFIX),
            "All numerical data checks run on the authorized lx_project server")
    require(root.name == "ccg_condition_confirmation" and root != project, "Use the dedicated experiment directory")
    inputs = {}

    def bind(path):
        path = Path(path).resolve()
        inputs[str(path)] = sha(path)
        return path

    protocol_path = bind(root / "configs/protocol.json")
    protocol = read(protocol_path)
    require(protocol.get("status") == "frozen", "Protocol must be frozen before process-value extraction/evaluation")
    selection_binding = protocol.get("condition_selection_sha256", {})
    require(set(selection_binding) == set(CONDITIONS), "Protocol must bind both and only the two prespecified selections")
    audit = read(bind(root / "data/audit_report.json"))
    context = read(bind(root / "data/audit_context.json"))
    require(audit["status"] == "READY_FOR_PROTOCOL_FREEZE", "Metadata-only source audit is not ready")
    require(audit["processdata_values_read"] is False and audit["selection_uses_window_completeness"] is False,
            "Selection must precede reading values and considering window eligibility")
    require(context["per_class"] == 20, "Twenty source runs per fault must be selected before exclusions")
    authorization = read(bind(root / "data/extraction_authorization.json"))
    require(authorization["protocol_sha256"] == sha(protocol_path), "Extraction was not bound to current frozen protocol")
    require(authorization["selection_hashes"] == selection_binding, "Extraction selection binding differs")
    require(authorization["model_parameters_fitted_or_updated"] is False and authorization["window_eligibility_replenishment"] is False,
            "Unexpected fitting or window replenishment")
    alignment = protocol["window_alignment"]
    require(alignment["allowed_time_origins_hours"] == [0, .05] and alignment["sampling_interval_hours"] == .05 and
            alignment["start_hour"] == 30 and alignment["end_hour_exclusive"] == 35 and
            alignment["time_points"] == 100 and alignment["grid_absolute_tolerance"] == 1e-8,
            "Physical window/alignment protocol differs")
    window_path = Path(alignment["extractor_path"])
    if not window_path.is_absolute():
        window_path = root / window_path
    window_script = bind(window_path)
    require(window_script == (root / "scripts/extract_aligned_windows.py").resolve(), "Unexpected aligned-window extractor path")
    metadata_script = bind(root / "scripts/extract_conditions.py")
    require(sha(window_script) == alignment["extractor_sha256"] == authorization["window_extractor_sha256"] == authorization["extractor_sha256"],
            "Timestamp-aligned extractor is not bound to the active protocol and extraction authorization")
    require(sha(metadata_script) == alignment["metadata_extractor_sha256"] == authorization["metadata_extractor_sha256"] == context["extractor_sha256"],
            "Original metadata extractor/selection implementation changed")
    require(authorization["audit_context_sha256"] == sha(root / "data/audit_context.json"), "Original metadata context binding differs")
    require(authorization["previous_protocol_sha256"] == protocol["previous_protocol_sha256"] and
            authorization["time_alignment_uses_timestamps_only"] is True,
            "Timestamp correction is not linked to the original frozen protocol")
    extracted = read(bind(root / "data/extraction_complete.json"))
    require(extracted["status"] == "COMPLETE" and extracted["new_model_fit"] is False, "Extraction has not completed without fitting")
    require(extracted["window_extractor_sha256"] == sha(window_script) and
            extracted["metadata_extractor_sha256"] == sha(metadata_script) and
            extracted["protocol_sha256"] == sha(protocol_path) and extracted["time_alignment_uses_timestamps_only"] is True,
            "Completed extraction does not match the aligned-window implementation/protocol")

    old_paths = sorted((project / "data/tep").rglob("run_manifest.jsonl"))
    fresh = project / "experiments/direct_gain_stability_trajectory/data/fresh_source/run_manifest.jsonl"
    require(fresh.is_file(), "Missing DGR-004 Run141-160 source manifest")
    old_paths.append(fresh)
    require(len(old_paths) == 6 and len(set(old_paths)) == 6,
            "Expected all six frozen old source manifests, including DGR-004 fresh")
    prior = context["previous_sources"]
    frozen_old = {str(Path(item["path"]).resolve()): item for item in prior["manifests"]}
    require(set(frozen_old) == {str(path.resolve()) for path in old_paths}, "Old source inventory changed since metadata audit")
    old_seeds, old_inventory, original_labels = set(), [], None
    for path in old_paths:
        bind(path)
        rec = records(path)
        prior_item = frozen_old[str(path.resolve())]
        require(sha(path) == prior_item["sha256"] and len(rec) == prior_item["records"], "Frozen old manifest changed")
        for row in rec:
            old_seeds.add(int(row["seed"]))  # Includes excluded/previously requested sources.
            labels = row.get("measurement_labels")
            if labels is not None:
                require(len(labels) == 41, "Old channel dimension is not 41")
                if original_labels is None:
                    original_labels = labels
                require(labels == original_labels, "Old source channel labels differ")
        old_inventory.append({"path": str(path), "sha256": sha(path), "records": len(rec)})
    require(original_labels is not None and original_labels == prior["original_measurement_labels"],
            "Original input channel order cannot be verified")
    require(len(old_seeds) == prior["unique_numeric_seeds"], "Historical seed union differs from metadata audit")
    bank_path = bind(project / "outputs/reliability_v1/reference_bank.npz")
    require(sha(bank_path) == prior["frozen_reference_bank_sha256"], "Frozen diagnosis/reference bank changed")
    bank = load(bank_path)
    require(bank["means"].shape == (28, 41) and bank["variances"].shape == (28, 41), "Frozen class/channel dimensions differ")
    require(bank["scaler_mean"].shape == (41,) and bank["scaler_scale"].shape == (41,) and
            np.isfinite(bank["scaler_scale"]).all() and (bank["scaler_scale"] > 0).all(), "Frozen scaler is invalid")

    prepared, reports, selected_sets = {}, {}, {}
    for name, (mode, magnitude) in CONDITIONS.items():
        directory = root / "data" / name
        selection_path = bind(directory / "selection_manifest.jsonl")
        require(sha(selection_path) == selection_binding[name] == audit["conditions"][name]["selection_manifest_sha256"],
                f"Selection protocol/hash mismatch: {name}")
        selection = records(selection_path)
        inventory = records(bind(directory / "inventory_manifest.jsonl"))
        key_path = bind(directory / "run_key_inventory.json")
        key_inventory = read(key_path)
        require(sorted(int(item["fault_id"]) for item in key_inventory) == list(range(1, 29)),
                "Run-key inventory must contain exactly the 28 prespecified fault classes")
        metadata_summary = read(bind(directory / "audit_summary.json"))
        require(metadata_summary == audit["conditions"][name], "Metadata summaries differ")
        require(sha(key_path) == metadata_summary["run_key_inventory_sha256"], "Run-key inventory hash differs")
        require(sha(directory / "inventory_manifest.jsonl") == metadata_summary["inventory_manifest_sha256"],
                "Readable metadata inventory hash differs")
        technical_path = bind(directory / "metadata_access_exclusions.jsonl")
        require(sha(technical_path) == metadata_summary["metadata_access_exclusions_sha256"],
                "Technical metadata exclusions changed after audit")
        technical_exclusions = records(technical_path)
        reject_network_exclusion(technical_exclusions)
        technical_keys = {(int(r["fault_id"]), int(r["run_id"])) for r in technical_exclusions}
        technical_lookup = {(int(r["fault_id"]), int(r["run_id"])): r for r in technical_exclusions}
        require(len(technical_keys) == len(technical_exclusions) and
                all(r["metadata_status"] == "UNREADABLE_METADATA" and r.get("metadata_error")
                    for r in technical_exclusions), "Malformed/duplicate technical metadata exclusions")
        audited_technical_keys = set()
        direct_probe_summaries = []
        for item in key_inventory:
            observed = sorted((r for r in inventory if r["fault_id"] == item["fault_id"]), key=lambda r: r["run_id"])
            if item.get("enumeration_complete", True):
                prefix = item["run_keys"][:len(observed)]
                require([(r["run_id"], r["source_path"].lstrip('/')) for r in observed] ==
                        [(r["run_id"], r["source_path"].lstrip('/')) for r in prefix],
                        "Inspected metadata are not a complete ascending prefix of enumerated keys")
            else:
                require(item["enumeration_method"] == "direct_ascending_metadata_eligible_RunID_prefix",
                        "Unexpected metadata fallback/selection rule")
                probes = item["direct_probe_records"]
                last = int(item["direct_probe_max_run_id"])
                require(item["direct_probe_upper_bound"] == 200 and 1 <= last <= 200 and
                        [int(p["run_id"]) for p in probes] == list(range(1, last+1)),
                        "Fallback metadata probe coverage must include every RunID1..max without concealed skips")
                readable, unreadable = [], []
                for probe in probes:
                    reject_network_exclusion(probe)
                    require(probe["condition"] == name and int(probe["fault_id"]) == int(item["fault_id"]) and
                            probe["processdata_values_read"] is False, "Probe condition/fault or metadata-only boundary differs")
                    require(len(probe["branch_probes"]) == 2 and
                            {b["termination_branch"] for b in probe["branch_probes"]} ==
                            {"SimulationCompleted", "SimulationStopped"}, "Both termination branches must be probed")
                    require(all(str(b["source_path"]).endswith(f"/Run{int(probe['run_id'])}") for b in probe["branch_probes"]),
                            "Branch probe belongs to another RunID")
                    if probe["metadata_status"] == "READABLE_METADATA":
                        readable.append(probe)
                    else:
                        require(probe["metadata_status"] == "UNREADABLE_METADATA" and probe.get("metadata_error"),
                                "Unreadable metadata must retain a concrete failure record")
                        unreadable.append(probe)
                        key = (int(item["fault_id"]), int(probe["run_id"]))
                        require(key in technical_lookup and technical_lookup[key] == probe,
                                "Unreadable metadata exclusion contents differ from original probe")
                        audited_technical_keys.add(key)
                require([(int(p["run_id"]), str(p["readable_source_path"]).lstrip('/'), int(p["actual_seed"])) for p in readable] ==
                        [(int(r["run_id"]), str(r["source_path"]).lstrip('/'), int(r["seed"])) for r in observed],
                        "Readable probes do not match complete readable metadata inventory")
                require([(int(r["run_id"]), str(r["source_path"]).lstrip('/')) for r in item["run_keys"]] ==
                        [(int(r["run_id"]), str(r["source_path"]).lstrip('/')) for r in observed],
                        "Fallback run-key inventory omitted readable metadata")
                direct_probe_summaries.append({"fault_id": int(item["fault_id"]), "first_run_id": 1,
                    "last_run_id": last, "probes": len(probes), "readable": len(readable),
                    "unreadable": len(unreadable), "upper_bound": 200})
        require(audited_technical_keys == technical_keys, "Technical exclusion table differs from complete probe records")
        require(len(selection) == 560, "Prespecified source request must contain 28 x 20 records")
        require(len(set(map(identity, selection))) == 560, "Duplicate selected record")
        within, reconstructed = set(), []
        for fault in range(1, 29):
            chosen = []
            for row in sorted((r for r in inventory if int(r["fault_id"]) == fault), key=lambda r: int(r["run_id"])):
                seed = int(row["seed"])
                if seed not in old_seeds and seed not in within and len(chosen) < 20:
                    chosen.append(row)
                    within.add(seed)
            require(len(chosen) == 20, f"Insufficient source-disjoint selected records in {name}, class {fault}")
            reconstructed.extend(chosen)
        require(list(map(identity, reconstructed)) == list(map(identity, selection)),
                "Selection is not the first 20 metadata-readable/source-disjoint ascending RunIDs per class before window checks")
        selected_sets[name] = {int(r["seed"]) for r in selection}
        require(len(selected_sets[name]) == 560 and not (selected_sets[name] & old_seeds), "Selected seed leakage or duplicates")
        rec = records(bind(directory / "run_manifest.jsonl"))
        require(list(map(identity, rec)) == list(map(identity, selection)), "Extraction changed selection order or replenished records")
        summary = read(bind(directory / "extraction_summary.json"))
        require(summary == extracted["conditions"][name], "Extraction summaries disagree")
        require(sha(directory / "run_manifest.jsonl") == summary["run_manifest_sha256"], "Run manifest hash mismatch")
        raw_path = bind(directory / "baseline_arrays.npz")
        require(sha(raw_path) == summary["baseline_arrays_sha256"], "Native cohort array hash mismatch")
        raw = load(raw_path)
        require(set(raw) == {"Xnative", "y", "seed", "run_id", "fault_id"}, "Unexpected extracted array schema")
        included, excluded, means = [], [], []
        for row in rec:
            require(int(row["mode"]) == mode and int(row["magnitude_percent"]) == magnitude and
                    row["fault_magnitude_onset_metadata_match"] is True, "Source condition/fault metadata differ")
            expected_idv = np.zeros((3, 28)); expected_idv[1, int(row["fault_id"])-1] = magnitude/100
            expected_idv[2, int(row["fault_id"])-1] = 30
            require(np.array_equal(np.asarray(row["idv_init_reference_only"]), expected_idv), "Fault injection metadata do not match condition")
            require(row["selection_manifest_sha256"] == selection_binding[name], "Row lost frozen selection binding")
            require(row["window_extractor_sha256"] == sha(window_script) and row["window_protocol_sha256"] == sha(protocol_path) and
                    row["timestamp_grid_absolute_tolerance"] == 1e-8, "Row lost aligned-window implementation/protocol binding")
            require(row["measurement_labels"] == original_labels and row["measurement_column_indices_zero_based"] == list(range(1, 42)),
                    "Input measurement labels/order differ from frozen diagnosis model")
            require(row["fixed_window_hours"] == [30.0, 35.0] and row["fixed_window_end_exclusive"] is True and
                    row["time_alignment_uses_timestamps_only"] is True, "Physical window or timestamp-only alignment changed")
            origin, sampling = float(row["source_time_origin_hours"]), float(row["sampling_interval_hours"])
            require(np.isfinite(origin) and np.isfinite(sampling) and
                    min(abs(origin), abs(origin-.05)) <= 1e-8 and abs(sampling-.05) <= 1e-8,
                    "Source timestamp origin or sampling interval is outside the frozen alignment rule")
            first_times = np.asarray(row["source_initial_time_values_hours"], dtype=float)
            require(first_times.shape == (2,) and np.isfinite(first_times).all() and
                    abs(first_times[0]-origin) <= 1e-8 and abs((first_times[1]-first_times[0])-sampling) <= 1e-8,
                    "Source time-origin/sampling record disagrees with the first two source timestamps")
            start = int(round((30-origin)/.05))
            expected_interval = [start, start+100]
            require(expected_interval in ([600, 700], [599, 699]) and
                    row["raw_row_interval_zero_based"] == row["actual_raw_row_interval_zero_based"] == expected_interval,
                    "Actual row interval does not implement fixed physical [30,35) h")
            if row["status"] != "included":
                require(row["status"] == "excluded" and row.get("reason") in
                        ("run_ended_before_complete_fixed_window", "fixed_timestamp_grid_mismatch", "nonfinite_fixed_window_values"),
                        "Unprespecified source exclusion")
                excluded.append(row)
                continue
            npz_path = (directory / row["npz_file"]).resolve()
            require(npz_path.is_relative_to(directory.resolve()), "Raw window path escapes condition directory")
            bind(npz_path)
            require(sha(npz_path) == row["npz_sha256"], "Raw window hash mismatch")
            window = load(npz_path)
            require(window["measurements"].shape == (100, 41) and np.isfinite(window["measurements"]).all(), "Invalid fixed window measurements")
            require(window["time_hours"].shape == (100,) and
                    np.allclose(window["time_hours"], np.arange(600, 700)*.05, atol=1e-8, rtol=0), "Timestamp grid mismatch")
            require(hashlib.sha256(window["measurements"].tobytes()).hexdigest() == row["measurements_float64_c_order_sha256"],
                    "Raw measurement byte fingerprint mismatch")
            mean = window["measurements"].mean(axis=0)
            np.testing.assert_array_equal(mean, window["mean_measurements"])
            means.append(mean); included.append(row)
        n = len(included)
        require(n > 0 and n + len(excluded) == 560 and n == summary["included"], "Missing/extra selected source records")
        require(raw["Xnative"].shape == (n, 41) and np.isfinite(raw["Xnative"]).all(), "Invalid native-unit model input")
        np.testing.assert_array_equal(raw["Xnative"], np.stack(means))
        for key in ("seed", "run_id", "fault_id"):
            require(raw[key].shape == (n,) and np.array_equal(raw[key], np.asarray([r[key] for r in included], dtype=np.int64)),
                    f"Native array/source manifest identity mismatch: {key}")
        np.testing.assert_array_equal(raw["y"], raw["fault_id"]-1)
        require(np.array_equal(np.unique(raw["y"]), np.arange(28)), "A fault class has no retained fixed window; do not change the endpoint")
        class_counts = np.bincount(raw["y"], minlength=28)
        require(class_counts.tolist() == summary["class_counts"], "Extraction class counts differ")
        prepared[name] = {"nativeX": raw["Xnative"], **{key: raw[key] for key in ("y", "seed", "run_id", "fault_id")}}
        reports[name] = {"status": "PASS", "condition": name, "mode": mode, "magnitude_percent": magnitude,
            "selected": 560, "included": n, "excluded_count": len(excluded), "excluded_records": excluded,
            "class_counts": class_counts.tolist(), "old_numeric_seed_overlap": 0,
            "technical_metadata_exclusions": technical_exclusions,
            "direct_metadata_probe_coverage": direct_probe_summaries,
            "technical_metadata_exclusions_not_counted_as_selected_window_exclusions": True,
            "all_six_old_manifests_including_excluded_sources_checked": old_inventory,
            "first_20_source_disjoint_run_ids_reconstructed_before_window_filtering": True,
            "source_selection_rule": "First 20 metadata-readable, historical-seed-disjoint and within-condition seed-unique records in ascending RunID per fault, before window eligibility; all fallback probes1..max<=200 retained",
            "selected_run_ids_by_fault": {str(f): [r["run_id"] for r in selection if r["fault_id"] == f] for f in range(1, 29)},
            "included_run_ids_by_fault": {str(f): [r["run_id"] for r in included if r["fault_id"] == f] for f in range(1, 29)},
            "selection_manifest_sha256": selection_binding[name], "protocol_sha256": sha(protocol_path),
            "window": {"hours": [30, 35], "end_exclusive": True, "time_points": 100,
                       "sampling_interval_hours": .05, "time_grid_hours": "30.00,30.05,...,34.95",
                       "timestamp_alignment_only": True,
                       "rows_zero_based_by_source_origin": {"0.0": [600, 700], "0.05": [599, 699]},
                       "actual_selected_row_interval_counts": {str(interval): sum(r["actual_raw_row_interval_zero_based"] == interval for r in rec)
                           for interval in ([600, 700], [599, 699])}},
            "measurement_labels": original_labels, "native_means_recomputed_from_all_retained_windows": True,
            "frozen_bank_sha256": sha(bank_path), "model_fits": 0, "scaler_fits": 0,
            "standardization": "Not applied here; evaluator must reuse the original training-bank mean/scale",
            "meaning": "Previously unevaluated official simulator operating/severity condition with source-disjoint retained seeds; not a new real-world source",
            "window_exclusions_not_replenished": True}
    selected_overlap = sorted(selected_sets["mode1_mag50"] & selected_sets["mode2_mag100"])
    included_overlap = sorted(set(prepared["mode1_mag50"]["seed"].tolist()) & set(prepared["mode2_mag100"]["seed"].tolist()))
    cross_condition = {"selected_seed_overlap_count": len(selected_overlap), "selected_seed_overlap": selected_overlap,
                       "included_seed_overlap_count": len(included_overlap), "included_seed_overlap": included_overlap,
                       "statistical_scope": "Each condition analyzed separately; shared source seeds across conditions are not independent repetitions"}
    bind(Path(__file__))
    require(inputs == {path: sha(path) for path in inputs}, "A frozen input changed during preparation")
    fingerprint = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    for name, arrays in prepared.items():
        out = root / "data" / f"cohort_{name}.npz"
        boundary = root / "data" / f"boundary_{name}.json"
        if out.exists() or boundary.exists():
            require(out.is_file() and boundary.is_file(), "Partial preparation preserved; inspect before retrying")
            existing = read(boundary)
            require(existing["status"] == "PASS" and existing["input_fingerprint"] == fingerprint and
                    existing["cohort_sha256"] == sha(out), "Existing prepared products differ; no overwrite")
            old = load(out)
            require(set(old) == set(arrays) and all(np.array_equal(old[k], v) for k, v in arrays.items()), "Existing cohort differs")
            continue
        with out.open("xb") as stream:
            np.savez_compressed(stream, **arrays)
        reports[name].update(cohort_path=str(out), cohort_sha256=sha(out), input_fingerprint=fingerprint,
                             input_sha256=inputs, cross_condition_seed_audit=cross_condition,
                             created_utc=datetime.now(timezone.utc).isoformat())
        write_json(boundary, reports[name])
    completion = root / "data/preparation_complete.json"
    if not completion.exists():
        write_json(completion, {"status": "PASS", "experiment": "COND-001", "input_fingerprint": fingerprint,
            "cross_condition_seed_audit": cross_condition, "conditions": {name: {
                "cohort_sha256": sha(root / "data" / f"cohort_{name}.npz"),
                "boundary_sha256": sha(root / "data" / f"boundary_{name}.json"),
                "included": len(prepared[name]["y"])} for name in CONDITIONS},
            "command": f"python scripts/prepare_conditions.py --root {root} --project-root {project}"})
    else:
        require(read(completion)["input_fingerprint"] == fingerprint, "Existing preparation completion differs")
    print(json.dumps({"status": "PASS", "output": str(completion), "included": {
        name: len(arrays["y"]) for name, arrays in prepared.items()}, "cross_condition_seed_audit": cross_condition}), flush=True)


if __name__ == "__main__":
    main()
