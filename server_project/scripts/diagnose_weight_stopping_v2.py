#!/usr/bin/env python3
"""Read-only, shared-state diagnosis of the frozen v2 gate stopping behavior.

Replays confirmation_v2 gate paths. q and gate always score the SAME observed
state and SAME H; labels and unread values enter only the post-action outcome
check. Fits nothing, changes no threshold, and does not evaluate a new policy.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np

import reliability_core as core
import reliability_weight_core as weight

VERSION = "weight_stopping_shared_state_diagnosis_v2"
STEPS = 16


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 ** 2), b""):
            digest.update(block)
    return digest.hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


class Sources:
    def __init__(self):
        self.files = {}

    def add(self, path):
        path = Path(path).resolve()
        entry = {"path": str(path), "bytes": path.stat().st_size, "sha256": sha(path)}
        if str(path) in self.files and self.files[str(path)] != entry:
            raise RuntimeError("Read-only source changed: " + str(path))
        self.files[str(path)] = entry
        return path

    def json(self, path):
        return json.loads(self.add(path).read_text(encoding="utf-8"))

    def npz(self, path):
        with np.load(self.add(path), allow_pickle=False) as z:
            return {key: z[key].copy() for key in z.files}

    def verify(self):
        for path in list(self.files):
            self.add(path)


def check(actual, expected, name, errors, atol=1e-9):
    actual, expected = np.asarray(actual), np.asarray(expected)
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=atol, err_msg=name)
    error = float(np.max(np.abs(actual - expected))) if actual.size else 0.0
    errors[name] = max(errors.get(name, 0.0), error)


def read_counts(maxgain):
    """The frozen rule checks budgets 1..15, with mandatory first reading."""
    stop = maxgain[:, 1:STEPS] <= 0
    return np.where(stop.any(axis=1), stop.argmax(axis=1) + 1, STEPS).astype(int)


def replay(x, y, saved, bank, model, device="cpu", progress=False):
    """Replay saved gate actions; scorers receive obs/NaN, never x or y."""
    n, d = x.shape
    c = bank["means"].shape[0]
    rows = np.arange(n)
    if d < STEPS or saved["paths"].shape != (n, d):
        raise ValueError("Unexpected full acquisition paths")
    np.testing.assert_array_equal(np.sort(saved["paths"], axis=1), np.broadcast_to(np.arange(d), (n, d)))
    np.testing.assert_array_equal(saved["ys"], y)
    mask = np.zeros((n, d), dtype=bool)
    obs = np.full_like(x, np.nan)
    state = np.full((n, c), -np.log(c))
    logp = np.empty((n, STEPS + 1, c))
    logp[:, 0] = core.log_softmax(state)
    arrays = {
        "observed_mask": np.empty((n, STEPS, d), dtype=bool),
        "q_scores": np.empty((n, STEPS, d)), "gate_scores": np.empty((n, STEPS, d)),
        "score_shift_gate_minus_q": np.empty((n, STEPS, d)),
        "q_outer": np.empty((n, STEPS, c)), "gate_outer": np.empty((n, STEPS, c)),
        "neighbor_outer": np.empty((n, STEPS, c)),
        "class_gain_at_gate_action": np.empty((n, STEPS, c)),
        "class_weight_shift_contribution_at_gate_action": np.empty((n, STEPS, c)),
        "gate_action": np.empty((n, STEPS), dtype=int), "q_action_same_state": np.empty((n, STEPS), dtype=int),
    }
    for key in ["gate_max_gain", "q_max_gain", "q_gain_at_gate_action", "gate_gain_at_q_action",
                "score_shift_at_gate_action", "score_shift_at_q_action", "realized_gate_action_gain",
                "alpha", "qmax", "tv_q_neighbor", "tv_q_gate", "neighbor_mean_squared_distance"]:
        arrays[key] = np.empty((n, STEPS))
    errors = {}
    check(logp[:, 0], saved["logp_states_0_to_16"][:, 0], "saved_logp", errors)
    for t in range(STEPS):
        lq = logp[:, t]
        # Frozen q remains inside H's denominator. Only the outer mass varies.
        h = weight.class_conditional_gains(lq, obs, mask, bank, device=device, h=.5, kappa=8)
        outer = weight.outer_weights(lq, obs, mask, bank, model)
        q, gate, neighbor = (outer["weights"][m] for m in ["q", "gate", "neighbor"])
        qs, gs = weight.weighted_scores(h, q, mask), weight.weighted_scores(h, gate, mask)
        ja, jq = np.argmax(gs, axis=1), np.argmax(qs, axis=1)
        np.testing.assert_array_equal(ja, saved["paths"][:, t], err_msg="Saved gate argmax path")
        if mask[rows, ja].any():
            raise ValueError("Gate revisits an observed channel")
        same_candidate_shift = np.einsum("bcd,bc->bd", h, gate - q)
        check(same_candidate_shift[~mask], (gs - np.where(mask, 0., qs))[~mask],
              "outer_weight_shift_identity", errors)
        check(gs[rows, ja], saved["maxgain"][:, t], "saved_maxgain", errors)
        check(gs[rows, ja], saved["predicted_selected_gains"][:, t], "saved_selected_gain", errors)
        check(gate, saved["auxiliary_class_weights_0_to_15"][:, t], "saved_gate_outer", errors)
        check(outer["alpha"]["gate"], saved["mixture_alpha_0_to_15"][:, t], "saved_alpha", errors)
        arrays["observed_mask"][:, t] = mask
        # Read channels are NaN in candidate output; they are not candidate zeros.
        arrays["q_scores"][:, t] = np.where(mask, np.nan, qs)
        arrays["gate_scores"][:, t] = np.where(mask, np.nan, gs)
        arrays["score_shift_gate_minus_q"][:, t] = np.where(mask, np.nan, same_candidate_shift)
        for name, values in [("q_outer", q), ("gate_outer", gate), ("neighbor_outer", neighbor)]:
            arrays[name][:, t] = values
        selected_h = h[rows, :, ja]
        arrays["class_gain_at_gate_action"][:, t] = selected_h
        arrays["class_weight_shift_contribution_at_gate_action"][:, t] = (gate - q) * selected_h
        values = {"gate_action": ja, "q_action_same_state": jq, "gate_max_gain": gs[rows, ja],
                  "q_max_gain": qs[rows, jq], "q_gain_at_gate_action": qs[rows, ja],
                  "gate_gain_at_q_action": gs[rows, jq],
                  "score_shift_at_gate_action": same_candidate_shift[rows, ja],
                  "score_shift_at_q_action": same_candidate_shift[rows, jq],
                  "alpha": outer["alpha"]["gate"], "qmax": q.max(axis=1),
                  "tv_q_neighbor": .5 * np.abs(q - neighbor).sum(axis=1),
                  "tv_q_gate": .5 * np.abs(q - gate).sum(axis=1),
                  "neighbor_mean_squared_distance": outer["diagnostics"]["neighbor"]["mean_squared_distance"]}
        for key, value in values.items():
            arrays[key][:, t] = value
        # Only after action selection do the acquired value and known label enter.
        read_x = x[rows, ja]
        mu, var = bank["means"][:, ja].T, bank["variances"][:, ja].T
        state += -.5 * (np.log(2 * np.pi * var) + (read_x[:, None] - mu) ** 2 / var)
        obs[rows, ja], mask[rows, ja] = read_x, True
        logp[:, t + 1] = core.log_softmax(state)
        realized = logp[rows, t + 1, y] - lq[rows, y]
        arrays["realized_gate_action_gain"][:, t] = realized
        check(logp[:, t + 1], saved["logp_states_0_to_16"][:, t + 1], "saved_logp", errors)
        check(realized, saved["realized_selected_gains"][:, t], "saved_realized_gain", errors)
        if progress:
            print(json.dumps({"replayed_budget": t, "gate_positive": int(np.sum(gs[rows, ja] > 0)),
                              "gate_positive_q_nonpositive": int(np.sum((gs[rows, ja] > 0) & (qs[rows, jq] <= 0)))}), flush=True)
    # Verify the saved completion tail and fixed full-channel diagnostic endpoint.
    for row in range(n):
        np.testing.assert_array_equal(saved["paths"][row, STEPS:], np.flatnonzero(~mask[row]))
    for t in range(STEPS, d):
        j = saved["paths"][:, t]
        mu, var = bank["means"][:, j].T, bank["variances"][:, j].T
        state += -.5 * (np.log(2 * np.pi * var) + (x[rows, j, None] - mu) ** 2 / var)
    full = core.log_softmax(state)
    check(full, saved["logp_full41"], "saved_full_endpoint", errors)
    direct = core.log_softmax(core.likelihood_terms(x, bank["means"], bank["variances"]).sum(axis=2) - np.log(c))
    check(full, direct, "direct_full_endpoint", errors)
    arrays.update({"logp_states_0_to_16": logp, "logp_full41": full,
                   "gate_positive_q_nonpositive": (arrays["gate_max_gain"] > 0) & (arrays["q_max_gain"] <= 0),
                   "gate_action_positive_after_nonpositive_q_score": (arrays["gate_max_gain"] > 0) & (arrays["q_gain_at_gate_action"] <= 0),
                   "diagnostic_correct": logp[:, :STEPS].argmax(axis=2) == y[:, None],
                   "gate_read_count": read_counts(arrays["gate_max_gain"]),
                   "q_first_nonpositive_on_gate_path": read_counts(arrays["q_max_gain"]),
                   "paths": saved["paths"].copy(), "y": y.copy()})
    return arrays, {"gate_paths_identical": True, "saved_tail_identical": True,
                    "all_replay_checks_passed": True, "max_absolute_errors": errors}


def correlation(x, y):
    x, y = np.asarray(x), np.asarray(y)
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def describe(a, selected, label):
    n = int(selected.sum())
    result = {"scope": label, "states": n, "source_runs": int(selected.any(axis=1).sum())}
    if not n:
        return result
    for key in ["gate_max_gain", "q_max_gain", "q_gain_at_gate_action", "score_shift_at_gate_action",
                "score_shift_at_q_action", "realized_gate_action_gain", "alpha", "qmax", "tv_q_neighbor", "tv_q_gate"]:
        values = a[key][selected]
        result[key + "_mean"] = float(values.mean())
        result[key + "_median"] = float(np.median(values))
    result.update({
        "gate_positive_fraction": float((a["gate_max_gain"][selected] > 0).mean()),
        "q_nonpositive_fraction": float((a["q_max_gain"][selected] <= 0).mean()),
        "gate_positive_q_nonpositive_fraction": float(a["gate_positive_q_nonpositive"][selected].mean()),
        "gate_action_sign_flip_fraction": float(a["gate_action_positive_after_nonpositive_q_score"][selected].mean()),
        "same_action_fraction": float((a["gate_action"][selected] == a["q_action_same_state"][selected]).mean()),
        "realized_negative_fraction": float((a["realized_gate_action_gain"][selected] < 0).mean()),
        "realized_zero_fraction": float((a["realized_gate_action_gain"][selected] == 0).mean()),
        "diagnostic_correct_fraction": float(a["diagnostic_correct"][selected].mean()),
    })
    return result


def summarize(a):
    shape = a["alpha"].shape
    late = np.broadcast_to(np.arange(STEPS)[None, :] >= 8, shape)
    crossing = a["gate_positive_q_nonpositive"]
    groups = {"all_budgets_0_to_15": np.ones(shape, bool), "late_budgets_8_to_15": late,
              "late_gate_positive_q_nonpositive": late & crossing,
              "late_remaining_states": late & ~crossing,
              "late_high_confidence_wrong": late & (a["qmax"] >= .8) & ~a["diagnostic_correct"],
              "late_diagnostic_correct": late & a["diagnostic_correct"]}
    rows = [describe(a, mask, name) for name, mask in groups.items()]
    rows += [describe(a, np.broadcast_to(np.arange(STEPS)[None, :] == t, shape), "budget_" + str(t)) for t in range(STEPS)]
    associations = {}
    for feature in ["alpha", "qmax", "tv_q_neighbor", "tv_q_gate"]:
        associations[feature] = {target: correlation(a[feature][late], a[target][late]) for target in
                                ["score_shift_at_gate_action", "gate_max_gain", "realized_gate_action_gain"]}
    return {"groups": {row["scope"]: row for row in rows},
            "late_run_fraction_with_any_gate_positive_q_nonpositive": float(crossing[:, 8:].any(axis=1).mean()),
            "late_run_fraction_with_all_gate_positive_q_nonpositive": float(crossing[:, 8:].all(axis=1).mean()),
            "gate_mean_read_count": float(a["gate_read_count"].mean()),
            "gate_fraction_at_16": float((a["gate_read_count"] == 16).mean()),
            "q_first_nonpositive_on_gate_path_mean": float(a["q_first_nonpositive_on_gate_path"].mean()),
            "late_pooled_pearson_associations": associations,
            "associations_note": "Repeated states share source runs; these descriptive correlations have no independence p-values."}, rows


def csv_write(path, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def report(summary):
    s = summary["diagnosis"]
    late = s["groups"]["late_budgets_8_to_15"]
    cross = s["groups"]["late_gate_positive_q_nonpositive"]
    lines = ["# 冻结 gate 轨迹的停止事后诊断", "",
        f"新确认集 {summary['runs']} 条运行；预算表示当前已读通道数。预算 0–15 的 gate 路径、诊断后验、预测收益、实际收益、外层权重和 α 全部复现，41 通道终点一致。",
        f"原 τ=0 停止规则下，gate 平均读取 {s['gate_mean_read_count']:.6f} 通道，读到 16 的比例为 {s['gate_fraction_at_16']:.2%}。原 q 自身轨迹平均读取 {summary['original_q_mean_read_count']:.6f}。", "",
        "## 相同状态的直接比较", "",
        f"预算 8–15 的 {late['states']} 个共享状态中，gate 最大预测收益 >0 且 q 最大预测收益 ≤0 的比例为 {late['gate_positive_q_nonpositive_fraction']:.2%}；涉及运行比例为 {s['late_run_fraction_with_any_gate_positive_q_nonpositive']:.2%}。",
        f"同一 gate 候选上的外层权重改变量 Δ=(r_gate−q)·H，平均为 {late['score_shift_at_gate_action_mean']:.6f} nats；gate 与 q 在同一状态选择相同动作的比例为 {late['same_action_fraction']:.2%}。",
        f"晚期状态平均 α={late['alpha_mean']:.6f}，max(q)={late['qmax_mean']:.6f}，TV(q,neighbor)={late['tv_q_neighbor_mean']:.6f}，TV(q,gate)={late['tv_q_gate_mean']:.6f}。",
        f"已实际读取的 gate 动作平均真实标签 log-score 增量为 {late['realized_gate_action_gain_mean']:.6f} nats，负增量比例 {late['realized_negative_fraction']:.2%}。这是逐运行已实现结果，不是真实条件期望收益。"]
    if cross["states"]:
        lines += [f"在 gate>0 而 q≤0 的 {cross['states']} 个状态中，同候选评分偏移平均 {cross['score_shift_at_gate_action_mean']:.6f} nats，实际增量平均 {cross['realized_gate_action_gain_mean']:.6f} nats，负增量比例 {cross['realized_negative_fraction']:.2%}。"]
    lines += ["", "## 能够说明的范围", "",
        "H、观测掩码与原诊断 q 均固定，因此同候选评分差可精确归于外层类别权重的替换；其正负变化直接显示该替换如何改变这些已保存状态上的零阈值判断。",
        "这仍是对已保存 gate 状态的事后关联诊断。它不能单独证明伪计数、NLL 训练目标或邻域估计中的某个因素导致总体停止饱和。α、TV、max(q) 与评分偏移的相关系数仅描述关联。",
        f"在强制沿 gate 路径走的状态序列上，q 首次非正收益对应的平均预算是 {s['q_first_nonpositive_on_gate_path_mean']:.6f}。该值不是 q 自身策略的停止成本，因为动作改变后后续状态也会改变。",
        "已知真实类别仅用于实际收益核验和诊断正确/错误分层，不进入评分。所有预算与 τ=0 阈值均沿用冻结方案；本分析未拟合、未选阈值、未重新评价新策略。", "",
        "## 文件", "",
        "- shared_state_diagnostics.npz：全部候选 q/gate 分数、同候选差、类别贡献、掩码、外层权重和运行种子。已读候选分数为 NaN。",
        "- state_diagnostics.csv：逐运行、逐预算的动作、评分、实际收益、α/TV/max(q)。通道索引从 0 开始。",
        "- budget_and_stratum_summary.csv 与 summary.json：逐预算、预设晚期及错误高置信分层；关联系数遇到常数变量为 null。",
        "- source_manifest.json：输入与代码运行前后 SHA256 一致性；artifact_sha256.json：本次新产物 SHA256。", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    started = time.perf_counter()
    root, out = args.project_root.resolve(), args.output_dir.resolve()
    source = root / "outputs/reliability_weight_v2/tep"
    if not out.is_relative_to(root) or out.is_relative_to(source) or out.exists():
        raise ValueError("Use a NEW output directory inside project root and outside frozen TEP outputs")
    sources = Sources()
    completion = sources.json(source / "completion.json")
    if completion["status"] != "completed" or completion["primary"] != "gate":
        raise ValueError("Frozen experiment is not complete")
    artifact = sources.json(source / "artifact_sha256.json")
    lock = sources.json(source / "fit_lock_before_evaluation.json")
    model = sources.json(source / "calibration_model.json")
    bank_path = sources.add(root / "outputs/reliability_v1/reference_bank.npz")
    bank = sources.npz(bank_path)
    saved = sources.npz(source / "confirmation_v2/gate.npz")
    original_q = sources.npz(source / "confirmation_v2/q.npz")
    data = sources.npz(source / "new_data_audit/confirmation_arrays.npz")
    source_rows = sources.json(source / "new_data_audit/source_rows.json")
    audit = sources.json(source / "new_data_audit/input_audit.json")
    code = [sources.add(Path(__file__)), sources.add(Path(core.__file__)), sources.add(Path(weight.__file__))]
    for path_string, entry in sources.files.items():
        path = Path(path_string)
        if path.is_relative_to(source) and path.name != "artifact_sha256.json":
            relative = path.relative_to(source).as_posix()
            if artifact.get(relative) != entry["sha256"]:
                raise ValueError("Frozen artifact checksum differs: " + relative)
    if sha(source / "calibration_model.json") != lock["calibration_model_sha256"]:
        raise ValueError("Calibration model differs from evaluation lock")
    frozen = lock["source_and_code_sha256"]
    for path in [bank_path] + code[1:]:
        expected = [value for name, value in frozen.items() if name.replace("\\", "/").split("/")[-1] == path.name]
        if len(expected) != 1 or sha(path) != expected[0]:
            raise ValueError("Frozen reference/scorer differs: " + str(path))
    y, raw, seeds = data["y"], data["X"], data["seed"]
    if raw.shape != (560, 41) or len(np.unique(seeds)) != 560 or not np.isfinite(raw).all():
        raise ValueError("Unexpected new confirmation inputs")
    np.testing.assert_array_equal(np.bincount(y, minlength=28), np.full(28, 20))
    np.testing.assert_array_equal(seeds, [r["seed"] for r in source_rows])
    np.testing.assert_array_equal(data["run_id"], [r["run_id"] for r in source_rows])
    np.testing.assert_array_equal(y + 1, [r["fault_id"] for r in source_rows])
    if not audit["actual_seeds_disjoint_from_all2240"] or not audit["new_actual_seeds_unique"]:
        raise ValueError("Frozen source seed audit failed")
    for roll in [saved, original_q]:
        np.testing.assert_array_equal(roll["source_seeds"], seeds)
        np.testing.assert_array_equal(roll["ys"], y)
        np.testing.assert_array_equal(roll["original_rows"], np.arange(len(y)))
    x = (raw - bank["scaler_mean"]) / bank["scaler_scale"]
    environment = {"python": platform.python_version(), "numpy": np.__version__, "device": args.device}
    if args.device not in ["cpu", "numpy"]:
        import torch
        torch.set_num_threads(2)
        environment["torch"] = torch.__version__
        if args.device.startswith("cuda"):
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA unavailable")
            torch.cuda.set_per_process_memory_fraction(.3, args.device)
    out.mkdir(parents=True)
    a, checks = replay(x, y, saved, bank, model, args.device, progress=True)
    a["source_seeds"], a["run_ids"] = seeds.copy(), data["run_id"].copy()
    diagnosis, group_rows = summarize(a)
    summary = {"version": VERSION, "created_utc": datetime.now(timezone.utc).isoformat(),
               "experiment_dir": str(source), "runs": len(y), "states": len(y) * STEPS,
               "dataset": "confirmation_v2", "gain_unit": "nats", "environment": environment,
               "state_source": "Frozen gate path; q/gate share H and original diagnostic q denominator",
               "original_q_mean_read_count": float(read_counts(original_q["maxgain"]).mean()),
               "checks": checks, "diagnosis": diagnosis,
               "code_sha256": {p.name: sha(p) for p in code},
               "no_fit_no_threshold_selection": True, "seconds": time.perf_counter() - started}
    state_rows = []
    scalar_keys = [key for key, value in a.items() if value.shape == (len(y), STEPS)]
    for row in range(len(y)):
        for t in range(STEPS):
            item = {"source_row": row, "source_seed": int(seeds[row]), "run_id": int(data["run_id"][row]),
                    "fault_id": int(y[row] + 1), "budget": t}
            item.update({key: a[key][row, t].item() for key in scalar_keys})
            state_rows.append(item)
    np.savez_compressed(out / "shared_state_diagnostics.npz", **a)
    csv_write(out / "state_diagnostics.csv", state_rows)
    csv_write(out / "budget_and_stratum_summary.csv", group_rows)
    sources.verify()
    summary["checks"]["all_input_and_code_hashes_unchanged"] = True
    dump(out / "summary.json", summary)
    (out / "report_zh.md").write_text(report(summary), encoding="utf-8")
    sources.verify()
    dump(out / "source_manifest.json", {"all_input_and_code_hashes_unchanged": True,
         "verification": "Each before hash re-read and compared after analysis", "files": list(sources.files.values())})
    dump(out / "artifact_sha256.json", {p.name: sha(p) for p in sorted(out.iterdir()) if p.is_file()})
    print(json.dumps({"status": "completed", "runs": len(y), "checks": checks, "output_dir": str(out)}), flush=True)


if __name__ == "__main__":
    main()
