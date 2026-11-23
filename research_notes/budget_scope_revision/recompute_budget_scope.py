"""Read-only budget-scope audit from frozen EXP-012 arrays; no fitting/evaluation.

Run from the project root with NumPy available:
python -B research_notes/budget_scope_revision/recompute_budget_scope.py
All new files are written beside this script. Original files are hash checked.
"""
from pathlib import Path
from datetime import datetime, timezone
import csv
import hashlib
import json
import math
import platform
import sys

import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
SNAP = ROOT / "outputs/sci_minimal/results/reliability_decision_exp012_snapshot"
TRAIN = SNAP / "outputs/reliability_decision_exp012/experiment/training/tep"


def dump(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifests(paths):
    return [{"path": str(p.relative_to(ROOT)), "bytes": p.stat().st_size, "sha256": sha(p)} for p in paths]


def main():
    inputs = [TRAIN / "states.npz", TRAIN / "model.json",
              SNAP / "scripts/reliability_decision_core.py",
              SNAP / "scripts/reliability_weight_core.py",
              SNAP / "scripts/reliability_core.py",
              SNAP / "scripts/run_decision_exp012.py",
              ROOT / "Paper_lx_v3/sections/method.tex",
              ROOT / "research_notes/exploratory_gate_holdout/evaluation/summary.json",
              ROOT / "research_notes/exploratory_gate_holdout/protocol.md"]
    before = manifests(inputs)
    dump("input_manifest_before.json", before)
    with np.load(TRAIN / "states.npz") as data:
        s = {key: data[key] for key in data.files}
    model = json.loads((TRAIN / "model.json").read_text(encoding="utf-8"))
    mask, observed = s["candidate_mask"], s["mask"]
    w = s["training_weight"]
    count = mask.sum(axis=1)
    assert mask.dtype == bool and np.array_equal(mask, ~observed)
    assert np.array_equal(observed.sum(axis=1), s["budget"])
    assert (count > 0).all() and np.isclose(w.sum(), 1)
    for key in ["Gq", "GNN", "Delta"]:
        assert np.isfinite(s[key][mask]).all() and np.isnan(s[key][~mask]).all()

    d = np.where(mask, s["GNN"] - s["Gq"], 0.)
    e = np.where(mask, s["Gq"] - s["Delta"], 0.)
    direct = np.column_stack([(d*d).sum(axis=1)/count,
                              (e*d).sum(axis=1)/count,
                              (e*e).sum(axis=1)/count])
    # Independently reconstruct the actual frozen loss_components rank+level path.
    em, dm = e.sum(axis=1)/count, d.sum(axis=1)/count
    ec, dc = np.where(mask, e-em[:,None], 0.), np.where(mask, d-dm[:,None], 0.)
    rank_level = np.column_stack([(dc*dc).sum(axis=1)/count+dm*dm,
                                  (ec*dc).sum(axis=1)/count+em*dm,
                                  (ec*ec).sum(axis=1)/count+em*em])
    np.testing.assert_allclose(rank_level, direct, rtol=2e-12, atol=1e-10)
    rows = []
    selected_scopes = [("all_budgets", np.ones(len(w), bool)),
                       ("decision_scope_t_lt16", s["budget"] < 16),
                       ("terminal_state_t_eq16", s["budget"] == 16)]
    for scope, select in selected_scopes:
        ws = float(w[select].sum())
        # Match the original weighted quadratic reduction; fsum checks roundoff.
        contribution = np.array([float(w[select] @ direct[select,k]) for k in range(3)])
        within = contribution / ws
        a, b, c = within
        alpha = float(np.clip(-b/a, 0, 1))
        optimal = float(a*alpha*alpha + 2*b*alpha + c)
        mse_direct = float(w[select] @ (((e[select]+alpha*d[select])**2).sum(axis=1)/count[select]) / ws)
        reconstructed = np.array([float(w[select] @ rank_level[select,k]) for k in range(3)])
        fsum_contribution = np.array([math.fsum((w[select]*direct[select,k]).tolist()) for k in range(3)])
        rows.append({"scope": scope, "states": int(select.sum()),
                     "source_runs": int(len(np.unique(s["source_row"][select]))),
                     "budgets": sorted(map(int,np.unique(s["budget"][select]))),
                     "state_fraction": float(select.mean()), "original_weight_sum": ws,
                     "candidate_pairs": int(count[select].sum()),
                     "A_original_weight_contribution": float(contribution[0]),
                     "B_original_weight_contribution": float(contribution[1]),
                     "C_original_weight_contribution": float(contribution[2]),
                     "A_conditional": float(a), "B_conditional": float(b), "C_conditional": float(c),
                     "alpha_unclipped": float(-b/a), "alpha_clipped": alpha,
                     "conditional_MSE_at_alpha0": float(c),
                     "conditional_MSE_at_closed_form_alpha": optimal,
                     "conditional_MSE_direct_check": mse_direct,
                     "conditional_MSE_reduction_absolute": float(c-optimal),
                     "conditional_MSE_reduction_percent": float(100*(c-optimal)/c),
                     "original_rank_plus_level_coefficients": reconstructed.tolist(),
                     "original_rank_plus_level_alpha": float(np.clip(-reconstructed[1]/reconstructed[0],0,1)),
                     "fsum_original_weight_coefficients": fsum_contribution.tolist(),
                     "fsum_alpha": float(np.clip(-fsum_contribution[1]/fsum_contribution[0],0,1)),
                     "max_abs_original_reconstruction_difference": float(np.max(np.abs(reconstructed-contribution))),
                     "max_abs_fsum_difference": float(np.max(np.abs(fsum_contribution-contribution)))})
        np.testing.assert_allclose(optimal, mse_direct, rtol=1e-12, atol=1e-14)
    result = {"status": "exploratory read-only scope diagnostic; no optimization, training, new predictions, or parameter replacement",
              "created_utc": datetime.now(timezone.utc).isoformat(),
              "environment": {"source": "local frozen snapshot; no server connection", "python": sys.version,
                              "numpy": np.__version__, "platform": platform.platform()},
              "definition": {"d": "GNN-Gq on original legal unread candidates", "e": "Gq-Delta on original legal unread candidates",
                             "a": "candidate mean d^2", "b": "candidate mean e*d", "c": "candidate mean e^2",
                             "contribution": "sum of original w times a/b/c over selected states",
                             "conditional": "contribution divided by sum of original weights over selected states",
                             "objective": "MSE(alpha)=A alpha^2+2B alpha+C (unnormalized nats^2 data MSE)",
                             "alpha": "clip(-B/A,0,1); descriptive constant optimum, never installed in a model",
                             "rounding": "IEEE754 float64; print sufficient digits for roundtrip; independent rank+level and fsum checks retained"},
              "source_dimension": int(mask.shape[1]), "original_training_s2_unchanged": model["s2"],
              "sample_weight_policy": "preserve original class/run/budget/candidate weighting; condition remaining states by a single common normalization; no reweighting within remaining population",
              "rows": rows,
              "preserved_holdout_results": "exploratory_gate_holdout/evaluation/summary.json remains unchanged; full-seven-budget MSE and t<16 diagnostics are retained separately"}
    after = manifests(inputs)
    assert before == after
    result["input_hashes_unchanged"] = True
    dump("input_manifest_after.json", after)
    dump("budget_scope_results.json", result)
    with (OUT / "budget_scope_results.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    print(json.dumps({"rows": rows, "input_hashes_unchanged": True},indent=2,ensure_ascii=False))


if __name__ == "__main__":
    main()
