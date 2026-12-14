#!/usr/bin/env python3
"""Frozen independent-cohort SCM diagnostics; no method tuning or old runs.

Only truth_A and four training-fitted mu/var arrays are loaded from v1 NPZs.
New trajectories are generated under namespace 205. The scorer never receives
labels or oracle means. Lambda outputs concern actions only, never accuracy
or selected-action gains. Requires NumPy and SciPy (Q641 in acquisition_core).
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import platform
from pathlib import Path
import time

import numpy as np

from acquisition_core import GaussianCommittee
import scm_generate as generator


ALLOWED_KEYS = ("truth_A", "mu_clean", "var_clean", "mu_perturbed", "var_perturbed")
CORRELATION_NEAR_CONSTANT_RTOL = 1e-12


def stamp():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    with Path(path).open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def logsumexp(values, axis, keepdims=False):
    peak = np.max(values, axis=axis, keepdims=True)
    result = peak + np.log(np.sum(np.exp(values - peak), axis=axis, keepdims=True))
    return result if keepdims else np.squeeze(result, axis=axis)


def descriptive(values):
    values = np.asarray(values, dtype=float).reshape(-1)
    finite = values[np.isfinite(values)]
    result = {"count": int(len(values)), "finite_count": int(len(finite)),
              "undefined_count": int(len(values) - len(finite))}
    if not len(finite):
        result.update({key: None for key in ["mean", "std", "min", "q25", "median", "q75", "max"]})
        return result
    result.update({"mean": float(finite.mean()), "std": float(finite.std(ddof=0)),
                   "min": float(finite.min()), "q25": float(np.quantile(finite, 0.25)),
                   "median": float(np.median(finite)), "q75": float(np.quantile(finite, 0.75)),
                   "max": float(finite.max())})
    return result


def average_ranks(values):
    values = np.asarray(values)
    order = np.argsort(values, kind="mergesort")
    ranked = np.empty(len(values), dtype=float)
    ordered = values[order]
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and ordered[end] == ordered[start]:
            end += 1
        ranked[order[start:end]] = 0.5 * (start + end - 1) + 1
        start = end
    return ranked


def correlation(a, b, ranked=False):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    valid = np.isfinite(a) & np.isfinite(b)
    a, b = a[valid], b[valid]
    result = {"n": len(a), "value": None, "undefined_reason": None}
    if len(a) < 3:
        result["undefined_reason"] = "fewer_than_three_finite_pairs"
    elif np.all(a == a[0]) or np.all(b == b[0]):
        result["undefined_reason"] = "constant_vector"
    elif (np.ptp(a) <= CORRELATION_NEAR_CONSTANT_RTOL * max(1.0, float(np.max(np.abs(a))))
          or np.ptp(b) <= CORRELATION_NEAR_CONSTANT_RTOL * max(1.0, float(np.max(np.abs(b))))):
        result["undefined_reason"] = "near_constant_vector"
    else:
        if ranked:
            a, b = average_ranks(a), average_ranks(b)
        a, b = a - a.mean(), b - b.mean()
        denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
        if denominator == 0:
            result["undefined_reason"] = "zero_centered_norm"
        else:
            result["value"] = float(np.dot(a, b) / denominator)
    return result


def associations(a, b):
    return {"pearson": correlation(a, b), "spearman": correlation(a, b, ranked=True)}


def class_balanced_mean(values, y):
    return np.stack([np.mean(values[y == c], axis=0) for c in range(4)]).mean(axis=0)


def posterior_entropies(state):
    logp = state - logsumexp(state, axis=(1, 2), keepdims=True)
    p = np.exp(logp)
    log_py = logsumexp(logp, axis=1)
    log_pm = logsumexp(logp, axis=2)
    h_y = -np.sum(np.exp(log_py) * log_py, axis=1)
    h_m = -np.sum(np.exp(log_pm) * log_pm, axis=1)
    h_joint = -np.sum(p * logp, axis=(1, 2))
    return {"H_model": h_m, "H_model_given_class": h_joint - h_y,
            "H_class": h_y, "H_joint": h_joint}, log_py


def score_actions(d, u, available, lambdas):
    """Policy boundary: no labels, unobserved values, amplitudes, or truth."""
    actions, margins = [], []
    for lam in lambdas:
        score = d - float(lam) * u
        score[:, ~available] = -np.inf
        order = np.sort(score, axis=1)
        action = np.argmax(score, axis=1)
        if not available[action].all():
            raise AssertionError("Already observed channel selected")
        actions.append(action)
        margins.append(order[:, -1] - order[:, -2])
    actions, margins = np.stack(actions), np.stack(margins)
    masked_d = d.copy()
    masked_d[:, ~available] = -np.inf
    assert np.array_equal(actions[0], masked_d.argmax(axis=1))
    return actions, margins


def evaluate_reveals(model, state, x, y, available):
    """Evaluator only: each candidate reveal starts from the same context."""
    n, channels = x.shape
    nll, gains = np.full((n, channels), np.nan), np.full((n, channels), np.nan)
    log_py = logsumexp(state, axis=1)
    rows = np.arange(n)
    log_true = log_py[rows, y]
    log_model_given_true = state[rows, :, y] - log_true[:, None]
    for j in np.flatnonzero(available):
        means = model.mu[:, y, j].T
        variances = model.var[:, y, j].T
        ll = -0.5 * (np.log(2 * np.pi * variances) + (x[:, j, None] - means)**2 / variances)
        nll[:, j] = -logsumexp(log_model_given_true + ll, axis=1)
        after = model.observe(state.copy(), np.full(n, j, dtype=int), x[:, j])
        log_after_true = logsumexp(after, axis=1)[rows, y]
        gains[:, j] = log_after_true - log_true
    assert np.isfinite(nll[:, available]).all() and np.isfinite(gains[:, available]).all()
    return gains, nll


def helper_self_check():
    """Small analytic software checks, not a simulated diagnostic cohort."""
    checked = {}
    checked['average_rank_ties'] = bool(np.array_equal(average_ranks([1,1,3,2]), [1.5,1.5,4,3]))
    near = correlation(np.array([1.,1.+1e-14,1.-1e-14]), [0,1,2], ranked=True)
    checked['near_constant_is_undefined'] = near['value'] is None and near['undefined_reason'] == 'near_constant_vector'
    uniform_model = GaussianCommittee(np.zeros((5,4,3)), np.ones((5,4,3)))
    entropies, _ = posterior_entropies(uniform_model.initial(2))
    checked['uniform_posterior_entropies'] = bool(np.allclose(entropies['H_model'],np.log(5))
        and np.allclose(entropies['H_model_given_class'],np.log(5)) and np.allclose(entropies['H_class'],np.log(4)))
    single = GaussianCommittee(np.array([[[0.2,-0.4]]]), np.array([[[0.5,2.0]]]))
    x = np.array([[0.1,0.4],[-0.7,0.0]])
    state = single.initial(2)
    saved = state.copy()
    gain, nll = evaluate_reveals(single,state,x,np.zeros(2,dtype=int),np.ones(2,dtype=bool))
    expected = 0.5*(np.log(2*np.pi*single.var[0,0]) + (x-single.mu[0,0])**2/single.var[0,0])
    checked['single_component_nll_matches_analytic_gaussian'] = bool(np.allclose(nll,expected,rtol=1e-13,atol=1e-13))
    checked['single_class_log_probability_gain_zero'] = bool(np.allclose(gain,0,atol=1e-13))
    checked['candidate_reveal_does_not_mutate_context'] = bool(np.array_equal(state,saved))
    actions,_ = score_actions(np.array([[10.,3.,3.]]),np.array([[1.,0.5,0.5]]),np.array([False,True,True]),[0.,0.1,0.3,1.])
    checked['lambda_zero_mask_and_lowest_index_tie_rule'] = bool(np.array_equal(actions,np.ones((4,1),dtype=int)))
    if not all(checked.values()):
        raise AssertionError(checked)
    return {'passed':True,'checks':checked,'scope':'analytic software checks only; no diagnostic cohort generated'}


def make_cohort(seed, truth_a, config):
    runs, labels, amplitudes, ids, seeds = [], [], [], [], []
    for c in range(config["classes"]):
        for i in range(config["runs_per_class"]):
            run_seed = generator.child_seed(seed, config["cohort_namespace"], c, i)
            trajectory, amplitude = generator.generate_run(truth_a, run_seed, c)
            runs.append(trajectory)
            labels.append(c)
            amplitudes.append(amplitude)
            ids.append(f"diag_v2_s{seed}_ns205_c{c}_r{i:03d}")
            seeds.append(run_seed)
    trajectories = np.stack(runs)
    y = np.array(labels, dtype=np.int16)
    oracle = []
    for c in range(config["classes"]):
        intervention = np.zeros(generator.CHANNELS)
        intervention[c] = 1.0  # Distribution mean amplitude, never a run amplitude.
        oracle.append(generator.expected_feature(truth_a, intervention))
    result = {"trajectories": trajectories, "x": trajectories[:, generator.FEATURE_START:].mean(axis=1),
              "y": y, "amplitudes": np.array(amplitudes), "run_ids": np.array(ids),
              "run_seeds": np.array(seeds, dtype=np.uint64), "oracle_class_mean": np.stack(oracle),
              "truth_A": truth_a}
    # Reconstruct old seed namespaces from the frozen algorithm, not old arrays.
    old_seeds = set()
    for split, count in generator.SPLIT_COUNTS.items():
        for c in range(4):
            old_seeds.update(generator.child_seed(seed, generator.SPLIT_CODES[split], c, i) for i in range(count))
    old_seeds.update(generator.child_seed(seed, generator.SPLIT_CODES["normal_train"], 0, i)
                     for i in range(generator.NORMAL_TRAIN_RUNS))
    assert not old_seeds.intersection(seeds)
    assert len(set(seeds)) == len(seeds) and len(set(ids)) == len(ids)
    assert np.array_equal(result["x"], trajectories[:, 64:96].mean(axis=1))
    for c in range(4):
        i = int(np.flatnonzero(y == c)[0])
        assert np.array_equal(generator.generate_run(truth_a, seeds[i], c)[0], trajectories[i])
    return result


def diagnose_one(seed, quality, cohort, mu, var, config, out):
    model = GaussianCommittee(mu, var)
    x, y = cohort["x"], cohort["y"]
    n, channels = x.shape
    fixed_scale = var.mean(axis=(0, 1))
    oracle = cohort["oracle_class_mean"]
    mix_error = ((mu.mean(axis=0) - oracle)**2).mean(axis=0)
    member_error = ((mu - oracle[None])**2).mean(axis=(0, 1))
    dispersion = np.var(mu, axis=0, ddof=0).mean(axis=0)
    decomposition_error = float(np.max(np.abs(member_error - mix_error - dispersion)))
    if not np.allclose(member_error, mix_error + dispersion, rtol=1e-10, atol=1e-12):
        raise AssertionError("Mechanism MSE decomposition failed")
    saved = {"run_ids": cohort["run_ids"], "y": y, "model_mu": mu, "model_var": var,
             "oracle_class_mean": oracle, "B_mix": mix_error, "B_member": member_error,
             "V_member": dispersion, "fixed_scale_s2": fixed_scale}
    contexts, channel_rows, state_rows, action_rows = [], [], [], []
    primary = None
    for context in config["contexts"]:
        name, observed = context["name"], context["observed_channels"]
        state = model.initial(n)  # Always independent reconstruction, never a prior policy's state.
        for j in observed:
            state = model.observe(state, np.full(n, j, dtype=int), x[:, j])
        entropy, log_py = posterior_entropies(state)
        normalization_error = float(np.max(np.abs(np.exp(state).sum(axis=(1, 2)) - 1)))
        if normalization_error > 1e-12:
            raise AssertionError("Posterior normalization failed")
        available = np.ones(channels, dtype=bool)
        available[observed] = False
        # The initial score state is identical for all runs: calculate once.
        unique_state = state[:1] if not observed else state
        unique_d, unique_u, _ = model.utilities(unique_state, config["quadrature_nodes"])
        d = np.broadcast_to(unique_d, (n, channels)).copy() if not observed else unique_d
        u = np.broadcast_to(unique_u, (n, channels)).copy() if not observed else unique_u
        if not np.isfinite(d).all() or not np.isfinite(u).all():
            raise FloatingPointError("Non-finite utility")
        actions, margins = score_actions(d, u, available, config["lambdas"])
        gains, nll = evaluate_reveals(model, state, x, y, available)
        nll_std = nll - 0.5 * np.log(fixed_scale)[None]
        mean_d, mean_u = class_balanced_mean(d, y), class_balanced_mean(u, y)
        # Average only available columns to keep NaNs for unavailable candidates explicit.
        mean_gain, mean_nll = np.full(channels, np.nan), np.full(channels, np.nan)
        mean_gain[available] = class_balanced_mean(gains[:, available], y)
        mean_nll[available] = class_balanced_mean(nll[:, available], y)
        mean_nll_std = mean_nll - 0.5 * np.log(fixed_scale)
        run_correlations = [correlation(d[i, available], gains[i, available], ranked=True) for i in range(n)]
        run_spearman = np.array([r["value"] if r["value"] is not None else np.nan for r in run_correlations])
        undefined_reasons = {}
        for item in run_correlations:
            if item["undefined_reason"]:
                reason = item["undefined_reason"]
                undefined_reasons[reason] = undefined_reasons.get(reason, 0) + 1
        tolerance = config["numerical_bound_tolerance"]
        numerical = {
            "unique_score_state_count": len(unique_state), "max_posterior_normalization_error": normalization_error,
            "minimum_available_D": float(unique_d[:, available].min()),
            "minimum_available_U": float(unique_u[:, available].min()),
            "D_negative_count_beyond_tolerance": int(np.count_nonzero(unique_d[:, available] < -tolerance)),
            "U_negative_count_beyond_tolerance": int(np.count_nonzero(unique_u[:, available] < -tolerance)),
            "D_above_class_entropy_count": int(np.count_nonzero(unique_d[:, available] > entropy["H_class"][:len(unique_state), None] + tolerance)),
            "U_above_conditional_model_entropy_count": int(np.count_nonzero(unique_u[:, available] > entropy["H_model_given_class"][:len(unique_state), None] + tolerance)),
            "largest_D_excess_above_class_entropy": max(0.0, float(np.max(unique_d[:, available] - entropy["H_class"][:len(unique_state), None]))),
            "largest_U_excess_above_conditional_model_entropy": max(0.0, float(np.max(unique_u[:, available] - entropy["H_model_given_class"][:len(unique_state), None]))),
            "probability_clipping_threshold": None, "probability_clipping_count": 0,
            "log_domain_class_posteriors": True,
        }
        action_summary = []
        for li, lam in enumerate(config["lambdas"]):
            overlaps = actions[li] == actions[0]
            action_summary.append({"lambda": lam, "overlap_with_lambda0_fraction": float(overlaps.mean()),
                                   "unique_score_state_count": len(unique_state),
                                   "top_two_score_gap": descriptive(margins[li, :len(unique_state)]),
                                   "choice_counts": {str(j): int(np.count_nonzero(actions[li] == j)) for j in np.flatnonzero(available)}})
            for i in range(n):
                action_rows.append({"seed": seed, "scenario": quality, "context": name,
                                    "run_id": str(cohort["run_ids"][i]), "lambda": lam,
                                    "chosen_channel": int(actions[li, i]), "same_as_lambda0": bool(overlaps[i]),
                                    "top_two_score_gap": float(margins[li, i])})
        context_summary = {
            "name": name, "observed_channels": observed, "candidate_count": int(available.sum()),
            "run_count": n, "unique_score_state_count": len(unique_state),
            "entropies": {key: descriptive(value) for key, value in entropy.items()},
            "entropies_by_class": {str(c): {key: descriptive(value[y == c]) for key, value in entropy.items()} for c in range(4)},
            "available_D": descriptive(unique_d[:, available]), "available_U": descriptive(unique_u[:, available]),
            "mean_U_divided_by_mean_D": None if mean_d[available].mean() == 0 else float(mean_u[available].mean() / mean_d[available].mean()),
            "channel_mean_D_vs_realized_gain": associations(mean_d[available], mean_gain[available]),
            "within_run_D_gain_spearman": {**descriptive(run_spearman), "undefined_reasons": undefined_reasons},
            "class_balanced_mean_realized_gain": float(mean_gain[available].mean()),
            "negative_realized_gain_fraction": float(np.mean(gains[:, available] < 0)),
            "actions": action_summary, "numerical": numerical,
        }
        contexts.append(context_summary)
        if name == "initial":
            primary = {
                "U_vs_B_mix": associations(mean_u, mix_error),
                "U_vs_B_member": associations(mean_u, member_error),
                "U_vs_V_member": associations(mean_u, dispersion),
                "U_vs_B_mix_scaled_auxiliary": associations(mean_u, mix_error / fixed_scale),
                "U_vs_B_member_scaled_auxiliary": associations(mean_u, member_error / fixed_scale),
                "U_vs_NLL": associations(mean_u, mean_nll),
                "U_vs_NLL_standardized_auxiliary": associations(mean_u, mean_nll_std),
                "channel_count": channels,
            }
        for j in np.flatnonzero(available):
            channel_rows.append({"seed": seed, "scenario": quality, "context": name, "channel": int(j),
                                 "class_balanced_D": float(mean_d[j]), "class_balanced_U": float(mean_u[j]),
                                 "class_balanced_realized_gain": float(mean_gain[j]),
                                 "class_balanced_NLL": float(mean_nll[j]), "class_balanced_NLL_standardized": float(mean_nll_std[j]),
                                 "B_mix_initial_unconditional": float(mix_error[j]),
                                 "B_member_initial_unconditional": float(member_error[j]),
                                 "V_member_initial_unconditional": float(dispersion[j]),
                                 "fixed_scale_s2": float(fixed_scale[j]), "B_mix_scaled_auxiliary": float(mix_error[j] / fixed_scale[j]),
                                 "B_member_scaled_auxiliary": float(member_error[j] / fixed_scale[j]),
                                 "V_member_scaled_auxiliary": float(dispersion[j] / fixed_scale[j]),
                                 "mechanism_error_is_context_conditional": False})
        for i in range(n):
            state_rows.append({"seed": seed, "scenario": quality, "context": name,
                               "run_id": str(cohort["run_ids"][i]), "true_class_evaluator_only": int(y[i]),
                               **{key: float(value[i]) for key, value in entropy.items()},
                               "mean_available_D": float(d[i, available].mean()), "mean_available_U": float(u[i, available].mean()),
                               "D_gain_within_run_spearman": run_correlations[i]["value"],
                               "correlation_undefined_reason": run_correlations[i]["undefined_reason"]})
        saved.update({f"{name}_{key}": value for key, value in {
            "state_log_joint": state, "D": d, "U": u, "available": available, "gain": gains,
            "nll": nll, "nll_standardized": nll_std, "actions": actions, "top_two_score_gap": margins,
            "within_run_D_gain_spearman": run_spearman, **entropy}.items()})
    path = out / f"diagnostics_seed_{seed}_{quality}.npz"
    np.savez_compressed(path, **saved)
    with np.load(path, allow_pickle=False) as reloaded:
        assert set(reloaded.files) == set(saved)
        for key, value in saved.items():
            if value.dtype.kind in "fc":
                assert np.array_equal(reloaded[key], value, equal_nan=True)
            else:
                assert np.array_equal(reloaded[key], value)
    return {"seed": seed, "scenario": quality, "initial_primary_associations": primary,
            "MSE_decomposition_max_absolute_error": decomposition_error,
            "contexts": contexts, "diagnostic_npz": path.name, "diagnostic_npz_sha256": sha(path)}, channel_rows, state_rows, action_rows


def fmt(value):
    return "不可定义" if value is None else f"{float(value):.4f}"


def table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"] +
                     ["| " + " | ".join(map(str, row)) + " |" for row in rows])


def report_text(results, config, checks):
    primary_rows, utility_rows, action_rows, entropy_rows = [], [], [], []
    for result in results:
        a = result["initial_primary_associations"]
        primary_rows.append([result['seed'], result['scenario'], fmt(a['U_vs_B_mix']['pearson']['value']),
                             fmt(a['U_vs_B_mix']['spearman']['value']), fmt(a['U_vs_B_member']['spearman']['value']),
                             fmt(a['U_vs_V_member']['spearman']['value']), fmt(a['U_vs_NLL']['spearman']['value']),
                             fmt(a['U_vs_NLL_standardized_auxiliary']['spearman']['value'])])
        for context in result['contexts']:
            prefix = [result['seed'], result['scenario'], context['name']]
            utility_rows.append(prefix + [context['candidate_count'],
                fmt(context['channel_mean_D_vs_realized_gain']['pearson']['value']),
                fmt(context['channel_mean_D_vs_realized_gain']['spearman']['value']),
                fmt(context['within_run_D_gain_spearman']['mean']), fmt(context['within_run_D_gain_spearman']['median']),
                context['within_run_D_gain_spearman']['finite_count']])
            action_rows.append(prefix + [fmt(context['available_D']['mean']), fmt(context['available_U']['mean'])] +
                               [f"{a['overlap_with_lambda0_fraction']:.3%}" for a in context['actions']])
            entropy_rows.append(prefix + [fmt(context['entropies'][key]['mean']) for key in ['H_model', 'H_model_given_class', 'H_class']])
    lines = ["# SCM 独立诊断 v2：描述性结果", "",
             "本报告检查既有 D/U 指标在独立模拟运行中的含义，不比较新方法胜负、不选 λ，也不改变 v1 结论。全部预定种子、先验和上下文均列出；相关性不能证明因果关系或 SCI 创新。", "",
             "## 数据与边界", "",
             "使用 seed 11、23、47 的既有系统和训练所得模型，只从 v1 NPZ 读取 truth_A、mu_clean、var_clean、mu_perturbed、var_perturbed。没有读取 v1 的训练/验证/测试运行、标签或性能结果。新运行在 namespace 205 下重新采样噪声和幅度，每类 80 条，共 960 条独立运行；clean/perturbed 重复评估同一运行，不能计为 1,920 条独立数据。", "",
             "所有上下文从均匀初始后验重新构建，固定为未观测、观测通道 0、观测通道 0 和 1。Q641 和全部 λ=0/0.1/0.3/1 在诊断前已冻结，运行在 CPU 上。初始状态同组模型内的 D/U 与动作完全相同，只代表 12 个通道的一组分数，重复 320 次不增加该相关性的独立样本数。", "",
             "## U 是否对应委员会平均预测偏差", "",
             "主误差 B_mix 使用真实机制、有限观测窗口和幅度期望 1 得到 oracle 类别均值，然后计算委员会均值的类别平均平方偏差。它不使用每次运行的实际幅度。B_member = B_mix + V_member 的分解已逐通道核验；成员误差包含分歧，因此 U 与成员误差相关可能具有机械成分。", "",
             table(['种子','先验','U/B_mix Pearson','U/B_mix Spearman','U/B_member Spearman','U/V_member Spearman','U/NLL Spearman','U/标准化NLL Spearman'], primary_rows), "",
             "每项初始关联仅有 12 个相关联的通道。原始 MSE 保留模拟量纲；固定模型方差归一化结果在 metrics.json 和逐通道 CSV 中作为辅助项全部保留，不能择优报告。NLL 是真实类别条件下的模型混合预测评分，受分布固有难度、熵和量纲影响；标准化后也不是纯机制误差或真实 KL。", "",
             "## D 与实际一步对数概率增益", "",
             table(['种子','先验','上下文','可选通道','均值Pearson','均值Spearman','运行内Spearman均值','运行内Spearman中位数','有效运行数'], utility_rows), "",
             "逐通道均值先在各类别内部取平均，再对四类等权平均。运行内相关只比较同一固定上下文下的可选通道。每次候选揭示都从上下文副本开始，不沿选择策略演进。G 可以为负；它是当前诊断器真实类别对数概率的变化，不是 oracle 互信息、维修收益或真实因果效应。恒定或数值近恒定向量的相关标为不可定义，未替换为 0；近恒定阈值预先固定为 ptp(v) <= 1e-12 × max(1,max|v|)，避免浮点噪声产生虚假的秩相关。", "",
             "## 惩罚是否改变动作", "",
             table(['种子','先验','上下文','平均D','平均U','λ0重合率','λ0.1重合率','λ0.3重合率','λ1重合率'], action_rows), "",
             "重合率相对于同一状态的 λ=0 动作；全部 λ 同时展示。actions.csv 保存每个动作和最高/次高分数差。这里没有报告各 λ 的准确率或所选动作收益，没有选出“最佳 λ”。动作不变说明本次状态下惩罚没有改变取证，不能解释成惩罚合理性已被验证。", "",
             "## 后验熵", "",
             table(['种子','先验','上下文','H(M|O)均值','H(M|Y,O)均值','H(Y|O)均值'], entropy_rows), "",
             "所有熵单位为 nats。metrics.json 保存完整分位数和按真实类别的描述；这可区分模型后验集中与类别后验集中，但不能单独证明后验概率已校准。", "",
             "## 数值与完整性", "",
             f"数据与流程完整性检查：{checks['integrity_passed']}；数值边界检查：{checks['numerical_bounds_passed']}。数值边界告警项总数：{checks['numerical_bound_warning_count']}，metrics.json另列超界幅度；非有限概率/效用会直接中止。真实类后验与 NLL 均在对数域计算，没有静默概率截断。固定 Q641 在这些新后验状态仍可能有有限积分误差；若存在边界告警，不能将该项解释为精确非负互信息。", "",
             "没有以通道独立为前提报告 p 值、置信区间或显著性检验，也没有将三个上下文、两个先验的重复观测拼成大量独立机制样本。相关方向不同、接近零或动作不变的结果全部保留。", "",
             "U 与 B_mix 正相关只支持继续调查指标含义，不自动支持减去 U；U 与 V_member 相关更强时可能主要反映集合内分散。D 与 G 关联较弱时只能提示模型内效用和独立观测效用不一致，不能立即归因于单一原因。下一轮改动应另立协议与独立评测数据。", "",
             "## 文件", "",
             "- cohort_seed_*.npz：新轨迹、特征、种子、幅度和评估用 oracle 均值。",
             "- diagnostics_seed_*_*.npz：固定上下文联合后验、D/U、G、NLL、熵和动作；不可选通道的 G/NLL 为 NaN，并附 available 掩码。",
             "- channel_metrics.csv / state_metrics.csv / actions.csv：逐通道、运行状态、动作明细。",
             "- metrics.json / checks.json：完整关联、分布及检查。",
             "- frozen_manifest.json / completion.json / artifact_manifest.json：协议、配置、数据、代码、环境和产物哈希。", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--v1-data-dir', type=Path)
    parser.add_argument('--protocol', type=Path)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--self-check', action='store_true', help='analytic helper checks only; never generate a cohort')
    args = parser.parse_args()
    helper_checks = helper_self_check()
    if args.self_check:
        print(json.dumps(helper_checks, ensure_ascii=False), flush=True)
        return
    if any(getattr(args,key) is None for key in ['v1_data_dir','protocol','config','output_dir']):
        parser.error('provide --v1-data-dir, --protocol, --config and --output-dir')
    config = json.loads(args.config.read_text(encoding='utf-8-sig'))
    expected_contexts = [{'name':'initial','observed_channels':[]}, {'name':'observed_0','observed_channels':[0]}, {'name':'observed_0_1','observed_channels':[0,1]}]
    if (config['seeds'] != [11,23,47] or config['scenarios'] != ['clean','perturbed']
        or config['cohort_namespace'] != 205 or config['runs_per_class'] != 80 or config['classes'] != 4
        or config['contexts'] != expected_contexts or config['quadrature_nodes'] != 641
        or config['lambdas'] != [0,0.1,0.3,1] or tuple(config['allowed_v1_npz_keys']) != ALLOWED_KEYS
        or config['correlation_near_constant_rtol'] != CORRELATION_NEAR_CONSTANT_RTOL
        or config['numerical_bound_tolerance'] != 1e-8 or config['device'] != 'CPU'
        or not config['no_parameter_selection'] or not config['no_accuracy_or_selected_action_gain_comparison']):
        raise ValueError('Configuration differs from the frozen diagnostic protocol')
    if sha(args.protocol) != config['protocol_sha256']:
        raise ValueError('Frozen protocol SHA256 mismatch')
    if sha(Path(generator.__file__)) != config['generator_sha256']:
        raise ValueError('Frozen generator SHA256 mismatch')
    if generator.CHANNELS != 12 or generator.FEATURE_START != 64 or generator.LENGTH != 96:
        raise ValueError('Generator dimensions changed')
    if config['cohort_namespace'] in generator.SPLIT_CODES.values():
        raise ValueError('Diagnostic namespace collides with original splits')
    out = args.output_dir
    if out.exists() and any(out.iterdir()):
        raise RuntimeError('Use a new empty diagnostic output directory')
    if out.resolve() == args.v1_data_dir.resolve() or args.v1_data_dir.resolve() in out.resolve().parents:
        raise ValueError('Diagnostic output must not be inside the v1 data directory')
    import scipy
    out.mkdir(parents=True, exist_ok=True)
    script_paths = [Path(__file__), Path(generator.__file__), Path(__file__).with_name('acquisition_core.py')]
    input_paths = {str(s): args.v1_data_dir / f'seed_{s}.npz' for s in config['seeds']}
    input_hashes = {s: sha(path) for s,path in input_paths.items()}
    frozen = {'started_utc':stamp(), 'protocol_sha256':sha(args.protocol), 'config_sha256':sha(args.config),
              'config':config, 'script_sha256':{p.name:sha(p) for p in script_paths},
              'v1_parameter_archive_sha256':input_hashes, 'allowed_npz_keys':list(ALLOWED_KEYS),
              'python':platform.python_version(), 'numpy':np.__version__, 'scipy':scipy.__version__,
              'platform':platform.platform(), 'device':'CPU', 'v1_run_arrays_loaded':False,
              'parameter_fitting_performed':False, 'diagnostic_cohort_used_for_tuning':False,
              'analytic_helper_self_checks':helper_checks}
    dump(out/'frozen_manifest.json', frozen)
    (out/'frozen_config.json').write_bytes(args.config.read_bytes())
    (out/'diagnostic_protocol_v2.md').write_bytes(args.protocol.read_bytes())
    started = time.perf_counter()
    results, all_channels, all_states, all_actions, all_run_seeds = [], [], [], [], set()
    cohort_checks = []
    for seed in config['seeds']:
        with np.load(input_paths[str(seed)], allow_pickle=False) as source:
            parameters = {key: np.array(source[key], copy=True) for key in ALLOWED_KEYS}
        assert parameters['truth_A'].shape == (12,12)
        for key in ALLOWED_KEYS[1:]:
            assert parameters[key].shape == (5,4,12)
        cohort = make_cohort(seed, parameters['truth_A'], config)
        current_seeds = set(map(int, cohort['run_seeds']))
        assert not all_run_seeds.intersection(current_seeds)
        all_run_seeds.update(current_seeds)
        cohort_path = out/f'cohort_seed_{seed}.npz'
        np.savez_compressed(cohort_path, **cohort)
        with np.load(cohort_path, allow_pickle=False) as reloaded:
            assert all(np.array_equal(reloaded[key], value) for key,value in cohort.items())
        cohort_checks.append({'seed':seed, 'runs':len(cohort['y']), 'class_counts':np.bincount(cohort['y']).tolist(),
                              'cohort_sha256':sha(cohort_path), 'exact_feature_recomputation':True,
                              'npz_readback_exact':True, 'new_namespace_seed_disjointness':True})
        for quality in config['scenarios']:
            result, channels, states, actions = diagnose_one(seed, quality, cohort,
                parameters[f'mu_{quality}'], parameters[f'var_{quality}'], config, out)
            results.append(result)
            all_channels.extend(channels); all_states.extend(states); all_actions.extend(actions)
            dump(out/f'metrics_seed_{seed}_{quality}.json', result)
            print(json.dumps({'completed_seed':seed, 'scenario':quality, 'seconds_so_far':round(time.perf_counter()-started,3)}), flush=True)
    expected_conditions = {(s,q) for s in config['seeds'] for q in config['scenarios']}
    assert {(r['seed'],r['scenario']) for r in results} == expected_conditions
    assert len(all_run_seeds) == 960
    warning_count = sum(sum(c['numerical'][key] for key in ['D_negative_count_beyond_tolerance','U_negative_count_beyond_tolerance','D_above_class_entropy_count','U_above_conditional_model_entropy_count']) for r in results for c in r['contexts'])
    after_hashes = {s:sha(path) for s,path in input_paths.items()}
    assert after_hashes == input_hashes
    assert {p.name:sha(p) for p in script_paths} == frozen['script_sha256']
    checks = {'passed':warning_count == 0, 'integrity_passed':True,
              'numerical_bounds_passed':warning_count == 0, 'conditions_complete':True, 'independent_run_count':960,
              'same_cohort_reused_across_prior_scenarios':True, 'cohorts':cohort_checks,
              'inputs_unchanged':True, 'scripts_unchanged_during_run':True,
              'runtime_loaded_v1_array_keys':list(ALLOWED_KEYS), 'old_run_or_performance_arrays_read':False,
              'numerical_bound_warning_count':int(warning_count), 'probability_clipping_count':0,
              'lambda0_equals_CMI':True, 'contexts_independently_rebuilt':True,
              'candidate_reveals_independent_from_fixed_context':True,
              'mechanism_MSE_decomposition_checked':True,
              'oracle_and_labels_not_passed_to_scoring_or_action_function':True}
    metrics = {'schema_version':'scm_diagnostics_v2', 'protocol_id':config['protocol_id'],
               'all_conditions':results, 'correlations_are_descriptive_no_p_values_or_CI':True,
               'initial_channel_count_per_parameter_group':12, 'independent_run_count':960,
               'new_system_generalization_evaluated':False, 'checks':checks}
    dump(out/'metrics.json', metrics); dump(out/'checks.json', checks)
    write_csv(out/'channel_metrics.csv', all_channels)
    write_csv(out/'state_metrics.csv', all_states)
    write_csv(out/'actions.csv', all_actions)
    (out/'diagnostic_report_zh.md').write_text(report_text(results,config,checks), encoding='utf-8')
    dump(out/'completion.json', {'complete':True, 'completed_utc':stamp(), 'elapsed_seconds':time.perf_counter()-started,
                                'independent_runs':960, 'conditions':len(results), 'contexts':18,
                                'channel_csv_rows':len(all_channels), 'state_csv_rows':len(all_states),
                                'action_csv_rows':len(all_actions), 'no_parameter_selection':True})
    dump(out/'artifact_manifest.json', {'files':{p.name:{'sha256':sha(p),'bytes':p.stat().st_size} for p in sorted(out.iterdir()) if p.is_file()},
                                       'created_utc':stamp(), 'input_hashes':input_hashes})
    print(json.dumps({'phase':'complete','output_dir':str(out),'integrity_passed':True,
                      'numerical_bounds_passed':warning_count == 0,
                      'numerical_bound_warning_count':int(warning_count)}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
