#!/usr/bin/env python3
"""COND-001 verified final report and portable review package; server only.

No fitting, scoring, new source selection, or rewriting existing artifacts.
The package excludes raw NPZ arrays/cache but records their frozen fingerprints.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import zipfile

CONDITIONS = ["mode1_mag50", "mode2_mag100"]
TITLES = {"mode1_mag50": "Mode1、50%故障幅度", "mode2_mag100": "Mode2、100%故障幅度"}
METHODS = ["CCG", "Global_OOF", "kNN", "Plug_in_EIG", "Posterior_separation", "CCG_deploy", "DGR_seed_mean"]
DISPLAY = {"CCG": "CCG", "Global_OOF": "Global OOF", "kNN": "kNN empirical gain", "Plug_in_EIG": "Plug-in EIG",
           "Posterior_separation": "Posterior separation", "CCG_deploy": "CCG部署似然对照", "DGR_seed_mean": "稳定直接收益回归（5seed均值）"}
KEYS = [("BAC_AUC", "budgets_0_1_2_4_8"), ("BAC_AUC", "all_budgets_0_to_16"),
        ("BAC", "budget_8"), ("BAC", "budget_16"), ("NLL", "budget_8"), ("NLL", "budget_16"),
        ("candidate_MSE", "decision_t_lt_16"), ("selected_realized_gain", "decision_t_lt_16"),
        ("candidate_MSE", "terminal_t_eq_16"), ("selected_realized_gain", "terminal_t_eq_16"),
        ("BAC", "full_41_channels"), ("NLL", "full_41_channels")]


def require(value, message):
    if not bool(value):
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def one(rows, **match):
    take = [row for row in rows if all(row.get(key) == value for key, value in match.items())]
    require(len(take) == 1, f"Expected exactly one row: {match}; found {len(take)}")
    return take[0]


def fmt(value):
    return "不适用" if value is None else f"{float(value):.9g}"


def interval(row, prefix="source"):
    return f"[{fmt(row[prefix+'_ci_low'])}, {fmt(row[prefix+'_ci_high'])}]"


def decision(row):
    low, high = row["seed_source_ci_low"], row["seed_source_ci_high"]
    if low > 0:
        return "来源与模型seed共同重采样的95%区间大于零，支持该条件下CCG的低预算诊断表现高于稳定学习式基线均值。"
    if high < 0:
        return "来源与模型seed共同重采样的95%区间小于零，支持该条件下稳定学习式基线均值的低预算诊断表现高于CCG。"
    return "来源与模型seed共同重采样的95%区间包含零，本条件下尚未确认CCG与稳定学习式基线均值的低预算诊断差异方向。"


def integrated_report(compact):
    lines = ["# COND-001：冻结模型的预定新工况验证", "",
        "本轮已完成两个预定官方TEP条件的来源审核、固定窗口接入、11种实际策略的完整读取轨迹、共享状态评价及独立统计复核。没有新增训练、目标域适配、参数搜索或修改Paper_lx_v8；CCG-G未参加本轮。", "",
        "两个条件均沿用Mode1、100%幅度下拟合的诊断器、原训练参考库、五个已选定直接收益回归检查点和全部策略参数。",
        "这是同一官方仿真数据来源的生产模式/故障幅度变化验证，不是新的真实工业数据来源。两个条件完整报告，不按表现筛选，不跨条件计算提升。", "",
        "## 来源、窗口与冻结边界", "",
        "每类先按Run编号升序选取20个元数据可读、与全部旧来源实际seed无交叠的记录，再检查固定[30,35)小时窗口；不完整或不合格窗口排除后不补样。HDF5组枚举失败时按预设规则逐一探查Run1至最多Run200，保存全部探查及不可读元数据记录；在读取信号或评价方法前冻结来源选择。输入为41个测量通道的100点窗口均值，缩放仅使用旧训练参数。", "",
        "固定物理时刻为30.00、30.05、…、34.95小时。官方文件的时间起点可能为0或0.05小时，因此分别按时间戳定位原始行[600,700)或[599,699)，所有100个时刻均以1e−8绝对容差核验。最初固定行号造成的失败尝试已归档；在任何方法评分前修正时间对齐并重新绑定协议。来源选择、物理窗口、特征、模型、参数和指标未改变，旧失败记录不计入本次最终窗口排除。", "",
        "|条件|选择前元数据技术排除|预选来源|实际纳入|固定窗口排除|类别|旧来源seed交叠|", "|---|---:|---:|---:|---:|---:|---:|"]
    for name in CONDITIONS:
        row = compact["conditions"][name]["boundary"]
        lines.append(f"|{TITLES[name]}|{len(row['technical_metadata_exclusions'])}|{row['selected']}|{row['included']}|{row['excluded_count']}|28|{row['old_numeric_seed_overlap']}|")
    cross = compact["cross_condition_seed_audit"]
    lines += ["", f"两条件预选seed交叠{cross['selected_seed_overlap_count']}个，实际纳入seed交叠{cross['included_seed_overlap_count']}个。区间分别在每个条件内按类别分层、来源运行配对抽样；共享seed不作为额外独立重复。",
              "六份旧来源清单均核查，包括旧排除记录和DGR-004 Run141–160。全部原始窗口均值、标签、通道顺序及原诊断库SHA通过独立准备审计。", "",
              "## 主要评价口径", "",
              "每条件主要终点是读取预算[0,1,2,4,8]上的BAC梯形积分除以8；主比较为CCG减五个稳定回归模型的指标均值，正值有利于CCG，单位为百分点。每个回归模型独立部署，没有集成后验或选证分数。",
              "2000次配对抽样同时报告固定五模型的来源区间，以及再重采样五个模型seed的来源＋seed区间。两个条件分别报告边际95%区间，没有跨条件多重性校正；不采用‘任一条件表现较好即整体确认’的判据。",
              "其他基线和预算为辅助比较。BAC按类别平衡，轨迹NLL按来源平均；共享状态先在来源内平均预算，再按类别平衡。候选MSE单位nats²，所选实际收益单位nats；真实TEP结果不是条件oracle regret。", ""]
    table_keys = KEYS[:8]
    for index, name in enumerate(CONDITIONS, 1):
        result = compact["conditions"][name]
        lines += [f"## 条件{index}：{TITLES[name]}", "",
                  "|方法|低预算BAC-AUC|0–16 BAC-AUC|BAC8|BAC16|NLL8|NLL16|候选MSE(t<16)|所选实际收益(t<16)|",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for method in METHODS:
            by_key = {(r["metric"], r["scope"]): r for r in result["metrics"] if r["method"] == method}
            values = [by_key[key]["value"] if key in by_key else None for key in table_keys]
            lines.append("|"+DISPLAY[method]+"|"+"|".join(fmt(value) for value in values)+"|")
        primary = result["primary"]
        lines += ["", f"**主要终点：** CCG−稳定回归均值={fmt(primary['difference'])}个百分点；固定五模型来源95%区间{interval(primary)}，来源＋seed区间{interval(primary, 'seed_source')}。{decision(primary)}", "",
                  "|比较（左−右）|指标/范围|差值|来源95%区间|来源＋seed95%区间|",
                  "|---|---|---:|---|---|"]
        for row in result["paired_comparisons"]:
            if (row["metric"], row["scope"]) not in [KEYS[0], KEYS[6], KEYS[7]]:
                continue
            if row["left"] not in ("CCG", "CCG_deploy") or row["right"] not in METHODS:
                continue
            lines.append(f"|{DISPLAY[row['left']]}−{DISPLAY[row['right']]}|{row['metric']}/{row['scope']}|{fmt(row['difference'])}|{interval(row)}|{interval(row, 'seed_source')}|")
        endpoint = result["full_diagnostician_endpoint"]
        lines += ["", f"**冻结诊断器的全41通道端点：** BAC={fmt(endpoint['BAC_percent'])}%，NLL={fmt(endpoint['NLL_nats'])} nats。该端点为共同诊断能力参照，使用的信息多于16次读取上限，不能混作同预算策略。",
                  "CCG部署似然对照固定其他评分规则，只替换参考候选似然；自主读取中状态和后验可以随选择分岔。它检验后端替换的实际策略结果，不单独隔离交叉拟合本身。", "",
                  "共享状态t=16的候选估值保存在独立行和完整表中，不属于最多读取16次的可决策范围；候选估值改善与完整轨迹BAC改善分别解释。", "",
                  "|共享状态诊断(t<16)|数值|来源95%区间|", "|---|---:|---|"]
        for row in result["shared_diagnostics"]:
            if row["scope"] == "decision_t_lt_16":
                lines.append(f"|{row['diagnostic']}|{row['value']}|[{row['ci_low']}, {row['ci_high']}]|")
        exclusions = Counter(row["reason"] for row in result["boundary"]["excluded_records"])
        technical = result["boundary"]["technical_metadata_exclusions"]
        lines += ["", "固定窗口排除原因：" + ("；".join(f"{reason}={count}" for reason, count in sorted(exclusions.items())) if exclusions else "无排除") + "。",
                  f"选择前不可读元数据技术排除{len(technical)}条，详情见boundary中的technical_metadata_exclusions和原始逐Run探查记录；这些未进入560个预选来源，不与窗口缺失混计，也不据此推断该官方条件的完整缺失率。",
                  "预选记录实际原始行区间计数：" + str(result["boundary"]["window"]["actual_selected_row_interval_counts"]) + "。",
                  "各类实际纳入数（IDV1至IDV28）：" + ", ".join(str(x) for x in result["boundary"]["class_counts"]) + "。", ""]
    lines += ["## 资源与核查", "", "|条件|方法|评分秒数|端到端记录秒数|每来源评分秒数|", "|---|---|---:|---:|---:|"]
    for name in CONDITIONS:
        for row in compact["conditions"][name]["resource"]["inference_costs"]:
            lines.append(f"|{TITLES[name]}|{row['method']}|{fmt(row.get('scoring_seconds'))}|{fmt(row.get('wall_seconds'))}|{fmt(row.get('scoring_seconds_per_source'))}|")
    lines += ["", "上述为各策略实际记录时间，不将评分时间与I/O/启动时间混称；五个稳定回归模型分别运行。共享状态评分用时、GPU峰值与独立复核用时保存在compact_results.json及各阶段JSON。",
              f"{compact['preservation']['protected_files']}份既有受保护产物的前后SHA全部相同。Paper_lx_v8的本机核查由主任务另外记录；本服务器任务没有改稿。",
              "两条件的后验、合法选证、实际收益、源级指标、所有bootstrap抽样值及CSV区间均由不导入评价器/分析器的验证脚本独立重构。旧训练小试及历史脚本归档保留；不要求历史小试的原脚本路径哈希等于后续增强版本。", "",
              "Mode2使用独立精度复核器，针对大数量级MSE的派生差值、标准差和区间传播float64重构误差界；BAC/BAC-AUC容差未改变，原验证脚本与Mode1验证记录保留。数值误差界与统计置信区间是不同概念，未据此修改任何实验数值。",
              *[warning["message"] for warning in compact["numeric_warnings"]], "",
              "## 产物与复现", "",
              "- `docs/compact_results.json`：两条件全精度主要指标、配对区间、来源排除、诊断端点和资源记录。",
              "- `analysis/<condition>/metrics.csv`、`paired_comparisons.csv`：全部方法、逐预算及t=16独立结果；全部五seed均保留。",
              "- `analysis/<condition>/bootstrap_draws.npz`：原始来源指标、来源及模型seed抽样索引、全精度抽样值；留在服务器，不打包原始NPZ。",
              "- `verification/<condition>.json`：正式独立核查；`data/boundary_<condition>.json`：来源和窗口审计。",
              f"- `{compact['figure_directory']}/*.{{pdf,svg,png}}`：四张新工况图；完整图注和精确绘图值同目录保存。",
              "- `COND001_review_bundle.zip`：可供导师审阅的代码、配置、文字记录、表格和图；不含原始数组/下载缓存。", "",
              "```bash", "# 所有命令在服务器 lx_project 项目内执行；已有输出不得覆盖", compact["reproduction"]["extract"], compact["reproduction"]["prepare"],
              *compact["reproduction"]["evaluate"], *compact["reproduction"]["analyze"], *compact["reproduction"]["verify"],
              compact["reproduction"]["figures"], compact["reproduction"]["finalize"], "```", "",
              "本轮按冻结协议保留两个条件的全部正负结果。新的工况证据与新的真实来源证据是不同问题；CCG-G的SCM之外支持仍未由本轮建立。后续是否改算法或改稿等待作者决定。", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--figures-name", default="figures")
    parser.add_argument("--expected-protected-files", type=int, default=2219)
    args = parser.parse_args()
    root, project = args.root.resolve(), args.project_root.resolve()
    require(platform.system() == "Linux" and root.is_relative_to("/home/ubuntu/lx_project") and
            project.is_relative_to("/home/ubuntu/lx_project"), "Finalization runs only on the authorized server")
    require(root.name == "ccg_condition_confirmation", "Unexpected experiment output directory")
    figures = root / args.figures_name
    require(figures.parent == root, "Figures must be inside this experiment")
    outputs = [root / "docs/compact_results.json", root / "docs/RESULTS_zh.md",
               root / "provenance/existing_artifacts_after.json", root / "COND001_review_bundle.zip", root / "completion.json"]
    require(not any(path.exists() for path in outputs), "Preserve existing finalization products; do not overwrite")
    tracked = {}

    def bound(path):
        path = Path(path).resolve(); tracked[str(path)] = sha(path); return path

    def verify_mapping(mapping):
        for path, expected in mapping.items():
            require(sha(bound(path)) == expected, f"Frozen formal input changed: {path}")

    protocol = read(bound(root / "configs/protocol.json"))
    require(protocol["status"] == "frozen", "Protocol was not frozen")
    preparation = read(bound(root / "data/preparation_complete.json"))
    require(preparation["status"] == "PASS", "Source preparation did not pass")
    figure_manifest = read(bound(figures / "manifest.json"))
    require(figure_manifest["status"] == "PASS" and figure_manifest["conditions"] == CONDITIONS and
            len(figure_manifest["figures"]) <= 5, "Both conditions and completed figures are required")
    verify_mapping(figure_manifest["input_sha256"])
    for stem in figure_manifest["figures"]:
        for extension in ("pdf", "svg", "png"):
            require((figures / f"{stem}.{extension}").is_file(), "Missing exported figure")
            bound(figures / f"{stem}.{extension}")
    compact = {"status": "PASS", "experiment": "COND-001", "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "Two prespecified new operating/severity conditions of the same official TEP simulator; frozen models, no target adaptation",
        "new_real_world_source": False, "CCG_G_evaluated": False, "new_training": False,
        "figure_directory": args.figures_name,
        "numeric_warnings": [],
        "conditions": {}, "cross_condition_seed_audit": preparation["cross_condition_seed_audit"]}
    import csv
    for name in CONDITIONS:
        verification = read(bound(root / "verification" / f"{name}.json"))
        require(verification["status"] == "PASS" and verification["statistics"]["status"] == "PASS" and
                verification["statistics"]["all_metrics_and_all_pair_intervals_reconstructed"] is True,
                f"Both formal state and statistical verifications required: {name}")
        verify_mapping(verification["inputs_sha256"])
        boundary_path = bound(root / "data" / f"boundary_{name}.json")
        boundary = read(boundary_path)
        require(boundary["status"] == "PASS" and boundary["condition"] == name, "Source audit differs")
        require(preparation["conditions"][name]["boundary_sha256"] == sha(boundary_path), "Boundary changed after preparation")
        require(boundary["cohort_sha256"] == sha(bound(root / "data" / f"cohort_{name}.npz")), "Prepared cohort hash differs")
        require(boundary["protocol_sha256"] == sha(root / "configs/protocol.json"), "Prepared protocol differs")
        analysis = root / "analysis" / name
        completed = read(bound(analysis / "completion.json"))
        summary = read(bound(analysis / "summary.json"))
        require(completed["status"] == summary["status"] == "PASS" and
                completed["summary_sha256"] == sha(analysis / "summary.json"), "Analysis completion differs")
        full = read(bound(analysis / "full_precision_results.json"))
        for section, filename, identity in (("metrics", "metrics.csv", ("method", "metric", "scope")),
                                            ("paired_comparisons", "paired_comparisons.csv", ("left", "right", "metric", "scope"))):
            table_path = bound(analysis / filename)
            with table_path.open(encoding="utf-8-sig", newline="") as stream:
                csv_rows = list(csv.DictReader(stream))
            keyed = {tuple(row[key] for key in identity): row for row in csv_rows}
            require(len(keyed) == len(csv_rows) == len(full[section]), "Full-precision JSON and verified CSV row counts differ")
            for row in full[section]:
                expected = keyed[tuple(row[key] for key in identity)]
                value_name = "value" if section == "metrics" else "difference"
                for key in (value_name, "source_ci_low", "source_ci_high", "seed_source_ci_low", "seed_source_ci_high"):
                    require(float(expected[key]) == float(row[key]), "Full-precision JSON differs from independently verified CSV")
        result_metrics = [r for r in full["metrics"] if (r["metric"], r["scope"]) in KEYS]
        result_pairs = [r for r in full["paired_comparisons"] if (r["metric"], r["scope"]) in KEYS]
        primary = one(result_pairs, left="CCG", right="DGR_seed_mean", metric="BAC_AUC", scope="budgets_0_1_2_4_8")
        require(primary["primary_contrast"] is True, "Primary comparison changed")
        require(set(r["method"] for r in result_metrics) == set(summary["methods"]), "A method was omitted")
        diagnostics_path = bound(analysis / "shared_diagnostics.csv")
        with diagnostics_path.open(encoding="utf-8-sig", newline="") as stream:
            diagnostics = list(csv.DictReader(stream))
        evaluation = read(bound(root / "evaluation" / name / "complete.json"))
        require(evaluation["status"] == "complete" and evaluation["model_fits"] == 0, "Formal evaluation incomplete or refitted")
        statistics = dict(verification["statistics"])
        precision = statistics.pop("precision_audit", None)
        if precision is None:
            precision_summary = {"available": False, "reason": "Original fixed-tolerance verifier passed for this condition"}
        else:
            unresolved = precision.get("numerically_unresolved_paired_quantities", [])
            precision_summary = {key: value for key, value in precision.items()
                                 if key not in ("records", "extended_checks", "numerically_unresolved_paired_quantities")}
            precision_summary.update(available=True, numerically_unresolved_paired_quantity_count=len(unresolved),
                                     full_records_path=f"verification/{name}.json")
            if unresolved:
                compact["numeric_warnings"].append({"cohort": name, "count": len(unresolved),
                    "message": f"{TITLES[name]}有{len(unresolved)}项配对量记录包含处于float64重构分辨范围内的估计或区间端点（包括零及极小量）；不据此宣称可分辨的非零改善。逐项标记见verification/{name}.json的precision_audit。",
                    "records_path": f"verification/{name}.json",
                    "field": "statistics.precision_audit.numerically_unresolved_paired_quantities"})
        compact["conditions"][name] = {"boundary": boundary, "primary": primary,
            "primary_decision": decision(primary), "metrics": result_metrics, "paired_comparisons": result_pairs,
            "full_diagnostician_endpoint": summary["full_diagnostician_endpoint"], "shared_diagnostics": diagnostics,
            "resource": {"inference_costs": summary["inference_costs"], "shared_evaluation": evaluation["shared_metadata"],
                         "trajectory_details": evaluation["trajectory_metadata"], "independent_verification_seconds": verification["runtime_seconds"],
                         "precision_audit_summary": precision_summary},
            "verification": {"status": "PASS", "statistics": statistics, "states": verification["state_artifacts"],
                             "precision_audit": precision_summary}}
    # Old project-relative artifacts are audited independently of current experiment inputs.
    before_path = bound(root / "provenance/existing_artifacts_before.json")
    old_hashes = read(before_path)
    require(len(old_hashes) == args.expected_protected_files, "Protected artifact inventory count differs")
    after_hashes = {}
    for relative, expected in old_hashes.items():
        path = (project / relative).resolve()
        require(path.is_relative_to(project), "Protected artifact escapes project root")
        actual = sha(path)
        require(actual == expected, f"Protected artifact changed: {relative}")
        after_hashes[relative] = actual
    preservation = {"status": "PASS", "protected_files": len(old_hashes), "before_manifest_sha256": sha(before_path),
                    "all_hashes_unchanged": True, "files_sha256": after_hashes,
                    "paper_local_audit": "Handled separately by the root task; no manuscript edits in this experiment"}
    compact["preservation"] = {k: v for k, v in preservation.items() if k != "files_sha256"}
    compact["reproduction"] = {
        "extract": f"/home/ubuntu/anaconda3/bin/python {root}/scripts/extract_aligned_windows.py --root {root} --project-root {project} --protocol {root}/configs/protocol.json --workers 16 --run-chunk-size 5",
        "prepare": f"{project}/.venv_torch/bin/python {root}/scripts/prepare_conditions.py --root {root} --project-root {project}",
        "evaluate": [f"{project}/.venv_torch/bin/python {root}/scripts/evaluate_conditions.py --root {root} --project-root {project} --cohort {name}" for name in CONDITIONS],
        "analyze": [f"{project}/.venv_torch/bin/python {root}/scripts/analyze_conditions.py --root {root} --cohort {name}" for name in CONDITIONS],
        "verify": [f"{project}/.venv_torch/bin/python {root}/scripts/{'verify_conditions_precision.py' if name == 'mode2_mag100' else 'verify_conditions.py'} --root {root} --project-root {project} --cohort {name}" for name in CONDITIONS],
        "figures": f"/home/ubuntu/anaconda3/bin/python {root}/scripts/{'build_figures_final.py' if args.figures_name == 'figures_final' else 'build_figures.py'} --root {root} --output-name {args.figures_name}",
        "finalize": f"{project}/.venv_torch/bin/python {root}/scripts/finalize_results.py --root {root} --project-root {project} --figures-name {args.figures_name}"}
    bound(Path(__file__))
    require(tracked == {path: sha(path) for path in tracked}, "A verified formal input changed before finalization")
    (root / "docs").mkdir(exist_ok=True)
    write_json(outputs[2], preservation)
    write_json(outputs[0], compact)
    with outputs[1].open("x", encoding="utf-8") as stream:
        stream.write(integrated_report(compact))
    # Preserve and package the archived smoke source without asserting that its
    # historical original path hash matches the current enhanced evaluator.
    source_files = []
    for directory in ("scripts", "configs", "docs", "provenance", "verification", "analysis", args.figures_name, "logs"):
        base = root / directory
        for path in sorted(base.rglob("*")):
            if path.is_file() and path.suffix.lower() not in (".npz", ".npy", ".pyc", ".zip") and "__pycache__" not in path.parts:
                source_files.append(path)
    for path in sorted((root / "smoke").rglob("*")):
        if path.is_file() and path.suffix.lower() in (".json", ".py", ".md", ".txt", ".log"):
            source_files.append(path)
    for pattern in ("boundary_*.json", "preparation_complete.json", "audit_report.json", "audit_context.json", "extraction_authorization.json", "extraction_complete.json"):
        source_files.extend(sorted((root / "data").glob(pattern)))
    for name in CONDITIONS:
        for filename in ("selection_manifest.jsonl", "run_manifest.jsonl", "audit_summary.json", "extraction_summary.json",
                         "run_key_inventory.json", "metadata_access_exclusions.jsonl"):
            source_files.append(root / "data" / name / filename)
    source_files = sorted(set(source_files))
    package_hashes = {str(path.relative_to(root)): sha(path) for path in source_files}
    with zipfile.ZipFile(outputs[3], "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in source_files:
            archive.write(path, str(path.relative_to(root)))
        archive.writestr("PACKAGE_MANIFEST.json", json.dumps({"experiment": "COND-001", "status": "PASS",
            "files_sha256": package_hashes, "file_count": len(source_files),
            "excluded": "Raw NPZ/NPY, HDF5, HTTP cache and checkpoint arrays remain on server"}, indent=2)+"\n")
    require(package_hashes == {str(path.relative_to(root)): sha(path) for path in source_files}, "A packaged source file changed")
    require(tracked == {path: sha(path) for path in tracked}, "A verified formal input changed while packaging")
    completion = {"status": "PASS", "experiment": "COND-001", "created_utc": datetime.now(timezone.utc).isoformat(),
        "conditions": CONDITIONS, "all_formal_verifications_pass": True, "protected_files": len(old_hashes),
        "protected_hashes_unchanged": True, "new_training": False, "CCG_G_evaluated": False,
        "numeric_warning_counts": {row["cohort"]: row["count"] for row in compact["numeric_warnings"]},
        "review_package": {"path": str(outputs[3]), "sha256": sha(outputs[3]), "bytes": outputs[3].stat().st_size,
                           "source_files_preserved": len(source_files), "raw_arrays_included": False},
        "final_outputs_sha256": {str(path.relative_to(root)): sha(path) for path in outputs[:-1]},
        "figures": figure_manifest["figures"], "verified_inputs_sha256": tracked}
    write_json(outputs[4], completion)
    print(json.dumps({"status": "PASS", "report": str(outputs[1]), "package": str(outputs[3]),
                      "protected_files": len(old_hashes), "packaged_source_files": len(source_files)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
