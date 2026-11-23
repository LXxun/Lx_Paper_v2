"""Lossless, deterministic maintenance normalization. Originals are read-only.

Only source headers identify canonical fields. Rules identify text candidates,
never physical causes, completed actions or a gold-standard diagnostic label.
Run from any cwd using Python; xlrd is included under scripts/vendor.
"""
from __future__ import annotations

import collections
import csv
import datetime as dt
import hashlib
import json
import math
import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data_deal_later" / "maintenance"
sys.path.insert(0, str(Path(__file__).resolve().parent / "vendor"))
import xlrd
import openpyxl
from openpyxl.utils.datetime import from_excel

sys.stdout.reconfigure(encoding="utf-8")


def dump(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(dump(value).encode("utf-8")).hexdigest()


def raw_value(value):
    if isinstance(value, (dt.datetime, dt.date, dt.time)):
        return value.isoformat()
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def text(value):
    if value is None:
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip()


def conservative(value):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text(value)))


def identifier(value):
    return text(value)


def column_name(index):
    out = ""
    while index:
        index, mod = divmod(index - 1, 26)
        out = chr(65 + mod) + out
    return out


PENDING = re.compile(r"待查|待修|待更换|待处理|待确认|后续处理|计划|拟更换|拟进行|尚未|未完成|未实施|未执行")
UNKNOWN = re.compile(r"原因不明|原因未知|原因不清|未找到原因|未查明|未明确|无法确定|不详|待查")
PLACEHOLDERS = {"/", "\\", "-", "--", "—", "——", "N/A", "NA", "NULL", "null"}
RULES = {
    "check_candidate": re.compile(r"检查|检测|测试|测量|试车|试运行|试加工|标定|排查"),
    "action_candidate": re.compile(r"更换|换新|替换|对换|对调|对串|清洁|清理|调整|重启|复位|修复|紧固|拆卸|拆检|重新安装|加油|润滑"),
    "outcome_statement_candidate": re.compile(r"正常|异常|无效|有效|恢复|依旧|仍然|消失|排除|未解决|未排除|未复现|解决|不再|NOK|\bOK\b", re.I),
    "cause_statement_candidate": re.compile(r"原因|导致|引起|造成|因为|由于|判断为|判定为"),
    "pending_statement_candidate": PENDING,
    "unknown_statement_candidate": UNKNOWN,
}


def status(value):
    v = text(value)
    if not v:
        kind = "missing"
    elif v in PLACEHOLDERS:
        kind = "placeholder"
    elif re.fullmatch(r"(?:未知|不详|不明|待查|原因不明|原因未知|原因不清|未找到原因|未查明|未明确|无法确定)[。.!！\s]*", v):
        kind = "explicit_unknown"
    else:
        kind = "present"
    return {"status": kind, "contains_pending_cue": bool(PENDING.search(v)), "contains_unknown_cue": bool(UNKNOWN.search(v))}


def parse_date(value, date_mode=0, xlsx_epoch=None):
    """Parse only an explicit full date or plausible Excel serial; never infer year."""
    raw = raw_value(value)
    v = text(raw)
    if not v:
        return None, "missing", None
    date = None
    precision = "datetime"
    method = None
    if isinstance(value, dt.datetime):
        date, method = value, "excel_datetime_cell"
    elif isinstance(value, dt.date):
        date, method, precision = dt.datetime.combine(value, dt.time()), "excel_date_cell", "date"
    elif re.fullmatch(r"\d{4,5}(?:\.\d+)?", v) and 20000 <= float(v) <= 60000:
        try:
            date = from_excel(float(v), xlsx_epoch) if xlsx_epoch is not None else xlrd.xldate_as_datetime(float(v), date_mode)
            if not isinstance(date, dt.datetime):
                return None, "invalid", "serial_not_full_date"
            precision = "date" if float(v).is_integer() else "datetime"
            method = "excel_serial"
        except (ValueError, OverflowError, TypeError, xlrd.xldate.XLDateError):
            return None, "invalid", "excel_serial_error"
    else:
        normalized = unicodedata.normalize("NFKC", v).strip()
        m = re.fullmatch(r"(\d{4})[./年-](\d{1,2})[./月-](\d{1,2})(?:日)?(?:[ T](\d{1,2}):(\d{1,2})(?::(\d{1,2})(?:\.\d+)?)?)?(?:\s*(白|夜)(?:班)?)?", normalized)
        if m:
            try:
                year, month, day, hour, minute, second, shift = m.groups()
                date = dt.datetime(int(year), int(month), int(day), int(hour or 0), int(minute or 0), int(second or 0))
                precision = "datetime" if hour is not None else "date"
                method = "explicit_full_date" + ("_with_shift" if shift else "")
            except ValueError:
                return None, "invalid", "invalid_calendar_date"
        elif re.fullmatch(r"\d{1,2}[-./月]\d{1,2}(?:日)?(?:白|夜|早|晚)?(?:班)?", normalized):
            return None, "partial", "year_not_recorded"
        else:
            return None, "invalid", "unrecognized_date_text"
    if not 1930 <= date.year <= 2100:
        return None, "invalid", "year_out_of_bounds"
    result = date.date().isoformat() if precision == "date" else date.isoformat(timespec="seconds")
    return result, "parsed", method


def worksheet_rows(path):
    """Read every worksheet, including auxiliary sheets, without modifying workbooks."""
    if path.suffix.lower() == ".xls":
        book = xlrd.open_workbook(str(path), on_demand=True)
        try:
            for sheet in book.sheets():
                yield sheet.name, [sheet.row_values(i) for i in range(sheet.nrows)], {"date_mode": book.datemode, "xlsx_epoch": None}
        finally:
            book.release_resources()
    else:
        book = openpyxl.load_workbook(path, read_only=True, data_only=True)
        try:
            for sheet in book:
                yield sheet.title, list(sheet.values), {"date_mode": 0, "xlsx_epoch": book.epoch}
        finally:
            book.close()


def make_raw(headers, values):
    assert len(headers) == len(set(headers)), "Duplicate source headers require explicit keys"
    return {h: raw_value(values[i]) if i < len(values) else None for i, h in enumerate(headers)}


def number(value):
    try:
        n = float(text(value))
        return n if math.isfinite(n) else None
    except ValueError:
        return None


def mapping(dataset):
    return {
        "saic": {"source_record_id": "工单号", "occurred_at": "发生时间", "equipment_raw": "设备", "line_raw": "生产线", "symptom": "问题描述", "process_text": "过程描述", "cause_category": "原因归类", "action_text": None, "result_text": None},
        "baolong": {"source_record_id": "故障ID", "occurred_at": "日期", "equipment_raw": "设备工位名称", "line_raw": "产线名称", "symptom": "故障现象", "process_text": None, "cause_category": None, "action_text": "处理方式", "result_text": None},
        "comac": {"source_record_id": "序号", "occurred_at": "发生日期", "equipment_raw": "机号", "line_raw": None, "symptom": "故障描述", "process_text": None, "cause_category": None, "action_text": "采取的措施", "result_text": None},
    }[dataset]


def canonical(dataset, raw, path, sheet, row, date_info):
    fm = mapping(dataset)
    get = lambda name: text(raw.get(fm[name])) if fm.get(name) else ""
    source_id = get("source_record_id")
    rid = dataset + ":" + (source_id if source_id else "row-" + digest([str(path.relative_to(ROOT)), sheet, row])[:20])
    if dataset == "comac":
        # The source sequence is not documented as a globally unique business ID.
        rid = "comac:" + digest(raw)[:24]
    date_raw = raw.get(fm["occurred_at"])
    date, date_status, date_method = parse_date(date_raw, **date_info)
    line, equipment = get("line_raw"), get("equipment_raw")
    key = dataset + ":" + digest([conservative(line), conservative(equipment)])[:24] if equipment else None
    rec = {
        "record_id": rid,
        "source_dataset": dataset,
        "record_type": "work_order" if dataset == "saic" else "maintenance_record",
        "source_record_id": source_id,
        "source_file": path.relative_to(ROOT).as_posix(),
        "source_sheet": sheet,
        "source_row": row,
        "occurred_at": date,
        "date_raw": date_raw,
        "date_status": date_status,
        "date_parse_method": date_method,
        "equipment_raw": equipment,
        "equipment_key": key,
        "line_raw": line,
        "symptom": get("symptom"),
        "process_text": get("process_text"),
        "cause_category": get("cause_category"),
        "why_original": [text(raw.get(f"Why{i}")) for i in range(1, 6)] if dataset == "saic" else [],
        "action_text": get("action_text"),
        "result_text": "",
        "source_category": text(raw.get("类别")) if dataset == "baolong" else "",
        "title": text(raw.get("工单描述" if dataset == "saic" else "标题" if dataset == "comac" else "")),
        "quality_flags": [],
        "field_status": {},
        "source_field_map": fm,
        "raw_fields": raw,
        "label_provenance": "source_record_only; not independently verified physical root cause",
        "semantic_annotation_status": "not_manually_verified; rule_candidates_only",
    }
    flags = rec["quality_flags"]
    for field in ["symptom", "process_text", "cause_category", "action_text", "result_text"]:
        st = status(rec[field])
        st["source_field_available"] = fm.get(field) is not None
        rec["field_status"][field] = st
        if fm.get(field) and st["status"] == "missing":
            flags.append("missing_" + field)
        if st["status"] in {"placeholder", "explicit_unknown"}:
            flags.append(field + "_" + st["status"])
    if not equipment:
        flags.append("missing_equipment")
    if date_status != "parsed":
        flags.append("date_" + date_status)
    if not source_id:
        flags.append("missing_source_record_id")
    if dataset == "saic":
        if rec["symptom"] and rec["why_original"][0] and re.sub(r"\s", "", rec["symptom"]) == re.sub(r"\s", "", rec["why_original"][0]):
            flags.append("why1_repeats_symptom_whitespace_normalized")
        if text(raw.get("是否没有找到问题的根本原因？")):
            flags.append("source_root_cause_unknown_indicator_recorded")
        rec["source_validation_fields"] = {k: text(raw.get(k)) for k in ["功能验证", "质量验证", "是否没有找到问题的根本原因？"]}
        rec["why_status"] = [status(value) for value in rec["why_original"]]
    if dataset == "baolong":
        count = number(raw.get("累计次数"))
        duration = number(raw.get("累计时间（分钟）"))
        rec["cumulative_count"] = count
        rec["cumulative_minutes"] = duration
        rec["time_range_raw"] = text(raw.get("故障起止时间"))
        reasons = []
        if count is not None and count > 1:
            reasons.append("source_cumulative_count_gt_1")
        normalized_time = unicodedata.normalize("NFKC", rec["time_range_raw"])
        m = re.fullmatch(r"\s*(\d{1,2}):(\d{2})\s*[-~～—至]\s*(\d{1,2}):(\d{2})\s*", normalized_time)
        if m:
            h1, m1, h2, m2 = map(int, m.groups())
            if h1 < 24 and h2 < 24 and m1 < 60 and m2 < 60:
                span = ((h2 * 60 + m2) - (h1 * 60 + m1)) % 1440
                if span == 720:
                    reasons.append("12_hour_shift_interval")
        if re.search(r"白班|夜班|早班|晚班|全天|全班", rec["time_range_raw"]):
            reasons.append("explicit_shift_word")
        if reasons:
            rec["record_type"] = "aggregate_record"
            flags.append("aggregate_not_single_failure_event")
        rec["aggregation_basis"] = reasons
        if count is None or count < 1 or not count.is_integer():
            flags.append("cumulative_count_missing_or_invalid")
        if duration is None or duration < 0:
            flags.append("cumulative_minutes_missing_or_invalid")
    return rec


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    source_roots = [ROOT / "数据", ROOT / "要提交数据"]
    saic = sorted(p for p in (ROOT / "数据").rglob("*.xls") if "设备问题解决报告" in p.parts)
    main_baolong = sorted((ROOT / "数据").rglob("maintain_record_summary.xlsx"))
    small_baolong = sorted((ROOT / "数据").rglob("保隆公司原始数据.xlsx"))
    comac = sorted(p for r in source_roots for p in r.rglob("飞机运行故障清单20230220.xls"))
    assert len(saic) == 12 and len(main_baolong) == 1 and len(small_baolong) == 1 and len(comac) == 4
    sources = saic + main_baolong + small_baolong + comac
    hashes_before = {p.relative_to(ROOT).as_posix(): sha(p) for p in sources}
    records = []
    rid_map = {}
    content_maps = collections.defaultdict(list)
    source_summary = []
    devices = {}
    flags_count = collections.Counter()
    clause_types = collections.Counter()
    source_rows_count = 0
    ancillary_count = 0
    clause_count = 0
    csv_formula_escape_counts = collections.Counter()
    small_mappings = collections.Counter()
    projection_variants = []
    handled_copies = []
    paths = {name: OUT / name for name in ["records.jsonl", "records.csv", "source_rows.jsonl", "quality_flags.jsonl", "devices.jsonl", "clauses.jsonl", "ancillary_rows.jsonl"]}

    with paths["source_rows.jsonl"].open("w", encoding="utf-8", newline="\n") as sf, paths["ancillary_rows.jsonl"].open("w", encoding="utf-8", newline="\n") as af:
        for dataset, candidates in [("saic", saic), ("baolong", main_baolong), ("comac", comac)]:
            for pi, path in enumerate(candidates):
                info = {"source_file": path.relative_to(ROOT).as_posix(), "sha256": hashes_before[path.relative_to(ROOT).as_posix()], "dataset": dataset, "sheets": []}
                for si, (sheet, all_rows, date_info) in enumerate(worksheet_rows(path)):
                    if si != 0:
                        n = 0
                        for rowno, values in enumerate(all_rows, 1):
                            if any(text(v) for v in values):
                                af.write(dump({"source_file": info["source_file"], "source_sheet": sheet, "source_row": rowno, "record_type": "unheaded_auxiliary_row", "raw_cells": {column_name(i + 1): raw_value(v) for i, v in enumerate(values)}, "reason_not_in_records": "auxiliary sheet without business schema"}) + "\n")
                                ancillary_count += 1
                                n += 1
                        info["sheets"].append({"name": sheet, "worksheet_rows": len(all_rows), "nonempty_rows": n, "role": "auxiliary_preserved"})
                        continue
                    original_headers = [raw_value(v) for v in all_rows[0]]
                    headers = [text(v) for v in original_headers]
                    assert len(headers) == len(set(headers))
                    sinfo = {"name": sheet, "header_row": 1, "headers_raw": original_headers, "column_map": {h: column_name(i + 1) for i, h in enumerate(headers)}, "rows": 0}
                    for rowno, values in enumerate(all_rows[1:], 2):
                        if not any(text(v) for v in values):
                            continue
                        raw = make_raw(headers, values)
                        rec = canonical(dataset, raw, path, sheet, rowno, date_info)
                        rid = rec["record_id"]
                        content_key = digest(raw)
                        if dataset == "comac" and pi > 0:
                            matches = content_maps[(dataset, content_key)]
                            if not matches:
                                raise AssertionError(f"Unexpected new COMAC record in copy: {path}:{rowno}")
                            relation = "exact_raw_fields_copy"
                            linked = matches
                        else:
                            if rid in rid_map:
                                # Preserve repeated identical source rows if they are not copies.
                                rid += ":row-" + digest([info["source_file"], sheet, rowno])[:12]
                                rec["record_id"] = rid
                                rec["quality_flags"].append("repeated_source_identifier_preserved")
                            records.append(rec)
                            rid_map[rid] = rec
                            content_maps[(dataset, content_key)].append(rid)
                            linked = [rid]
                            relation = "canonical_source_row"
                        sf.write(dump({"source_row_id": "row:" + digest([info["source_file"], sheet, rowno])[:24], "record_ids": linked, "source_dataset": dataset, "source_file": info["source_file"], "source_sheet": sheet, "source_row": rowno, "source_file_sha256": info["sha256"], "relation": relation, "match_basis": "full_raw_fields_exact" if relation != "canonical_source_row" else "primary_source", "raw_fields": raw}) + "\n")
                        source_rows_count += 1
                        sinfo["rows"] += 1
                    info["sheets"].append(sinfo)
                source_summary.append(info)
                print(dump({"read": info["source_file"], "records_total": len(records)}), flush=True)

        projection_fields = ["设备工位名称", "故障起止时间", "故障现象", "处理方式", "类别", "责任部门"]
        projection = collections.defaultdict(list)
        for rec in records:
            if rec["source_dataset"] == "baolong":
                projection[tuple(text(rec["raw_fields"].get(k)) for k in projection_fields)].append(rec["record_id"])
        for path in small_baolong:
            info = {"source_file": path.relative_to(ROOT).as_posix(), "sha256": hashes_before[path.relative_to(ROOT).as_posix()], "dataset": "baolong_projection", "sheets": []}
            for sheet, all_rows, date_info in worksheet_rows(path):
                headers = [text(v) for v in all_rows[0]]
                assert headers == projection_fields
                n = 0
                for rowno, values in enumerate(all_rows[1:], 2):
                    if not any(text(v) for v in values):
                        continue
                    raw = make_raw(headers, values)
                    linked = projection[tuple(text(raw.get(k)) for k in projection_fields)]
                    ambiguity = "unique" if len(linked) == 1 else "multiple_possible_original_records" if linked else "unmatched_variant_preserved"
                    small_mappings[ambiguity] += 1
                    variant_id = None
                    if not linked:
                        variant = canonical("baolong", raw, path, sheet, rowno, date_info)
                        variant_id = "baolong_projection:row-" + str(rowno)
                        variant["record_id"] = variant_id
                        variant["record_type"] = "projection_variant"
                        variant["quality_flags"].append("projection_does_not_exactly_match_primary")
                        candidate_matches = []
                        for original in records:
                            if original["source_dataset"] != "baolong":
                                continue
                            diff = [k for k in projection_fields if text(raw.get(k)) != text(original["raw_fields"].get(k))]
                            if len(diff) == 1:
                                candidate_matches.append({"record_id": original["record_id"], "differing_field": diff[0], "primary_value": original["raw_fields"].get(diff[0]), "projection_value": raw.get(diff[0]), "status": "five_of_six_fields_match; identity_not_verified"})
                        variant["possible_primary_records"] = candidate_matches
                        variant["use_policy"] = "preserved alternative source version, not automatically merged or counted as independent event"
                        projection_variants.append(variant)
                    sf.write(dump({"source_row_id": "row:" + digest([info["source_file"], sheet, rowno])[:24], "record_ids": linked, "variant_record_id": variant_id, "source_dataset": "baolong", "source_file": info["source_file"], "source_sheet": sheet, "source_row": rowno, "source_file_sha256": info["sha256"], "relation": "six_field_projection" if linked else "projection_variant", "match_basis": "six_source_fields_equal_after_edge_whitespace_trim_and_numeric_format" if linked else "no_exact_six_field_match; raw variant separately preserved", "link_status": ambiguity, "raw_fields": raw}) + "\n")
                    n += 1
                    source_rows_count += 1
                info["sheets"].append({"name": sheet, "header_row": 1, "headers_raw": [raw_value(v) for v in all_rows[0]], "column_map": {h: column_name(i + 1) for i, h in enumerate(headers)}, "rows": n})
            source_summary.append(info)

    # Identify exact duplicate content excluding only source ID; retain separate records.
    repeat_groups = collections.defaultdict(list)
    for rec in records:
        id_field = rec["source_field_map"]["source_record_id"]
        content = {k: v for k, v in rec["raw_fields"].items() if k != id_field}
        repeat_groups[(rec["source_dataset"], digest(content))].append(rec)
    repeated_content_groups = []
    for (dataset, h), members in repeat_groups.items():
        if len(members) > 1:
            repeated_content_groups.append({"content_group_id": "same-content:" + h[:24], "source_dataset": dataset, "record_ids": [r["record_id"] for r in members], "policy": "separate business records retained; same content is not proof of same physical event"})
            for rec in members:
                rec["quality_flags"].append("exact_other_fields_repeated_different_source_record")
                rec["same_content_group"] = "same-content:" + h[:24]

    clause_fields = {
        "saic": ["问题描述", "过程描述", "Why1", "Why2", "Why3", "Why4", "Why5", "功能验证", "质量验证"] + [f"长期措施{i}" for i in range(1, 6)],
        "baolong": ["故障现象", "处理方式"],
        "comac": ["标题", "故障描述", "采取的措施", "历史情况及其他信息", "风险描述"],
    }
    csv_fields = ["record_id", "source_dataset", "record_type", "source_record_id", "source_file", "source_sheet", "source_row", "occurred_at", "date_raw", "date_status", "date_parse_method", "equipment_raw", "equipment_key", "line_raw", "symptom", "process_text", "cause_category", "why_original", "action_text", "result_text", "source_category", "title", "quality_flags", "field_status", "source_field_map", "raw_fields"]
    with paths["records.jsonl"].open("w", encoding="utf-8", newline="\n") as rf, paths["records.csv"].open("w", encoding="utf-8-sig", newline="") as cf, paths["quality_flags.jsonl"].open("w", encoding="utf-8", newline="\n") as qf, paths["clauses.jsonl"].open("w", encoding="utf-8", newline="\n") as clf:
        writer = csv.DictWriter(cf, fieldnames=csv_fields, extrasaction="ignore")
        writer.writeheader()
        for rec in records:
            dataset = rec["source_dataset"]
            field_cues = []
            for field in clause_fields[dataset]:
                raw_text = rec["raw_fields"].get(field)
                if not isinstance(raw_text, str) or not raw_text.strip():
                    continue
                for match in re.finditer(r"[^。；;\r\n]+", raw_text):
                    raw_segment = match.group(0)
                    left = len(raw_segment) - len(raw_segment.lstrip())
                    right = len(raw_segment.rstrip())
                    if right <= left:
                        continue
                    start, end = match.start() + left, match.start() + right
                    segment = raw_text[start:end]
                    kinds = [k for k, pattern in RULES.items() if pattern.search(segment)]
                    if field in ["问题描述", "故障现象", "故障描述", "标题"]:
                        kinds.append("source_symptom_field")
                    if field.startswith("Why"):
                        kinds.append("source_why_field")
                    if field in ["处理方式", "采取的措施"] or field.startswith("长期措施"):
                        kinds.append("source_action_field")
                    if field in ["功能验证", "质量验证"]:
                        kinds.append("source_validation_field")
                    if not kinds:
                        kinds.append("unclassified_text")
                    if "pending_statement_candidate" in kinds:
                        field_cues.append("text_contains_pending_cue")
                    if "unknown_statement_candidate" in kinds:
                        field_cues.append("text_contains_unknown_cue")
                    clause = {"clause_id": "clause:" + digest([rec["record_id"], field, start, end])[:24], "record_id": rec["record_id"], "source_dataset": dataset, "source_field": field, "source_file": rec["source_file"], "source_sheet": rec["source_sheet"], "source_row": rec["source_row"], "span_start": start, "span_end": end, "span_indexing": "Python Unicode codepoints, zero-based, end-exclusive, against raw_fields[source_field]", "text": segment, "candidate_types": kinds, "annotation_method": "keyword_rules_v1; source_field_roles", "semantic_status": "unverified_candidate; no_execution_or_causality_asserted"}
                    assert raw_text[start:end] == clause["text"]
                    clf.write(dump(clause) + "\n")
                    clause_count += 1
                    clause_types.update(kinds)
            rec["quality_flags"] = sorted(set(rec["quality_flags"] + field_cues))
            flags_count.update(rec["quality_flags"])
            qf.write(dump({"record_id": rec["record_id"], "quality_flags": rec["quality_flags"], "date_status": rec["date_status"], "field_status": rec["field_status"], "policy": "flags describe source completeness/rule cues, not expert validity"}) + "\n")
            rf.write(dump(rec) + "\n")
            row = {k: dump(v) if isinstance(v, (dict, list)) else v for k, v in rec.items()}
            for field, value in list(row.items()):
                if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
                    row[field] = "'" + value
                    csv_formula_escape_counts[field] += 1
            writer.writerow(row)
            if rec["equipment_key"]:
                key = rec["equipment_key"]
                dev = devices.setdefault(key, {"equipment_key": key, "source_dataset": dataset, "line_normalized": conservative(rec["line_raw"]), "equipment_normalized": conservative(rec["equipment_raw"]), "raw_variants": set(), "record_count": 0, "first_date": None, "last_date": None, "identity_scope": "source dataset plus production line plus normalized equipment label; not verified physical asset", "normalization": "NFC + trim + collapse whitespace; case, punctuation and digits retained"})
                dev["raw_variants"].add(rec["equipment_raw"])
                dev["record_count"] += 1
                if rec["occurred_at"]:
                    dev["first_date"] = min(dev["first_date"], rec["occurred_at"]) if dev["first_date"] else rec["occurred_at"]
                    dev["last_date"] = max(dev["last_date"], rec["occurred_at"]) if dev["last_date"] else rec["occurred_at"]
    with paths["devices.jsonl"].open("w", encoding="utf-8", newline="\n") as f:
        for key, dev in sorted(devices.items()):
            dev["raw_variants"] = sorted(dev["raw_variants"])
            f.write(dump(dev) + "\n")

    assert len(records) == 23325 + 36515 + 5067
    assert len(rid_map) == len(records)
    assert source_rows_count == 23325 + 36515 + 5067 * 4 + 4299
    assert all(sha(ROOT / p) == h for p, h in hashes_before.items()), "Source file changed"
    by_dataset = {}
    for dataset in ["saic", "baolong", "comac"]:
        rs = [r for r in records if r["source_dataset"] == dataset]
        by_dataset[dataset] = {"records": len(rs), "raw_field_count_distribution": dict(collections.Counter(len(r["raw_fields"]) for r in rs)), "record_types": dict(collections.Counter(r["record_type"] for r in rs)), "date_status_counts": dict(collections.Counter(r["date_status"] for r in rs)), "date_parse_methods": dict(collections.Counter(r["date_parse_method"] for r in rs)), "nonempty_fields": {field: sum(bool(r[field]) for r in rs) for field in ["symptom", "process_text", "action_text", "cause_category", "equipment_raw"]}, "flag_counts": dict(collections.Counter(flag for r in rs for flag in r["quality_flags"])), "date_min": min((r["occurred_at"] for r in rs if r["occurred_at"]), default=None), "date_max": max((r["occurred_at"] for r in rs if r["occurred_at"]), default=None)}
    summary = {"schema_version": "maintenance_v1", "records": len(records), "source_rows": source_rows_count, "source_files": len(sources), "ancillary_rows": ancillary_count, "clauses": clause_count, "equipment_keys": len(devices), "by_dataset": by_dataset, "quality_flag_counts": dict(flags_count), "clause_candidate_type_counts": dict(clause_types), "baolong_projection_mapping": dict(small_mappings), "same_content_different_id_groups": len(repeated_content_groups), "source_files_unchanged": True, "validation": {"unique_record_ids": True, "all_clause_spans_exact": True, "all_comac_copies_matched_exact_raw_fields": True, "all_baolong_projection_rows_matched": True, "expected_source_and_canonical_counts": True}, "rules": {"deduplication": "COMAC copies linked by exact full raw fields. Baolong six-column projection linked to all possible primary rows; no invented unique match. Distinct business IDs retained.", "text": "Canonical fields trim edge whitespace and standardize integer-valued numeric rendering; original typed values retained in raw_fields, original headers and cell columns in source_manifest.json.", "dates": "Explicit year-month-day or Excel serial only; no inferred years for partial dates.", "result_text": "Empty when no dedicated result source field; outcomes inside prose remain source text and unverified clause candidates.", "cause_category": "Only original SAIC cause-category field; Baolong operational category separately retained as source_category. Neither is verified physical ground truth.", "record_type": "Baolong count>1, 12-hour interval or explicit shift word marked aggregate_record; not split into fabricated events.", "privacy": "Complete local internal-use data. Names and other original fields are preserved for traceability; not a public-release anonymized dataset.", "csv": "UTF-8 BOM, embedded objects JSON encoded, literal source text preserved. JSONL is the authoritative machine-readable format."}}
    summary["validation"].pop("all_baolong_projection_rows_matched")
    summary["validation"]["all_baolong_projection_rows_preserved"] = True
    summary["projection_variant_records"] = len(projection_variants)
    summary["csv_formula_escape_counts"] = dict(csv_formula_escape_counts)
    summary["rules"]["csv"] = "UTF-8 BOM, embedded objects JSON encoded; cells beginning =,+,-,@ after whitespace receive a CSV-only leading apostrophe. JSONL retains exact source values and is authoritative."
    summary["rules"]["projection_variants"] = "Ten nonmatching small-table rows retained in projection_variants.jsonl with nonauthoritative five-of-six-field links; no overwrite of primary records and no count as new independent events."
    with (OUT / "projection_variants.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for variant in projection_variants:
            f.write(dump(variant) + "\n")
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (OUT / "source_manifest.json").write_text(json.dumps(source_summary, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    (OUT / "repeated_content_groups.json").write_text(json.dumps(repeated_content_groups, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(dump(summary), flush=True)


def verify_outputs():
    """Independent disk readback, including every CSV row and every quoted span."""
    rows = {}
    with (OUT / "records.jsonl").open(encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            assert rec["record_id"] not in rows
            rows[rec["record_id"]] = rec
            assert len(rec["raw_fields"]) == {"saic": 78, "baolong": 14, "comac": 10}[rec["source_dataset"]]
    variants = {}
    with (OUT / "projection_variants.jsonl").open(encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            variants[rec["record_id"]] = rec
    primary = set()
    source_rows = 0
    with (OUT / "source_rows.jsonl").open(encoding="utf-8") as f:
        for line in f:
            entry = json.loads(line)
            for rid in entry["record_ids"]:
                assert rid in rows
                rec = rows[rid]
                if entry["relation"] in {"canonical_source_row", "exact_raw_fields_copy"}:
                    assert entry["raw_fields"] == rec["raw_fields"]
                elif entry["relation"] == "six_field_projection":
                    assert all(text(value) == text(rec["raw_fields"].get(field)) for field, value in entry["raw_fields"].items())
                if entry["relation"] == "canonical_source_row":
                    assert (entry["source_file"], entry["source_sheet"], entry["source_row"]) == (rec["source_file"], rec["source_sheet"], rec["source_row"])
                    primary.add(rid)
            if entry["relation"] == "projection_variant":
                assert variants[entry["variant_record_id"]]["raw_fields"] == entry["raw_fields"]
            source_rows += 1
    assert primary == set(rows)
    clauses = set()
    with (OUT / "clauses.jsonl").open(encoding="utf-8") as f:
        for line in f:
            clause = json.loads(line)
            assert clause["clause_id"] not in clauses
            clauses.add(clause["clause_id"])
            rec = rows[clause["record_id"]]
            raw = rec["raw_fields"][clause["source_field"]]
            assert raw[clause["span_start"]:clause["span_end"]] == clause["text"]
    csv_count = 0
    csv.field_size_limit(10 * 1024 * 1024)
    with (OUT / "records.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            rec = rows[row["record_id"]]
            for field, actual in row.items():
                value = rec.get(field)
                expected = dump(value) if isinstance(value, (dict, list)) else "" if value is None else str(value)
                if expected.lstrip().startswith(("=", "+", "-", "@")):
                    expected = "'" + expected
                assert actual == expected, (rec["record_id"], field)
            csv_count += 1
    q_count = 0
    with (OUT / "quality_flags.jsonl").open(encoding="utf-8") as f:
        for line in f:
            q = json.loads(line)
            assert q["quality_flags"] == rows[q["record_id"]]["quality_flags"]
            q_count += 1
    assert len(rows) == csv_count == q_count == 64907
    assert len(variants) == 10 and source_rows == 84407
    result = {"status": "passed", "records": len(rows), "csv_rows": csv_count, "quality_flag_rows": q_count, "source_rows_checked": source_rows, "clause_spans_checked": len(clauses), "projection_variants_checked": len(variants), "checks": ["unique record IDs", "all raw field counts 78/14/10", "every master has exact primary source row", "all source duplicate/projection links match original fields", "every quote recovers exact source text at its offsets", "every CSV field equals corresponding JSON value with documented Excel escaping", "quality flag file agrees with master"]}
    (OUT / "validation.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(dump(result), flush=True)


if __name__ == "__main__":
    if "--verify" in sys.argv:
        verify_outputs()
    else:
        main()
