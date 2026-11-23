"""Read-only source audit; write factual statistics only beside this script.

Run with the bundled Python runtime. No dependency installation is performed.
XLS readers use the existing data_audit/deps/xlrd package; XLSX uses openpyxl.
Source workbooks are never saved or changed.
"""

from __future__ import annotations

import collections
import hashlib
import json
import re
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT / "data_audit" / "deps"))

import xlrd
import openpyxl


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def text(value):
    return "" if value is None else str(value).strip()


def without_whitespace(value):
    return re.sub(r"\s+", "", value)


def frequencies(values):
    return dict(sorted(collections.Counter(values).items(), key=lambda x: (-x[1], x[0])))


def excel_column(index):
    result = ""
    number = index + 1
    while number:
        number, remainder = divmod(number - 1, 26)
        result = chr(65 + remainder) + result
    return result


def main():
    reports = sorted(
        (path for path in (ROOT / "数据").rglob("*.xls") if "设备问题解决报告" in path.parts),
        key=lambda path: str(path),
    )
    rows = []
    sources = []
    original_hashes = {}
    fields = ["工单号", "发生时间", "生产线", "设备", "问题描述", "过程描述", "原因归类"]
    fields += [f"Why{index}" for index in range(1, 6)]
    for path in reports:
        original_hashes[path] = sha256(path)
        workbook = xlrd.open_workbook(str(path), on_demand=True)
        sheet = workbook.sheet_by_index(0)
        header = [text(value) for value in sheet.row_values(0)]
        indices = {name: header.index(name) for name in fields}
        count = 0
        date_errors = []
        for index in range(1, sheet.nrows):
            values = [text(value) for value in sheet.row_values(index)]
            if not any(values):
                continue
            row = {name: values[column] for name, column in indices.items()}
            date_value = sheet.cell_value(index, indices["发生时间"])
            try:
                row["_year"] = str(xlrd.xldate_as_datetime(float(date_value), workbook.datemode).year)
            except (TypeError, ValueError, OverflowError, xlrd.xldate.XLDateError):
                row["_year"] = "unparsed"
                date_errors.append(index + 1)
            row["_source"] = str(path.relative_to(ROOT))
            row["_sheet"] = sheet.name
            row["_excel_row"] = index + 1
            rows.append(row)
            count += 1
        sources.append({
            "path": str(path.resolve()),
            "relative_path": str(path.relative_to(ROOT)),
            "sha256": original_hashes[path],
            "sheet": sheet.name,
            "header_row": 1,
            "inspected_excel_rows": [2, sheet.nrows],
            "nonempty_data_rows": count,
            "columns": {name: excel_column(index) for name, index in indices.items()},
            "excel_date_mode": workbook.datemode,
            "unparsed_occurred_at_excel_rows": date_errors,
        })
        workbook.release_resources()

    both = [row for row in rows if row["问题描述"] and row["Why1"]]
    equal = sum(without_whitespace(row["问题描述"]) == without_whitespace(row["Why1"]) for row in both)
    containment = sum(
        without_whitespace(row["问题描述"]) in without_whitespace(row["Why1"])
        or without_whitespace(row["Why1"]) in without_whitespace(row["问题描述"])
        for row in both
    )
    why = {}
    for index in range(1, 6):
        name = f"Why{index}"
        values = collections.Counter(without_whitespace(row[name]) for row in rows if row[name])
        why[name] = {
            "nonempty_rows": sum(values.values()),
            "unique_whitespace_normalized_values": len(values),
            "singleton_values": sum(value == 1 for value in values.values()),
            "rows_with_repeated_values": sum(value for value in values.values() if value > 1),
            "top_20": values.most_common(20),
        }
    categorized = [row for row in rows if row["原因归类"]]

    intent_path = ROOT / "数据/意图识别/保隆+上汽/上汽/上汽意图识别数据集（意图类别+槽填充）.xlsx"
    original_hashes[intent_path] = sha256(intent_path)
    workbook = openpyxl.load_workbook(intent_path, read_only=True, data_only=True)
    sheet = workbook.worksheets[0]
    intent_rows = [tuple(row[:3]) for row in sheet.iter_rows(values_only=True) if any(row)]
    text_labels = collections.defaultdict(set)
    for utterance, label, slots in intent_rows:
        text_labels[utterance].add((label, slots))
    intent = {
        "source": {
            "path": str(intent_path.resolve()),
            "relative_path": str(intent_path.relative_to(ROOT)),
            "sha256": original_hashes[intent_path],
            "sheet": sheet.title,
            "header_row": None,
            "inspected_excel_rows": [1, sheet.max_row],
            "columns": {"text": "A", "intent": "B", "space_separated_BIO_slots": "C"},
        },
        "nonempty_rows": len(intent_rows),
        "intent_frequencies": frequencies(row[1] for row in intent_rows),
        "unique_text_raw": len(set(row[0] for row in intent_rows)),
        "unique_full_rows_raw": len(set(intent_rows)),
        "exact_duplicate_rows_beyond_first": len(intent_rows) - len(set(intent_rows)),
        "texts_with_multiple_intent_or_slot_annotations": sum(len(labels) > 1 for labels in text_labels.values()),
        "char_slot_length_mismatch_rows": sum(
            len(utterance) != len(slots.split())
            for utterance, _, slots in intent_rows
            if isinstance(utterance, str) and isinstance(slots, str)
        ),
        "rows_missing_string_text_or_slots": sum(
            not isinstance(utterance, str) or not isinstance(slots, str)
            for utterance, _, slots in intent_rows
        ),
    }
    workbook.close()
    unchanged = all(sha256(path) == checksum for path, checksum in original_hashes.items())
    if not unchanged:
        raise RuntimeError("A source checksum changed during the read-only audit")
    summary = {
        "schema_version": 1,
        "workspace_root": str(ROOT),
        "normalization_rules": {
            "xls_headers_and_values": "str(value).strip(); an empty resulting string is missing",
            "why_distinct_and_problem_comparison": "Python re.sub(r'\\s+', '', value); Unicode whitespace removed; punctuation/case/digits unchanged",
            "containment": "Either normalized nonempty text contains the other; equality is included; denominator requires both source fields nonempty",
            "singletons": "Number of normalized values occurring exactly once (also the number of rows carrying those values)",
            "category_and_line": "Leading/trailing whitespace trimmed; original text labels retained; blank cause categories excluded from category distributions",
            "date_year": "Column named 发生时间 interpreted as Excel serial date using each workbook's date mode",
            "intent_deduplication": "Exact raw text/row equality; no whitespace or punctuation normalization; the first worksheet has no header and row 1 is data",
            "counting_unit": "Nonempty worksheet row; work-order IDs separately counted; no claim of independent physical failure events",
        },
        "saic": {
            "file_count": len(reports),
            "nonempty_rows": len(rows),
            "unique_nonempty_work_order_ids": len({row["工单号"] for row in rows if row["工单号"]}),
            "blank_work_order_id_rows": sum(not row["工单号"] for row in rows),
            "sources": sources,
            "field_nonempty_rows": {name: sum(bool(row[name]) for row in rows) for name in fields},
            "problem_why1_comparison": {
                "joint_nonempty_rows": len(both),
                "whitespace_normalized_equal_rows": equal,
                "whitespace_normalized_either_contains_other_rows_including_equal": containment,
                "equal_fraction_of_joint_nonempty": equal / len(both) if both else None,
                "containment_fraction_of_joint_nonempty": containment / len(both) if both else None,
            },
            "why_fields": why,
            "cause_categories": {
                "nonempty_rows": len(categorized),
                "distinct_categories": len({row["原因归类"] for row in categorized}),
                "frequencies": frequencies(row["原因归类"] for row in categorized),
                "joint_nonempty_rows_by_field": {name: sum(bool(row[name]) for row in categorized) for name in ["问题描述", "过程描述", "Why1", "Why2", "Why3", "Why4", "Why5"]},
                "occurred_at_year_frequencies": frequencies(row["_year"] for row in categorized),
                "production_line_frequencies": frequencies(row["生产线"] for row in categorized),
                "source_file_frequencies": frequencies(row["_source"] for row in categorized),
                "unique_equipment_values": len({row["设备"] for row in categorized if row["设备"]}),
            },
        },
        "saic_intent": intent,
        "verification": {"source_file_count": len(original_hashes), "all_source_sha256_unchanged_after_read": unchanged},
    }
    target = OUT / "summary.json"
    target.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(target),
        "saic_files": len(reports),
        "saic_rows": len(rows),
        "joint_problem_why1": len(both),
        "equal": equal,
        "containment_including_equal": containment,
        "cause_category_rows": len(categorized),
        "intent_rows": len(intent_rows),
        "source_files_unchanged": unchanged,
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
