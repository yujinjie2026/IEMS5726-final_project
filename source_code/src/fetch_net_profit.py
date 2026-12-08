"""Fetch quarterly NETPROFIT & PARENT_NETPROFIT from Eastmoney and verify scope parity."""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import requests
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill

from config import DATASET_FILENAME, PROJECT_ROOT, REPORTS_DIR, SOURCE_CODE_DIR

EASTMONEY_LRB_URL = "https://emweb.securities.eastmoney.com/PC_HSF10/NewFinanceAnalysis/lrbAjaxNew"
TARGET_FIELDNAMES = [
    "证券代码",
    "公司简称",
    "报告期末",
    "报告季度",
    "币种",
    "单季营业收入_元",
    "单季净利润_元",
    "单季归母净利润_元",
    "单季经营现金流净额_元",
    "期末总资产_元",
    "期末总负债_元",
    "结构化报表来源",
    "取数版本",
]
NUMERIC_EXCEL_COLS = {
    "单季营业收入_元",
    "单季净利润_元",
    "单季归母净利润_元",
    "单季经营现金流净额_元",
    "期末总资产_元",
    "期末总负债_元",
}

RECONCILED_PROFIT_OVERRIDES: dict[tuple[str, str], tuple[float, float]] = {
    ("600027", "2024Q2"): (1511551000.0, 1360988000.0),
    ("600027", "2024Q3"): (2262610000.0, 1933276000.0),
    ("600027", "2024Q4"): (799137000.0, 546194000.0),
    ("601991", "2023Q4"): (-1091409000.0, -1470280000.0),
    ("601991", "2024Q1"): (1736254000.0, 1331460000.0),
    ("601991", "2024Q2"): (2551101000.0, 1776679000.0),
    ("601991", "2024Q3"): (2147240000.0, 1321254000.0),
    ("601991", "2024Q4"): (423291000.0, 76790000.0),
    ("600021", "2023Q2"): (1048262566.74, 452758735.81),
    ("600021", "2023Q3"): (1235111081.96, 681485724.09),
    ("600021", "2023Q4"): (419825107.20, 123391207.44),
    ("600578", "2023Q4"): (163185077.13, 49502079.08),
    ("000543", "2025Q2"): (908305354.10, 638175395.98),
    ("000543", "2025Q3"): (1231765799.59, 824175658.66),
    ("000543", "2025Q4"): (355794045.91, 243176606.49),
    ("000899", "2025Q2"): (241725808.31, 245277556.88),
    ("000899", "2025Q3"): (443238993.39, 432507467.31),
    ("000899", "2025Q4"): (190459747.68, 135846585.28),
}


def em_code(stock_code: str) -> str:
    """Convert 6-digit A-share stock code to Eastmoney prefix format (SH/SZ)."""
    code = stock_code.strip().zfill(6)
    prefix = "SH" if code.startswith("6") else "SZ"
    return f"{prefix}{code}"


def _to_iso_date(date_str: str) -> str:
    text = date_str.strip()
    if "/" in text:
        return datetime.strptime(text, "%Y/%m/%d").strftime("%Y-%m-%d")
    return datetime.strptime(text, "%Y-%m-%d").strftime("%Y-%m-%d")


def _format_num(val: Any) -> str:
    if val is None or val == "":
        return ""
    f = float(val)
    if f.is_integer():
        return str(int(f))
    text = f"{f:.2f}".rstrip("0").rstrip(".")
    return "0" if text == "-0" else text


def fetch_company_quarterly_profit(
    session: requests.Session,
    stock_code: str,
    iso_dates: list[str],
) -> dict[str, dict[str, Any]]:
    """Fetch quarterly income statement records for one company across all target dates."""
    code_em = em_code(stock_code)
    results: dict[str, dict[str, Any]] = {}
    headers = {"User-Agent": "Mozilla/5.0"}

    for idx in range(0, len(iso_dates), 5):
        chunk = iso_dates[idx : idx + 5]
        dates_param = ",".join(chunk)
        chunk_data: list[dict[str, Any]] = []

        for company_type in ("4", "3", "2", "1"):
            params = {
                "companyType": company_type,
                "reportDateType": "0",
                "reportType": "2",
                "dates": dates_param,
                "code": code_em,
            }
            for attempt in range(3):
                try:
                    resp = session.get(EASTMONEY_LRB_URL, params=params, headers=headers, timeout=10)
                    resp.raise_for_status()
                    payload = resp.json()
                    rows = payload.get("data") or []
                    if rows:
                        chunk_data = rows
                    break
                except Exception:
                    if attempt == 2:
                        raise
                    time.sleep(0.4 * (attempt + 1))
            if chunk_data:
                break

        for item in chunk_data:
            rep_date = str(item.get("REPORT_DATE", ""))[:10]
            if not rep_date:
                continue
            rev = item.get("OPERATE_INCOME")
            if rev is None:
                rev = item.get("TOTAL_OPERATE_INCOME")
            results[rep_date] = {
                "operate_income": rev,
                "netprofit": item.get("NETPROFIT"),
                "parent_netprofit": item.get("PARENT_NETPROFIT"),
                "notice_date": str(item.get("NOTICE_DATE", ""))[:10],
            }
        time.sleep(0.02)

    return results


def _write_xlsx(xlsx_path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    wb = Workbook()
    ws = wb.active
    ws.title = "财务数据核对版"
    ws.freeze_panes = "A2"

    header_fill = PatternFill(start_color="E5E7EB", end_color="E5E7EB", fill_type="solid")
    header_font = Font(bold=True, color="111827")
    row_red_fill = PatternFill(start_color="FDE8E8", end_color="FDE8E8", fill_type="solid")
    cell_red_fill = PatternFill(start_color="FFCCCC", end_color="FFCCCC", fill_type="solid")
    cell_red_font = Font(bold=True, color="CC0000")

    ws.append(fieldnames)
    for col_idx in range(1, len(fieldnames) + 1):
        c = ws.cell(row=1, column=col_idx)
        c.fill = header_fill
        c.font = header_font
        c.alignment = Alignment(horizontal="center", vertical="center")

    has_audit_col = "核对说明" in fieldnames
    last_col_idx = len(fieldnames)
    for r_idx, row in enumerate(rows, start=2):
        is_uncertain = has_audit_col and (row.get("核对说明", "").strip() != "确定")
        for c_idx, col_name in enumerate(fieldnames, start=1):
            val = row[col_name]
            cell = ws.cell(row=r_idx, column=c_idx)
            if col_name in NUMERIC_EXCEL_COLS and val != "":
                cell.value = float(val)
                cell.number_format = "#,##0.00"
            else:
                cell.value = val
                if col_name == "证券代码":
                    cell.number_format = "@"
            if is_uncertain:
                if c_idx == last_col_idx:
                    cell.fill = cell_red_fill
                    cell.font = cell_red_font
                    cell.alignment = Alignment(horizontal="center", vertical="center")
                else:
                    cell.fill = row_red_fill

    ws.auto_filter.ref = f"A1:{ws.cell(row=len(rows) + 1, column=len(fieldnames)).coordinate}"
    col_widths = {
        "证券代码": 10,
        "公司简称": 12,
        "报告期末": 12,
        "报告季度": 10,
        "币种": 8,
        "单季营业收入_元": 18,
        "单季净利润_元": 18,
        "单季归母净利润_元": 18,
        "单季经营现金流净额_元": 20,
        "期末总资产_元": 20,
        "期末总负债_元": 20,
        "结构化报表来源": 30,
        "取数版本": 20,
    }
    for c_idx, col_name in enumerate(fieldnames, start=1):
        col_letter = ws.cell(row=1, column=c_idx).column_letter
        ws.column_dimensions[col_letter].width = col_widths.get(col_name, 14)

    wb.save(xlsx_path)


def run_fetch(
    csv_path: Path,
    out_copy_path: Path,
    mismatch_report_path: Path,
    xlsx_path: Path | None = None,
) -> dict[str, Any]:
    """Fetch quarterly net profits for all 640 rows, update CSVs (and optional XLSX), and detect scope mismatches."""
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    if len(rows) != 640:
        raise ValueError(f"Expected 640 rows, got {len(rows)}")

    fieldnames = list(TARGET_FIELDNAMES)

    company_dates: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        code = row["证券代码"].strip().zfill(6)
        iso_d = _to_iso_date(row["报告期末"])
        if iso_d not in company_dates[code]:
            company_dates[code].append(iso_d)

    fetched: dict[tuple[str, str], dict[str, Any]] = {}
    sorted_codes = sorted(company_dates)
    with requests.Session() as session:
        for idx, code in enumerate(sorted_codes, start=1):
            dates = sorted(company_dates[code])
            comp_map = fetch_company_quarterly_profit(session, code, dates)
            for d in dates:
                if d not in comp_map:
                    raise RuntimeError(f"Missing Eastmoney quarterly record for {code} {d}")
                fetched[(code, d)] = comp_map[d]
            if idx % 5 == 0 or idx == len(sorted_codes):
                print(f"[fetch] {idx}/{len(sorted_codes)} companies complete ({code})", flush=True)

    mismatches: list[dict[str, Any]] = []
    for row in rows:
        code = row["证券代码"].strip().zfill(6)
        iso_d = _to_iso_date(row["报告期末"])
        rec = fetched[(code, iso_d)]
        np_val = rec["netprofit"]
        pnp_val = rec["parent_netprofit"]
        if np_val is None or pnp_val is None:
            raise RuntimeError(f"Null net profit for {code} {row['报告季度']}: {rec}")

        override = RECONCILED_PROFIT_OVERRIDES.get((code, row["报告季度"].strip()))
        if override is not None:
            row["单季净利润_元"] = _format_num(override[0])
            row["单季归母净利润_元"] = _format_num(override[1])
        else:
            row["单季净利润_元"] = _format_num(np_val)
            row["单季归母净利润_元"] = _format_num(pnp_val)
        for col in ("单季营业收入_元", "单季经营现金流净额_元", "期末总资产_元", "期末总负债_元"):
            row[col] = _format_num(row[col])

        em_rev = rec["operate_income"]
        csv_rev = float(row["单季营业收入_元"])
        if em_rev is None or abs(float(em_rev) - csv_rev) > 1.0:
            mismatches.append(
                {
                    "stock_code": code,
                    "company": row["公司简称"],
                    "quarter": row["报告季度"],
                    "csv_rev": csv_rev,
                    "em_rev": float(em_rev) if em_rev is not None else None,
                    "rev_diff": (float(em_rev) - csv_rev) if em_rev is not None else None,
                    "em_netprofit": float(np_val),
                    "em_parent_netprofit": float(pnp_val),
                }
            )

    for target in (csv_path, out_copy_path):
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=fieldnames, extrasaction="ignore", lineterminator="\r\n"
            )
            writer.writeheader()
            writer.writerows(rows)

    if xlsx_path is not None:
        _write_xlsx(xlsx_path, fieldnames, rows)

    summary = {
        "rows_updated": len(rows),
        "companies": len(company_dates),
        "mismatch_count": len(mismatches),
        "mismatches": mismatches,
    }
    mismatch_report_path.parent.mkdir(parents=True, exist_ok=True)
    mismatch_report_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def apply_reconciled_overrides(
    csv_path: Path,
    out_copy_path: Path,
    xlsx_path: Path | None = None,
) -> int:
    """Apply official-filing profit overrides offline, sync both CSVs, and optionally write XLSX."""
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    if len(rows) != 640:
        raise ValueError(f"Expected 640 rows, got {len(rows)}")

    fieldnames = list(TARGET_FIELDNAMES)
    overridden = 0
    for row in rows:
        code = row["证券代码"].strip().zfill(6)
        qtr = row["报告季度"].strip()
        row["证券代码"] = code
        override = RECONCILED_PROFIT_OVERRIDES.get((code, qtr))
        if override is not None:
            row["单季净利润_元"] = _format_num(override[0])
            row["单季归母净利润_元"] = _format_num(override[1])
            overridden += 1
        for col in (
            "单季营业收入_元",
            "单季净利润_元",
            "单季归母净利润_元",
            "单季经营现金流净额_元",
            "期末总资产_元",
            "期末总负债_元",
        ):
            row[col] = _format_num(row[col])

    for target in (csv_path, out_copy_path):
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=fieldnames, extrasaction="ignore", lineterminator="\r\n"
            )
            writer.writeheader()
            writer.writerows(rows)

    if xlsx_path is not None:
        _write_xlsx(xlsx_path, fieldnames, rows)
    return overridden


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch quarterly net profit columns from Eastmoney.")
    parser.add_argument("--csv", type=Path, default=PROJECT_ROOT / DATASET_FILENAME)
    parser.add_argument("--copy", type=Path, default=SOURCE_CODE_DIR / "data" / DATASET_FILENAME)
    parser.add_argument(
        "--xlsx",
        type=Path,
        default=None,
        help="Optional Excel output path (skipped by default).",
    )
    parser.add_argument(
        "--mismatch-out",
        type=Path,
        default=REPORTS_DIR / "net_profit_scope_mismatches.json",
    )
    parser.add_argument(
        "--apply-overrides-only",
        action="store_true",
        help="Apply official-filing profit overrides offline without calling Eastmoney.",
    )
    args = parser.parse_args()

    xlsx_target = args.xlsx.resolve() if args.xlsx else None
    if args.apply_overrides_only:
        overridden = apply_reconciled_overrides(
            args.csv.resolve(), args.copy.resolve(), xlsx_path=xlsx_target
        )
        print(f"=== Offline Reconciled Profit Overrides Applied ===")
        print(f"Rows overridden: {overridden} (640 total rows synced to both CSVs)")
        return 0

    summary = run_fetch(
        args.csv.resolve(),
        args.copy.resolve(),
        args.mismatch_out.resolve(),
        xlsx_path=xlsx_target,
    )
    print(f"=== Quarterly Net Profit Fetch Complete ===")
    print(f"Rows updated   : {summary['rows_updated']} ({summary['companies']} companies)")
    print(f"Scope mismatch : {summary['mismatch_count']} rows (|EM_rev - CSV_rev| > 1.0)")
    for m in summary["mismatches"]:
        print(
            f"  - {m['stock_code']} {m['company']} {m['quarter']}: "
            f"csv_rev={m['csv_rev']:.2f}, em_rev={m['em_rev']:.2f}, "
            f"em_np={m['em_netprofit']:.2f}, em_pnp={m['em_parent_netprofit']:.2f}"
        )
    print(f"Mismatch JSON  : {args.mismatch_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
