"""Audit dataset completeness, numerical distributions, and reconciliation notes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from config import CORE_NUMERIC_COLS, REPORTS_DIR, resolve_dataset_path


def load_financial_panel(csv_path: Path | None = None) -> pd.DataFrame:
    """Load the A-share power generation quarterly financial panel CSV."""
    target = Path(csv_path) if csv_path else resolve_dataset_path()
    df = pd.read_csv(target, encoding="utf-8-sig", dtype={"证券代码": str})
    df["证券代码"] = df["证券代码"].astype(str).str.strip().str.zfill(6)
    df["公司简称"] = df["公司简称"].astype(str).str.strip()
    df["报告季度"] = df["报告季度"].astype(str).str.strip()
    for col in CORE_NUMERIC_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["year"] = df["报告季度"].str.slice(0, 4).astype(int)
    df["quarter_num"] = df["报告季度"].str.extract(r"Q([1-4])")[0].astype(int)
    return df.sort_values(["证券代码", "year", "quarter_num"]).reset_index(drop=True)


def run_audit(df: pd.DataFrame) -> dict[str, Any]:
    """Compute structural, numerical, and audit-note diagnostics for the panel."""
    per_company_counts = df.groupby("证券代码").size()
    quarters = sorted(df["报告季度"].unique().tolist())

    core_summary: dict[str, dict[str, Any]] = {}
    for col in CORE_NUMERIC_COLS:
        s = df[col]
        core_summary[col] = {
            "missing_count": int(s.isna().sum()),
            "min": float(s.min()),
            "median": float(s.median()),
            "max": float(s.max()),
            "non_positive_count": int((s <= 0).sum()),
        }

    all_empty_columns = [
        col
        for col in df.columns
        if df[col].isna().all() or (df[col].astype(str).str.strip() == "").all()
    ]

    platform_counts = (
        {str(k): int(v) for k, v in df["来源平台"].fillna("").value_counts().items()}
        if "来源平台" in df.columns
        else {}
    )

    pending_notes = []
    scope_notes = []
    if "核对说明" in df.columns:
        notes_series = df["核对说明"].fillna("").astype(str).str.strip()
        non_empty_notes = df[~notes_series.isin(["", "确定"])]
        for _, row in non_empty_notes.iterrows():
            note = str(row["核对说明"]).strip()
            item = {
                "stock_code": row["证券代码"],
                "company": row["公司简称"],
                "quarter": row["报告季度"],
                "note": note,
            }
            if "不确定" in note or "待核报表版本" in note:
                pending_notes.append(item)
            if "合并范围" in note or "追溯调整" in note:
                scope_notes.append(item)
        confirmed_count = int((notes_series == "确定").sum())
        uncertain_count = int((notes_series == "不确定").sum())
        other_notes_count = int(len(non_empty_notes))
    else:
        confirmed_count = int(len(df))
        uncertain_count = 0
        other_notes_count = 0

    return {
        "total_rows": int(len(df)),
        "company_count": int(df["证券代码"].nunique()),
        "quarter_count": len(quarters),
        "quarter_range": [quarters[0], quarters[-1]] if quarters else [],
        "rows_per_company_min": int(per_company_counts.min()),
        "rows_per_company_max": int(per_company_counts.max()),
        "core_numeric_summary": core_summary,
        "all_empty_columns": all_empty_columns,
        "platform_counts": platform_counts,
        "confirmed_count": confirmed_count,
        "uncertain_count": uncertain_count,
        "audit_notes_total": other_notes_count,
        "pending_report_version_count": len(pending_notes),
        "pending_report_version_notes": pending_notes,
        "scope_change_notes": scope_notes,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run data audit on A-share power financial panel.")
    parser.add_argument("--csv", type=Path, default=None, help="Optional path to dataset CSV.")
    parser.add_argument(
        "--out",
        type=Path,
        default=REPORTS_DIR / "data_audit_summary.json",
        help="Output JSON summary path.",
    )
    args = parser.parse_args()

    csv_path = args.csv.resolve() if args.csv else resolve_dataset_path()
    df = load_financial_panel(csv_path)
    summary = run_audit(df)
    summary["dataset_path"] = str(csv_path)

    print("=== PowerFin-AE Data Audit ===")
    print(f"Dataset       : {csv_path.name}")
    print(f"Rows          : {summary['total_rows']}")
    print(f"Companies     : {summary['company_count']}")
    print(
        f"Quarters      : {summary['quarter_count']} "
        f"({summary['quarter_range'][0]} .. {summary['quarter_range'][1]})"
    )
    print(
        f"Rows/Company  : {summary['rows_per_company_min']} .. {summary['rows_per_company_max']}"
    )
    print(f"All-empty cols: {summary['all_empty_columns']}")
    print("Core metrics  :")
    for col, stats in summary["core_numeric_summary"].items():
        print(
            f"  - {col}: missing={stats['missing_count']}, "
            f"non_pos={stats['non_positive_count']}, "
            f"min={stats['min']:.2e}, max={stats['max']:.2e}"
        )
    print(
        f"Audit status  : confirmed={summary['confirmed_count']}, "
        f"uncertain={summary['uncertain_count']}, "
        f"other_notes={summary['audit_notes_total']}"
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved JSON    : {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
