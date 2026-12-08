"""SQLite storage layer and panel query helpers for PowerFin-AE."""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd

BACKEND_DIR = Path(__file__).resolve().parent
APPLICATION_DIR = BACKEND_DIR.parent
PROJECT_ROOT = APPLICATION_DIR.parent
DATASET_FILENAME = "A股发电企业季度财务数据_2018-2025.csv"


def resolve_csv_path() -> Path:
    """Locate the dataset CSV from env var, source_code/data/, or project root."""
    env_path = os.environ.get("DATA_CSV_PATH")
    candidates = [
        Path(env_path).expanduser() if env_path else None,
        PROJECT_ROOT / "source_code" / "data" / DATASET_FILENAME,
        PROJECT_ROOT / DATASET_FILENAME,
    ]
    for candidate in candidates:
        if candidate is not None and candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Could not find {DATASET_FILENAME}")


def resolve_db_path() -> Path:
    """Resolve SQLite database path."""
    env_db = os.environ.get("APP_DB_PATH")
    if env_db:
        return Path(env_db).expanduser()
    return BACKEND_DIR / "instance" / "financial_panel.db"


def get_connection(db_path: Path | None = None) -> sqlite3.Connection:
    """Open a SQLite connection with Row factory enabled."""
    target = Path(db_path) if db_path else resolve_db_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target))
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path | None = None, csv_path: Path | None = None) -> Path:
    """Create tables if missing and seed the 640-row financial panel when empty."""
    target_db = Path(db_path) if db_path else resolve_db_path()
    target_csv = Path(csv_path) if csv_path else resolve_csv_path()

    with get_connection(target_db) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS financial_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                stock_code TEXT NOT NULL,
                company_name TEXT NOT NULL,
                report_date TEXT NOT NULL,
                report_quarter TEXT NOT NULL,
                year INTEGER NOT NULL,
                quarter_num INTEGER NOT NULL,
                currency TEXT NOT NULL,
                revenue REAL NOT NULL,
                net_profit REAL NOT NULL DEFAULT 0,
                parent_net_profit REAL NOT NULL DEFAULT 0,
                ocf REAL NOT NULL,
                total_assets REAL NOT NULL,
                total_liabilities REAL NOT NULL,
                debt_ratio REAL NOT NULL,
                ocf_to_revenue REAL NOT NULL,
                accrual_ratio REAL NOT NULL DEFAULT 0,
                source_platform TEXT,
                flow_method TEXT,
                income_ann_date TEXT,
                cf_ann_date TEXT,
                bs_ann_date TEXT,
                report_url TEXT,
                snapshot_version TEXT,
                audit_note TEXT,
                is_pending_check INTEGER NOT NULL DEFAULT 0,
                UNIQUE(stock_code, report_quarter)
            );
            CREATE INDEX IF NOT EXISTS idx_records_company_qtr
                ON financial_records(stock_code, year, quarter_num);
            CREATE INDEX IF NOT EXISTS idx_records_year
                ON financial_records(year);

            CREATE TABLE IF NOT EXISTS model_rankings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_version TEXT NOT NULL,
                rank_order INTEGER NOT NULL,
                stock_code TEXT NOT NULL,
                company_name TEXT NOT NULL,
                report_quarter TEXT NOT NULL,
                mse REAL NOT NULL,
                UNIQUE(model_version, stock_code, report_quarter)
            );
            """
        )

        existing_count = conn.execute("SELECT COUNT(*) FROM financial_records").fetchone()[0]
        if existing_count == 0:
            df = pd.read_csv(target_csv, encoding="utf-8-sig", dtype={"证券代码": str})
            rows_to_insert = []
            for _, row in df.iterrows():
                code = str(row["证券代码"]).strip().zfill(6)
                quarter = str(row["报告季度"]).strip()
                year = int(quarter[:4])
                q_num = int(quarter[-1])
                rev = float(row["单季营业收入_元"])
                np_val = float(row["单季净利润_元"]) if "单季净利润_元" in df.columns and not pd.isna(row["单季净利润_元"]) else 0.0
                pnp_val = float(row["单季归母净利润_元"]) if "单季归母净利润_元" in df.columns and not pd.isna(row["单季归母净利润_元"]) else 0.0
                ocf = float(row["单季经营现金流净额_元"])
                assets = float(row["期末总资产_元"])
                liab = float(row["期末总负债_元"])
                debt_ratio = (liab / assets) if assets else 0.0
                ocf_to_rev = (ocf / rev) if rev else 0.0
                accrual_ratio = ((np_val - ocf) / rev) if rev else 0.0
                def _opt_str(col_name: str) -> str:
                    if col_name not in df.columns:
                        return ""
                    v = row[col_name]
                    return "" if pd.isna(v) else str(v).strip()

                note = _opt_str("核对说明") or "确定"
                pending = 1 if ("不确定" in note or "待核报表版本" in note) else 0

                rows_to_insert.append(
                    (
                        code,
                        str(row["公司简称"]).strip(),
                        str(row["报告期末"]).strip(),
                        quarter,
                        year,
                        q_num,
                        str(row["币种"]).strip(),
                        rev,
                        np_val,
                        pnp_val,
                        ocf,
                        assets,
                        liab,
                        debt_ratio,
                        ocf_to_rev,
                        accrual_ratio,
                        _opt_str("来源平台"),
                        _opt_str("流量取数方式"),
                        _opt_str("利润表供应商公告日期"),
                        _opt_str("现金流量表供应商公告日期"),
                        _opt_str("资产负债表供应商公告日期"),
                        _opt_str("结构化报表来源"),
                        _opt_str("取数版本"),
                        note,
                        pending,
                    )
                )

            conn.executemany(
                """
                INSERT INTO financial_records (
                    stock_code, company_name, report_date, report_quarter,
                    year, quarter_num, currency, revenue, net_profit, parent_net_profit,
                    ocf, total_assets, total_liabilities, debt_ratio, ocf_to_revenue,
                    accrual_ratio, source_platform, flow_method, income_ann_date,
                    cf_ann_date, bs_ann_date, report_url, snapshot_version,
                    audit_note, is_pending_check
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows_to_insert,
            )
            conn.commit()
    return target_db


def _rows_to_dicts(rows: list[sqlite3.Row]) -> list[dict[str, Any]]:
    return [dict(r) for r in rows]


def get_overview_stats(db_path: Path | None = None) -> dict[str, Any]:
    """Return high-level panel KPIs and quarterly aggregate time series."""
    with get_connection(db_path) as conn:
        kpi = conn.execute(
            """
            SELECT
                COUNT(*) AS total_records,
                COUNT(DISTINCT stock_code) AS company_count,
                COUNT(DISTINCT report_quarter) AS quarter_count,
                MIN(report_quarter) AS min_quarter,
                MAX(report_quarter) AS max_quarter,
                SUM(CASE WHEN audit_note NOT IN ('', '确定') THEN 1 ELSE 0 END) AS total_audit_notes,
                SUM(is_pending_check) AS pending_audit_notes,
                SUM(CASE WHEN ocf <= 0 THEN 1 ELSE 0 END) AS negative_ocf_quarters
            FROM financial_records
            """
        ).fetchone()

        quarterly = conn.execute(
            """
            SELECT
                report_quarter,
                year,
                quarter_num,
                SUM(revenue) AS total_revenue,
                SUM(ocf) AS total_ocf,
                AVG(debt_ratio) AS avg_debt_ratio,
                SUM(CASE WHEN ocf <= 0 THEN 1 ELSE 0 END) AS neg_ocf_count
            FROM financial_records
            GROUP BY report_quarter, year, quarter_num
            ORDER BY year ASC, quarter_num ASC
            """
        ).fetchall()

    return {
        "kpis": dict(kpi),
        "quarterly_series": _rows_to_dicts(quarterly),
    }


def list_companies(db_path: Path | None = None) -> list[dict[str, Any]]:
    """List all 20 companies with their 2025Q4 snapshot and pending audit count."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT
                r.stock_code,
                r.company_name,
                r.report_quarter AS latest_quarter,
                r.revenue AS latest_revenue,
                r.ocf AS latest_ocf,
                r.total_assets AS latest_assets,
                r.total_liabilities AS latest_liabilities,
                r.debt_ratio AS latest_debt_ratio,
                r.ocf_to_revenue AS latest_ocf_to_revenue,
                r.source_platform,
                (
                    SELECT SUM(f2.is_pending_check)
                    FROM financial_records f2
                    WHERE f2.stock_code = r.stock_code
                ) AS pending_notes_count
            FROM financial_records r
            WHERE r.report_quarter = '2025Q4'
            ORDER BY r.total_assets DESC
            """
        ).fetchall()
    return _rows_to_dicts(rows)


def get_company_series(stock_code: str, db_path: Path | None = None) -> dict[str, Any] | None:
    """Return 32-quarter time series and metadata for a single company."""
    code = stock_code.strip().zfill(6)
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT *
            FROM financial_records
            WHERE stock_code = ?
            ORDER BY year ASC, quarter_num ASC
            """,
            (code,),
        ).fetchall()
    if not rows:
        return None
    records = _rows_to_dicts(rows)
    return {
        "stock_code": code,
        "company_name": records[0]["company_name"],
        "record_count": len(records),
        "records": records,
    }


def list_audit_notes(pending_only: bool = False, db_path: Path | None = None) -> list[dict[str, Any]]:
    """Return reconciliation notes, optionally filtered to pending report-version items."""
    query = """
        SELECT
            stock_code, company_name, report_quarter,
            revenue, ocf, total_assets, total_liabilities,
            source_platform, audit_note, is_pending_check
        FROM financial_records
        WHERE audit_note NOT IN ('', '确定')
    """
    if pending_only:
        query += " AND is_pending_check = 1"
    query += " ORDER BY is_pending_check DESC, stock_code ASC, year ASC, quarter_num ASC"
    with get_connection(db_path) as conn:
        rows = conn.execute(query).fetchall()
    return _rows_to_dicts(rows)


def load_all_panel_df(db_path: Path | None = None) -> pd.DataFrame:
    """Load the full financial_records table into a pandas DataFrame for model scoring."""
    with get_connection(db_path) as conn:
        return pd.read_sql_query(
            """
            SELECT stock_code, company_name, report_quarter, year, quarter_num,
                   revenue, net_profit, parent_net_profit, ocf, total_assets, total_liabilities,
                   debt_ratio, ocf_to_revenue, accrual_ratio, audit_note, is_pending_check
            FROM financial_records
            ORDER BY stock_code ASC, year ASC, quarter_num ASC
            """,
            conn,
        )
