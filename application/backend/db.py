"""SQLite storage layer and panel / verified-case query helpers for PowerFin-AE."""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd

BACKEND_DIR = Path(__file__).resolve().parent
APPLICATION_DIR = BACKEND_DIR.parent
PROJECT_ROOT = APPLICATION_DIR.parent
DATASET_FILENAME = "A股发电企业季度财务数据_2018-2025.csv"
VERIFIED_CASES_FILENAME = "verified_cases_2025.json"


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


def resolve_verified_cases_path() -> Path | None:
    """Locate verified 2025 filing cases JSON in source_code/data/."""
    candidate = PROJECT_ROOT / "source_code" / "data" / VERIFIED_CASES_FILENAME
    return candidate if candidate.is_file() else None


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
    conn = sqlite3.connect(str(target), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path | None = None, csv_path: Path | None = None) -> Path:
    """Create tables if missing and seed both financial_records (640) and verified_cases (9)."""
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
                accrual_ratio REAL NOT NULL DEFAULT 0,
                report_url TEXT,
                snapshot_version TEXT,
                UNIQUE(stock_code, report_quarter)
            );
            CREATE INDEX IF NOT EXISTS idx_records_company_qtr
                ON financial_records(stock_code, year, quarter_num);
            CREATE INDEX IF NOT EXISTS idx_records_year
                ON financial_records(year);

            CREATE TABLE IF NOT EXISTS verified_cases (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                stock_code TEXT NOT NULL,
                company_name TEXT NOT NULL,
                report_quarter TEXT NOT NULL,
                pca_rank INTEGER,
                ae500_rank INTEGER,
                cause_category TEXT NOT NULL,
                filing_source TEXT NOT NULL,
                summary TEXT NOT NULL,
                history_note TEXT,
                UNIQUE(stock_code, report_quarter)
            );
            """
        )

        # Handle upgrades from legacy schema if missing accrual_ratio or empty
        cols = {row["name"] for row in conn.execute("PRAGMA table_info(financial_records)").fetchall()}
        if "accrual_ratio" not in cols or "net_profit" not in cols:
            conn.execute("DROP TABLE IF EXISTS financial_records")
            conn.commit()
            return init_db(target_db, target_csv)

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
                np_val = float(row["单季净利润_元"])
                pnp_val = float(row["单季归母净利润_元"])
                ocf = float(row["单季经营现金流净额_元"])
                assets = float(row["期末总资产_元"])
                liab = float(row["期末总负债_元"])
                debt_ratio = (liab / assets) if assets else 0.0
                accrual_ratio = ((np_val - ocf) / rev) if rev else 0.0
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
                        accrual_ratio,
                        "" if pd.isna(row.get("结构化报表来源")) else str(row["结构化报表来源"]).strip(),
                        "" if pd.isna(row.get("取数版本")) else str(row["取数版本"]).strip(),
                    )
                )

            conn.executemany(
                """
                INSERT INTO financial_records (
                    stock_code, company_name, report_date, report_quarter,
                    year, quarter_num, currency, revenue, net_profit, parent_net_profit,
                    ocf, total_assets, total_liabilities, debt_ratio, accrual_ratio,
                    report_url, snapshot_version
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows_to_insert,
            )

        cases_path = resolve_verified_cases_path()
        if cases_path is not None:
            cases_data = json.loads(cases_path.read_text(encoding="utf-8"))
            conn.execute("DELETE FROM verified_cases")
            conn.executemany(
                """
                INSERT INTO verified_cases (
                    stock_code, company_name, report_quarter, pca_rank, ae500_rank,
                    cause_category, filing_source, summary, history_note
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        str(c["stock_code"]).zfill(6),
                        c["company_name"],
                        c["report_quarter"],
                        c.get("pca_rank"),
                        c.get("ae500_rank"),
                        c["cause_category"],
                        c["filing_source"],
                        c["summary"],
                        c.get("history_note", ""),
                    )
                    for c in cases_data
                ],
            )
        conn.commit()
    return target_db


def get_overview_stats(db_path: Path | None = None) -> dict[str, Any]:
    """Return high-level panel KPIs."""
    with get_connection(db_path) as conn:
        kpi = conn.execute(
            """
            SELECT
                COUNT(*) AS total_records,
                COUNT(DISTINCT stock_code) AS company_count,
                COUNT(DISTINCT report_quarter) AS quarter_count,
                MIN(report_quarter) AS min_quarter,
                MAX(report_quarter) AS max_quarter
            FROM financial_records
            """
        ).fetchone()
        vc_count = conn.execute("SELECT COUNT(*) FROM verified_cases").fetchone()[0]
    res = dict(kpi)
    res["verified_cases_count"] = int(vc_count)
    return res


def list_verified_cases(db_path: Path | None = None) -> list[dict[str, Any]]:
    """Return all verified 2025 Top-5 filing case provenance entries."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT *
            FROM verified_cases
            ORDER BY COALESCE(ae500_rank, 999) ASC, COALESCE(pca_rank, 999) ASC
            """
        ).fetchall()
    return [dict(r) for r in rows]


def get_verified_cases_map(db_path: Path | None = None) -> dict[tuple[str, str], dict[str, Any]]:
    """Return verified cases keyed by (stock_code, report_quarter)."""
    return {
        (str(r["stock_code"]).zfill(6), str(r["report_quarter"])): r
        for r in list_verified_cases(db_path)
    }


def list_companies(db_path: Path | None = None) -> list[dict[str, Any]]:
    """List all 20 companies ordered by stock code."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT DISTINCT stock_code, company_name
            FROM financial_records
            ORDER BY stock_code ASC
            """
        ).fetchall()
    return [dict(r) for r in rows]


def get_company_raw_series(stock_code: str, db_path: Path | None = None) -> list[dict[str, Any]]:
    """Return all 32 quarterly financial records for one company from SQLite."""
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
    return [dict(r) for r in rows]
