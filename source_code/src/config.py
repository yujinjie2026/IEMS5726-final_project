"""Central configuration and path resolution for the data science pipeline."""

from __future__ import annotations

import os
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
SOURCE_CODE_DIR = SRC_DIR.parent
PROJECT_ROOT = SOURCE_CODE_DIR.parent

LOCAL_ARTIFACTS_DIR = PROJECT_ROOT / "local_artifacts"
MODELS_DIR = LOCAL_ARTIFACTS_DIR / "models"
REPORTS_DIR = LOCAL_ARTIFACTS_DIR / "reports"
FIGURES_DIR = LOCAL_ARTIFACTS_DIR / "figures"

DATASET_FILENAME = "A股发电企业季度财务数据_2018-2025.csv"

CORE_NUMERIC_COLS = [
    "单季营业收入_元",
    "单季净利润_元",
    "单季归母净利润_元",
    "单季经营现金流净额_元",
    "期末总资产_元",
    "期末总负债_元",
]

CORE_NUMERIC_EN = {
    "单季营业收入_元": "Quarterly Revenue (CNY)",
    "单季净利润_元": "Quarterly Net Profit (CNY)",
    "单季归母净利润_元": "Quarterly Parent Net Profit (CNY)",
    "单季经营现金流净额_元": "Quarterly Operating Cash Flow (CNY)",
    "期末总资产_元": "Total Assets (CNY)",
    "期末总负债_元": "Total Liabilities (CNY)",
}

META_COLS = [
    "证券代码",
    "公司简称",
    "报告期末",
    "报告季度",
    "币种",
    "结构化报表来源",
    "取数版本",
]

RANDOM_SEED = 42
TEST_YEAR = 2025


def resolve_dataset_path() -> Path:
    """Resolve dataset CSV path from env var, source_code/data/, or project root."""
    env_path = os.environ.get("DATA_CSV_PATH")
    candidates = [
        Path(env_path).expanduser() if env_path else None,
        SOURCE_CODE_DIR / "data" / DATASET_FILENAME,
        PROJECT_ROOT / DATASET_FILENAME,
    ]
    for candidate in candidates:
        if candidate is not None and candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"Dataset CSV not found. Checked: {[str(c) for c in candidates if c is not None]}"
    )
