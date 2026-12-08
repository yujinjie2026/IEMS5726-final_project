"""Strict panel integrity checks, 3-indicator computation, leave-one-out peer medians, and temporal splits."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from config import CORE_NUMERIC_COLS, resolve_dataset_path

BASE_FEATURES = ["rev_yoy", "accrual_ratio", "debt_ratio_yoy"]
PEER_MED_FEATURES = [f"peer_med_{col}" for col in BASE_FEATURES]
PEER_DEV_FEATURES = [f"peer_dev_{col}" for col in BASE_FEATURES]

FEATURE_CN = {
    "rev_yoy": "营收同比",
    "accrual_ratio": "盈利现金差率",
    "debt_ratio_yoy": "资产负债率同比变化",
}
FEATURE_EN = {
    "rev_yoy": "Revenue YoY (%)",
    "accrual_ratio": "(Net Profit - OCF) / Rev (%)",
    "debt_ratio_yoy": "Debt Ratio YoY (pp)",
}

CODE_COL = "证券代码"
NAME_COL = "公司简称"
DATE_COL = "报告期末"
QUARTER_COL = "报告季度"
CURRENCY_COL = "币种"
REV_COL = "单季营业收入_元"
NP_COL = "单季净利润_元"
PNP_COL = "单季归母净利润_元"
OCF_COL = "单季经营现金流净额_元"
ASSETS_COL = "期末总资产_元"
DEBT_COL = "期末总负债_元"

REQUIRED_COLUMNS = [
    CODE_COL,
    NAME_COL,
    DATE_COL,
    QUARTER_COL,
    CURRENCY_COL,
    *CORE_NUMERIC_COLS,
]


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def assign_split(year: int) -> str:
    """Assign temporal split matching the study protocol."""
    if year == 2018:
        return "baseline"
    if 2019 <= year <= 2023:
        return "train"
    if year == 2024:
        return "val"
    if year == 2025:
        return "test"
    raise ValueError(f"Unexpected year: {year}")


def load_validated_raw_panel(csv_path: Path | None = None) -> pd.DataFrame:
    """Load the 640-row quarterly panel CSV and enforce strict panel integrity invariants."""
    target = Path(csv_path) if csv_path else resolve_dataset_path()
    raw = pd.read_csv(target, encoding="utf-8-sig", dtype={CODE_COL: str})

    missing_cols = set(REQUIRED_COLUMNS) - set(raw.columns)
    _require(not missing_cols, f"缺少必需字段: {sorted(missing_cols)}")

    for col in REQUIRED_COLUMNS:
        empty_mask = raw[col].isna() | raw[col].astype(str).str.strip().eq("")
        _require(not empty_mask.any(), f"必需字段存在空值: {col}")

    raw[CODE_COL] = raw[CODE_COL].astype(str).str.strip()
    raw[NAME_COL] = raw[NAME_COL].astype(str).str.strip()
    raw[QUARTER_COL] = raw[QUARTER_COL].astype(str).str.strip()
    raw[CURRENCY_COL] = raw[CURRENCY_COL].astype(str).str.strip()

    _require(raw[CODE_COL].str.fullmatch(r"\d{6}").all(), "证券代码必须为 6 位数字字符串")
    _require(len(raw) == 640, f"面板总行数必须为 640，实际为 {len(raw)}")
    _require(raw[CODE_COL].nunique() == 20, f"公司数量必须为 20，实际为 {raw[CODE_COL].nunique()}")
    _require(not raw.duplicated([CODE_COL, QUARTER_COL]).any(), "存在重复的 (证券代码, 报告季度)")

    expected_quarters = {f"{y}Q{q}" for y in range(2018, 2026) for q in range(1, 5)}
    _require(set(raw[QUARTER_COL]) == expected_quarters, "报告季度未完整覆盖 2018Q1–2025Q4")
    _require(raw.groupby(QUARTER_COL).size().eq(20).all(), "每个季度必须恰好包含 20 家公司")
    _require(raw.groupby(CODE_COL)[NAME_COL].nunique().eq(1).all(), "同一证券代码存在多个公司简称")
    _require(raw[CURRENCY_COL].eq("CNY").all(), "币种必须统一为 CNY")

    period = pd.PeriodIndex(raw[QUARTER_COL], freq="Q-DEC")
    dates = pd.to_datetime(raw[DATE_COL], errors="coerce")
    _require(
        (dates.to_numpy() == period.end_time.normalize().to_numpy()).all(),
        "报告期末日期与报告季度季末日期不一致",
    )

    for col in CORE_NUMERIC_COLS:
        raw[col] = pd.to_numeric(raw[col], errors="coerce")
        _require(bool(np.isfinite(raw[col]).all()), f"字段包含非有限或无效数值: {col}")

    _require(bool(raw[REV_COL].gt(0).all()), "单季营业收入作为分母必须严格大于 0")
    _require(bool(raw[ASSETS_COL].gt(0).all()), "期末总资产作为分母必须严格大于 0")
    _require(bool(raw[DEBT_COL].ge(0).all()), "期末总负债不得为负")

    raw["year"] = raw[QUARTER_COL].str.slice(0, 4).astype(int)
    raw["quarter_num"] = raw[QUARTER_COL].str.extract(r"Q([1-4])")[0].astype(int)
    raw["split"] = raw["year"].map(assign_split)
    raw = raw.sort_values([QUARTER_COL, CODE_COL]).reset_index(drop=True)
    return raw


def compute_features(csv_path: Path | None = None) -> pd.DataFrame:
    """Compute the 3 financial indicators, leave-one-out peer medians, and peer deviations."""
    raw = load_validated_raw_panel(csv_path)
    raw["debt_ratio"] = raw[DEBT_COL] / raw[ASSETS_COL]

    # Exact 1-to-1 prior-year same-quarter match (+4 quarters via PeriodIndex)
    prev = raw[[CODE_COL, QUARTER_COL, REV_COL, ASSETS_COL, DEBT_COL]].copy()
    prev[QUARTER_COL] = (pd.PeriodIndex(prev[QUARTER_COL], freq="Q-DEC") + 4).astype(str)
    prev = prev.rename(
        columns={
            REV_COL: f"去年_{REV_COL}",
            ASSETS_COL: f"去年_{ASSETS_COL}",
            DEBT_COL: f"去年_{DEBT_COL}",
        }
    )

    frame = raw.merge(prev, on=[CODE_COL, QUARTER_COL], how="left", validate="one_to_one", sort=False)
    model_mask = frame["year"] >= 2019
    _require(
        bool(frame.loc[model_mask, [f"去年_{REV_COL}", f"去年_{ASSETS_COL}", f"去年_{DEBT_COL}"]].notna().all().all()),
        "2019–2025 存在缺失去年同季基期的记录",
    )

    frame["rev_yoy"] = frame[REV_COL] / frame[f"去年_{REV_COL}"] - 1.0
    frame["accrual_ratio"] = (frame[NP_COL] - frame[OCF_COL]) / frame[REV_COL]
    frame["debt_ratio_yoy"] = (frame[DEBT_COL] / frame[ASSETS_COL]) - (
        frame[f"去年_{DEBT_COL}"] / frame[f"去年_{ASSETS_COL}"]
    )
    frame["debt_ratio_yoy_pp"] = frame["debt_ratio_yoy"] * 100.0

    # Leave-one-out peer median across the other 19 companies in the exact same quarter
    for col in [*PEER_MED_FEATURES, *PEER_DEV_FEATURES]:
        frame[col] = np.nan

    for _qtr, indices in frame.loc[model_mask].groupby(QUARTER_COL, sort=True).groups.items():
        vals = frame.loc[indices, BASE_FEATURES].to_numpy(dtype=float)
        peer_meds = np.array([np.median(np.delete(vals, i, axis=0), axis=0) for i in range(len(vals))])
        frame.loc[indices, PEER_MED_FEATURES] = peer_meds
        frame.loc[indices, PEER_DEV_FEATURES] = vals - peer_meds

    return frame


def validate_model_window(df: pd.DataFrame) -> pd.DataFrame:
    """Assert 2019-2025 (560 rows) has zero NaNs and zero Infs across all 6 features."""
    eval_df = df[df["year"] >= 2019].copy().reset_index(drop=True)
    if len(eval_df) != 560:
        raise AssertionError(f"Expected 560 rows for 2019-2025, got {len(eval_df)}")
    check_cols = BASE_FEATURES + PEER_MED_FEATURES + PEER_DEV_FEATURES
    nan_counts = eval_df[check_cols].isna().sum()
    if (nan_counts > 0).any():
        raise AssertionError(f"NaNs found in 2019-2025 features:\n{nan_counts}")
    inf_counts = int(np.isinf(eval_df[check_cols].to_numpy(dtype=float)).sum())
    if inf_counts > 0:
        raise AssertionError(f"Infs found in 2019-2025 features: {inf_counts}")
    return eval_df


def load_panel_and_splits(
    csv_path: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame]]:
    """Return (raw_640_df, eval_560_df, {'train': 400, 'val': 80, 'test': 80})."""
    full_df = compute_features(csv_path)
    eval_df = validate_model_window(full_df)
    splits = {
        "train": eval_df[eval_df["split"] == "train"].copy().reset_index(drop=True),
        "val": eval_df[eval_df["split"] == "val"].copy().reset_index(drop=True),
        "test": eval_df[eval_df["split"] == "test"].copy().reset_index(drop=True),
    }
    _require(
        len(splits["train"]) == 400 and len(splits["val"]) == 80 and len(splits["test"]) == 80,
        f"Temporal split sizes mismatch: { {k: len(v) for k, v in splits.items()} }",
    )
    return full_df, eval_df, splits


def main() -> int:
    parser = argparse.ArgumentParser(description="Compute and validate 3 peer-adjusted features.")
    parser.add_argument("--csv", type=Path, default=None, help="Optional path to dataset CSV.")
    args = parser.parse_args()

    full_df, eval_df, splits = load_panel_and_splits(args.csv)
    print("=== PowerFin-AE Feature Pipeline Validation ===")
    print("Split row counts:", full_df["split"].value_counts().to_dict())
    print("Eval window     :", len(eval_df), {k: len(v) for k, v in splits.items()})
    print("\n2019-2025 (560 rows) Feature Summary (0 NaN, 0 Inf verified):")
    summary = eval_df[BASE_FEATURES + PEER_DEV_FEATURES].describe().T[["mean", "std", "min", "50%", "max"]]
    print(summary.to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
