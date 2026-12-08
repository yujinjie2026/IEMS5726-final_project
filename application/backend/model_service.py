"""Model status detector, PCA baseline scoring, AE integration hook, and perturbation simulator."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from db import load_all_panel_df

BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_DIR.parent.parent
MODELS_DIR = PROJECT_ROOT / "local_artifacts" / "models"
REPORTS_DIR = PROJECT_ROOT / "local_artifacts" / "reports"

FEATURE_COLS = ["revenue", "ocf", "total_assets", "total_liabilities"]
FEATURE_LABELS = {
    "revenue": "Quarterly Revenue",
    "ocf": "Operating Cash Flow",
    "total_assets": "Total Assets",
    "total_liabilities": "Total Liabilities",
}


def get_model_status() -> dict[str, Any]:
    """Inspect local_artifacts for AE weights, experiment rankings, and PyTorch runtime."""
    pt_files = sorted(p.name for p in MODELS_DIR.glob("*.pt")) if MODELS_DIR.exists() else []
    ranking_files = (
        sorted(p.name for p in REPORTS_DIR.glob("rankings*.csv")) if REPORTS_DIR.exists() else []
    )
    torch_available = importlib.util.find_spec("torch") is not None
    ready_for_ae = bool(pt_files and torch_available)
    return {
        "status": "ready" if ready_for_ae else "pending_model_import",
        "torch_available": torch_available,
        "weights_found": pt_files,
        "rankings_found": ranking_files,
        "ready_for_ae_inference": ready_for_ae,
        "active_preview_engine": "pca_baseline_preview",
        "message": (
            "Autoencoder checkpoints detected."
            if ready_for_ae
            else "Awaiting weights_100.pt / weights_500.pt in local_artifacts/models/; serving PCA baseline preview."
        ),
    }


def _fit_pca_baseline(df: pd.DataFrame) -> tuple[StandardScaler, PCA]:
    """Fit StandardScaler + 2-component PCA on 2018-2024 training quarters."""
    train_df = df[df["year"] <= 2024]
    scaler = StandardScaler()
    x_train = scaler.fit_transform(train_df[FEATURE_COLS].to_numpy(dtype=float))
    pca = PCA(n_components=2, random_state=42)
    pca.fit(x_train)
    return scaler, pca


def _score_pca(df_target: pd.DataFrame, scaler: StandardScaler, pca: PCA) -> tuple[np.ndarray, np.ndarray]:
    """Return per-sample MSE and per-feature squared error in standardized space."""
    x_scaled = scaler.transform(df_target[FEATURE_COLS].to_numpy(dtype=float))
    x_recon = pca.inverse_transform(pca.transform(x_scaled))
    sq_err = (x_scaled - x_recon) ** 2
    mse = sq_err.mean(axis=1)
    return mse, sq_err


def score_with_autoencoder(*_args: Any, **_kwargs: Any) -> None:
    """Integration hook for PyTorch Autoencoder scoring once weights_*.pt are imported."""
    return None


def _load_imported_rankings(model_version: str) -> pd.DataFrame | None:
    """Load externally generated rankings CSV from local_artifacts/reports if present."""
    candidates = [
        REPORTS_DIR / f"rankings_{model_version}.csv",
        REPORTS_DIR / "rankings_500.csv",
        REPORTS_DIR / "rankings.csv",
    ]
    for path in candidates:
        if path.is_file():
            return pd.read_csv(path, encoding="utf-8-sig")
    return None


def get_rankings(model_version: str = "500", db_path: Path | None = None) -> dict[str, Any]:
    """Return 2025 anomaly screening rankings (imported AE report or live PCA baseline preview)."""
    model_status = get_model_status()
    imported = _load_imported_rankings(model_version)
    if imported is not None and not imported.empty:
        records = imported.to_dict(orient="records")
        return {
            "status": "loaded_from_report",
            "engine": f"ae_{model_version}",
            "ae_status": model_status["status"],
            "count": len(records),
            "items": records,
        }

    df = load_all_panel_df(db_path)
    scaler, pca = _fit_pca_baseline(df)
    test_df = df[df["year"] == 2025].copy().reset_index(drop=True)
    mse, sq_err = _score_pca(test_df, scaler, pca)

    test_df["mse"] = mse
    for idx, col in enumerate(FEATURE_COLS):
        test_df[f"err_{col}"] = sq_err[:, idx]

    test_df = test_df.sort_values("mse", ascending=False).reset_index(drop=True)
    test_df["rank"] = np.arange(1, len(test_df) + 1)

    items = []
    for _, row in test_df.iterrows():
        items.append(
            {
                "rank": int(row["rank"]),
                "stock_code": row["stock_code"],
                "company_name": row["company_name"],
                "report_quarter": row["report_quarter"],
                "mse": round(float(row["mse"]), 6),
                "revenue": float(row["revenue"]),
                "ocf": float(row["ocf"]),
                "total_assets": float(row["total_assets"]),
                "total_liabilities": float(row["total_liabilities"]),
                "debt_ratio": round(float(row["debt_ratio"]), 4),
                "is_pending_check": int(row["is_pending_check"]),
                "audit_note": row["audit_note"],
                "feature_errors": {
                    FEATURE_LABELS[col]: round(float(row[f"err_{col}"]), 6) for col in FEATURE_COLS
                },
            }
        )

    return {
        "status": "pending_model_import",
        "engine": "pca_baseline_preview",
        "ae_status": model_status["status"],
        "count": len(items),
        "items": items,
    }


def simulate_perturbation(
    stock_code: str,
    quarter: str,
    ocf_delta_pct: float,
    rev_delta_pct: float = 0.0,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Simulate a cash-flow / revenue perturbation on a 2025 company-quarter and measure rank shift."""
    code = stock_code.strip().zfill(6)
    qtr = quarter.strip().upper()
    df = load_all_panel_df(db_path)
    scaler, pca = _fit_pca_baseline(df)

    test_df = df[df["year"] == 2025].copy().reset_index(drop=True)
    mask = (test_df["stock_code"] == code) & (test_df["report_quarter"] == qtr)
    if not mask.any():
        raise ValueError(f"No 2025 record found for stock_code={code}, quarter={qtr}")

    def _evaluate_snapshot(frame: pd.DataFrame) -> dict[str, Any]:
        mse, sq_err = _score_pca(frame, scaler, pca)
        scored = frame.copy()
        scored["mse"] = mse
        for idx, col in enumerate(FEATURE_COLS):
            scored[f"err_{col}"] = sq_err[:, idx]
        scored = scored.sort_values("mse", ascending=False).reset_index(drop=True)
        scored["rank"] = np.arange(1, len(scored) + 1)
        row = scored[(scored["stock_code"] == code) & (scored["report_quarter"] == qtr)].iloc[0]
        return {
            "rank": int(row["rank"]),
            "total_candidates": int(len(scored)),
            "mse": round(float(row["mse"]), 6),
            "revenue": float(row["revenue"]),
            "ocf": float(row["ocf"]),
            "feature_errors": {
                FEATURE_LABELS[col]: round(float(row[f"err_{col}"]), 6) for col in FEATURE_COLS
            },
        }

    before = _evaluate_snapshot(test_df)

    perturbed_df = test_df.copy()
    perturbed_df.loc[mask, "ocf"] = perturbed_df.loc[mask, "ocf"] * (1.0 + ocf_delta_pct / 100.0)
    perturbed_df.loc[mask, "revenue"] = perturbed_df.loc[mask, "revenue"] * (1.0 + rev_delta_pct / 100.0)
    after = _evaluate_snapshot(perturbed_df)

    company_name = str(test_df.loc[mask, "company_name"].iloc[0])
    return {
        "stock_code": code,
        "company_name": company_name,
        "report_quarter": qtr,
        "ocf_delta_pct": float(ocf_delta_pct),
        "rev_delta_pct": float(rev_delta_pct),
        "engine": "pca_baseline_preview",
        "ae_status": "awaiting_weights",
        "before": before,
        "after": after,
        "rank_shift": int(before["rank"] - after["rank"]),
        "mse_delta": round(float(after["mse"] - before["mse"]), 6),
    }
