"""Model runtime (PyTorch AE + PCA baseline), 560-row scoring, perturbation simulator, and chart PNG cache."""

from __future__ import annotations

import io
import json
import os
import sys
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_iems5726")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

BACKEND_DIR = Path(__file__).resolve().parent
APPLICATION_DIR = BACKEND_DIR.parent
PROJECT_ROOT = APPLICATION_DIR.parent
SOURCE_SRC_DIR = PROJECT_ROOT / "source_code" / "src"

if str(SOURCE_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SOURCE_SRC_DIR))

from experiment import FinancialAutoencoder, descending_ranks  # noqa: E402
from features import (  # noqa: E402
    BASE_FEATURES,
    CODE_COL,
    FEATURE_CN,
    NAME_COL,
    NP_COL,
    OCF_COL,
    PEER_DEV_FEATURES,
    PEER_MED_FEATURES,
    QUARTER_COL,
    REV_COL,
    load_panel_and_splits,
)
from visualize import (  # noqa: E402
    build_anomaly_heatmap_figure,
    build_company_history_figure,
    build_peer_boxplot_figure,
)

from db import get_verified_cases_map, resolve_csv_path  # noqa: E402

try:
    import torch
except ImportError:
    torch = None

MODELS_DIR = PROJECT_ROOT / "local_artifacts" / "models"
REPORTS_DIR = PROJECT_ROOT / "local_artifacts" / "reports"
MODEL_LABELS = {
    "ae_500": "自编码器 AE-500（主模型）",
    "ae_100": "自编码器 AE-100（100轮对照）",
    "pca": "PCA 基线（3→2→3）",
}
_PLOT_LOCK = threading.Lock()


def _parse_source_links(raw_url: str) -> list[dict[str, str]]:
    if not raw_url:
        return []
    links = []
    for part in str(raw_url).split("|"):
        u = part.strip()
        if not u:
            continue
        if "eastmoney.com" in u:
            label = "东方财富网财报中心"
        elif "sina.com" in u:
            label = "新浪财经财务摘要"
        else:
            label = "结构化报表来源"
        links.append({"label": label, "url": u})
    return links


class PowerFinRuntime:
    """In-memory scoring engine backed by verified CSV/SQLite + PyTorch checkpoints."""

    def __init__(self) -> None:
        self.csv_path = resolve_csv_path()
        self.raw_df, self.eval_df, self.splits = load_panel_and_splits(self.csv_path)
        train_df = self.splits["train"]
        self.scaler = StandardScaler().fit(train_df[PEER_DEV_FEATURES].to_numpy(dtype=float))
        train_x = self.scaler.transform(train_df[PEER_DEV_FEATURES].to_numpy(dtype=float))
        self.pca = PCA(n_components=2, svd_solver="full").fit(train_x)

        self.ae_models: dict[str, Any] = {}
        self.ckpt_meta: dict[str, dict[str, Any]] = {}
        for key, fname in (("ae_500", "weights_500.pt"), ("ae_100", "weights_100.pt")):
            ckpt_path = MODELS_DIR / fname
            if torch is not None and ckpt_path.is_file():
                ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
                hidden_dim = int(ckpt.get("hidden_dim", 8))
                model = FinancialAutoencoder(hidden_dim=hidden_dim).cpu()
                model.load_state_dict(ckpt["model_state_dict"])
                model.eval()
                self.ae_models[key] = model
                self.ckpt_meta[key] = {
                    "epochs": int(ckpt.get("epochs", 500 if key == "ae_500" else 100)),
                    "best_epoch": int(ckpt.get("best_epoch", 1)),
                    "hidden_dim": hidden_dim,
                    "learning_rate": float(ckpt.get("learning_rate", 1e-3)),
                    "weight_decay": float(ckpt.get("weight_decay", 0.0)),
                }

        self.summary_json: dict[str, Any] | None = None
        summary_path = REPORTS_DIR / "experiment_summary.json"
        if summary_path.is_file():
            self.summary_json = json.loads(summary_path.read_text(encoding="utf-8"))

        self.panel_df = self._build_scored_panel()
        self.quarters_desc = (
            self.eval_df[["year", "quarter_num", QUARTER_COL]]
            .drop_duplicates()
            .sort_values(["year", "quarter_num"], ascending=[False, False])[QUARTER_COL]
            .tolist()
        )
        self.companies = sorted(
            [
                (str(r[CODE_COL]).zfill(6), str(r[NAME_COL]))
                for _, r in self.eval_df[[CODE_COL, NAME_COL]].drop_duplicates().iterrows()
            ],
            key=lambda x: x[0],
        )

    def _score_matrix(self, model_key: str, scaled_x: np.ndarray) -> np.ndarray:
        x_arr = np.asarray(scaled_x, dtype=float)
        if model_key == "pca":
            recon = self.pca.inverse_transform(self.pca.transform(x_arr))
            return (x_arr - recon) ** 2
        model = self.ae_models.get(model_key)
        if model is None:
            recon = self.pca.inverse_transform(self.pca.transform(x_arr))
            return (x_arr - recon) ** 2
        with torch.no_grad():
            t = torch.tensor(x_arr, dtype=torch.float32)
            return (t - model(t)).square().cpu().numpy().astype(float)

    def _build_scored_panel(self) -> pd.DataFrame:
        df = self.eval_df.copy().reset_index(drop=True)
        scaled_x = self.scaler.transform(df[PEER_DEV_FEATURES].to_numpy(dtype=float))

        # Precompute PCA, AE-500, and AE-100 scores across all 560 quarters (2019-2025)
        for mkey in ("pca", "ae_500", "ae_100"):
            sq = self._score_matrix(mkey, scaled_x)
            mse = sq.mean(axis=1)
            df[f"{mkey}_score"] = mse
            df[f"{mkey}_dom"] = [FEATURE_CN[BASE_FEATURES[i]] for i in sq.argmax(axis=1)]
            df[f"{mkey}_qrank"] = 0
            for idxs in df.groupby(QUARTER_COL).groups.values():
                df.loc[idxs, f"{mkey}_qrank"] = descending_ranks(mse[idxs])
            # 2025 annual rank (1..80)
            df[f"{mkey}_rank_2025"] = np.nan
            mask_2025 = df["year"] == 2025
            df.loc[mask_2025, f"{mkey}_rank_2025"] = descending_ranks(mse[mask_2025.to_numpy()])

        # Standard column aliases expected by visualize.build_anomaly_heatmap_figure
        df["AE_分数"] = df["ae_500_score"]
        df["PCA_分数"] = df["pca_score"]
        return df

    def status(self) -> dict[str, Any]:
        return {
            "torch_available": torch is not None,
            "ae_500_loaded": "ae_500" in self.ae_models,
            "ae_100_loaded": "ae_100" in self.ae_models,
            "checkpoints": self.ckpt_meta,
            "panel_eval_rows": int(len(self.panel_df)),
            "pca_var_explained": [float(v) for v in self.pca.explained_variance_ratio_],
        }


_RUNTIME_LOCK = threading.Lock()
_RUNTIME_INSTANCE: PowerFinRuntime | None = None


def get_runtime() -> PowerFinRuntime:
    global _RUNTIME_INSTANCE
    if _RUNTIME_INSTANCE is None:
        with _RUNTIME_LOCK:
            if _RUNTIME_INSTANCE is None:
                _RUNTIME_INSTANCE = PowerFinRuntime()
    return _RUNTIME_INSTANCE


def get_rankings_view(
    quarter: str = "2025Q4",
    model: str = "ae_500",
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Return ranked records for either a single quarter (20 rows) or 2025_ALL (80 rows)."""
    rt = get_runtime()
    mkey = model if model in MODEL_LABELS else "ae_500"
    verified_map = get_verified_cases_map(db_path)

    if quarter == "2025_ALL":
        sub = rt.panel_df[rt.panel_df["year"] == 2025].copy()
        rank_col = f"{mkey}_rank_2025"
    else:
        qtr = quarter if quarter in rt.quarters_desc else rt.quarters_desc[0]
        quarter = qtr
        sub = rt.panel_df[rt.panel_df[QUARTER_COL] == qtr].copy()
        rank_col = f"{mkey}_qrank"

    score_col = f"{mkey}_score"
    dom_col = f"{mkey}_dom"
    sub = sub.sort_values([f"{score_col}", QUARTER_COL, CODE_COL], ascending=[False, True, True]).reset_index(drop=True)

    items = []
    for _, r in sub.iterrows():
        code = str(r[CODE_COL]).zfill(6)
        qtr_val = str(r[QUARTER_COL])
        vc = verified_map.get((code, qtr_val))
        items.append(
            {
                "rank": int(r[rank_col]),
                "stock_code": code,
                "company_name": str(r[NAME_COL]),
                "report_quarter": qtr_val,
                "score": float(r[score_col]),
                "dominant_feature": str(r[dom_col]),
                "rev_yoy_pct": float(r["rev_yoy"] * 100.0),
                "accrual_ratio_pct": float(r["accrual_ratio"] * 100.0),
                "debt_ratio_yoy_pp": float(r["debt_ratio_yoy"] * 100.0),
                "peer_dev_rev_pp": float(r["peer_dev_rev_yoy"] * 100.0),
                "peer_dev_accrual_pp": float(r["peer_dev_accrual_ratio"] * 100.0),
                "peer_dev_debt_pp": float(r["peer_dev_debt_ratio_yoy"] * 100.0),
                "revenue_yi": float(r[REV_COL] / 1e8),
                "net_profit_yi": float(r[NP_COL] / 1e8),
                "ocf_yi": float(r[OCF_COL] / 1e8),
                "debt_ratio_pct": float(r["debt_ratio"] * 100.0),
                "verified_case": vc,
            }
        )

    return {
        "quarter": quarter,
        "model": mkey,
        "model_label": MODEL_LABELS[mkey],
        "is_ae_live": (mkey in rt.ae_models) if mkey != "pca" else True,
        "count": len(items),
        "items": items,
    }


def get_company_detail(
    stock_code: str,
    quarter: str | None = None,
    model: str = "ae_500",
    db_path: Path | None = None,
) -> dict[str, Any] | None:
    """Return full 2019-2025 trajectory, selected quarter peer comparison, and filing provenance."""
    rt = get_runtime()
    code = stock_code.strip().zfill(6)
    comp = rt.panel_df[rt.panel_df[CODE_COL] == code].sort_values(["year", "quarter_num"]).reset_index(drop=True)
    if comp.empty:
        return None

    mkey = model if model in MODEL_LABELS else "ae_500"
    avail_qtrs = comp[QUARTER_COL].tolist()
    selected_qtr = quarter if (quarter in avail_qtrs) else avail_qtrs[-1]
    sel = comp[comp[QUARTER_COL] == selected_qtr].iloc[0]

    verified_map = get_verified_cases_map(db_path)
    verified_case = verified_map.get((code, selected_qtr))
    all_company_verified = [
        vc for (vc_code, _vc_qtr), vc in verified_map.items() if vc_code == code
    ]

    history_rows = []
    for _, r in comp.sort_values(["year", "quarter_num"], ascending=[False, False]).iterrows():
        q = str(r[QUARTER_COL])
        history_rows.append(
            {
                "report_quarter": q,
                "revenue_yi": float(r[REV_COL] / 1e8),
                "net_profit_yi": float(r[NP_COL] / 1e8),
                "ocf_yi": float(r[OCF_COL] / 1e8),
                "debt_ratio_pct": float(r["debt_ratio"] * 100.0),
                "rev_yoy_pct": float(r["rev_yoy"] * 100.0),
                "accrual_ratio_pct": float(r["accrual_ratio"] * 100.0),
                "debt_ratio_yoy_pp": float(r["debt_ratio_yoy"] * 100.0),
                "pca_score": float(r["pca_score"]),
                "pca_qrank": int(r["pca_qrank"]),
                "ae500_score": float(r["ae_500_score"]),
                "ae500_qrank": int(r["ae_500_qrank"]),
                "verified_case": verified_map.get((code, q)),
            }
        )

    return {
        "stock_code": code,
        "company_name": str(sel[NAME_COL]),
        "selected_quarter": selected_qtr,
        "selected_year": int(sel["year"]),
        "model": mkey,
        "model_label": MODEL_LABELS[mkey],
        "snapshot": {
            "revenue_yi": float(sel[REV_COL] / 1e8),
            "net_profit_yi": float(sel[NP_COL] / 1e8),
            "ocf_yi": float(sel[OCF_COL] / 1e8),
            "debt_ratio_pct": float(sel["debt_ratio"] * 100.0),
            "rev_yoy_pct": float(sel["rev_yoy"] * 100.0),
            "rev_peer_med_pct": float(sel["peer_med_rev_yoy"] * 100.0),
            "rev_gap_pp": float(sel["peer_dev_rev_yoy"] * 100.0),
            "accrual_ratio_pct": float(sel["accrual_ratio"] * 100.0),
            "accrual_peer_med_pct": float(sel["peer_med_accrual_ratio"] * 100.0),
            "accrual_gap_pp": float(sel["peer_dev_accrual_ratio"] * 100.0),
            "debt_ratio_yoy_pp": float(sel["debt_ratio_yoy"] * 100.0),
            "debt_peer_med_pp": float(sel["peer_med_debt_ratio_yoy"] * 100.0),
            "debt_gap_pp": float(sel["peer_dev_debt_ratio_yoy"] * 100.0),
            "pca_score": float(sel["pca_score"]),
            "pca_qrank": int(sel["pca_qrank"]),
            "pca_rank_2025": None if pd.isna(sel["pca_rank_2025"]) else int(sel["pca_rank_2025"]),
            "pca_dom": str(sel["pca_dom"]),
            "ae500_score": float(sel["ae_500_score"]),
            "ae500_qrank": int(sel["ae_500_qrank"]),
            "ae500_rank_2025": None if pd.isna(sel["ae_500_rank_2025"]) else int(sel["ae_500_rank_2025"]),
            "ae500_dom": str(sel["ae_500_dom"]),
            "ae100_score": float(sel["ae_100_score"]),
            "ae100_qrank": int(sel["ae_100_qrank"]),
        },
        "verified_case": verified_case,
        "all_company_verified": all_company_verified,
        "source_links": _parse_source_links(str(sel.get("结构化报表来源", ""))),
        "history_rows": history_rows,
    }


def simulate_ocf_perturbation(
    stock_code: str,
    quarter: str,
    ocf_shock_rev_pct: float = -20.0,
    rev_shock_pct: float = 0.0,
) -> dict[str, Any]:
    """Run controlled perturbation on 1 row of 2025 test set across BOTH PCA and PyTorch AE-500."""
    rt = get_runtime()
    code = stock_code.strip().zfill(6)
    qtr = quarter.strip().upper()
    test_df = rt.panel_df[rt.panel_df["year"] == 2025].copy().reset_index(drop=True)
    mask = (test_df[CODE_COL] == code) & (test_df[QUARTER_COL] == qtr)
    if not mask.any():
        raise ValueError(f"2025 评估集中未找到 {code} {qtr}")

    clean_peers = test_df[PEER_MED_FEATURES].to_numpy(dtype=float)

    def _eval_frame(frame: pd.DataFrame) -> dict[str, dict[str, Any]]:
        gaps = frame[BASE_FEATURES].to_numpy(dtype=float) - clean_peers
        scaled = rt.scaler.transform(gaps)
        out: dict[str, dict[str, Any]] = {}
        for mkey in ("pca", "ae_500"):
            sq = rt._score_matrix(mkey, scaled)
            mse = sq.mean(axis=1)
            ranks_2025 = descending_ranks(mse)
            q_mask = (frame[QUARTER_COL] == qtr).to_numpy()
            q_ranks = descending_ranks(mse[q_mask])
            row_idx = int(np.where(mask.to_numpy())[0][0])
            q_pos = int(np.where((frame.loc[q_mask, CODE_COL] == code).to_numpy())[0][0])
            dom = FEATURE_CN[BASE_FEATURES[int(sq[row_idx].argmax())]]
            out[mkey] = {
                "rank_2025": int(ranks_2025[row_idx]),
                "rank_quarter": int(q_ranks[q_pos]),
                "mse": float(mse[row_idx]),
                "dominant_feature": dom,
            }
        return out

    before = _eval_frame(test_df)

    mod = test_df.copy()
    row_i = int(np.where(mask.to_numpy())[0][0])
    old_rev = float(mod.loc[row_i, REV_COL])
    old_ocf = float(mod.loc[row_i, OCF_COL])
    old_np = float(mod.loc[row_i, NP_COL])
    prev_rev = old_rev / (1.0 + float(mod.loc[row_i, "rev_yoy"]))

    new_rev = old_rev * (1.0 + rev_shock_pct / 100.0)
    if new_rev <= 0:
        raise ValueError("扰动后营业收入必须大于 0")
    new_ocf = old_ocf + (ocf_shock_rev_pct / 100.0) * old_rev

    mod.loc[row_i, REV_COL] = new_rev
    mod.loc[row_i, OCF_COL] = new_ocf
    mod.loc[row_i, "rev_yoy"] = new_rev / prev_rev - 1.0
    mod.loc[row_i, "accrual_ratio"] = (old_np - new_ocf) / new_rev
    after = _eval_frame(mod)

    return {
        "stock_code": code,
        "company_name": str(test_df.loc[row_i, NAME_COL]),
        "report_quarter": qtr,
        "ocf_shock_rev_pct": float(ocf_shock_rev_pct),
        "rev_shock_pct": float(rev_shock_pct),
        "metrics_before": {
            "revenue_yi": old_rev / 1e8,
            "ocf_yi": old_ocf / 1e8,
            "accrual_ratio_pct": float(test_df.loc[row_i, "accrual_ratio"] * 100.0),
            "rev_yoy_pct": float(test_df.loc[row_i, "rev_yoy"] * 100.0),
        },
        "metrics_after": {
            "revenue_yi": new_rev / 1e8,
            "ocf_yi": new_ocf / 1e8,
            "accrual_ratio_pct": float(mod.loc[row_i, "accrual_ratio"] * 100.0),
            "rev_yoy_pct": float(mod.loc[row_i, "rev_yoy"] * 100.0),
        },
        "pca": {
            "before": before["pca"],
            "after": after["pca"],
            "rank_shift": before["pca"]["rank_2025"] - after["pca"]["rank_2025"],
            "mse_delta": after["pca"]["mse"] - before["pca"]["mse"],
        },
        "ae_500": {
            "before": before["ae_500"],
            "after": after["ae_500"],
            "rank_shift": before["ae_500"]["rank_2025"] - after["ae_500"]["rank_2025"],
            "mse_delta": after["ae_500"]["mse"] - before["ae_500"]["mse"],
        },
    }


def _fig_to_png(fig: Any) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


@lru_cache(maxsize=160)
def render_history_png(stock_code: str, highlight_quarter: str = "") -> bytes:
    """Render and cache the 3-indicator historical line chart PNG for one company."""
    rt = get_runtime()
    with _PLOT_LOCK:
        fig = build_company_history_figure(
            rt.panel_df,
            stock_code=stock_code,
            highlight_quarter=highlight_quarter or None,
        )
        return _fig_to_png(fig)


@lru_cache(maxsize=160)
def render_boxplot_png(quarter: str, highlight_code: str = "") -> bytes:
    """Render and cache the same-quarter 20-peer Seaborn boxplot PNG."""
    rt = get_runtime()
    with _PLOT_LOCK:
        fig = build_peer_boxplot_figure(
            rt.panel_df,
            quarter=quarter,
            highlight_code=highlight_code or None,
        )
        return _fig_to_png(fig)


@lru_cache(maxsize=32)
def render_heatmap_png(model: str = "ae_500", year: int = 2025) -> bytes:
    """Render and cache the Seaborn 20-company x quarter anomaly heatmap PNG."""
    rt = get_runtime()
    mcol = "PCA_分数" if model == "pca" else "AE_分数"
    if year == 0:
        quarters = None
        title = f"20 Companies x 28 Quarters Anomaly Heatmap ({MODEL_LABELS.get(model, model)})"
    else:
        quarters = [f"{year}Q{q}" for q in range(1, 5)]
        title = f"{year} Anomaly Heatmap: 20 Power Firms x 4 Quarters ({MODEL_LABELS.get(model, model)})"
    with _PLOT_LOCK:
        fig = build_anomaly_heatmap_figure(
            rt.panel_df,
            model_col=mcol,
            quarters=quarters,
            title=title,
        )
        return _fig_to_png(fig)
