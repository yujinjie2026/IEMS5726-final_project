"""PCA baseline & PyTorch Autoencoder (100/500 epochs + 5-seed stability + 20-seed perturbation) engine."""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib
import json
import platform
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from config import MODELS_DIR, RANDOM_SEED, REPORTS_DIR, TEST_YEAR, resolve_dataset_path
from features import (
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
    load_validated_raw_panel,
)

TRIAL_SEEDS = tuple(range(4200, 4220))
STABILITY_SEEDS = (42, 43, 44, 45, 46)
TUNING_SEEDS = (42, 43, 44)
HIDDEN_DIMS = (4, 8, 16)
LEARNING_RATES = (1e-3, 5e-3)
WEIGHT_DECAYS = (0.0, 1e-3)
LEARNING_RATE = 1e-3
BATCH_SIZE = 32


class FinancialAutoencoder(nn.Module):
    """Configurable 3 -> H -> 2 -> H -> 3 PyTorch Autoencoder."""

    def __init__(self, hidden_dim: int = 8) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.encoder = nn.Sequential(
            nn.Linear(3, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, 2),
        )
        self.decoder = nn.Sequential(
            nn.Linear(2, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, 3),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


def set_deterministic_seed(seed: int) -> None:
    """Configure deterministic CPU execution for Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def descending_ranks(scores: np.ndarray) -> np.ndarray:
    """Compute stable 1-based descending ranks (ties broken by row order)."""
    arr = np.asarray(scores, dtype=float)
    order = np.argsort(-arr, kind="stable")
    ranks = np.empty(len(order), dtype=int)
    ranks[order] = np.arange(1, len(order) + 1)
    return ranks


def compute_squared_errors(
    pca: PCA,
    model: FinancialAutoencoder,
    scaled_x: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute per-feature squared reconstruction errors in standardized space."""
    x_arr = np.asarray(scaled_x, dtype=float)
    pca_recon = pca.inverse_transform(pca.transform(x_arr))
    pca_sq = (x_arr - pca_recon) ** 2

    model.eval()
    with torch.no_grad():
        x_tensor = torch.tensor(x_arr, dtype=torch.float32)
        ae_sq = (x_tensor - model(x_tensor)).square().cpu().numpy().astype(float)

    for name, err in (("PCA", pca_sq), ("AE", ae_sq)):
        if not np.isfinite(err).all():
            raise ValueError(f"Non-finite reconstruction error detected for {name}")
    return {"PCA": pca_sq, "AE": ae_sq}


def train_autoencoder(
    train_x: np.ndarray,
    val_x: np.ndarray,
    epochs: int,
    seed: int = RANDOM_SEED,
    hidden_dim: int = 8,
    learning_rate: float = LEARNING_RATE,
    weight_decay: float = 0.0,
    verbose: bool = True,
) -> tuple[FinancialAutoencoder, list[tuple[int, float, float]], int, dict[str, torch.Tensor]]:
    """Train FinancialAutoencoder with Adam + MSELoss, selecting best validation epoch."""
    set_deterministic_seed(seed)
    model = FinancialAutoencoder(hidden_dim=hidden_dim).cpu()
    train_tensor = torch.tensor(np.asarray(train_x, dtype=np.float32))
    val_tensor = torch.tensor(np.asarray(val_x, dtype=np.float32))

    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        TensorDataset(train_tensor),
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
        num_workers=0,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    criterion = nn.MSELoss()

    history: list[tuple[int, float, float]] = []
    best_val_loss = float("inf")
    best_epoch = 1
    best_state: dict[str, torch.Tensor] = copy.deepcopy(model.state_dict())

    for epoch in range(1, epochs + 1):
        model.train()
        for (batch,) in loader:
            optimizer.zero_grad()
            loss = criterion(model(batch), batch)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            tr_mse = float(criterion(model(train_tensor), train_tensor).item())
            va_mse = float(criterion(model(val_tensor), val_tensor).item())

        if not (np.isfinite(tr_mse) and np.isfinite(va_mse)):
            raise ValueError(f"Non-finite MSE at epoch {epoch}: train={tr_mse}, val={va_mse}")

        history.append((epoch, tr_mse, va_mse))
        if va_mse < best_val_loss:
            best_val_loss = va_mse
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

        if verbose and (epoch == 1 or epoch % 50 == 0 or epoch == epochs):
            print(f"  Epoch {epoch:3d}/{epochs}: train={tr_mse:.6f}, val={va_mse:.6f}")

    final_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    model.eval()
    return model, history, best_epoch, final_state


def score_frame(
    frame: pd.DataFrame,
    scaler: StandardScaler,
    pca: PCA,
    model: FinancialAutoencoder,
    include_overall_rank: bool = True,
) -> pd.DataFrame:
    """Attach PCA and AE anomaly scores, per-feature shares, and ranks to a dataframe."""
    scaled_x = scaler.transform(frame[PEER_DEV_FEATURES].to_numpy(dtype=float))
    errors = compute_squared_errors(pca, model, scaled_x)

    out_cols = [
        CODE_COL,
        NAME_COL,
        QUARTER_COL,
        "year",
        "quarter_num",
        "split",
        REV_COL,
        NP_COL,
        "单季归母净利润_元",
        OCF_COL,
        "期末总资产_元",
        "期末总负债_元",
        "debt_ratio",
        *BASE_FEATURES,
        *PEER_MED_FEATURES,
        *PEER_DEV_FEATURES,
        "结构化报表来源",
    ]
    available_cols = [c for c in out_cols if c in frame.columns]
    scored = frame[available_cols].copy().reset_index(drop=True)

    for model_name in ("PCA", "AE"):
        sq = errors[model_name]
        mse = sq.mean(axis=1)
        total_sq = sq.sum(axis=1)
        scored[f"{model_name}_分数"] = mse
        if include_overall_rank:
            scored[f"{model_name}_全年排名"] = descending_ranks(mse)
        scored[f"{model_name}_当季排名"] = 0
        for idxs in scored.groupby(QUARTER_COL).groups.values():
            scored.loc[idxs, f"{model_name}_当季排名"] = descending_ranks(mse[idxs])
        dom_idx = sq.argmax(axis=1)
        scored[f"{model_name}_主要误差指标"] = [FEATURE_CN[BASE_FEATURES[i]] for i in dom_idx]
        for f_idx, feat in enumerate(BASE_FEATURES):
            shares = np.where(total_sq > 0, sq[:, f_idx] / total_sq, 0.0)
            scored[f"{model_name}_err_{feat}"] = sq[:, f_idx]
            scored[f"{model_name}_share_{feat}"] = shares

    return scored


def run_perturbation_trials(
    test_df: pd.DataFrame,
    scaler: StandardScaler,
    pca: PCA,
    model: FinancialAutoencoder,
) -> list[dict[str, Any]]:
    """Run 20 stratified controlled trials lowering OCF by 20% of quarterly revenue."""
    clean_x = scaler.transform(test_df[PEER_DEV_FEATURES].to_numpy(dtype=float))
    clean_errors = compute_squared_errors(pca, model, clean_x)
    clean_ranks = {name: descending_ranks(err.mean(axis=1)) for name, err in clean_errors.items()}

    # Fixed clean leave-one-out peer medians (no peer recalculation under perturbation)
    clean_peers = test_df[PEER_MED_FEATURES].to_numpy(dtype=float)
    base_raw = test_df[BASE_FEATURES].to_numpy(dtype=float)
    quarter_groups = [np.array(idxs, dtype=int) for idxs in test_df.groupby(QUARTER_COL, sort=True).groups.values()]

    trials: list[dict[str, Any]] = []
    for seed in TRIAL_SEEDS:
        rng = np.random.default_rng(seed)
        selected = np.concatenate([rng.choice(idxs, size=2, replace=False) for idxs in quarter_groups])
        if len(selected) != 8 or len(set(selected.tolist())) != 8:
            raise AssertionError(f"Seed {seed} did not draw 8 unique samples")

        modified = test_df.copy()
        modified.loc[selected, OCF_COL] = modified.loc[selected, OCF_COL] - 0.20 * modified.loc[selected, REV_COL]
        modified["accrual_ratio"] = (modified[NP_COL] - modified[OCF_COL]) / modified[REV_COL]
        modified_gaps = modified[BASE_FEATURES].to_numpy(dtype=float) - clean_peers

        expected_gaps = (base_raw - clean_peers).copy()
        expected_gaps[selected, 1] += 0.20
        if not np.allclose(modified_gaps, expected_gaps, rtol=0.0, atol=1e-12):
            raise AssertionError("Perturbation delta check failed (expected accrual gap +0.20)")

        mod_scaled = scaler.transform(modified_gaps)
        mod_errors = compute_squared_errors(pca, model, mod_scaled)
        trial_rec: dict[str, Any] = {
            "seed": int(seed),
            "selected_indices": selected.tolist(),
            "selected_labels": [f"{test_df.loc[i, CODE_COL]}/{test_df.loc[i, QUARTER_COL]}" for i in selected],
        }
        for name in ("PCA", "AE"):
            new_ranks = descending_ranks(mod_errors[name].mean(axis=1))
            trial_rec[name] = {
                "hits": int((new_ranks[selected] <= 10).sum()),
                "clean_hits": int((clean_ranks[name][selected] <= 10).sum()),
                "rise": float((clean_ranks[name][selected] - new_ranks[selected]).mean()),
            }
        trials.append(trial_rec)

    return trials


def summarize_trials(trials: list[dict[str, Any]], model_key: str) -> dict[str, Any]:
    hits = [t[model_key]["hits"] for t in trials]
    clean_hits = [t[model_key]["clean_hits"] for t in trials]
    rises = [t[model_key]["rise"] for t in trials]
    return {
        "clean_top10_mean": float(np.mean(clean_hits)),
        "perturbed_top10_mean": float(np.mean(hits)),
        "perturbed_top10_min": int(min(hits)),
        "perturbed_top10_max": int(max(hits)),
        "mean_rank_rise": float(np.mean(rises)),
    }


def run_2024_validation_tuning(
    train_x: np.ndarray,
    val_x: np.ndarray,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    """Run zero-leakage 12-config x 3-seed hyperparameter grid search on 2024 validation set."""
    print("\n=== Running 2024 Validation Hyperparameter Grid Search (12 configs x 3 seeds) ===")
    rows: list[dict[str, Any]] = []
    for hidden_dim in HIDDEN_DIMS:
        for lr in LEARNING_RATES:
            for wd in WEIGHT_DECAYS:
                val_mses: list[float] = []
                best_epochs: list[int] = []
                param_count = 0
                for seed in TUNING_SEEDS:
                    model, history, best_epoch, _ = train_autoencoder(
                        train_x,
                        val_x,
                        epochs=500,
                        seed=seed,
                        hidden_dim=hidden_dim,
                        learning_rate=lr,
                        weight_decay=wd,
                        verbose=False,
                    )
                    if param_count == 0:
                        param_count = int(sum(p.numel() for p in model.parameters()))
                    val_mses.append(float(history[best_epoch - 1][2]))
                    best_epochs.append(int(best_epoch))

                rec = {
                    "hidden_dim": int(hidden_dim),
                    "param_count": param_count,
                    "learning_rate": float(lr),
                    "weight_decay": float(wd),
                    "val_mse_mean": float(np.mean(val_mses)),
                    "val_mse_std": float(np.std(val_mses)),
                    "val_mse_seed42": float(val_mses[0]),
                    "best_epoch_seed42": int(best_epochs[0]),
                    "best_epoch_mean": float(np.mean(best_epochs)),
                    "is_default": bool(hidden_dim == 8 and lr == 1e-3 and wd == 0.0),
                }
                rows.append(rec)
                print(
                    f"  h={hidden_dim:<2d} ({param_count}p) lr={lr:<5g} wd={wd:<5g} -> "
                    f"val_mse={rec['val_mse_mean']:.6f} +/- {rec['val_mse_std']:.6f} "
                    f"(seed42={rec['val_mse_seed42']:.6f} @ E{rec['best_epoch_seed42']})"
                )

    rows.sort(key=lambda r: (r["val_mse_mean"], r["val_mse_std"], r["param_count"]))
    for rank, rec in enumerate(rows, start=1):
        rec["val_rank"] = rank
    best_cfg = rows[0]
    default_cfg = next(r for r in rows if r["is_default"])

    pd.DataFrame(rows).to_csv(
        REPORTS_DIR / "tuning_results_2024.csv",
        index=False,
        encoding="utf-8-sig",
        float_format="%.10g",
    )
    print(
        f"[OK] Selected 2024 best config: hidden_dim={best_cfg['hidden_dim']}, "
        f"lr={best_cfg['learning_rate']}, weight_decay={best_cfg['weight_decay']} "
        f"(3-seed val MSE={best_cfg['val_mse_mean']:.6f} vs default={default_cfg['val_mse_mean']:.6f})"
    )
    return rows, best_cfg, default_cfg


def save_verified_checkpoint(
    ckpt_path: Path,
    epochs: int,
    seed: int,
    best_epoch: int,
    history: list[tuple[int, float, float]],
    model: FinancialAutoencoder,
    final_state: dict[str, torch.Tensor],
    scaler: StandardScaler,
    pca: PCA,
    data_sha256: str,
    learning_rate: float = LEARNING_RATE,
    weight_decay: float = 0.0,
) -> None:
    """Save weights_only=True compatible checkpoint and assert reload bit-parity."""
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    hidden_dim = int(model.hidden_dim)
    checkpoint = {
        "epochs": int(epochs),
        "best_epoch": int(best_epoch),
        "seed": int(seed),
        "hidden_dim": hidden_dim,
        "architecture": [3, hidden_dim, 2, hidden_dim, 3],
        "learning_rate": float(learning_rate),
        "weight_decay": float(weight_decay),
        "batch_size": int(BATCH_SIZE),
        "feature_order": list(PEER_DEV_FEATURES),
        "feature_labels_cn": [FEATURE_CN[c] for c in BASE_FEATURES],
        "model_state_dict": copy.deepcopy(model.state_dict()),
        "final_model_state_dict": final_state,
        "history": history,
        "scaler_mean": torch.tensor(scaler.mean_, dtype=torch.float64),
        "scaler_scale": torch.tensor(scaler.scale_, dtype=torch.float64),
        "pca_components": torch.tensor(pca.components_, dtype=torch.float64),
        "pca_mean": torch.tensor(pca.mean_, dtype=torch.float64),
        "pca_explained_variance_ratio": torch.tensor(pca.explained_variance_ratio_, dtype=torch.float64),
        "data_sha256": data_sha256,
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "sklearn": sklearn.__version__,
            "torch": str(torch.__version__),
        },
    }
    torch.save(checkpoint, ckpt_path)

    restored = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if restored["best_epoch"] != best_epoch:
        raise AssertionError("Checkpoint best_epoch mismatch after reload")
    probe_model = FinancialAutoencoder(hidden_dim=int(restored.get("hidden_dim", 8))).cpu()
    probe_model.load_state_dict(restored["model_state_dict"])
    probe_model.eval()
    probe = torch.tensor([[0.0, 0.0, 0.0], [1.0, -2.0, 3.0]], dtype=torch.float32)
    with torch.no_grad():
        if not torch.equal(probe_model(probe), model(probe)):
            raise AssertionError(f"Reloaded checkpoint output mismatch: {ckpt_path}")


def run_stability_check(
    train_x: np.ndarray,
    val_x: np.ndarray,
    test_df: pd.DataFrame,
    scaler: StandardScaler,
    pca: PCA,
    base_rankings_500: pd.DataFrame,
    hidden_dim: int = 8,
    learning_rate: float = LEARNING_RATE,
    weight_decay: float = 0.0,
) -> list[dict[str, Any]]:
    """Run 500-epoch AE across 5 seeds to quantify seed sensitivity."""
    base_ranks = base_rankings_500["AE_全年排名"].to_numpy()
    base_top5_keys = {
        (r[CODE_COL], r[QUARTER_COL])
        for _, r in base_rankings_500.nsmallest(5, "AE_全年排名").iterrows()
    }
    test_x = scaler.transform(test_df[PEER_DEV_FEATURES].to_numpy(dtype=float))
    results: list[dict[str, Any]] = []

    for seed in STABILITY_SEEDS:
        print(f"  [stability seed={seed}] training 500 epochs...")
        model, history, best_epoch, _ = train_autoencoder(
            train_x,
            val_x,
            epochs=500,
            seed=seed,
            hidden_dim=hidden_dim,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            verbose=False,
        )
        errors = compute_squared_errors(pca, model, test_x)
        ae_scores = errors["AE"].mean(axis=1)
        test_mse = float(ae_scores.mean())
        ranks = descending_ranks(ae_scores)
        top5_keys = {
            (test_df.loc[i, CODE_COL], test_df.loc[i, QUARTER_COL])
            for i in np.argsort(ranks)[:5]
        }
        spearman_r = float(np.corrcoef(base_ranks, ranks)[0, 1])
        trials = run_perturbation_trials(test_df, scaler, pca, model)
        ae_pert = summarize_trials(trials, "AE")
        results.append(
            {
                "seed": int(seed),
                "best_epoch": int(best_epoch),
                "best_train_mse": float(history[best_epoch - 1][1]),
                "best_val_mse": float(history[best_epoch - 1][2]),
                "test_mse": test_mse,
                "top5_overlap_vs_42": int(len(base_top5_keys & top5_keys)),
                "spearman_vs_42": spearman_r,
                "pert_top10_mean": ae_pert["perturbed_top10_mean"],
                "pert_rank_rise_mean": ae_pert["mean_rank_rise"],
            }
        )
    return results


def _md_table(headers: list[str], rows: list[list[Any]]) -> str:
    def _cell(val: Any) -> str:
        return str(val).replace("|", "\\|").replace("\n", " ").replace("\r", " ")

    lines = [
        "| " + " | ".join(_cell(h) for h in headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(_cell(v) for v in row) + " |")
    return "\n".join(lines)


def build_single_report(
    csv_name: str,
    data_sha256: str,
    epochs: int,
    best_epoch: int,
    history: list[tuple[int, float, float]],
    scaler: StandardScaler,
    pca: PCA,
    split_mse: dict[str, dict[str, float]],
    rankings_2025: pd.DataFrame,
    trials: list[dict[str, Any]],
    selected_cfg: dict[str, Any],
) -> str:
    pca_var = pca.explained_variance_ratio_
    pca_top5 = rankings_2025.nsmallest(5, "PCA_全年排名")
    ae_top5 = rankings_2025.nsmallest(5, "AE_全年排名")
    union_idx = sorted(set(pca_top5.index) | set(ae_top5.index))
    overlap = len(set(pca_top5.index) & set(ae_top5.index))
    rank_corr = float(np.corrcoef(rankings_2025["PCA_全年排名"], rankings_2025["AE_全年排名"])[0, 1])

    pca_pert = summarize_trials(trials, "PCA")
    ae_pert = summarize_trials(trials, "AE")
    best_tr, best_va = history[best_epoch - 1][1], history[best_epoch - 1][2]
    h_dim = int(selected_cfg["hidden_dim"])
    lr_val = float(selected_cfg["learning_rate"])
    wd_val = float(selected_cfg["weight_decay"])

    sections = [
        f"# 发电企业季度财报异常检测实验（AE {epochs} 轮）",
        (
            f"## 1. 主要结果\n\n"
            f"- 数据来源：`{csv_name}`（SHA-256: `{data_sha256}`）\n"
            f"- 特征口径：`营收同比`、`盈利现金差率 = (净利润 - 经营现金流) / 营收`、`资产负债率同比变化`（均扣除同季其余 19 家同业中位数并经 `StandardScaler` 标准化）\n"
            f"- PCA 基线（3→2→3）：前两主成分方差解释率分别为 **{pca_var[0]:.4%}**、**{pca_var[1]:.4%}**，累计 **{pca_var.sum():.4%}**\n"
            f"- AE（3→{h_dim}→2→{h_dim}→3，lr={lr_val:g}，weight_decay={wd_val:g}，seed={RANDOM_SEED}）：最佳验证轮次 **Epoch {best_epoch}**，训练 MSE = **{best_tr:.6f}**，验证 MSE = **{best_va:.6f}**"
        ),
        "## 2. 标准化参数与各数据集重构误差\n\n"
        + _md_table(
            ["指标", "训练集同行差距均值（百分点）", "训练集同行差距标准差（百分点）"],
            [
                [FEATURE_CN[f], f"{m * 100:.4f}", f"{s * 100:.4f}"]
                for f, m, s in zip(BASE_FEATURES, scaler.mean_, scaler.scale_)
            ],
        )
        + "\n\n"
        + _md_table(
            ["集合", "样本数", "PCA MSE", f"AE ({epochs}轮最佳权重) MSE"],
            [
                [label, n, f"{split_mse[key]['PCA']:.6f}", f"{split_mse[key]['AE']:.6f}"]
                for key, label, n in (
                    ("train", "训练 2019–2023", 400),
                    ("val", "验证 2024", 80),
                    ("test", "测试 2025", 80),
                )
            ],
        ),
        "## 3. 2025 年 PCA 与 AE Top 5 复核候选\n\n"
        + f"Top 5 交集 **{overlap}** 条，去重后共 **{len(union_idx)}** 条候选；80 条全年排名 Spearman 相关系数 **{rank_corr:.4f}**。\n\n"
        + "### PCA Top 5\n\n"
        + _md_table(
            ["排名", "代码", "公司", "季度", "重构MSE", "主要误差指标"],
            [
                [
                    int(r["PCA_全年排名"]),
                    r[CODE_COL],
                    r[NAME_COL],
                    r[QUARTER_COL],
                    f"{r['PCA_分数']:.6f}",
                    r["PCA_主要误差指标"],
                ]
                for _, r in pca_top5.iterrows()
            ],
        )
        + "\n\n### AE Top 5\n\n"
        + _md_table(
            ["排名", "代码", "公司", "季度", "重构MSE", "主要误差指标"],
            [
                [
                    int(r["AE_全年排名"]),
                    r[CODE_COL],
                    r[NAME_COL],
                    r[QUARTER_COL],
                    f"{r['AE_分数']:.6f}",
                    r["AE_主要误差指标"],
                ]
                for _, r in ae_top5.iterrows()
            ],
        )
        + "\n\n### 去重候选指标明细\n\n"
        + _md_table(
            [
                "代码/季度",
                "公司",
                "PCA排名",
                "AE排名",
                "营收同比%",
                "盈利现金差率%",
                "负债率变化pp",
                "PCA主导误差",
                "AE主导误差",
            ],
            [
                [
                    f"{rankings_2025.loc[i, CODE_COL]}/{rankings_2025.loc[i, QUARTER_COL]}",
                    rankings_2025.loc[i, NAME_COL],
                    int(rankings_2025.loc[i, "PCA_全年排名"]),
                    int(rankings_2025.loc[i, "AE_全年排名"]),
                    f"{rankings_2025.loc[i, 'rev_yoy'] * 100:.2f}",
                    f"{rankings_2025.loc[i, 'accrual_ratio'] * 100:.2f}",
                    f"{rankings_2025.loc[i, 'debt_ratio_yoy'] * 100:.2f}",
                    rankings_2025.loc[i, "PCA_主要误差指标"],
                    rankings_2025.loc[i, "AE_主要误差指标"],
                ]
                for i in union_idx
            ],
        ),
        "## 4. 受控现金流扰动实验（20 个固定种子 × 每季 2 条共 8 条，经营现金流下调 20% 营收）\n\n"
        + _md_table(
            ["模型", "干净Top10均值", "扰动后Top10均值/8", "命中范围", "平均上升名次"],
            [
                [
                    "PCA",
                    f"{pca_pert['clean_top10_mean']:.4f}",
                    f"{pca_pert['perturbed_top10_mean']:.4f}",
                    f"{pca_pert['perturbed_top10_min']}–{pca_pert['perturbed_top10_max']}",
                    f"{pca_pert['mean_rank_rise']:+.4f}",
                ],
                [
                    f"AE ({epochs}轮)",
                    f"{ae_pert['clean_top10_mean']:.4f}",
                    f"{ae_pert['perturbed_top10_mean']:.4f}",
                    f"{ae_pert['perturbed_top10_min']}–{ae_pert['perturbed_top10_max']}",
                    f"{ae_pert['mean_rank_rise']:+.4f}",
                ],
            ],
        ),
    ]
    return "\n\n".join(sections) + "\n"


def build_comparison_report(
    summary: dict[str, Any],
    rankings_100: pd.DataFrame,
    rankings_500: pd.DataFrame,
) -> str:
    r100 = summary["runs"]["100"]
    r500 = summary["runs"]["500"]
    pca_m = summary["pca"]
    stab = summary["stability_5_seeds"]
    tuning = summary["tuning_2024"]
    sel = tuning["selected_config"]
    dflt = tuning["default_config"]

    val_red = (1.0 - r500["split_mse"]["val"]["AE"] / r100["split_mse"]["val"]["AE"]) * 100.0
    overlap5 = len(
        set(rankings_100.nsmallest(5, "AE_全年排名").index)
        & set(rankings_500.nsmallest(5, "AE_全年排名").index)
    )
    overlap10 = len(
        set(rankings_100.nsmallest(10, "AE_全年排名").index)
        & set(rankings_500.nsmallest(10, "AE_全年排名").index)
    )
    ae_corr = float(np.corrcoef(rankings_100["AE_全年排名"], rankings_500["AE_全年排名"])[0, 1])

    tuning_rows = [
        [
            t["val_rank"],
            f"3→{t['hidden_dim']}→2→{t['hidden_dim']}→3 ({t['param_count']})",
            f"{t['learning_rate']:g}",
            f"{t['weight_decay']:g}",
            f"{t['val_mse_mean']:.6f} ± {t['val_mse_std']:.6f}",
            f"{t['val_mse_seed42']:.6f} (E{t['best_epoch_seed42']})",
            "★ 最优入选" if t["val_rank"] == 1 else ("默认基准" if t["is_default"] else "候选"),
        ]
        for t in tuning["results"]
    ]

    stab_rows = [
        [
            s["seed"],
            s["best_epoch"],
            f"{s['best_val_mse']:.6f}",
            f"{s['test_mse']:.6f}",
            f"{s['top5_overlap_vs_42']}/5",
            f"{s['spearman_vs_42']:.4f}",
            f"{s['pert_top10_mean']:.2f}",
            f"{s['pert_rank_rise_mean']:+.2f}",
        ]
        for s in stab
    ]
    stab_rows.append(
        [
            "均值 ± 标准差",
            f"{np.mean([s['best_epoch'] for s in stab]):.1f} ± {np.std([s['best_epoch'] for s in stab]):.1f}",
            f"{np.mean([s['best_val_mse'] for s in stab]):.6f} ± {np.std([s['best_val_mse'] for s in stab]):.6f}",
            f"{np.mean([s['test_mse'] for s in stab]):.6f} ± {np.std([s['test_mse'] for s in stab]):.6f}",
            "—",
            f"{np.mean([s['spearman_vs_42'] for s in stab]):.4f}",
            f"{np.mean([s['pert_top10_mean'] for s in stab]):.2f} ± {np.std([s['pert_top10_mean'] for s in stab]):.2f}",
            f"{np.mean([s['pert_rank_rise_mean'] for s in stab]):+.2f}",
        ]
    )

    sections = [
        "# 2024 验证集调参、100/500 轮对比与多种子稳定性实验",
        (
            f"严格基于 2019–2023 训练集与 2024 验证集（**零 2025 测试泄漏**）对 12 组超参数（每组 3 个种子）开展网格搜索，"
            f"选定最优架构 **`3→{sel['hidden_dim']}→2→{sel['hidden_dim']}→3`（lr={sel['learning_rate']:g}, weight_decay={sel['weight_decay']:g}）**，"
            f"3 种子 2024 验证 MSE 均值为 **{sel['val_mse_mean']:.6f} ± {sel['val_mse_std']:.6f}**"
            f"（优于默认基准 `h=8, lr=0.001, wd=0` 的 **{dflt['val_mse_mean']:.6f}**）。\n\n"
            f"按入选配置在 seed=42 下训练，500 轮 AE 在 **Epoch {r500['best_epoch']}** 取得最低验证 MSE "
            f"**{r500['split_mse']['val']['AE']:.6f}**，相比 100 轮最佳（Epoch {r100['best_epoch']}，"
            f"{r100['split_mse']['val']['AE']:.6f}）变化 **{-val_red:+.2f}%**。"
        ),
        "## 1. 重构误差对比（PCA vs AE-100 vs AE-500）\n\n"
        + _md_table(
            ["集合 / 指标", "PCA 基线", "AE 100 轮", "AE 500 轮"],
            [
                ["最佳验证轮次", "— (闭式解)", r100["best_epoch"], r500["best_epoch"]],
                [
                    "训练集 MSE (2019–2023)",
                    f"{pca_m['split_mse']['train']:.6f}",
                    f"{r100['split_mse']['train']['AE']:.6f}",
                    f"{r500['split_mse']['train']['AE']:.6f}",
                ],
                [
                    "验证集 MSE (2024)",
                    f"{pca_m['split_mse']['val']:.6f}",
                    f"{r100['split_mse']['val']['AE']:.6f}",
                    f"{r500['split_mse']['val']['AE']:.6f}",
                ],
                [
                    "测试集 MSE (2025)",
                    f"{pca_m['split_mse']['test']:.6f}",
                    f"{r100['split_mse']['test']['AE']:.6f}",
                    f"{r500['split_mse']['test']['AE']:.6f}",
                ],
                ["末轮训练 MSE", "—", f"{r100['final_train_mse']:.6f}", f"{r500['final_train_mse']:.6f}"],
                ["末轮验证 MSE", "—", f"{r100['final_val_mse']:.6f}", f"{r500['final_val_mse']:.6f}"],
            ],
        ),
        "## 2. 受控现金流扰动敏感度（20 次 × 8 条，经营现金流 -20% 营收）\n\n"
        + _md_table(
            ["模型", "干净Top10均值", "扰动后Top10均值/8", "命中范围", "平均上升名次"],
            [
                [
                    "PCA 基线",
                    f"{r500['perturbation']['PCA']['clean_top10_mean']:.4f}",
                    f"{r500['perturbation']['PCA']['perturbed_top10_mean']:.4f}",
                    f"{r500['perturbation']['PCA']['perturbed_top10_min']}–{r500['perturbation']['PCA']['perturbed_top10_max']}",
                    f"{r500['perturbation']['PCA']['mean_rank_rise']:+.4f}",
                ],
                [
                    "AE 100 轮",
                    f"{r100['perturbation']['AE']['clean_top10_mean']:.4f}",
                    f"{r100['perturbation']['AE']['perturbed_top10_mean']:.4f}",
                    f"{r100['perturbation']['AE']['perturbed_top10_min']}–{r100['perturbation']['AE']['perturbed_top10_max']}",
                    f"{r100['perturbation']['AE']['mean_rank_rise']:+.4f}",
                ],
                [
                    "AE 500 轮",
                    f"{r500['perturbation']['AE']['clean_top10_mean']:.4f}",
                    f"{r500['perturbation']['AE']['perturbed_top10_mean']:.4f}",
                    f"{r500['perturbation']['AE']['perturbed_top10_min']}–{r500['perturbation']['AE']['perturbed_top10_max']}",
                    f"{r500['perturbation']['AE']['mean_rank_rise']:+.4f}",
                ],
            ],
        ),
        "## 3. AE-100 与 AE-500 2025 年排名一致性\n\n"
        + f"- AE-100 与 AE-500 全年 Top 5 重合 **{overlap5}/5**，Top 10 重合 **{overlap10}/10**，80 条排名 Spearman 相关系数 **{ae_corr:.4f}**。\n"
        + f"- PCA Top 5 与 AE-500 Top 5 交集 **{summary['top5_union']['overlap_count']}** 条，去重候选共 **{len(summary['top5_union']['candidates'])}** 条。",
        f"## 4. 5 组随机种子稳定性检验（入选 AE 500 轮：h={sel['hidden_dim']}, lr={sel['learning_rate']:g}, wd={sel['weight_decay']:g}，seed=42..46）\n\n"
        + _md_table(
            ["Seed", "最佳Epoch", "最佳验证MSE", "2025测试MSE", "Top5重合(vs42)", "Spearman(vs42)", "扰动Top10均值", "平均上升名次"],
            stab_rows,
        ),
        "## 5. 2024 年验证集超参数网格调参明细（12 组 × 3 种子，仅使用 2019–2024 数据）\n\n"
        + _md_table(
            ["验证排名", "网络结构 (参数量)", "学习率 lr", "weight_decay", "2024验证MSE (3种子均值±标准差)", "Seed=42 验证MSE", "结论"],
            tuning_rows,
        ),
    ]
    return "\n\n".join(sections) + "\n"


def run_full_experiment(csv_path: Path | None = None) -> dict[str, Any]:
    """Run end-to-end 2024 tuning, PCA & PyTorch AE experiments, and persist models + reports."""
    target_csv = Path(csv_path).resolve() if csv_path else resolve_dataset_path()
    data_sha256 = hashlib.sha256(target_csv.read_bytes()).hexdigest()

    raw_df, eval_df, splits = load_panel_and_splits(target_csv)
    _ = raw_df  # validated 640-row panel
    train_df, val_df, test_df = splits["train"], splits["val"], splits["test"]

    scaler = StandardScaler().fit(train_df[PEER_DEV_FEATURES].to_numpy(dtype=float))
    train_x = scaler.transform(train_df[PEER_DEV_FEATURES].to_numpy(dtype=float))
    val_x = scaler.transform(val_df[PEER_DEV_FEATURES].to_numpy(dtype=float))
    test_x = scaler.transform(test_df[PEER_DEV_FEATURES].to_numpy(dtype=float))

    pca = PCA(n_components=2, svd_solver="full").fit(train_x)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    tuning_rows, best_cfg, default_cfg = run_2024_validation_tuning(train_x, val_x)
    sel_h = int(best_cfg["hidden_dim"])
    sel_lr = float(best_cfg["learning_rate"])
    sel_wd = float(best_cfg["weight_decay"])

    runs_meta: dict[str, Any] = {}
    histories_by_epochs: dict[int, list[tuple[int, float, float]]] = {}
    rankings_by_epochs: dict[int, pd.DataFrame] = {}
    models_by_epochs: dict[int, FinancialAutoencoder] = {}

    for epochs in (100, 500):
        print(
            f"\n=== Training FinancialAutoencoder ({epochs} epochs, h={sel_h}, lr={sel_lr:g}, wd={sel_wd:g}, seed={RANDOM_SEED}) ==="
        )
        model, history, best_epoch, final_state = train_autoencoder(
            train_x,
            val_x,
            epochs=epochs,
            seed=RANDOM_SEED,
            hidden_dim=sel_h,
            learning_rate=sel_lr,
            weight_decay=sel_wd,
            verbose=True,
        )
        histories_by_epochs[epochs] = history
        models_by_epochs[epochs] = model

        split_mse: dict[str, dict[str, float]] = {}
        for split_key, x_arr in (("train", train_x), ("val", val_x), ("test", test_x)):
            errs = compute_squared_errors(pca, model, x_arr)
            split_mse[split_key] = {
                "PCA": float(errs["PCA"].mean()),
                "AE": float(errs["AE"].mean()),
            }

        rankings = score_frame(test_df, scaler, pca, model, include_overall_rank=True)
        rankings_by_epochs[epochs] = rankings
        out_csv = REPORTS_DIR / ("rankings_100.csv" if epochs == 100 else "rankings_500.csv")
        rankings.to_csv(out_csv, index=False, encoding="utf-8-sig", float_format="%.10g")

        trials = run_perturbation_trials(test_df, scaler, pca, model)
        report_md = build_single_report(
            csv_name=target_csv.name,
            data_sha256=data_sha256,
            epochs=epochs,
            best_epoch=best_epoch,
            history=history,
            scaler=scaler,
            pca=pca,
            split_mse=split_mse,
            rankings_2025=rankings,
            trials=trials,
            selected_cfg=best_cfg,
        )
        (REPORTS_DIR / f"report_{epochs}.md").write_text(report_md, encoding="utf-8")

        ckpt_path = MODELS_DIR / f"weights_{epochs}.pt"
        save_verified_checkpoint(
            ckpt_path=ckpt_path,
            epochs=epochs,
            seed=RANDOM_SEED,
            best_epoch=best_epoch,
            history=history,
            model=model,
            final_state=final_state,
            scaler=scaler,
            pca=pca,
            data_sha256=data_sha256,
            learning_rate=sel_lr,
            weight_decay=sel_wd,
        )

        runs_meta[str(epochs)] = {
            "epochs": epochs,
            "best_epoch": int(best_epoch),
            "final_train_mse": float(history[-1][1]),
            "final_val_mse": float(history[-1][2]),
            "split_mse": split_mse,
            "history": [[int(e), float(tr), float(va)] for e, tr, va in history],
            "perturbation": {
                "PCA": summarize_trials(trials, "PCA"),
                "AE": summarize_trials(trials, "AE"),
                "trials": trials,
            },
        }

    # Reproducibility invariant: 500-epoch first 100 epochs must match 100-epoch run identically
    if histories_by_epochs[100] != histories_by_epochs[500][:100]:
        raise AssertionError("Reproducibility check failed: 500-epoch first 100 epochs differ from 100-epoch run")
    print("\n[OK] Deterministic reproducibility verified: history_100 == history_500[:100]")

    # Score full 560-row 2019-2025 panel using AE-500 & PCA
    panel_scores = score_frame(eval_df, scaler, pca, models_by_epochs[500], include_overall_rank=False)
    rank_map_500 = {
        (r[CODE_COL], r[QUARTER_COL]): (int(r["PCA_全年排名"]), int(r["AE_全年排名"]))
        for _, r in rankings_by_epochs[500].iterrows()
    }
    panel_scores["PCA_2025全年排名"] = [
        rank_map_500.get((r[CODE_COL], r[QUARTER_COL]), (None, None))[0]
        for _, r in panel_scores.iterrows()
    ]
    panel_scores["AE_2025全年排名"] = [
        rank_map_500.get((r[CODE_COL], r[QUARTER_COL]), (None, None))[1]
        for _, r in panel_scores.iterrows()
    ]
    panel_scores.to_csv(REPORTS_DIR / "panel_scores_all.csv", index=False, encoding="utf-8-sig", float_format="%.10g")

    print(
        f"\n=== Running 5-Seed Stability Check (AE 500 epochs, h={sel_h}, lr={sel_lr:g}, wd={sel_wd:g}, seeds 42..46) ==="
    )
    stability = run_stability_check(
        train_x,
        val_x,
        test_df,
        scaler,
        pca,
        rankings_by_epochs[500],
        hidden_dim=sel_h,
        learning_rate=sel_lr,
        weight_decay=sel_wd,
    )

    r500_df = rankings_by_epochs[500]
    pca_top5 = r500_df.nsmallest(5, "PCA_全年排名")
    ae_top5 = r500_df.nsmallest(5, "AE_全年排名")
    union_indices = sorted(set(pca_top5.index) | set(ae_top5.index))
    candidates = []
    for idx in union_indices:
        row = r500_df.loc[idx]
        candidates.append(
            {
                "stock_code": row[CODE_COL],
                "company_name": row[NAME_COL],
                "report_quarter": row[QUARTER_COL],
                "pca_rank": int(row["PCA_全年排名"]),
                "pca_mse": float(row["PCA_分数"]),
                "pca_dominant": row["PCA_主要误差指标"],
                "ae_rank": int(row["AE_全年排名"]),
                "ae_mse": float(row["AE_分数"]),
                "ae_dominant": row["AE_主要误差指标"],
                "rev_yoy_pct": float(row["rev_yoy"] * 100.0),
                "accrual_ratio_pct": float(row["accrual_ratio"] * 100.0),
                "debt_ratio_yoy_pp": float(row["debt_ratio_yoy"] * 100.0),
                "source_url": str(row.get("结构化报表来源", "")),
            }
        )

    summary = {
        "dataset": str(target_csv.name),
        "data_sha256": data_sha256,
        "seed": RANDOM_SEED,
        "architecture": [3, sel_h, 2, sel_h, 3],
        "tuning_2024": {
            "seeds": list(TUNING_SEEDS),
            "selected_config": best_cfg,
            "default_config": default_cfg,
            "results": tuning_rows,
        },
        "features": BASE_FEATURES,
        "feature_labels_cn": [FEATURE_CN[c] for c in BASE_FEATURES],
        "scaler": {
            "mean": scaler.mean_.tolist(),
            "scale": scaler.scale_.tolist(),
        },
        "pca": {
            "explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
            "explained_variance_sum": float(pca.explained_variance_ratio_.sum()),
            "split_mse": {k: runs_meta["500"]["split_mse"][k]["PCA"] for k in ("train", "val", "test")},
        },
        "runs": runs_meta,
        "top5_union": {
            "pca_top5": [
                {
                    "rank": int(r["PCA_全年排名"]),
                    "stock_code": r[CODE_COL],
                    "company_name": r[NAME_COL],
                    "report_quarter": r[QUARTER_COL],
                    "mse": float(r["PCA_分数"]),
                    "dominant": r["PCA_主要误差指标"],
                }
                for _, r in pca_top5.iterrows()
            ],
            "ae500_top5": [
                {
                    "rank": int(r["AE_全年排名"]),
                    "stock_code": r[CODE_COL],
                    "company_name": r[NAME_COL],
                    "report_quarter": r[QUARTER_COL],
                    "mse": float(r["AE_分数"]),
                    "dominant": r["AE_主要误差指标"],
                }
                for _, r in ae_top5.iterrows()
            ],
            "overlap_count": int(len(set(pca_top5.index) & set(ae_top5.index))),
            "spearman_corr_2025": float(np.corrcoef(r500_df["PCA_全年排名"], r500_df["AE_全年排名"])[0, 1]),
            "candidates": candidates,
        },
        "stability_5_seeds": stability,
    }

    (REPORTS_DIR / "experiment_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    comparison_md = build_comparison_report(summary, rankings_by_epochs[100], r500_df)
    (REPORTS_DIR / "comparison.md").write_text(comparison_md, encoding="utf-8")

    print("\n=== Experiment Summary (Tuned 2024 Config on Finalized 13-Column Panel) ===")
    print(
        f"Selected AE   : 3->{sel_h}->2->{sel_h}->3 ({best_cfg['param_count']} params), "
        f"lr={sel_lr:g}, wd={sel_wd:g} (3-seed val MSE={best_cfg['val_mse_mean']:.6f})"
    )
    print(
        f"PCA Variance  : PC1={pca.explained_variance_ratio_[0]:.2%}, "
        f"PC2={pca.explained_variance_ratio_[1]:.2%}, Sum={pca.explained_variance_ratio_.sum():.2%}"
    )
    for ep in ("100", "500"):
        rm = runs_meta[ep]
        print(
            f"AE-{ep:<3}        : best_epoch={rm['best_epoch']}, "
            f"train_mse={rm['split_mse']['train']['AE']:.6f}, "
            f"val_mse={rm['split_mse']['val']['AE']:.6f}, "
            f"test_mse={rm['split_mse']['test']['AE']:.6f}, "
            f"pert_top10={rm['perturbation']['AE']['perturbed_top10_mean']:.2f}/8 "
            f"(rise={rm['perturbation']['AE']['mean_rank_rise']:+.2f})"
        )
    print(
        f"PCA Perturb   : pert_top10={runs_meta['500']['perturbation']['PCA']['perturbed_top10_mean']:.2f}/8 "
        f"(rise={runs_meta['500']['perturbation']['PCA']['mean_rank_rise']:+.2f})"
    )
    print(f"5-Seed Stab   : val_mse={np.mean([s['best_val_mse'] for s in stability]):.6f} +/- {np.std([s['best_val_mse'] for s in stability]):.6f}")
    print(f"\nDeduplicated 2025 Top-5 Candidates ({len(candidates)} rows, overlap={summary['top5_union']['overlap_count']}):")
    for c in candidates:
        print(
            f"  - {c['stock_code']} {c['company_name']} {c['report_quarter']}: "
            f"PCA=#{c['pca_rank']} ({c['pca_dominant']}), AE500=#{c['ae_rank']} ({c['ae_dominant']})"
        )
    return summary


def check_readiness() -> int:
    """Inspect environment dependencies, dataset access, and imported model/report artifacts."""
    print("=== PowerFin-AE Experiment Integration Check ===")
    print(f"Python        : {sys.version.split()[0]}")
    print(f"Seed / TestYr : seed={RANDOM_SEED}, test_year={TEST_YEAR}")

    for pkg in ("torch", "sklearn", "pandas", "numpy", "scipy", "matplotlib", "seaborn", "fastapi"):
        try:
            mod = importlib.import_module(pkg)
            ver = getattr(mod, "__version__", "installed")
        except ImportError:
            ver = "NOT_INSTALLED"
        print(f"  pkg {pkg:<10}: {ver}")

    try:
        csv_path = resolve_dataset_path()
        df = load_validated_raw_panel(csv_path)
        print(f"Dataset OK    : {csv_path} ({len(df)} rows, {df[CODE_COL].nunique()} firms)")
    except Exception as exc:
        print(f"Dataset ERROR : {exc}")
        return 1

    pt_files = sorted(p.name for p in MODELS_DIR.glob("*.pt")) if MODELS_DIR.exists() else []
    report_files = (
        sorted(p.name for p in REPORTS_DIR.iterdir() if p.is_file() and not p.name.startswith("."))
        if REPORTS_DIR.exists()
        else []
    )
    print(f"Models dir    : {MODELS_DIR} -> {pt_files or ['(none yet)']}")
    print(f"Reports dir   : {REPORTS_DIR} -> {report_files or ['(none yet)']}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="PowerFin-AE PCA & PyTorch Autoencoder experiment engine.")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Check dependencies, dataset, and local_artifacts readiness without running training.",
    )
    parser.add_argument("--csv", type=Path, default=None, help="Optional dataset CSV path.")
    args = parser.parse_args()

    if args.check:
        return check_readiness()

    run_full_experiment(args.csv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
