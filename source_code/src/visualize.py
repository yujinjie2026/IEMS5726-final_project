"""Generate report-ready Matplotlib + Seaborn figures and reusable web chart builders."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import seaborn as sns

from config import FIGURES_DIR, REPORTS_DIR
from data_audit import load_financial_panel

plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei",
    "PingFang SC",
    "Heiti TC",
    "Arial Unicode MS",
    "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False

YI_SCALE = 1e8  # Convert CNY to 100M CNY (亿元)
INDICATOR_META = [
    ("rev_yoy", "peer_med_rev_yoy", "Revenue YoY (%)", 100.0),
    ("accrual_ratio", "peer_med_accrual_ratio", "(Net Profit - OCF) / Rev (%)", 100.0),
    ("debt_ratio_yoy", "peer_med_debt_ratio_yoy", "Debt Ratio YoY Change (pp)", 100.0),
]


def plot_panel_overview_trends(df: pd.DataFrame, out_dir: Path) -> Path:
    """Plot 2018Q1-2025Q4 aggregate industry revenue, OCF, and negative-OCF count."""
    quarterly = (
        df.groupby(["year", "quarter_num", "报告季度"], as_index=False)
        .agg(
            total_rev=("单季营业收入_元", "sum"),
            total_ocf=("单季经营现金流净额_元", "sum"),
            neg_ocf_firms=("单季经营现金流净额_元", lambda s: int((s <= 0).sum())),
        )
        .sort_values(["year", "quarter_num"])
        .reset_index(drop=True)
    )

    x = range(len(quarterly))
    labels = quarterly["报告季度"].tolist()

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(12.5, 7.2), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]}
    )

    ax1.plot(
        x,
        quarterly["total_rev"] / YI_SCALE,
        marker="o",
        linewidth=2.2,
        markersize=4,
        color="#1f4e79",
        label="Aggregate Quarterly Revenue (100M CNY)",
    )
    ax1.plot(
        x,
        quarterly["total_ocf"] / YI_SCALE,
        marker="s",
        linewidth=2.2,
        markersize=4,
        color="#d95f02",
        label="Aggregate Operating Cash Flow (100M CNY)",
    )
    ax1.axhline(0, color="#666666", linestyle="--", linewidth=0.9)
    ax1.axvspan(12, 19, color="#fdebd0", alpha=0.45, label="2021-2022 Coal Cost Stress Window")
    ax1.set_ylabel("Amount (100M CNY / 亿元)", fontsize=10.5)
    ax1.set_title(
        "A-Share Power Generation Panel (20 Firms, 2018Q1-2025Q4): Revenue vs. Operating Cash Flow",
        fontsize=12.5,
        fontweight="bold",
        pad=10,
    )
    ax1.grid(axis="y", linestyle=":", alpha=0.55)
    ax1.legend(loc="upper left", frameon=True, fontsize=9.5)

    bars = ax2.bar(
        x,
        quarterly["neg_ocf_firms"],
        color=["#c0392b" if v >= 4 else "#5d6d7e" for v in quarterly["neg_ocf_firms"]],
        alpha=0.88,
        width=0.68,
    )
    for bar, val in zip(bars, quarterly["neg_ocf_firms"]):
        if val > 0:
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.12,
                str(val),
                ha="center",
                va="bottom",
                fontsize=8.5,
                color="#2c3e50",
            )
    ax2.set_ylabel("Firms w/ OCF <= 0", fontsize=10.5)
    ax2.set_ylim(0, max(6, int(quarterly["neg_ocf_firms"].max()) + 1.5))
    ax2.grid(axis="y", linestyle=":", alpha=0.55)
    ax2.set_xticks(list(x[::2]))
    ax2.set_xticklabels([labels[i] for i in x[::2]], rotation=35, ha="right", fontsize=9)
    ax2.set_xlabel("Reporting Quarter", fontsize=10.5)

    fig.tight_layout()
    out_path = out_dir / "fig01_panel_overview_trends.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_company_scale_and_leverage(df: pd.DataFrame, out_dir: Path) -> Path:
    """Plot 2025Q4 total assets vs. debt-to-asset ratio across all 20 companies."""
    pending_codes = (
        set(
            df.loc[
                df["核对说明"].fillna("").str.contains("不确定|待核报表版本", na=False),
                "证券代码",
            ]
        )
        if "核对说明" in df.columns
        else set()
    )
    snap = df[df["报告季度"] == "2025Q4"].copy()
    snap["assets_yi"] = snap["期末总资产_元"] / YI_SCALE
    snap["debt_ratio_pct"] = (snap["期末总负债_元"] / snap["期末总资产_元"]) * 100.0
    snap["pending_check"] = snap["证券代码"].isin(pending_codes)
    snap = snap.sort_values("assets_yi", ascending=True).reset_index(drop=True)

    y = range(len(snap))
    labels = [f"{r['证券代码']} {r['公司简称']}" for _, r in snap.iterrows()]
    colors = ["#d95f02" if flag else "#2b6cb0" for flag in snap["pending_check"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 7.5), sharey=True)

    ax1.barh(y, snap["assets_yi"], color=colors, alpha=0.88)
    ax1.set_yticks(list(y))
    ax1.set_yticklabels(labels, fontsize=9.5)
    ax1.set_xlabel("2025Q4 Total Assets (100M CNY / 亿元)", fontsize=10.5)
    ax1.set_title("Asset Scale by Company (2025Q4)", fontsize=11.5, fontweight="bold")
    ax1.grid(axis="x", linestyle=":", alpha=0.55)
    for idx, val in enumerate(snap["assets_yi"]):
        ax1.text(val + 60, idx, f"{val:,.0f}", va="center", fontsize=8.2, color="#1f2933")
    ax1.set_xlim(0, float(snap["assets_yi"].max()) * 1.18)

    ax2.barh(y, snap["debt_ratio_pct"], color=colors, alpha=0.88)
    mean_debt = float(snap["debt_ratio_pct"].mean())
    ax2.axvline(
        mean_debt,
        color="#2c3e50",
        linestyle="--",
        linewidth=1.1,
        label=f"Panel Mean ({mean_debt:.1f}%)",
    )
    ax2.set_xlabel("Debt-to-Asset Ratio (%)", fontsize=10.5)
    ax2.set_title("Leverage Profile (2025Q4)", fontsize=11.5, fontweight="bold")
    ax2.set_xlim(0, 100)
    ax2.grid(axis="x", linestyle=":", alpha=0.55)
    for idx, val in enumerate(snap["debt_ratio_pct"]):
        ax2.text(val + 1.0, idx, f"{val:.1f}%", va="center", fontsize=8.2, color="#1f2933")

    if pending_codes:
        legend_handles = [
            Patch(facecolor="#2b6cb0", label="All Quarters Confirmed (确定)"),
            Patch(facecolor="#d95f02", label="Has Uncertain Historical Row (不确定)"),
            plt.Line2D([0], [0], color="#2c3e50", linestyle="--", label=f"Mean ({mean_debt:.1f}%)"),
        ]
        suptitle = "20 A-Share Power Generation Companies: 2025Q4 Scale, Leverage & Audit Flag"
    else:
        legend_handles = [
            Patch(facecolor="#2b6cb0", label="All 20 Firms Reconciled (640/640)"),
            plt.Line2D([0], [0], color="#2c3e50", linestyle="--", label=f"Mean ({mean_debt:.1f}%)"),
        ]
        suptitle = "20 A-Share Power Generation Companies: 2025Q4 Scale & Leverage"
    ax2.legend(handles=legend_handles, loc="lower right", frameon=True, fontsize=8.8)

    fig.suptitle(suptitle, fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout()
    out_path = out_dir / "fig02_company_scale_and_leverage.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def build_company_history_figure(
    panel_df: pd.DataFrame,
    stock_code: str,
    highlight_quarter: str | None = None,
) -> Figure:
    """Build 3-indicator historical line chart vs peer median and IQR band for one company."""
    code = str(stock_code).strip().zfill(6)
    comp = (
        panel_df[panel_df["证券代码"].astype(str).str.zfill(6) == code]
        .sort_values(["year", "quarter_num"])
        .reset_index(drop=True)
    )
    if comp.empty:
        raise ValueError(f"Company {code} not found in panel")
    company_name = str(comp["公司简称"].iloc[0])
    quarters = comp["报告季度"].tolist()
    x = np.arange(len(quarters))

    fig, axes = plt.subplots(3, 1, figsize=(11.5, 8.2), sharex=True)
    for ax, (col, med_col, label, scale) in zip(axes, INDICATOR_META):
        stats = panel_df.groupby("报告季度")[col].quantile([0.25, 0.75]).unstack()
        q25 = np.array([stats.loc[q, 0.25] * scale for q in quarters])
        q75 = np.array([stats.loc[q, 0.75] * scale for q in quarters])
        peer_med = comp[med_col].to_numpy(dtype=float) * scale
        comp_vals = comp[col].to_numpy(dtype=float) * scale

        ax.fill_between(x, q25, q75, color="#cbd5e1", alpha=0.45, label="Peer IQR (25%–75%)")
        ax.plot(x, peer_med, color="#475569", linestyle="--", linewidth=1.6, label="Leave-1-Out Peer Median")
        ax.plot(x, comp_vals, color="#1d4ed8", marker="o", markersize=3.8, linewidth=2.1, label=f"{code} {company_name}")
        ax.axhline(0, color="#94a3b8", linestyle=":", linewidth=0.9)

        if highlight_quarter and highlight_quarter in quarters:
            h_idx = quarters.index(highlight_quarter)
            ax.axvline(h_idx, color="#dc2626", linestyle="--", linewidth=1.1, alpha=0.8)
            ax.scatter([h_idx], [comp_vals[h_idx]], color="#dc2626", s=65, zorder=5, label=f"Selected ({highlight_quarter})")

        ax.set_ylabel(label, fontsize=9.5)
        ax.grid(axis="y", linestyle=":", alpha=0.5)
        ax.legend(loc="upper left", ncol=4, fontsize=8.2, frameon=True)

    axes[0].set_title(
        f"{code} {company_name}: 3-Indicator Historical Trajectory vs. Peer Median & IQR (2019Q1–2025Q4)",
        fontsize=12,
        fontweight="bold",
        pad=8,
    )
    axes[-1].set_xticks(x[::2])
    axes[-1].set_xticklabels([quarters[i] for i in x[::2]], rotation=35, ha="right", fontsize=8.8)
    axes[-1].set_xlabel("Reporting Quarter", fontsize=10)
    fig.tight_layout()
    return fig


def build_peer_boxplot_figure(
    panel_df: pd.DataFrame,
    quarter: str,
    highlight_code: str | None = None,
) -> Figure:
    """Build 3 side-by-side Seaborn peer boxplots + stripplots for a single quarter."""
    qtr = str(quarter).strip().upper()
    qdf = panel_df[panel_df["报告季度"] == qtr].copy().reset_index(drop=True)
    if qdf.empty:
        raise ValueError(f"Quarter {qtr} not found in panel")

    target_code = str(highlight_code).strip().zfill(6) if highlight_code else None
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.6))

    for ax, (col, _med_col, label, scale) in zip(axes, INDICATOR_META):
        vals = qdf[col].to_numpy(dtype=float) * scale
        sns.boxplot(y=vals, color="#dbeafe", width=0.42, showfliers=False, ax=ax)
        sns.stripplot(y=vals, color="#3b82f6", size=5.5, alpha=0.72, jitter=0.14, ax=ax)
        ax.axhline(0, color="#94a3b8", linestyle=":", linewidth=0.9)

        if target_code and (qdf["证券代码"].astype(str).str.zfill(6) == target_code).any():
            sel = qdf[qdf["证券代码"].astype(str).str.zfill(6) == target_code].iloc[0]
            sel_val = float(sel[col]) * scale
            ax.scatter([0], [sel_val], color="#dc2626", marker="D", s=85, zorder=6, label=f"{target_code} {sel['公司简称']}")
            ax.annotate(
                f"{sel['公司简称']}\n{sel_val:+.1f}",
                xy=(0, sel_val),
                xytext=(12, 4),
                textcoords="offset points",
                fontsize=8.5,
                fontweight="bold",
                color="#b91c1c",
            )
            ax.legend(loc="best", fontsize=8.2, frameon=True)

        ax.set_title(label, fontsize=10.5, fontweight="bold")
        ax.set_xlabel(f"{qtr} (20 Peers)", fontsize=9)
        ax.grid(axis="y", linestyle=":", alpha=0.5)

    fig.suptitle(
        f"{qtr} Cross-Sectional Peer Distribution (Box = IQR, Points = 20 Firms)",
        fontsize=12,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    return fig


def build_anomaly_heatmap_figure(
    panel_df: pd.DataFrame,
    model_col: str = "AE_分数",
    quarters: list[str] | None = None,
    title: str | None = None,
) -> Figure:
    """Build Seaborn 20-company x quarter reconstruction MSE heatmap."""
    sub = panel_df.copy()
    sub["公司标签"] = sub["证券代码"].astype(str).str.zfill(6) + " " + sub["公司简称"].astype(str)
    if quarters:
        sub = sub[sub["报告季度"].isin(quarters)].copy()
        ordered_quarters = [q for q in quarters if q in set(sub["报告季度"])]
    else:
        ordered_quarters = (
            sub[["year", "quarter_num", "报告季度"]]
            .drop_duplicates()
            .sort_values(["year", "quarter_num"])["报告季度"]
            .tolist()
        )

    pivot = sub.pivot(index="公司标签", columns="报告季度", values=model_col)[ordered_quarters]
    order_idx = pivot.max(axis=1).sort_values(ascending=False).index
    pivot = pivot.loc[order_idx]

    fig_w = max(8.5, len(ordered_quarters) * 0.65 + 4.0)
    fig, ax = plt.subplots(figsize=(fig_w, 7.6))
    sns.heatmap(
        pivot,
        cmap="YlOrRd",
        annot=len(ordered_quarters) <= 12,
        fmt=".2f",
        linewidths=0.4,
        linecolor="#f1f5f9",
        cbar_kws={"label": "Reconstruction MSE"},
        ax=ax,
    )
    ax.set_title(title or f"Company x Quarter Reconstruction MSE ({model_col})", fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("Reporting Quarter", fontsize=10)
    ax.set_ylabel("Company", fontsize=10)
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right", fontsize=9)
    plt.setp(ax.get_yticklabels(), fontsize=9)
    fig.tight_layout()
    return fig


def plot_top3_company_history_grid(panel_df: pd.DataFrame, summary: dict, out_dir: Path) -> Path:
    """Generate fig03: 3x3 indicator trajectories for Top-3 unique 2025 anomaly companies."""
    candidates = summary["top5_union"]["candidates"]
    seen_codes: list[tuple[str, str, str]] = []
    for cand in sorted(candidates, key=lambda c: min(c["ae_rank"], c["pca_rank"])):
        if cand["stock_code"] not in {x[0] for x in seen_codes}:
            seen_codes.append((cand["stock_code"], cand["company_name"], cand["report_quarter"]))
        if len(seen_codes) == 3:
            break

    fig, axes = plt.subplots(len(seen_codes), 3, figsize=(15.0, 9.8), sharex=True)
    if len(seen_codes) == 1:
        axes = np.array([axes])

    for r_idx, (code, cname, top_qtr) in enumerate(seen_codes):
        comp = (
            panel_df[panel_df["证券代码"].astype(str).str.zfill(6) == code]
            .sort_values(["year", "quarter_num"])
            .reset_index(drop=True)
        )
        quarters = comp["报告季度"].tolist()
        x = np.arange(len(quarters))
        for c_idx, (col, med_col, label, scale) in enumerate(INDICATOR_META):
            ax = axes[r_idx, c_idx]
            stats = panel_df.groupby("报告季度")[col].quantile([0.25, 0.75]).unstack()
            q25 = np.array([stats.loc[q, 0.25] * scale for q in quarters])
            q75 = np.array([stats.loc[q, 0.75] * scale for q in quarters])
            peer_med = comp[med_col].to_numpy(dtype=float) * scale
            comp_vals = comp[col].to_numpy(dtype=float) * scale

            ax.fill_between(x, q25, q75, color="#cbd5e1", alpha=0.45, label="Peer IQR")
            ax.plot(x, peer_med, color="#475569", linestyle="--", linewidth=1.3, label="Peer Median")
            ax.plot(x, comp_vals, color="#1d4ed8", marker="o", markersize=3.0, linewidth=1.8, label=cname)
            if top_qtr in quarters:
                hi = quarters.index(top_qtr)
                ax.scatter([hi], [comp_vals[hi]], color="#dc2626", s=50, zorder=5, label=top_qtr)
            ax.axhline(0, color="#94a3b8", linestyle=":", linewidth=0.8)
            ax.grid(axis="y", linestyle=":", alpha=0.45)
            if r_idx == 0:
                ax.set_title(label, fontsize=11, fontweight="bold")
            if c_idx == 0:
                ax.set_ylabel(f"{code} {cname}\n({label.split(' ')[0]})", fontsize=9.5)
            if r_idx == len(seen_codes) - 1:
                ax.set_xticks(x[::4])
                ax.set_xticklabels([quarters[i] for i in x[::4]], rotation=30, ha="right", fontsize=8.5)
            if r_idx == 0 and c_idx == 2:
                ax.legend(loc="upper right", fontsize=8, frameon=True)

    fig.suptitle(
        "Top-3 Anomalous Power Firms (2025): Multi-Year Deviation vs. Same-Quarter Peer Median & IQR",
        fontsize=13,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout()
    out_path = out_dir / "fig03_company_history_lines.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_2025_peer_boxplots(panel_df: pd.DataFrame, summary: dict, out_dir: Path) -> Path:
    """Generate fig04: 2025Q1-2025Q4 same-quarter peer boxplots with top outlier annotations."""
    test_df = panel_df[panel_df["year"] == 2025].copy()
    test_df["scaled_rev_yoy"] = test_df["rev_yoy"] * 100.0
    test_df["scaled_accrual"] = test_df["accrual_ratio"] * 100.0
    test_df["scaled_debt_pp"] = test_df["debt_ratio_yoy"] * 100.0
    top_keys = {(c["stock_code"], c["report_quarter"]) for c in summary["top5_union"]["candidates"]}
    test_df["is_candidate"] = [
        (str(r["证券代码"]).zfill(6), str(r["报告季度"])) in top_keys for _, r in test_df.iterrows()
    ]

    q_order = ["2025Q1", "2025Q2", "2025Q3", "2025Q4"]
    panels = [
        ("scaled_rev_yoy", "Revenue YoY (%)"),
        ("scaled_accrual", "(Net Profit - OCF) / Rev (%)"),
        ("scaled_debt_pp", "Debt Ratio YoY Change (pp)"),
    ]

    fig, axes = plt.subplots(3, 1, figsize=(12.2, 10.0), sharex=True)
    for ax, (col, ylabel) in zip(axes, panels):
        sns.boxplot(data=test_df, x="报告季度", y=col, order=q_order, color="#dbeafe", width=0.48, showfliers=False, ax=ax)
        sns.stripplot(
            data=test_df[~test_df["is_candidate"]],
            x="报告季度",
            y=col,
            order=q_order,
            color="#475569",
            size=4.5,
            alpha=0.55,
            jitter=0.14,
            ax=ax,
        )
        cand_df = test_df[test_df["is_candidate"]]
        for q_idx, qtr in enumerate(q_order):
            sub_c = cand_df[cand_df["报告季度"] == qtr]
            for _, row in sub_c.iterrows():
                yval = float(row[col])
                ax.scatter([q_idx], [yval], color="#dc2626", marker="D", s=58, zorder=6)
                ax.annotate(
                    str(row["公司简称"]),
                    xy=(q_idx, yval),
                    xytext=(6, 2),
                    textcoords="offset points",
                    fontsize=7.8,
                    fontweight="bold",
                    color="#991b1b",
                )
        ax.axhline(0, color="#94a3b8", linestyle=":", linewidth=0.9)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_xlabel("")
        ax.grid(axis="y", linestyle=":", alpha=0.5)

    axes[0].set_title(
        "2025 Same-Quarter Peer Distributions (Boxplots) & Top-5 PCA/AE Anomaly Candidates",
        fontsize=12.5,
        fontweight="bold",
        pad=10,
    )
    axes[-1].set_xlabel("2025 Evaluation Quarter (20 Companies / Quarter)", fontsize=10)
    legend_handles = [
        Patch(facecolor="#dbeafe", edgecolor="#475569", label="Peer Distribution (IQR)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#475569", alpha=0.6, markersize=6, label="Normal Peers"),
        plt.Line2D([0], [0], marker="D", color="w", markerfacecolor="#dc2626", markersize=7, label="Top-5 PCA/AE Union Candidate"),
    ]
    axes[0].legend(handles=legend_handles, loc="upper left", ncol=3, fontsize=8.8, frameon=True)
    fig.tight_layout()
    out_path = out_dir / "fig04_peer_quarter_boxplots.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_2025_company_quarter_heatmap(rankings_500: pd.DataFrame, out_dir: Path) -> Path:
    """Generate fig05: Side-by-side 20x4 heatmaps comparing PCA vs AE-500 2025 MSE."""
    df = rankings_500.copy()
    df["label"] = df["证券代码"].astype(str).str.zfill(6) + " " + df["公司简称"].astype(str)
    q_order = ["2025Q1", "2025Q2", "2025Q3", "2025Q4"]

    p_ae = df.pivot(index="label", columns="报告季度", values="AE_分数")[q_order]
    p_pca = df.pivot(index="label", columns="报告季度", values="PCA_分数")[q_order]
    row_order = p_ae.max(axis=1).sort_values(ascending=False).index
    p_ae = p_ae.loc[row_order]
    p_pca = p_pca.loc[row_order]
    vmax = float(max(p_ae.to_numpy().max(), p_pca.to_numpy().max()))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 7.8), sharey=True)
    sns.heatmap(
        p_pca,
        cmap="YlOrRd",
        vmin=0.0,
        vmax=vmax,
        annot=True,
        fmt=".2f",
        linewidths=0.45,
        linecolor="#f1f5f9",
        cbar=False,
        ax=ax1,
    )
    ax1.set_title("PCA Baseline (3 -> 2 -> 3) 2025 MSE", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("2025 Quarter", fontsize=10)
    ax1.set_ylabel("Company (Sorted by Max AE Score)", fontsize=10)

    sns.heatmap(
        p_ae,
        cmap="YlOrRd",
        vmin=0.0,
        vmax=vmax,
        annot=True,
        fmt=".2f",
        linewidths=0.45,
        linecolor="#f1f5f9",
        cbar_kws={"label": "Reconstruction MSE"},
        ax=ax2,
    )
    ax2.set_title("PyTorch Autoencoder (500 Epochs Best Val) 2025 MSE", fontsize=11.5, fontweight="bold")
    ax2.set_xlabel("2025 Quarter", fontsize=10)
    ax2.set_ylabel("")

    fig.suptitle(
        "2025 Anomaly Screening Heatmap: 20 Power Companies x 4 Quarters (PCA vs. AE-500)",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout()
    out_path = out_dir / "fig05_company_quarter_heatmap.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_training_curves(summary: dict, out_dir: Path) -> Path:
    """Generate fig06: 500-epoch train vs validation MSE trajectory with PCA baseline."""
    hist = np.array(summary["runs"]["500"]["history"], dtype=float)
    epochs = hist[:, 0]
    tr_mse = hist[:, 1]
    va_mse = hist[:, 2]
    best_ep = int(summary["runs"]["500"]["best_epoch"])
    best_va = float(va_mse[best_ep - 1])
    pca_va = float(summary["pca"]["split_mse"]["val"])

    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    ax.plot(epochs, tr_mse, color="#1d4ed8", linewidth=2.0, label="AE Train MSE (2019–2023)")
    ax.plot(epochs, va_mse, color="#d97706", linewidth=2.0, label="AE Validation MSE (2024)")
    ax.axhline(pca_va, color="#475569", linestyle="--", linewidth=1.4, label=f"PCA Val MSE Baseline ({pca_va:.4f})")
    ax.axvline(100, color="#64748b", linestyle=":", linewidth=1.2, label="Epoch 100 Cutoff")
    ax.scatter([best_ep], [best_va], color="#dc2626", s=80, zorder=6, label=f"Best Val Checkpoint (Epoch {best_ep}: {best_va:.4f})")

    sel_cfg = summary.get("tuning_2024", {}).get("selected_config")
    cfg_tag = (
        f" (3->{sel_cfg['hidden_dim']}->2->{sel_cfg['hidden_dim']}->3, lr={sel_cfg['learning_rate']:g}, wd={sel_cfg['weight_decay']:g})"
        if sel_cfg
        else ""
    )
    ax.set_title(
        f"PyTorch Autoencoder Training vs. Validation MSE Trajectory{cfg_tag}",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_xlabel("Epoch", fontsize=10.5)
    ax.set_ylabel("Mean Squared Reconstruction Error", fontsize=10.5)
    ax.grid(axis="both", linestyle=":", alpha=0.5)
    ax.legend(loc="upper right", frameon=True, fontsize=9)
    fig.tight_layout()
    out_path = out_dir / "fig06_ae_training_curves.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_perturbation_and_ranking_comparison(
    rankings_500: pd.DataFrame,
    summary: dict,
    out_dir: Path,
) -> Path:
    """Generate fig07: Perturbation sensitivity comparison + PCA vs AE-500 2025 scatter."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.6))

    # Left: Perturbation sensitivity (PCA vs AE-100 vs AE-500)
    r100 = summary["runs"]["100"]["perturbation"]
    r500 = summary["runs"]["500"]["perturbation"]
    models = ["PCA Baseline", "AE (100 Epochs)", "AE (500 Epochs)"]
    clean_hits = [r500["PCA"]["clean_top10_mean"], r100["AE"]["clean_top10_mean"], r500["AE"]["clean_top10_mean"]]
    pert_hits = [r500["PCA"]["perturbed_top10_mean"], r100["AE"]["perturbed_top10_mean"], r500["AE"]["perturbed_top10_mean"]]
    rises = [r500["PCA"]["mean_rank_rise"], r100["AE"]["mean_rank_rise"], r500["AE"]["mean_rank_rise"]]

    x = np.arange(len(models))
    width = 0.34
    b1 = ax1.bar(x - width / 2, clean_hits, width, color="#94a3b8", label="Clean Top-10 Overlap (/8)")
    b2 = ax1.bar(x + width / 2, pert_hits, width, color="#2563eb", label="Perturbed Top-10 Hits (/8)")
    for bar, val in zip(b1, clean_hits):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.08, f"{val:.2f}", ha="center", va="bottom", fontsize=8.5)
    for bar, val, rise in zip(b2, pert_hits, rises):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.08,
            f"{val:.2f}\n({rise:+.1f} rk)",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color="#1e3a8a",
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels(models, fontsize=9.5)
    ax1.set_ylim(0, max(pert_hits) + 1.4)
    ax1.set_ylabel("Mean Top-10 Hits out of 8 Perturbed Cases", fontsize=10)
    ax1.set_title("Controlled -20% Revenue OCF Perturbation (20 Seeds)", fontsize=11.5, fontweight="bold")
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.legend(loc="upper right", fontsize=8.8, frameon=True)

    # Right: PCA vs AE-500 2025 score scatter
    top_keys = {(c["stock_code"], c["report_quarter"]) for c in summary["top5_union"]["candidates"]}
    is_top = [
        (str(r["证券代码"]).zfill(6), str(r["报告季度"])) in top_keys for _, r in rankings_500.iterrows()
    ]
    normal_df = rankings_500[~np.array(is_top)]
    top_df = rankings_500[np.array(is_top)]

    ax2.scatter(
        normal_df["PCA_分数"],
        normal_df["AE_分数"],
        color="#64748b",
        alpha=0.55,
        s=32,
        label="Other 2025 Quarters",
    )
    ax2.scatter(
        top_df["PCA_分数"],
        top_df["AE_分数"],
        color="#dc2626",
        s=68,
        zorder=5,
        label="Top-5 PCA / AE-500 Union Candidates",
    )
    for _, row in top_df.iterrows():
        ax2.annotate(
            f"{row['公司简称']} {row['报告季度'][2:]}",
            xy=(float(row["PCA_分数"]), float(row["AE_分数"])),
            xytext=(5, 4),
            textcoords="offset points",
            fontsize=8,
            color="#991b1b",
        )
    lim_max = max(float(rankings_500["PCA_分数"].max()), float(rankings_500["AE_分数"].max())) * 1.08
    ax2.plot([0, lim_max], [0, lim_max], color="#94a3b8", linestyle="--", linewidth=1.0, label="y = x Reference")
    ax2.set_xlim(-0.05, lim_max)
    ax2.set_ylim(-0.05, lim_max)
    ax2.set_xlabel("PCA Reconstruction MSE", fontsize=10)
    ax2.set_ylabel("AE-500 Reconstruction MSE", fontsize=10)
    ax2.set_title("2025 Anomaly Score Comparison: PCA vs. AE-500", fontsize=11.5, fontweight="bold")
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(loc="lower right", fontsize=8.6, frameon=True)

    fig.tight_layout()
    out_path = out_dir / "fig07_perturbation_and_ranking_comparison.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_hyperparam_tuning(summary: dict, out_dir: Path) -> Path:
    """Generate fig08: 2024 validation 12-config grid search bars & heatmap."""
    t_rows = summary["tuning_2024"]["results"]
    pca_val = float(summary["pca"]["split_mse"]["val"])
    tdf = pd.DataFrame(t_rows).sort_values("val_rank", ascending=False).reset_index(drop=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.8), gridspec_kw={"width_ratios": [1.35, 1.0]})

    y = np.arange(len(tdf))
    labels = [
        f"h={int(r['hidden_dim'])}, lr={r['learning_rate']:g}, wd={r['weight_decay']:g}"
        + (" [Selected]" if r["val_rank"] == 1 else (" [Default]" if r["is_default"] else ""))
        for _, r in tdf.iterrows()
    ]
    colors = [
        "#dc2626" if r["val_rank"] == 1 else ("#d97706" if r["is_default"] else "#3b82f6")
        for _, r in tdf.iterrows()
    ]

    ax1.barh(
        y,
        tdf["val_mse_mean"],
        xerr=tdf["val_mse_std"],
        color=colors,
        alpha=0.88,
        capsize=3,
        ecolor="#334155",
    )
    ax1.axvline(pca_val, color="#475569", linestyle="--", linewidth=1.3, label=f"PCA Val MSE ({pca_val:.4f})")
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=9)
    ax1.set_xlabel("2024 Validation MSE (Mean +/- Std across 3 Seeds)", fontsize=10)
    ax1.set_title("12 Hyperparameter Configs Ranked by 2024 Validation MSE", fontsize=11.5, fontweight="bold")
    ax1.grid(axis="x", linestyle=":", alpha=0.5)
    for idx, r in tdf.iterrows():
        ax1.text(
            float(r["val_mse_mean"]) + float(r["val_mse_std"]) + 0.003,
            idx,
            f"{r['val_mse_mean']:.4f}",
            va="center",
            fontsize=8.2,
        )
    ax1.set_xlim(0, float((tdf["val_mse_mean"] + tdf["val_mse_std"]).max()) * 1.18)
    ax1.legend(loc="lower right", fontsize=8.8, frameon=True)

    grid_df = pd.DataFrame(t_rows)
    grid_df["col_label"] = [f"lr={r['learning_rate']:g}\nwd={r['weight_decay']:g}" for _, r in grid_df.iterrows()]
    col_order = ["lr=0.001\nwd=0", "lr=0.001\nwd=0.001", "lr=0.005\nwd=0", "lr=0.005\nwd=0.001"]
    pivot = grid_df.pivot(index="hidden_dim", columns="col_label", values="val_mse_mean")[col_order]
    pivot.index = [f"hidden={h}" for h in pivot.index]

    sns.heatmap(
        pivot,
        annot=True,
        fmt=".4f",
        cmap="YlGnBu_r",
        linewidths=0.6,
        linecolor="#f8fafc",
        cbar_kws={"label": "3-Seed Mean Val MSE"},
        ax=ax2,
    )
    ax2.set_title("2024 Val MSE Grid (Width x LR x Weight Decay)", fontsize=11.5, fontweight="bold")
    ax2.set_xlabel("Optimizer Settings", fontsize=10)
    ax2.set_ylabel("Hidden Layer Width", fontsize=10)

    fig.suptitle(
        "Zero-Leakage Hyperparameter Tuning on 2024 Validation Set (12 Configs x 3 Seeds)",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout()
    out_path = out_dir / "fig08_hyperparam_tuning_2024.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate PowerFin-AE figures.")
    parser.add_argument("--csv", type=Path, default=None, help="Optional dataset CSV path.")
    parser.add_argument("--out-dir", type=Path, default=FIGURES_DIR, help="Output directory for PNG figures.")
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    df = load_financial_panel(args.csv)

    fig1 = plot_panel_overview_trends(df, out_dir)
    fig2 = plot_company_scale_and_leverage(df, out_dir)
    print(f"[OK] Generated {fig1}")
    print(f"[OK] Generated {fig2}")

    summary_path = REPORTS_DIR / "experiment_summary.json"
    panel_scores_path = REPORTS_DIR / "panel_scores_all.csv"
    rankings_500_path = REPORTS_DIR / "rankings_500.csv"

    if summary_path.is_file() and panel_scores_path.is_file() and rankings_500_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        panel_scores = pd.read_csv(panel_scores_path, dtype={"证券代码": str}, encoding="utf-8-sig")
        rankings_500 = pd.read_csv(rankings_500_path, dtype={"证券代码": str}, encoding="utf-8-sig")

        builders = [
            (plot_top3_company_history_grid, (panel_scores, summary, out_dir)),
            (plot_2025_peer_boxplots, (panel_scores, summary, out_dir)),
            (plot_2025_company_quarter_heatmap, (rankings_500, out_dir)),
            (plot_training_curves, (summary, out_dir)),
            (plot_perturbation_and_ranking_comparison, (rankings_500, summary, out_dir)),
        ]
        if "tuning_2024" in summary:
            builders.append((plot_hyperparam_tuning, (summary, out_dir)))

        for builder_fn, fig_args in builders:
            generated = builder_fn(*fig_args)
            print(f"[OK] Generated {generated}")
    else:
        print("[SKIP] Experiment artifacts not found yet; run source_code/src/experiment.py first for fig03..fig07.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
