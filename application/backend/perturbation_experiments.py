"""Paired, reproducible cash-flow sensitivity experiments using the published weights."""

from __future__ import annotations

import base64
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from model_service import MODEL_LABELS, _PLOT_LOCK, _fig_to_png, get_runtime
from experiment import descending_ranks
from features import CODE_COL, NAME_COL, QUARTER_COL, PEER_DEV_FEATURES

MODELS = ("pca", "ae_500")
GROUP_LABELS = {"all": "随机10条", "high": "原始高分组", "low": "原始低分组"}


def run_batch_experiment(
    method: str = "random", repeats: int = 20, seed: int = 42,
    shock_pct: float = 20.0, group_model: str = "ae_500", *, runtime: Any = None,
) -> dict[str, Any]:
    """All ranks are over the same 80 records; positive rank rise means moving forward."""
    if method not in ("random", "grouped"):
        raise ValueError("实验方法必须为random或grouped")
    if not isinstance(repeats, int) or isinstance(repeats, bool) or not 1 <= repeats <= 100:
        raise ValueError("重复次数必须为1至100的整数")
    if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed <= 2**32 - 1:
        raise ValueError("种子必须为0至4294967295的整数")
    if not np.isfinite(shock_pct) or not 0 <= shock_pct <= 80:
        raise ValueError("现金流率下调幅度必须为0至80个百分点")
    if group_model not in MODELS:
        raise ValueError("分组依据必须为PCA或AE-500")

    rt = runtime if runtime is not None else get_runtime()
    if "ae_500" not in rt.ae_models:
        raise ValueError("AE-500权重未加载，请检查weights_500.pt后重启应用。")
    test = rt.panel_df.loc[rt.panel_df["year"] == 2025].sort_values(
        [QUARTER_COL, CODE_COL]
    ).reset_index(drop=True)
    if len(test) != 80:
        raise ValueError("2025年实验集必须包含80条记录")
    clean_gaps = test[PEER_DEV_FEATURES].to_numpy(dtype=float)

    def scores(gaps):
        scaled = rt.scaler.transform(gaps)
        result = {key: rt._score_matrix(key, scaled).mean(axis=1) for key in MODELS}
        if not all(np.isfinite(value).all() for value in result.values()):
            raise ValueError("模型产生非有限分数")
        return result

    clean_scores = scores(clean_gaps)
    clean_ranks = {key: descending_ranks(value) for key, value in clean_scores.items()}
    basis_order = np.argsort(-clean_scores[group_model], kind="stable")
    pools = {"high": basis_order[:20], "low": basis_order[-20:]}
    magnitudes = (float(shock_pct),)
    groups = ("all",) if method == "random" else ("high", "low")
    rng = np.random.default_rng(seed)
    rows, details, trials = [], [], []

    for trial in range(1, repeats + 1):
        if method == "random":
            chosen = {"all": np.sort(rng.choice(80, size=10, replace=False))}
        else:
            chosen = {group: np.sort(rng.choice(pools[group], size=5, replace=False)) for group in groups}
        selected = np.concatenate(list(chosen.values()))
        trials.append({"trial": trial, "groups": {
            group: [f"{test.loc[i, CODE_COL]}/{test.loc[i, QUARTER_COL]}" for i in indices]
            for group, indices in chosen.items()
        }})
        for magnitude in magnitudes:
            modified = clean_gaps.copy()
            # OCF' = OCF - (magnitude/100)*revenue; profit and revenue stay fixed.
            # Therefore (net_profit-OCF')/revenue rises by exactly magnitude/100.
            # Clean leave-one-out peer medians, scaler and model weights stay fixed.
            modified[selected, 1] += magnitude / 100.0
            after_scores = scores(modified)
            after_ranks = {key: descending_ranks(value) for key, value in after_scores.items()}
            for key in MODELS:
                for group, indices in chosen.items():
                    before_hit = clean_ranks[key][indices] <= 10
                    after_hit = after_ranks[key][indices] <= 10
                    delta = after_scores[key][indices] - clean_scores[key][indices]
                    row = {
                        "trial": trial, "model": key, "group": group, "magnitude": float(magnitude),
                        "n": len(indices), "clean_hits": int(before_hit.sum()), "hits": int(after_hit.sum()),
                        "new_entries": int((~before_hit & after_hit).sum()),
                        "exits": int((before_hit & ~after_hit).sum()),
                        "mean_before_score": float(clean_scores[key][indices].mean()),
                        "mean_after_score": float(after_scores[key][indices].mean()),
                        "mean_score_delta": float(delta.mean()),
                        "mean_before_rank": float(clean_ranks[key][indices].mean()),
                        "mean_after_rank": float(after_ranks[key][indices].mean()),
                        "mean_rank_rise": float((clean_ranks[key][indices] - after_ranks[key][indices]).mean()),
                        "score_increases": int((delta > 1e-10 * (1 + np.abs(clean_scores[key][indices]))).sum()),
                        "score_decreases": int((delta < -1e-10 * (1 + np.abs(clean_scores[key][indices]))).sum()),
                    }
                    rows.append(row)
                    for i in indices:
                        details.append({
                                "trial": trial,
                                "model": key, "group": group, "magnitude": float(magnitude),
                                "code": str(test.loc[i, CODE_COL]), "company": str(test.loc[i, NAME_COL]),
                                "quarter": str(test.loc[i, QUARTER_COL]),
                                "before_score": float(clean_scores[key][i]), "after_score": float(after_scores[key][i]),
                                "before_rank": int(clean_ranks[key][i]), "after_rank": int(after_ranks[key][i]),
                                "rank_rise": int(clean_ranks[key][i] - after_ranks[key][i]),
                                "score_delta": float(after_scores[key][i] - clean_scores[key][i]),
                            })

    summaries = []
    for magnitude in magnitudes:
        for key in MODELS:
            for group in groups:
                subset = [r for r in rows if r["model"] == key and r["group"] == group and r["magnitude"] == magnitude]
                n = sum(r["n"] for r in subset)
                before = sum(r["clean_hits"] for r in subset)
                after = sum(r["hits"] for r in subset)
                entries = sum(r["new_entries"] for r in subset)
                exits = sum(r["exits"] for r in subset)
                deltas = [r["score_delta"] for r in details if r["model"] == key and r["group"] == group]
                summaries.append({
                    "model": key, "model_label": MODEL_LABELS[key], "group": group,
                    "group_label": GROUP_LABELS[group], "magnitude": float(magnitude), "observations": n,
                    "sample_size": subset[0]["n"], "mean_clean_hits": before / repeats, "mean_hits": after / repeats,
                    "clean_hit_rate": before / n, "hit_rate": after / n, "hit_rate_change_pp": (after - before) / n * 100,
                    "min_hits": min(r["hits"] for r in subset), "max_hits": max(r["hits"] for r in subset),
                    "mean_new_entries": entries / repeats, "mean_exits": exits / repeats,
                    "new_entry_rate": entries / (n - before) if n != before else None,
                    "exit_rate": exits / before if before else None,
                    "score_increase_rate": sum(r["score_increases"] for r in subset) / n,
                    "score_decrease_rate": sum(r["score_decreases"] for r in subset) / n,
                    "median_score_delta": float(np.median(deltas)),
                    **{field: float(np.mean([r[field] for r in subset])) for field in (
                        "mean_before_score", "mean_after_score", "mean_score_delta",
                        "mean_before_rank", "mean_after_rank", "mean_rank_rise",
                    )},
                })
    return {
        "method": method, "repeats": repeats, "seed": seed, "shock_pct": float(shock_pct),
        "group_model": group_model, "group_model_label": MODEL_LABELS[group_model],
        "population_size": 80, "injections_per_trial": 10, "top_k": 10,
        "magnitudes": list(magnitudes), "summaries": summaries, "trials": trials,
        "trial_metrics": rows, "record_changes": details,
        "first_trial_details": [r for r in details if r["trial"] == 1],
        "checkpoints": rt.ckpt_meta,
    }


def experiment_charts(result: dict[str, Any]) -> dict[str, str]:
    """One figure per model; points are individual record-occurrences, not trial means."""
    charts = {}
    with _PLOT_LOCK:
        for model in MODELS:
            summaries = [r for r in result["summaries"] if r["model"] == model]
            groups = [r["group"] for r in summaries]
            labels = ["高分组" if g == "high" else "低分组" if g == "low" else "随机10条" for g in groups]
            records = [[r for r in result["record_changes"] if r["model"] == model and r["group"] == g] for g in groups]
            colors = ["#254e70" if g != "low" else "#b78b3e" for g in groups]
            x = np.arange(len(groups))
            fig, axes = plt.subplots(2, 2, figsize=(10, 6.6), constrained_layout=True)
            for ax, field, title, ylabel in (
                (axes[0, 0], "score_delta", "逐条MSE变化分布", "MSE变化（扰动后 − 原始）"),
                (axes[0, 1], "rank_rise", "逐条名次变化分布", "上升名次（原始 − 扰动后）"),
            ):
                data = [[r[field] for r in rows] for rows in records]
                boxes = ax.boxplot(data, positions=x, widths=.38, patch_artist=True,
                                   showfliers=False, medianprops={"color": "#111", "linewidth": 1.5})
                jitter = np.random.default_rng(0)
                for i, (values, color, box) in enumerate(zip(data, colors, boxes["boxes"])):
                    box.set_facecolor(color)
                    box.set_alpha(.2)
                    ax.scatter(i + jitter.uniform(-.12, .12, len(values)), values, s=12, alpha=.35, color=color)
                ax.axhline(0, color="#888", linewidth=.8)
                ax.set_title(title)
                ax.set_ylabel(ylabel)
                ax.set_xticks(x, labels)
            axes[1, 0].bar(x - .18, [r["mean_score_delta"] for r in summaries], .36, label="均值", color="#254e70")
            axes[1, 0].bar(x + .18, [r["median_score_delta"] for r in summaries], .36, label="中位数", color="#b78b3e")
            axes[1, 0].set_title("MSE变化：均值与中位数")
            axes[1, 0].set_ylabel("MSE变化")
            axes[1, 0].set_xticks(x, labels)
            axes[1, 0].axhline(0, color="#888", linewidth=.8)
            axes[1, 0].legend()
            bottom = np.zeros(len(groups))
            for label, color, values in (
                ("下降", "#a94343", np.array([r["score_decrease_rate"] * 100 for r in summaries])),
                ("基本不变", "#c6c8ca", np.array([1 - r["score_decrease_rate"] - r["score_increase_rate"] for r in summaries]).clip(0) * 100),
                ("上升", "#254e70", np.array([r["score_increase_rate"] * 100 for r in summaries])),
            ):
                axes[1, 1].bar(x, values, .5, bottom=bottom, label=label, color=color)
                if label == "下降":
                    for i, value in enumerate(values):
                        axes[1, 1].text(i, value / 2 if value >= 15 else value + 3, f"{value:.1f}%",
                                        ha="center", va="center", color="white" if value >= 15 else "#a94343")
                bottom += values
            axes[1, 1].set_title("MSE下降比例与变化方向")
            axes[1, 1].set_ylabel("样本次比例（%）")
            axes[1, 1].set_ylim(0, 105)
            axes[1, 1].set_xticks(x, labels)
            axes[1, 1].legend(loc="upper center", ncol=3, fontsize=8)
            for ax in axes.flat:
                ax.grid(axis="y", alpha=.15)
                ax.set_axisbelow(True)
            title = "PCA" if model == "pca" else "AE-500"
            fig.suptitle(f"{title} · 现金流率下调 {result['shock_pct']:g} pp", fontsize=14)
            charts[model] = base64.b64encode(_fig_to_png(fig)).decode("ascii")
    return charts
