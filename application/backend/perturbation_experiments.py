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
SWEEP = (0, 10, 20, 40, 60)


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
        raise ValueError("AE-500权重未加载，无法比较两个真实模型。请放置组员上传的权重并重启应用。")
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
    magnitudes = (float(shock_pct),) if method == "random" else SWEEP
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
                    if trial == 1:
                        for i in indices:
                            details.append({
                                "model": key, "group": group, "magnitude": float(magnitude),
                                "code": str(test.loc[i, CODE_COL]), "company": str(test.loc[i, NAME_COL]),
                                "quarter": str(test.loc[i, QUARTER_COL]),
                                "before_score": float(clean_scores[key][i]), "after_score": float(after_scores[key][i]),
                                "before_rank": int(clean_ranks[key][i]), "after_rank": int(after_ranks[key][i]),
                                "rank_rise": int(clean_ranks[key][i] - after_ranks[key][i]),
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
        "trial_metrics": rows, "first_trial_details": details,
        "checkpoints": rt.ckpt_meta,
    }


def experiment_chart(result: dict[str, Any]) -> str:
    """Inline PNG: grouped amplitude response, or paired random-experiment hit rates."""
    with _PLOT_LOCK:
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), constrained_layout=True)
        if result["method"] == "grouped":
            for key, color in (("pca", "#254e70"), ("ae_500", "#a94343")):
                for group, style in (("high", "-"), ("low", "--")):
                    values = [r for r in result["summaries"] if r["model"] == key and r["group"] == group]
                    label = f"{'PCA' if key == 'pca' else 'AE-500'} / {group}"
                    for ax, field in zip(axes, ("mean_score_delta", "mean_rank_rise")):
                        ax.plot([r["magnitude"] for r in values], [r[field] for r in values],
                                style, marker="o", color=color, label=label)
            axes[0].set_ylabel("Mean reconstruction MSE change")
            axes[1].set_ylabel("Mean rank rise (before - after)")
            for ax in axes:
                ax.set_xlabel("Cash-flow-rate reduction (percentage points)")
                ax.axhline(0, color="#999", linewidth=.7)
                ax.legend(fontsize=8)
        else:
            x = np.arange(2)
            values = result["summaries"]
            axes[0].bar(x - .18, [r["clean_hit_rate"] * 100 for r in values], .36, label="Before")
            axes[0].bar(x + .18, [r["hit_rate"] * 100 for r in values], .36, label="After")
            axes[0].set_xticks(x, ["PCA", "AE-500"])
            axes[0].set_ylabel("Top-10 inclusion rate (%)")
            axes[0].set_ylim(0, 100)
            axes[0].legend()
            for key in MODELS:
                values = [r for r in result["trial_metrics"] if r["model"] == key]
                axes[1].plot([r["trial"] for r in values], [r["mean_rank_rise"] for r in values],
                             marker=".", label="PCA" if key == "pca" else "AE-500")
            axes[1].set_xlabel("Trial")
            axes[1].set_ylabel("Mean rank rise (before - after)")
            axes[1].axhline(0, color="#999", linewidth=.7)
            axes[1].legend()
        for ax in axes:
            ax.grid(alpha=.2)
        return base64.b64encode(_fig_to_png(fig)).decode("ascii")
