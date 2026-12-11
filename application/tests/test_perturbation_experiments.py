"""Exercise sampling, fixed cohorts, metrics and genuine published-checkpoint scoring."""

import copy
import base64
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "iems5726-batch-test-mpl"))
sys.path.insert(0, str(ROOT / "application" / "backend"))
import model_service as models
from perturbation_experiments import experiment_charts, run_batch_experiment
from features import BASE_FEATURES, NP_COL, OCF_COL, REV_COL, PEER_MED_FEATURES


class BatchExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.rt = models.PowerFinRuntime()

    def test_random_ten_is_reproducible_paired_and_without_replacement(self):
        result = run_batch_experiment(repeats=3, runtime=self.rt)
        self.assertEqual(result, run_batch_experiment(repeats=3, runtime=self.rt))
        self.assertNotEqual(result["trials"], run_batch_experiment(repeats=3, seed=43, runtime=self.rt)["trials"])
        for trial in result["trials"]:
            self.assertEqual(len(set(trial["groups"]["all"])), 10)
        self.assertEqual(len(result["trial_metrics"]), 6)
        self.assertEqual(len(result["first_trial_details"]), 20)

    def test_group_membership_is_fixed_and_shared_across_models_and_runs(self):
        for basis in ("pca", "ae_500"):
            result = run_batch_experiment(method="grouped", repeats=2, group_model=basis, runtime=self.rt)
            test = self.rt.panel_df[self.rt.panel_df["year"] == 2025].sort_values([models.QUARTER_COL, models.CODE_COL])
            ordered = test.sort_values(f"{basis}_score", ascending=False, kind="stable")
            pools = {g: set(f"{r[models.CODE_COL]}/{r[models.QUARTER_COL]}" for _, r in subset.iterrows())
                     for g, subset in (("high", ordered.iloc[:20]), ("low", ordered.iloc[-20:]))}
            for trial in result["trials"]:
                self.assertEqual(len(set(trial["groups"]["high"] + trial["groups"]["low"])), 10)
                for group in ("high", "low"):
                    self.assertEqual(len(trial["groups"][group]), 5)
                    self.assertTrue(set(trial["groups"][group]) <= pools[group])
            self.assertEqual(len(result["summaries"]), 4)
            self.assertEqual(len(result["trial_metrics"]), 8)
            other = run_batch_experiment(method="grouped", repeats=2, group_model=basis, shock_pct=37.5, runtime=self.rt)
            self.assertEqual(result["trials"], other["trials"])
            self.assertEqual(other["magnitudes"], [37.5])
            self.assertTrue(all(r["magnitude"] == 37.5 for r in other["record_changes"]))
            for model in ("pca", "ae_500"):
                for group in ("high", "low"):
                    sets = [set((d["code"], d["quarter"]) for d in result["first_trial_details"]
                                if d["model"] == model and d["group"] == group and d["magnitude"] == m)
                            for m in result["magnitudes"]]
                    self.assertTrue(all(s == sets[0] for s in sets))

    def test_zero_shock_is_identity(self):
        result = run_batch_experiment(method="grouped", repeats=2, shock_pct=0, runtime=self.rt)
        for row in result["summaries"]:
            self.assertEqual(row["magnitude"], 0)
            self.assertEqual(row["hit_rate"], row["clean_hit_rate"])
            for field in ("mean_score_delta", "median_score_delta", "mean_rank_rise", "mean_new_entries", "mean_exits",
                          "score_increase_rate", "score_decrease_rate"):
                self.assertEqual(row[field], 0)

    def test_aggregation_and_denominators(self):
        result = run_batch_experiment(method="grouped", repeats=3, runtime=self.rt)
        for row in result["summaries"]:
            subset = [r for r in result["trial_metrics"] if all(r[k] == row[k] for k in ("model", "group", "magnitude"))]
            self.assertEqual(row["observations"], 15)
            self.assertAlmostEqual(row["hit_rate"], sum(r["hits"] for r in subset) / 15)
            self.assertAlmostEqual(row["mean_hits"], sum(r["hits"] for r in subset) / 3)
            self.assertAlmostEqual(row["mean_hits"] - row["mean_clean_hits"], row["mean_new_entries"] - row["mean_exits"])
            self.assertTrue(0 <= row["hit_rate"] <= 1)
            self.assertTrue(0 <= row["min_hits"] <= row["max_hits"] <= 5)

    def test_first_trial_matches_independent_raw_cash_flow_perturbation(self):
        result = run_batch_experiment(repeats=1, shock_pct=20, runtime=self.rt)
        frame = self.rt.panel_df[self.rt.panel_df["year"] == 2025].sort_values([models.QUARTER_COL, models.CODE_COL]).reset_index(drop=True)
        labels = set(result["trials"][0]["groups"]["all"])
        selected = [i for i, r in frame.iterrows() if f"{r[models.CODE_COL]}/{r[models.QUARTER_COL]}" in labels]
        modified = frame.copy()
        modified.loc[selected, OCF_COL] -= .2 * modified.loc[selected, REV_COL]
        modified["accrual_ratio"] = (modified[NP_COL] - modified[OCF_COL]) / modified[REV_COL]
        gaps = modified[BASE_FEATURES].to_numpy() - frame[PEER_MED_FEATURES].to_numpy()
        scaled = self.rt.scaler.transform(gaps)
        for key in ("pca", "ae_500"):
            values = self.rt._score_matrix(key, scaled).mean(axis=1)
            ranks = np.empty(80, dtype=int)
            ranks[np.argsort(-values, kind="stable")] = np.arange(1, 81)
            for detail in result["first_trial_details"]:
                if detail["model"] == key:
                    i = next(i for i, r in frame.iterrows() if r[models.CODE_COL] == detail["code"] and r[models.QUARTER_COL] == detail["quarter"])
                    self.assertAlmostEqual(detail["after_score"], values[i], places=7)
                    self.assertEqual(detail["after_rank"], ranks[i])

    def test_median_and_decrease_rate_use_all_individual_occurrences(self):
        result = run_batch_experiment(method="grouped", repeats=3, runtime=self.rt)
        self.assertEqual(len(result["record_changes"]), 60)
        self.assertEqual(len(result["first_trial_details"]), 20)
        for summary in result["summaries"]:
            records = [r for r in result["record_changes"] if r["model"] == summary["model"] and r["group"] == summary["group"]]
            self.assertEqual(len(records), summary["observations"])
            deltas = sorted(r["after_score"] - r["before_score"] for r in records)
            self.assertAlmostEqual(summary["median_score_delta"], deltas[len(deltas)//2])
            self.assertAlmostEqual(summary["mean_score_delta"], sum(deltas)/len(deltas))
            decreases = sum(r["after_score"] - r["before_score"] < -1e-10 * (1 + abs(r["before_score"])) for r in records)
            self.assertAlmostEqual(summary["score_decrease_rate"], decreases / len(records))

    def test_each_model_has_its_own_distribution_figure_including_zero_shock(self):
        for method, shock in (("random", 20), ("grouped", 0), ("grouped", 25)):
            result = run_batch_experiment(method=method, repeats=1, shock_pct=shock, runtime=self.rt)
            charts = experiment_charts(result)
            self.assertEqual(set(charts), {"pca", "ae_500"})
            for image in charts.values():
                self.assertTrue(base64.b64decode(image).startswith(b'\x89PNG'))
            self.assertNotEqual(charts["pca"], charts["ae_500"])

    def test_runtime_data_scaler_and_weights_are_unchanged(self):
        frame = self.rt.panel_df.copy(deep=True)
        mean = self.rt.scaler.mean_.copy()
        weights = copy.deepcopy(self.rt.ae_models["ae_500"].state_dict())
        run_batch_experiment(method="grouped", repeats=2, runtime=self.rt)
        pd.testing.assert_frame_equal(frame, self.rt.panel_df)
        np.testing.assert_array_equal(mean, self.rt.scaler.mean_)
        for key, value in weights.items():
            self.assertTrue(torch.equal(value, self.rt.ae_models["ae_500"].state_dict()[key]))

    def test_reduced_anomaly_scores_are_counted_without_forcing_an_increase(self):
        result = run_batch_experiment(repeats=20, runtime=self.rt)
        self.assertTrue(any(row["score_decreases"] > 0 for row in result["trial_metrics"]))
        self.assertTrue(any(row["after_score"] < row["before_score"] for row in result["first_trial_details"]))

    def test_missing_ae_does_not_silently_compare_pca_with_itself(self):
        with patch.object(self.rt, "ae_models", {}):
            with self.assertRaisesRegex(ValueError, "权重未加载"):
                run_batch_experiment(runtime=self.rt)

    def test_invalid_inputs(self):
        for kwargs in ({"method": "bad"}, {"repeats": 0}, {"repeats": 101}, {"seed": -1},
                       {"shock_pct": float("nan")}, {"shock_pct": 81}, {"group_model": "bad"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                run_batch_experiment(runtime=self.rt, **kwargs)


if __name__ == "__main__":
    unittest.main()
