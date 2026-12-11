# Application-(FastAPI + Jinja2)

## 1. System Architecture

1. **Data & Storage Layer (`backend/db.py`)**: SQLite (`instance/financial_panel.db`) seeded automatically from `source_code/data/A股发电企业季度财务数据_2018-2025.csv` (640 rows × 13 cols) and `source_code/data/verified_cases_2025.json` (9 verified 2025 Top-5 filing provenances).
2. **Model & Visualization Layer (`backend/model_service.py`)**: Loads `local_artifacts/models/weights_500.pt` and `weights_100.pt` (`weights_only=True`) alongside `scikit-learn` PCA baseline and `StandardScaler` trained on `2019–2023`; falls back cleanly to PCA if checkpoints are not yet downloaded locally. Renders Matplotlib + Seaborn PNGs on demand (historical line chart, same-quarter peer boxplot, and company × quarter heatmap).
3. **Web & API Layer (`backend/app.py`, `templates/`, `static/`)**:
   - `GET /`: Quarter & Model selection form (`2025_ALL` or any single quarter `2019Q1–2025Q4`; `AE-500`, `AE-100`, or `PCA`), anomaly rankings table, 9 verified Top-5 badges, and live Seaborn Company × Quarter Heatmap.
   - `GET /company/{stock_code}`: Selected quarter 3-indicator vs 19-peer median cards, verified official filing provenance, live Matplotlib history line chart, and live Seaborn same-quarter peer boxplot.
   - `GET/POST /simulate`: Live `-20% * Revenue` operating cash flow perturbation test comparing PCA vs PyTorch AE-500 rank jumps.

## 2. Quick Start

```bash
python application/backend/app.py
```

The command automatically selects a free port (default `8080`), configures `MPLCONFIGDIR`, and opens the browser once the server is ready (pass `--no-browser` for headless/server use).

## 3. Batch cash-flow experiments

Open **批量实验** (`GET /experiments`) from the navigation bar or the single-record simulator. Both methods use the committed AE-500 checkpoint and the training-only PCA/scaler. No retraining is performed. The page identifies the model and checkpoint filename (`weights_500.pt`).

- **Random ten**: independently sample 10 distinct company-quarter records from the 80 test records without replacement in each trial. Default: 20 trials, seed 42, OCF reduced by 20% of the original revenue. The same ten records are used for both models. Records can recur in different trials.
- **Fixed high/low groups**: choose PCA or AE-500 as the grouping reference (default AE-500). Freeze the top 20 and bottom 20 records by clean score; the middle 40 remain in all ranking comparisons. In each trial, draw five from each group, then jointly perturb these ten at the user-selected reduction. Both methods test only one magnitude per run (0–80 pp, default 20). Keeping seed, repeats and grouping reference unchanged preserves samples across runs at different magnitudes. Groups mean high/low *model scores*, not verified abnormal/normal financial statements.

Cash-flow-rate reduction `s` means `OCF_after = OCF_before - (s/100) * revenue_before`; with revenue and net profit unchanged, `(net_profit - OCF)/revenue` increases by `s/100`. Clean leave-one-out peer medians, scaler and weights are held fixed. For each trial/magnitude, all 80 records are re-ranked together (ties broken by quarter/code order).

**Metrics:** Top-10 hit rate is the fraction of injected records in the post-shock annual Top 10. Its denominator is ten for the random method or five per group for the grouped method. Reported rates pool record-occurrences over trials, including repeats. The page also shows clean inclusion rates, hit-rate changes, mean new entries/exits per trial, score changes and rank rises (`clean_rank - after_rank`, positive means moving forward). New-entry rate divides new entries by injected record-occurrences outside the clean Top 10; exit rate divides exits by occurrences inside it. A zero denominator is shown as “—”. Score increase/decrease counts use tolerance `1e-10 * (1 + abs(clean_score))`.

This is a sensitivity experiment, not a true-anomaly recall estimate. A shock can reduce reconstruction error. Group membership depends on the selected reference model and is held identical across models; changing the reference changes the cohorts. Random Top-10 selection has expected inclusion 12.5%, but this reference does not apply to score-selected cohorts. MSE changes should be interpreted within each model rather than compared as calibrated anomaly probabilities.

`POST /api/experiments` accepts JSON, for example:

```json
{"method":"grouped","repeats":20,"seed":42,"group_model":"ae_500","shock_pct":20}
```

For both methods, `shock_pct` is the chosen reduction, including fractional pp values. Repeats are limited to 1–100 and reductions to 0–80 pp. The API returns summaries, each trial's metrics and sample labels, all per-record changes in `record_changes`, and the first trial's details. `median_score_delta` is the median of all selected record-occurrence deltas within each model/group, rather than the median of trial means. Score-decrease proportions use the same record-occurrence denominator and numerical tolerance as before.

PCA and AE-500 have separate figures and independent axes. Each figure contains per-record MSE/rank-change boxplots with all occurrence points, mean-versus-median MSE changes, and score-direction proportions (decrease/unchanged/increase). Boxplots show Q1–Q3 and the median; scatter includes every observation, including outliers. No points are trimmed from statistics. Repeated occurrences are not independent companies. Grouped records are jointly perturbed, so rank changes include competition between both groups. Charts and tables are rendered on `POST /experiments`.

Regression checks (no extra test dependency):

```bash
python -m unittest discover -s application/tests -v
```
