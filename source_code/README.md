# Source Code — Data Science Pipeline

This folder contains the reproducible data science pipeline for **PowerFin-AE** (strict panel validation, feature engineering, PCA + PyTorch Autoencoder modeling, controlled perturbation testing, and Matplotlib/Seaborn visualizations).

## Contents

- `data/A股发电企业季度财务数据_2018-2025.csv`: Self-contained copy of the finalized 13-column 2018Q1–2025Q4 panel dataset (20 A-share power generation firms × 32 quarters = 640 reconciled records).
- `data/verified_cases_2025.json`: 9 verified official-filing provenances for the deduplicated 2025 Top-5 candidates across PCA and AE-500.
- `src/config.py`: Path resolution, feature definitions, and experiment constants (`RANDOM_SEED = 42`, `TEST_YEAR = 2025`).
- `src/data_audit.py`: Verifies panel completeness, missing values, and core numerical distributions (`640/640` rows).
- `src/fetch_net_profit.py`: Eastmoney quarterly `NETPROFIT` / `PARENT_NETPROFIT` ingestion and official-filing reconciliation overrides.
- `src/features.py`: Strict panel invariants, 1-to-1 YoY alignment, 3 financial indicators (`营收同比`, `盈利现金差率`, `资产负债率同比变化`), leave-one-out peer medians across the other 19 peers, and temporal splits (`2018` baseline, `2019–2023` train, `2024` val, `2025` test).
- `src/experiment.py`: Runs zero-leakage 2024 validation grid search (12 configs × 3 seeds) selecting `3→16→2→16→3` (`lr=0.005`, `weight_decay=0.001`), trains 100/500-epoch AE (`seed=42`) and PCA baseline (`3→2→3`), runs 5-seed stability checks (`42..46`) and 20-seed `-20% * revenue` cash-flow perturbation trials, and saves checkpoints/reports to `local_artifacts/`.
- `src/visualize.py`: Generates 8 report-ready Matplotlib + Seaborn figures (`fig01`–`fig08`, including `fig08_hyperparam_tuning_2024.png`) and exposes reusable chart builders for the web app.

## Quick Run

```bash
/opt/anaconda3/bin/python source_code/src/data_audit.py
/opt/anaconda3/bin/python source_code/src/features.py
/opt/anaconda3/bin/python source_code/src/experiment.py
MPLCONFIGDIR=/tmp/mpl_iems5726 /opt/anaconda3/bin/python source_code/src/visualize.py
```
