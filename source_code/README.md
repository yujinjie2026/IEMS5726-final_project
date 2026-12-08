# Source Code — Data Science Pipeline

This folder contains the reproducible data science pipeline for **PowerFin-AE** (strict panel validation, feature engineering, PCA + PyTorch Autoencoder modeling, controlled perturbation testing, and Matplotlib/Seaborn visualizations).

## Contents

- `data/A股发电企业季度财务数据_2018-2025.csv`: Self-contained copy of the finalized 13-column 2018Q1–2025Q4 panel dataset (20 A-share power generation firms × 32 quarters = 640 reconciled records).
- `src/config.py`: Path resolution, feature definitions, and experiment constants (`RANDOM_SEED = 42`, `TEST_YEAR = 2025`).
- `src/data_audit.py`: Verifies panel completeness, missing values, and core numerical distributions (`640/640` rows).
- `src/fetch_net_profit.py`: Eastmoney quarterly `NETPROFIT` / `PARENT_NETPROFIT` ingestion and official-filing reconciliation overrides.
- `src/features.py`: Strict panel invariants, 1-to-1 YoY alignment, 3 financial indicators (`营收同比`, `盈利现金差率`, `资产负债率同比变化`), leave-one-out peer medians across the other 19 peers, and temporal splits (`2018` baseline, `2019–2023` train, `2024` val, `2025` test).
- `src/experiment.py`: Trains PCA (`3→2→3`) and PyTorch `FinancialAutoencoder` (`3→8→2→8→3`, 100/500 epochs + 5-seed stability check + 20-seed `-20% * revenue` cash-flow perturbation trials); saves checkpoints and reports to `local_artifacts/`.
- `src/visualize.py`: Generates 7 report-ready Matplotlib + Seaborn figures (`fig01`–`fig07`) and exposes reusable chart builders for the web app.

## Quick Run

```bash
/opt/anaconda3/bin/python source_code/src/data_audit.py
/opt/anaconda3/bin/python source_code/src/features.py
/opt/anaconda3/bin/python source_code/src/experiment.py
MPLCONFIGDIR=/tmp/mpl_iems5726 /opt/anaconda3/bin/python source_code/src/visualize.py
```
