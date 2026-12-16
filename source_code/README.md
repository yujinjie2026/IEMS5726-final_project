# Source Code — Data Science Pipeline

Data science pipeline for **Unsupervised Financial Risk Indicator Detection for A-Share Power Generation Companies**.

## Contents

- `data/A股发电企业季度财务数据_2018-2025.csv`: Quarterly panel dataset (20 companies × 32 quarters, 2018Q1–2025Q4).
- `data/verified_cases_2025.json`: Official-filing provenance for the 2025 Top-5 candidates.
- `src/config.py`: Path resolution, feature definitions, and constants.
- `src/data_audit.py`: Panel completeness and numerical checks.
- `src/fetch_net_profit.py`: Eastmoney net profit retrieval and filing overrides.
- `src/features.py`: Panel validation, indicator computation, peer centering, and temporal splits.
- `src/experiment.py`: Hyperparameter tuning, PCA and PyTorch autoencoder training, stability checks, and perturbation runs.
- `src/visualize.py`: Report figure generation and web chart builders.

## Quick Run

```bash
/opt/anaconda3/bin/python source_code/src/data_audit.py
/opt/anaconda3/bin/python source_code/src/features.py
/opt/anaconda3/bin/python source_code/src/experiment.py
MPLCONFIGDIR=/tmp/mpl_iems5726 /opt/anaconda3/bin/python source_code/src/visualize.py
```
