# Application — PowerFin-AE (FastAPI + Jinja2)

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
