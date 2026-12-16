# Application — Unsupervised Financial Risk Indicator Detection for A-Share Power Generation Companies

## 1. System Architecture

1. **Data & Storage Layer (`backend/db.py`)**: Embedded SQLite (`instance/financial_panel.db`) seeded from `source_code/data/A股发电企业季度财务数据_2018-2025.csv` and `source_code/data/verified_cases_2025.json`.
2. **Model & Visualization Layer (`backend/model_service.py`, `backend/perturbation_experiments.py`)**: Loads `local_artifacts/models/weights_500.pt` and `weights_100.pt` alongside the PCA baseline and `StandardScaler` (falls back to PCA if weights are absent), scores the panel, and renders charts on demand.
3. **Web & API Layer (`backend/app.py`, `templates/`, `static/`)**:
   - `GET /`: Quarterly/annual rankings and annual heatmap.
   - `GET /company/{stock_code}`: Company indicators, official-filing notes, history chart, and peer boxplot.
   - `GET/POST /simulate`: Single-record cash-flow and revenue shock simulator.
   - `GET/POST /experiments`: Paired random-10 and grouped high/low cash-flow batch trials (`POST /api/experiments` JSON API supported).

## 2. Quick Start

```bash
python application/backend/app.py
```

Selects a free port (default `8080`), sets `MPLCONFIGDIR`, and opens the browser (pass `--no-browser` for headless use).

## 3. Regression Tests

```bash
python -m unittest discover -s application/tests -v
```
