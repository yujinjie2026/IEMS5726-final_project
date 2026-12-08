# Application — PowerFin-AE Interactive Screening Dashboard

## 1. System Architecture

1. **Data & Storage Layer (`backend/db.py`)**: SQLite (`instance/financial_panel.db`) initialized automatically from the finalized 13-column 640-row A-share power generation panel (`A股发电企业季度财务数据_2018-2025.csv`, `2018Q1–2025Q4`, 20 companies), storing core financials (including `net_profit` and `parent_net_profit`) and derived ratios (`debt_ratio`, `ocf_to_revenue`, `accrual_ratio`).
2. **Inference & API Layer (`backend/app.py`, `backend/model_service.py`)**: Flask REST API that detects trained Autoencoder checkpoints (`local_artifacts/models/weights_*.pt`) and experiment rankings (`local_artifacts/reports/rankings*.csv`). When AE weights are not yet imported locally, it serves a real **PCA baseline preview** (`StandardScaler` + `PCA` fitted on `2018–2024`) for 2025 anomaly screening and live cash-flow perturbation simulation, while transparently reporting `pending_model_import`.
3. **Frontend Layer (`frontend/`)**: Dependency-free HTML/CSS/JS dashboard with inline SVG charts and four interactive views (2025 Screening Rankings, Company Financial Explorer, Cash-Flow Perturbation Simulator, and Data Audit Notes).

## 2. Quick Start

```bash
/opt/anaconda3/bin/python backend/app.py --host 127.0.0.1 --port 5050
```
Open `http://127.0.0.1:5050` in your browser.

## 3. REST API Endpoints

- `GET /api/health`: Service status, DB record count, and AE weight/ranking availability.
- `GET /api/overview`: Industry-level KPIs and quarterly revenue/OCF aggregates (`2018Q1–2025Q4`).
- `GET /api/companies`: List of 20 power generation companies with `2025Q4` snapshot metrics.
- `GET /api/companies/<stock_code>`: 32-quarter time series and audit notes for one company.
- `GET /api/audit-notes?pending_only=1`: Reconciliation notes (`0` pending after full 640/640 verification).
- `GET /api/rankings`: 2025 anomaly screening rankings (80 company-quarters).
- `POST /api/simulate`: Interactive perturbation test (`stock_code`, `quarter`, `ocf_delta_pct`, `rev_delta_pct`).
