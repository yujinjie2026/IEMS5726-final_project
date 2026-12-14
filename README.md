# PowerFin-AE: Unsupervised Financial Anomaly Screening for A-Share Power Generation Companies

> **CUHK IERG4320 / IEMS5726A (2026–27 Term 1) Course Project**  
> **Deadline**: Thursday, Dec 17, 2026  
> **Subtitle**: 基于自编码器与 PCA 基线的 A 股发电企业季度财报异常复核与现金流扰动模拟系统

---

## 1. Repository & Submission Structure

Per the Project Instructions, the Blackboard ZIP submission must contain **only** `source_code/` and `application/`, excluding trained model weights and demonstration videos.

```text
IEMS5726 final project/
├── README.md
├── .gitignore
├── start_app.command                              # One-click macOS/shell app launcher
├── source_code/                                   # [PACKED] Data science pipeline
│   ├── README.md
│   ├── requirements.txt
│   ├── data/
│   │   ├── A股发电企业季度财务数据_2018-2025.csv     # Reconciled 13-col quarterly panel (640 rows)
│   │   └── verified_cases_2025.json               # 9 verified 2025 Top-5 filing provenances
│   └── src/
│       ├── config.py
│       ├── data_audit.py
│       ├── fetch_net_profit.py
│       ├── features.py
│       ├── experiment.py                          # 2024 tuning, AE-100/500 & PCA evaluation
│       └── visualize.py                           # 8 report figures & reusable web chart builders
├── application/                                   # [PACKED] FastAPI + Jinja2 web application
│   ├── README.md
│   ├── requirements.txt
│   ├── MODEL_LINK.md                              # Public download links & SHA-256 for trained weights
│   ├── backend/
│   │   ├── app.py                                 # FastAPI routes, Jinja2 pages & live PNG charts
│   │   ├── db.py                                  # SQLite schema & CSV/verified-case loader
│   │   ├── model_service.py                       # PyTorch AE-500/100 + PCA scoring & simulator
│   │   └── perturbation_experiments.py            # Paired random & grouped cash-flow batch trials
│   ├── templates/                                 # Jinja2 templates (base, index, company, simulate, experiments)
│   ├── static/                                    # Warm institutional CSS (styles.css)
│   └── tests/                                     # Regression unit tests (test_perturbation_experiments.py)
├── scripts/
│   └── pack_submission.py                         # Validates & builds compliant Blackboard ZIP
└── local_artifacts/                               # [NOT PACKED] Heavy weights, figures, reports, videos
    ├── README.md
    ├── models/                                    # weights_100.pt, weights_500.pt
    ├── reports/                                   # comparison.md, tuning_results_2024.csv, rankings, JSONs
    ├── figures/                                   # fig01–fig08 PNGs
    ├── video/
    └── submission/
```

---

## 2. Environment & Quick Commands

All Python scripts are verified with `/opt/anaconda3/bin/python` (Python 3.14, with `torch`, `fastapi`, `uvicorn`, `jinja2`, `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`, `scipy` installed).

### Data Audit & Experiments
```bash
/opt/anaconda3/bin/python source_code/src/data_audit.py
/opt/anaconda3/bin/python source_code/src/features.py
/opt/anaconda3/bin/python source_code/src/experiment.py
MPLCONFIGDIR=/tmp/mpl_iems5726 /opt/anaconda3/bin/python source_code/src/visualize.py
```

### Launch the Web Application (FastAPI + Jinja2)
```bash
./start_app.command
# Or run directly:
python application/backend/app.py
```
On macOS, you can also double-click `start_app.command` in Finder. It automatically selects a working Python interpreter and free port (default `8080`), sets `MPLCONFIGDIR`, and opens the browser once ready (pass `--no-browser` for headless/server use).

### Run Application Unit Tests
```bash
/opt/anaconda3/bin/python -m unittest discover -s application/tests -v
```

### Validate & Package Submission ZIP
```bash
# Dry-run check (lists included files and warnings without writing ZIP)
/opt/anaconda3/bin/python scripts/pack_submission.py --dry-run

# Build ZIP to local_artifacts/submission/GroupXX_submission.zip
/opt/anaconda3/bin/python scripts/pack_submission.py
```

---

## 3. Project Milestones & Remaining Checklist (Due Dec 17, 2026)

| Assessment Component | Weight | Current Status | Next Action |
| :--- | :---: | :--- | :--- |
| 1. Problem Definition | 10% | Complete | Finalize write-up in short report |
| 2.1 Data Collection & Preprocessing | 15% | Complete (640 × 13 panel + 9 verified 2025 filings) | Complete |
| 2.2 Data Modeling | 15% | Complete (`3→16→2→16→3` tuned on 2024 val, PCA baseline, 5-seed & perturbation runs) | Complete |
| 2.3 Data Visualization | 15% | Complete (`fig01`–`fig08` + live web charts & batch experiment boxplots) | Complete |
| 3. Deployment (Arch 10% + UI/UX 5%) | 15% | Complete (FastAPI + Jinja2 web app, `/simulate`, `/experiments`, 11/11 tests passing) | Confirm GitHub repo visibility is Public for weight links |
| 4. Challenges | 10% | Identified (restatements/scope shifts, capacity vs sensitivity trade-off, negative-to-normal offset) | Condense into <= 4 concise points in report |
| 5. Demonstration Video | 10% | Ready to record | Record <= 10 min MP4 (`GroupX.mp4`), >50% live app demo |
| 6. Source Code & Report Submission | 10% | Code & packager ready | Draft English report, single VeriGuide submission + signed receipt, export PDF & run `pack_submission.py` |
