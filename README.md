# Unsupervised Financial Risk Indicator Detection for A-Share Power Generation Companies

> **CUHK IERG4320 / IEMS5726A (2026–27 Term 1) Course Project**  
> **Deadline**: Thursday, Dec 17, 2026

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
│   │   ├── A股发电企业季度财务数据_2018-2025.csv     # Quarterly panel (640 rows)
│   │   └── verified_cases_2025.json               # 2025 Top-5 filing provenance
│   └── src/
│       ├── config.py
│       ├── data_audit.py
│       ├── fetch_net_profit.py
│       ├── features.py
│       ├── experiment.py
│       └── visualize.py
├── application/                                   # [PACKED] FastAPI + Jinja2 web application
│   ├── README.md
│   ├── requirements.txt
│   ├── MODEL_LINK.md                              # Public download links & SHA-256 for trained weights
│   ├── backend/
│   │   ├── app.py
│   │   ├── db.py
│   │   ├── model_service.py
│   │   └── perturbation_experiments.py
│   ├── templates/
│   ├── static/
│   └── tests/
│       └── test_perturbation_experiments.py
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
