# PowerFin-AE: Unsupervised Financial Anomaly Screening for A-Share Power Generation Companies

> **CUHK IERG4320 / IEMS5726A (2026–27 Term 1) Course Project**  
> **Deadline**: Thursday, Dec 17, 2026  
> **Subtitle**: 基于自编码器与 PCA 基线的 A 股发电企业季度财报异常复核与现金流扰动模拟系统

---

## 1. Repository & Submission Structure

Per the [Project Instructions](IERG4320-IEMS5726A_2026-27_ProjectInstructions.pdf), the ZIP submission must contain **only** `source_code/` and `application/`, excluding trained model weights and demonstration videos.

```text
IEMS5726 final project/
├── A股发电企业季度财务数据_2018-2025.csv           # Reconciled 13-col quarterly panel (640 rows)
├── IERG4320-IEMS5726A_2026-27_ProjectInstructions.pdf
├── IERG4320-IEMS5726A_GroupXXReport.docx          # Official report template
├── README.md
├── .gitignore
├── source_code/                                   # [PACKED] Data science pipeline
│   ├── README.md
│   ├── requirements.txt
│   ├── data/                                      # Self-contained CSV copy
│   └── src/
│       ├── config.py
│       ├── data_audit.py
│       ├── experiment.py                          # Integration entry for AE 100/500 & PCA
│       └── visualize.py                           # Exploratory & result visualizations
├── application/                                   # [PACKED] FastAPI + Jinja2 web application
│   ├── README.md
│   ├── requirements.txt
│   ├── MODEL_LINK.md                              # Public download link for trained weights
│   ├── backend/
│   │   ├── app.py                                 # FastAPI routes, Jinja2 & Matplotlib/Seaborn PNGs
│   │   ├── db.py                                  # SQLite schema & CSV/verified-case loader
│   │   └── model_service.py                       # PyTorch AE-500/100 + PCA scoring & simulator
│   ├── templates/                                 # Jinja2 HTML templates (index, company, simulate)
│   └── static/                                    # Stylesheet (styles.css)
├── scripts/
│   └── pack_submission.py                         # Validates & builds compliant ZIP
└── local_artifacts/                               # [NOT PACKED] Heavy weights, figures, reports, videos
    ├── models/
    ├── reports/
    ├── figures/
    ├── video/
    └── submission/
```

---

## 2. Environment & Quick Commands

All Python scripts are verified with `/opt/anaconda3/bin/python` (Python 3.14, with `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`, `plotly`, `flask`, `scipy` installed).

### Data Audit
```bash
/opt/anaconda3/bin/python source_code/src/data_audit.py
```

### Generate Exploratory Figures
```bash
MPLCONFIGDIR=/tmp/mpl_iems5726 /opt/anaconda3/bin/python source_code/src/visualize.py
```

### Check Model / Experiment Integration Status
```bash
/opt/anaconda3/bin/python source_code/src/experiment.py --check
```

### Launch the Web Application (FastAPI + Jinja2)
```bash
./start_app.command
# Or run directly:
python application/backend/app.py
```
On macOS, you can also double-click `start_app.command` in Finder. It automatically selects a working Python interpreter and free port (default `8080`), sets `MPLCONFIGDIR`, and opens the browser once ready (pass `--no-browser` for headless/server use).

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
| 1. Problem Definition | 10% | Scoped | Document Input/Output & use-case in report |
| 2.1 Data Collection & Preprocessing | 15% | Panel (640 rows, 20 firms, 13 cols) fully reconciled | Complete |
| 2.2 Data Modeling | 15% | 100/500-epoch AE & PCA experiments run externally | Integrate `experiment.py`, weights, and finalize model choice |
| 2.3 Data Visualization | 15% | Exploratory data figures ready | Add training curves & AE vs PCA ranking plots |
| 3. Deployment (Arch 10% + UI/UX 5%) | 15% | Full-stack app skeleton & PCA simulator ready | Connect AE weights, upload weights publicly, draw arch diagram |
| 4. Challenges | 10% | Identified (restatements, sensitivity trade-off) | Condense into <= 4 clear points in report |
| 5. Demonstration Video | 10% | Not started | Record <= 10 min MP4 (`GroupX.mp4`), >50% live app demo |
| 6. Source Code & Report Submission | 10% | Packager & template ready | Complete DOCX, single VeriGuide submission + receipt, export PDF & ZIP |
