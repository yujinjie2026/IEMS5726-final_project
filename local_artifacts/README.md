# Local Artifacts Workspace

This directory holds generated files, heavy model checkpoints, demonstration videos, and final ZIP packages that must **not** be directly packed into the Blackboard source code submission (per course rules, trained weights and demo videos are submitted separately / via public links).

## Subdirectories

- `models/`: Place trained model checkpoints here (e.g., `weights_100.pt`, `weights_500.pt`).
- `reports/`: Experiment markdown reports (`comparison.md`, `report_100.md`, `report_500.md`, `verified_cases_2025.md`), ranking/tuning CSVs (`rankings_100.csv`, `rankings_500.csv`, `tuning_results_2024.csv`), and audit JSON summaries.
- `figures/`: Generated matplotlib/seaborn figures for the project report (`fig01_*.png`, `fig02_*.png`, ...).
- `video/`: Recorded demonstration video (`GroupX.mp4` / `GroupX.m4a`, <= 10 minutes, > 50% live app demo) to upload directly to Blackboard `Content > Course Project`.
- `submission/`: Generated submission ZIP archive (`GroupXX_submission.zip`) containing only `source_code/` and `application/`.
