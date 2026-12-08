# Local Artifacts Workspace

This directory holds generated files, heavy model checkpoints, demonstration videos, and final ZIP packages that must **not** be directly packed into the Blackboard source code submission (per course rules, trained weights and demo videos are submitted separately / via public links).

## Subdirectories

- `models/`: Place trained model checkpoints here (e.g., `weights_100.pt`, `weights_500.pt`).
- `reports/`: Place experiment markdown reports (`report.md`, `report_500.md`), ranking CSVs (`rankings.csv`, `rankings_500.csv`), and audit JSON summaries here.
- `figures/`: Generated matplotlib/seaborn figures for the project report (`fig01_*.png`, `fig02_*.png`, ...).
- `video/`: Recorded demonstration video (`GroupX.mp4` / `GroupX.m4a`, <= 10 minutes, > 50% live app demo) to upload directly to Blackboard `Content > Course Project`.
- `submission/`: Generated submission ZIP archive (`GroupXX_submission.zip`) containing only `source_code/` and `application/`.
