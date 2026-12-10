# Public exhibit snapshot

These CSVs and figures, and `retail_flow.pdf`, are aggregate outputs from the team's 2010–2025 run. The Pages job can rebuild the site using these files and the archive results already tracked in `reports/tick_pilot/` and `reports/weekly_imbalance/`. Source datasets and producer scripts are recorded for each table in the root ChartBook manifest.

To refresh the snapshot after a full data run, copy the files already named in this folder from the configured output directory (and `reports/retail_flow.pdf`, which `doit` compiles), review the changes, and rerun `python scripts/build_project_site.py --snapshot`. The full pipeline builds the site from its current outputs. The two TAQ-only robustness studies have separate reproduction commands in their reports.
