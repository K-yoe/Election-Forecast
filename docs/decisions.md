# Decision log

Every judgement call, with the date and the reason. Newest at the bottom.

| Date | Task | Decision | Reason |
|---|---|---|---|
| 2026-11-10 | Setup | Pinned MECo at commit `ffb0712b030dd7dab68e17d4c35b2ad3713584af` (2 Nov 2026). | Matches the commit the plan's data facts were checked against. Recorded in `data/raw/meco_commit.txt`. |
| 2026-11-10 | Setup | Installed PyMC 6.4.0 and ArviZ 1.3.0 (latest at install time). | The plan only requires `pymc>=5.16`. ArviZ 1.x reorganised its API; check `az.summary` and `az.loo` still behave as T9 expects before relying on them, and pin `arviz<1` if not. |
| 2026-11-10 | T1 | Generated parquet files in `data/interim/` and `data/processed/` are git-ignored. | They are rebuilt exactly from the pinned MECo commit by `scripts/01_ingest.py`, so committing them would only duplicate data. |
| 2026-11-10 | T1 | Paths to MECo and data folders are resolved from the project root, not the current directory. | Scripts and tests then work from any working directory. |
