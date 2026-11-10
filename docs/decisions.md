# Decision log

Every judgement call, with the date and the reason. Newest at the bottom.

| Date | Task | Decision | Reason |
|---|---|---|---|
| 2026-11-10 | Setup | Pinned MECo at commit `ffb0712b030dd7dab68e17d4c35b2ad3713584af` (2 Nov 2026). | Matches the commit the plan's data facts were checked against. Recorded in `data/raw/meco_commit.txt`. |
| 2026-11-10 | Setup | Pinned `pymc>=5.16,<6` and `arviz<1` (installed PyMC 5.28.5, ArviZ 0.23.4). | The plan's T8/T9 code uses the ArviZ 0.x API. Pinning only ArviZ was not enough: PyMC 6.4 returns an xarray DataTree, which ArviZ 0.x cannot read. A smoke test with the pinned pair returned InferenceData, and `az.summary`, `az.loo` and the divergence count all ran. Approved by the project owner. |
| 2026-11-10 | Setup | ArviZ 0.23 flags Pareto k above a sample-size-dependent threshold (0.62 in the smoke test), not the fixed 0.67 in T9. | Note for T9: report k values against the threshold ArviZ prints, and also list any above 0.7. |
| 2026-11-10 | T1 | Generated parquet files in `data/interim/` and `data/processed/` are git-ignored. | They are rebuilt exactly from the pinned MECo commit by `scripts/01_ingest.py`, so committing them would only duplicate data. Approved by the project owner. |
| 2026-11-10 | T1 | Work is committed locally on branch `day1-data-foundation` and pushed to `K-yoe/Election-Forecast` once GitHub access is fixed. | The build session could not reach the repository. Approved by the project owner. |
| 2026-11-10 | T1 | Paths to MECo and data folders are resolved from the project root, not the current directory. | Scripts and tests then work from any working directory. |
| 2026-11-10 | T2 | Added data checks beyond the plan: candidate votes sum exactly to `votes_valid` in SE-14 and SE-15 (0 mismatches), and vote and voter counts load as integers. | T4's "rows sum to 1" relies on the first. Approved by the project owner. |
