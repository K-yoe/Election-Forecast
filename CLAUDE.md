# PRN Melaka 2026 forecast

## Goal
Probabilistic forecast of the 28 Melaka DUN seats for polling day 14 Nov 2026.
Full plan: docs/PLAN.md. Follow its task order (T1..T13) and verify steps.

## Hard rules
- Freeze deadline: Fri 13 Nov 2026 23:59 MYT. After tag v-forecast-2026-11-13, change nothing.
- Join seats on dun_code (e.g. "N.01"), never on the seat name.
- MECo path: data/raw/meco/data/. Melaka 2026 rows: election == "SE-16" (pending).
- Camps: MUAFAKAT (BN+PN), PH, BERSATU, BERSAMA, OTHER.
- All assumptions live in config/*.yaml with a reason. Never hard-code a prior in code.
- Never use 2021 turnout or results of the target election as features (leakage).
- Logic goes in src/melaka/; notebooks are exploration only.
- Every task ends with its verify command passing. Add a pytest test for each module.
- Record every judgement call in docs/decisions.md with date and reason.
- Neutral naming and colours for all camps. No partisan wording in outputs.

## Commands
- Tests: pytest -q
- Ingest: python scripts/01_ingest.py
- Baselines + backtest: python scripts/02_baselines.py
- Bayesian fit: python scripts/03_fit_bayes.py
- Simulate: python scripts/04_simulate.py --seed 2026 --draws 10000
- Freeze: python scripts/05_freeze.py
