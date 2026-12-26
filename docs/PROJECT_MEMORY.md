---
title: PRN Melaka 2026 seat forecast
type: project
status: active
phase: Days 1-4 done (T1-T12); T13 freeze outstanding
repo: https://github.com/K-yoe/election-forecast
branch: day3-bayes
head: 587167f
polling_day: 2026-11-14
freeze_deadline: 2026-11-13 23:59 MYT
created: 2026-11-10
updated: 2026-11-11
tags: [project, election-forecast, melaka, bayesian, pymc]
---

# PRN Melaka 2026 seat forecast

Everything known about this project as of **11 Nov 2026**, after Days 1-4. The repo
is the source of truth; this note summarises it. If they disagree, trust the repo
(`docs/decisions.md`, `git log`).

## 1. At a glance

- **Goal:** a probabilistic forecast of Melaka's 28 state seats for polling day,
  **Sat 14 Nov 2026**: P(win) per seat per camp, the seat distribution, and the
  chance of a 15-seat majority.
- **Freeze:** **Fri 13 Nov 2026, 23:59 MYT**, after which tag `v-forecast-2026-11-13`
  and change nothing.
- **Progress:**

| | Stage | State |
|---|---|---|
| ✅ | Day 1: data foundation (T1-T4) | Done, reviewed, pushed |
| ✅ | Day 2: demographics, baselines, backtest (T5-T7) | Done, reviewed, pushed |
| ✅ | Day 3: Bayesian model and quality gate (T8-T10) | Done; gate passed; reviewed; pushed |
| ✅ | Day 4: simulator and report (T11-T12) | Done; reviewed; pushed |
| ⬜ | T13: freeze, sha256, tag | **Outstanding - the owner runs it** |

- **Tests:** 213 passing. Run from the repository root:
  `.venv\Scripts\python.exe -m pytest -q` (Windows) or `.venv/bin/pytest -q`.
- **GitHub:** `main` still has only the Initial commit (`57a2a8c`). Work is on three
  pushed branches, no pull request, nothing merged.

## 2. Where everything lives

| Thing | Location |
|---|---|
| GitHub repo | `K-yoe/election-forecast` |
| Branch, Day 1 | `day1-data-foundation` at `abdaf46` |
| Branch, Day 2 | `day2-baselines` at `89adb04` |
| Branch, Days 3-4 (current) | `day3-bayes` at `587167f` |
| Working copy, this machine | `C:\Users\abang\Desktop\election forecast\repo` |
| MECo | `data/raw/meco/`, git-ignored, pinned `ffb0712` (`data/raw/meco_commit.txt`) |
| Decisions and errata | `docs/decisions.md` (the authoritative log) |
| Plan | `docs/PLAN.md` |
| Model diagnostics | `outputs/bayes/diagnostics.md`, `diagnostics_2018.md` |
| Gate | `outputs/backtest/bayes_gate.csv`, `bayes_gate_verdict.json`, `bayes_gate_sensitivity.csv` |
| Forecast | `outputs/forecast/REPORT.md`, `METHODS.md`, `seat_table.csv`, `majority.json`, histograms, tornado |

## 3. How to run it

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.venv\Scripts\python.exe -m pip install -e ".[dev]"
git clone https://github.com/Thevesh/paper-malaysian-election-corpus data/raw/meco
git -C data/raw/meco checkout (Get-Content data/raw/meco_commit.txt)
.venv\Scripts\python.exe scripts\01_ingest.py
.venv\Scripts\python.exe scripts\02_baselines.py
.venv\Scripts\python.exe scripts\03_fit_bayes.py main      # ~30 min; add --reuse to reuse trace.nc
.venv\Scripts\python.exe scripts\03_fit_bayes.py backtest   # ~40 min
.venv\Scripts\python.exe scripts\03_fit_bayes.py gate
.venv\Scripts\python.exe scripts\04_simulate.py --check             # PLAN 7.3, no seat output
.venv\Scripts\python.exe scripts\04_simulate.py --draws 10000 --seed 2026 --report
```

## 4. What the model says

**Group support (2021 fit, %):**

| Group | BN | PH | PN | OTHER |
|---|---|---|---|---|
| MALAY | 53.3 | 11.8 | 32.9 | 2.0 |
| CHINESE | 2.9 | 93.6 | 1.7 | 1.8 |
| INDIAN | 22.6 | 57.3 | 7.9 | 12.2 |

kappa 48.4; seat residual SD 0.0606; R-hat 1.0017, ESS bulk 1031, 0 divergences,
0 of 28 seats above ArviZ's Pareto-k threshold.

**Forecast (10,000 draws, seed 2026, four equally weighted scenarios):**
Revised 11 Nov after the first run (99.5%) was judged too confident: a shared
statewide error (Normal sd 0.075, from the backtest's 7.5-point statewide miss) and
`bn_defection` (share of 2021 BN voters not following to MUAFAKAT, skipped in the 5
PAS/Wawasan/Gerakan seats) were added - not pre-registered, see `docs/decisions.md`.
MUAFAKAT **22.1 expected seats**, PH 5.5, BERSATU 0.4;
**P(MUAFAKAT >= 15) = 92.9%**, P(PH >= 15) 4.1%, P(PH+BERSATU >= 15) 5.8%,
P(no camp >= 15) = 3.0%. P(MUAFAKAT >= 15) by scenario: base 98.9%, consolidation
99.6%, weak_transfer 74.0%, abstention 99.2%. Expected seats per scenario: base
23.2/4.8, consolidation 23.8/4.2, weak_transfer 17.2/9.2, abstention 24.2/3.7.
Ratings: 13 Safe, 12 Likely, 3 Lean. Closest seats: N.17 (63%), N.13 (73%),
N.24 (77%) - all transfer-party seats. First run, for the record: 23.1 seats, 99.5%.

**Tornado (base scenario):** the scenario choice dominates (weak_transfer, 4.6
seats), then the statewide error (2.3), the UMNO-to-PN transfer (0.5). One parameter
at a time still leaves P(MUAFAKAT >= 15) near 1 in base; the majority risk comes from
combinations, mostly in weak_transfer.

## 5. Decisions and errata worth knowing

Full log with dates and reasons: `docs/decisions.md`. The ones that change how the
result should be read:

- **Absent bloc rule:** the Dirichlet is fitted only over the blocs that stood,
  renormalising Y and mu. Without it kappa fell from about 57 to about 11 and the
  posterior was pulled toward blocs that did not stand.
- **Calibration:** the T10 tie-break is the Brier reliability term over
  seat x standing-bloc cells, 10 equal-width bins, lower is better.
- **Sampling budget:** 1000 draws / 1000 tune / target_accept 0.9, not the plan's
  2000/2000/0.95, because this host has no C++ compiler: measured 0.45 s per NUTS
  iteration. It passed ESS 1031 on 2021 but only 446 on 2018.
- **Erratum 1 - the gate verdict is noise.** Same code and seed, only the draw
  count changed: 2,000 draws passes (Brier 0.4297 vs 0.4316), 20,000 fails, 50,000
  passes; 2 of 10 seeds fail at the registered settings. Rungs 3 and 4 are
  indistinguishable on this backtest.
- **Erratum 2 - the gate's rung-3 score does not depend on the group support.**
  Under the registered single-group swing, `base + W @ (new - S)` collapses to an
  S-independent expression; perturbing NNLS S by 30% moves shares by under 2e-7.
  Testing whether S matters needs a swing over two or more groups, i.e. a new
  pre-registration.
- **Disclosure:** the reported intervals exclude model error. The 2018->2021
  backtest had expected seat counts 12.5 seats away in total - about 6 seats
  misplaced, 21 of 28 called correctly.

## 6. Reviews

Three independent reviewer agents on fresh contexts: Day 1-2 (during the earlier
session), Day 3, and Day 4, plus a whole-branch pass split across foundation,
modelling/evaluation and inference/forecast. No reviewer found a defect that
changes a forecast number; they found two Criticals in the gate/diagnostics code
(fixed), a leakage path (fixed), and the two errata above (recorded).

**Deliberately still open, before the freeze could care:**
- `trace.nc` is git-ignored and `run.json` carries only its sha256, so a frozen
  forecast is not regenerable from the repo without a ~1 hour refit. Committing the
  posterior draws (~0.4 MB) was attempted and reverted because the edit kept
  breaking the scenario-check path.
- `gate.own_sigma` and `also_report` config keys are parsed but not enforced.
- `seat_error` is an L1 sum that counts each misplaced seat twice (documented where
  quoted).
- Hard-coded constants remain outside `config/`: the 15-seat line, the transfer
  parties, the prior-predictive width threshold.
- The T2-T4 parquet writers are write-only; models recompute from the MECo clone.

## 7. Publication

Forecasts were not established to be legal to publish during the campaign or on
polling day under Malaysian law/SPR rules. The forecast therefore stays private in
the tagged commit and is published, with its hash, only after polls close on
14 Nov 2026. The parliamentary-office affiliation must be disclosed in any
write-up; the project is kept separate from office channels.

## 8. Next action: T13 freeze

```powershell
.venv\Scripts\python.exe scripts\04_simulate.py --draws 10000 --seed 2026 --report --out outputs/forecast_frozen
Get-FileHash outputs\forecast_frozen\* -Algorithm SHA256 | Out-File outputs\forecast_frozen\SHA256SUMS
git add -A; git commit -m "Frozen pre-election forecast"
git tag -a v-forecast-2026-11-13 -m "Frozen before polling 14 Nov 2026"
```

Then change nothing. On 14 Nov, record results only; score the frozen forecast from
15 Nov (Brier, log loss, seat error, and whether the actual seats fall inside the
80% intervals).

## 9. Environment notes (this machine)

- Windows, Python 3.12.10, `.venv` built with `uv` from `requirements-lock.txt`
  (PyMC 5.28.5, ArviZ 0.23.4, pandas 3.1.1, NumPy 2.5.4, pytest 9.2.0).
- **No C++ compiler**, so PyTensor runs in Python: about 0.45 s per NUTS iteration.
  PyMC chains run with `cores=1` because the sandbox blocks joblib's pipes.
- The two MCMC fits take about 30 and 40 minutes; both save `trace.nc` /
  `trace_2018.nc` before the diagnostics step, so a diagnostics bug does not lose
  the sampling.
