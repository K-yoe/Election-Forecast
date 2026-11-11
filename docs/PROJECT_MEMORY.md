---
title: PRN Melaka 2026 seat forecast
type: project
status: active
phase: Day 2 done, Day 3 (T8-T10) next
repo: https://github.com/K-yoe/election-forecast
branch: day2-baselines
head: 58a2658
polling_day: 2026-11-14
freeze_deadline: 2026-11-13 23:59 MYT
created: 2026-11-10
updated: 2026-11-11
tags: [project, election-forecast, melaka, bayesian, pymc]
---

# PRN Melaka 2026 seat forecast

Everything known about this project as of **11 Nov 2026**, exported from the Claude Code session that built Days 1 and 2. The repo is the source of truth; this note summarises it. If they disagree, trust the repo (`docs/decisions.md`, `git log`).

## 1. At a glance

- **Goal:** a probabilistic forecast of Melaka's 28 state seats (DUN) for polling day, **Sat 14 Nov 2026**. For each seat it gives the probability each camp wins, and from that the seat distribution and the chance of a 15-seat majority.
- **Freeze:** **Fri 13 Nov 2026, 23:59 MYT**. After the tag `v-forecast-2026-11-13`, change nothing.
- **Plan:** `docs/PLAN.md` (Build Plan v2), tasks T1 to T13 over four days. Project rules are in `CLAUDE.md`.
- **Progress:**

| | Stage | State |
|---|---|---|
| ✅ | Day 1: data foundation (T1-T4) | Done, independently reviewed, fixes in, pushed |
| ✅ | Day 2: demographics, baselines, backtest (T5-T7) | Done, independently reviewed, fixes in, pushed |
| ⬜ | Day 3: Bayesian model and quality gate (T8-T10) | Not started; plan date Thu 12 Nov |
| ⬜ | Day 4: simulate, report, freeze (T11-T13) | Not started; plan date Fri 13 Nov |

- **Tests:** 136 passing (`.venv/bin/pytest -q`, run 11 Nov).
- **GitHub:** `main` still has only the Initial commit (`57a2a8c`). The work is on two pushed branches and has not been merged; no pull request is open.

## 2. Where everything lives

| Thing | Location |
|---|---|
| GitHub repo | `K-yoe/election-forecast` (https://github.com/K-yoe/election-forecast) |
| Branch, Day 1 | `day1-data-foundation` at `abdaf46` |
| Branch, Day 2 (stacked on Day 1) | `day2-baselines` at `58a2658`, the current working branch |
| Working copy in the cloud session | `/home/user/prn-melaka-forecast` |
| Plain clone of the GitHub repo (`main` only) | `/home/user/election-forecast` (holds this note) |
| Election data | MECo, cloned at `data/raw/meco/` (git-ignored), pinned at `ffb0712` |
| Decision log | `docs/decisions.md`: every judgement call, dated, with its reason |
| Assumptions | `config/bloc_map.yaml`, `config/demographics.yaml`, `config/backtest.yaml` |
| Backtest results | `outputs/backtest/baselines_2018_2021.csv` and `..._seats.csv` |

### Commits (oldest first)

| SHA | Date | What |
|---|---|---|
| `57a2a8c` | 10 Nov | Initial commit (on GitHub before the project; one-line README) |
| `51eebe3` | 10 Nov | T1: project skeleton |
| `9f4c8e3` | 10 Nov | T2: ingest MECo for Melaka SE-13 to SE-16 |
| `ffea06a` | 10 Nov | T3: 2026 line-up, camps and presence matrix |
| `c171f0e` | 10 Nov | T4: 2021 and 2018 bloc shares and remap to 2026 camps |
| `abdaf46` | 10 Nov | Day 1 review fixes |
| `61d41c1` | 10 Nov | T5: seat demographics from the 2020 census, with three roll figures |
| `7d26bd7` | 10 Nov | Pre-register the 2018 to 2021 backtest assumptions |
| `8c70ef3` | 10 Nov | T6: baseline models, rungs 0 to 3 |
| `8d9af68` | 10 Nov | T7: evaluation harness and the 2018 to 2021 baseline backtest |
| `d485dce` | 11 Nov | Day 2 review: a swing missing a bloc now raises |
| `77ebd66` | 11 Nov | Pre-register the T10 gate comparison |
| `58a2658` | 11 Nov | Day 2 review: T9-readiness fixes and a loader-level leakage test |

### Code map

| File | Does |
|---|---|
| `src/melaka/ingest.py` | Loads MECo for Melaka SE-13 to SE-16; `dun_code` from the seat label; MECo pin check; `WIN_RESULTS` |
| `src/melaka/config.py` | Cached reader for `config/*.yaml` |
| `src/melaka/lineup.py` | 2026 camps, incumbents, PH-Bersatu clash flag, presence matrix, config validation |
| `src/melaka/remap.py` | 2018/2021 bloc shares (raw and zero-adjusted), `bloc_presence`, `remap_to_2026(shares, lam)` |
| `src/melaka/demographics.py` | Loads and validates the seat demographics; `electorate_shares` gives W (28 x [MALAY, CHINESE, INDIAN]) |
| `src/melaka/baselines.py` | Rungs 0-3, NNLS group support, group swing, presence, win probabilities, `run_rungs` |
| `src/melaka/evaluate.py` | Brier, log loss, seat error, share MAE; `prediction_inputs`, `load_backtest`, `baseline_backtest` |
| `src/melaka/bayes.py`, `simulate.py`, `report.py` | Empty stubs for T8, T11, T12 |
| `scripts/00_draft_demographics.py` | Rebuilds the census draft of the demographics CSV (won't overwrite without `--force`) |
| `scripts/01_ingest.py` | Writes the interim and processed parquet files, prints the T3/T4 checks |
| `scripts/02_baselines.py` | Runs the backtest, writes `outputs/backtest/` |

## 3. How to run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-lock.txt
pip install -e ".[dev]"
git clone https://github.com/Thevesh/paper-malaysian-election-corpus data/raw/meco
git -C data/raw/meco checkout "$(cat data/raw/meco_commit.txt)"
python scripts/01_ingest.py
python scripts/02_baselines.py
pytest -q
```

Versions (in `requirements-lock.txt`): Python 3.13, PyMC 5.28.5, PyTensor 2.38.2, ArviZ 0.23.4, pandas 3.1.1, NumPy 2.5.4, SciPy 1.18.1, pyarrow 26.0.1, pytest 9.2.0. The cloud session used `uv` to build `.venv`.

## 4. Data

### MECo (election results)
- Malaysian Election Corpus, CC0, by Thevesh Thevananthan: https://github.com/Thevesh/paper-malaysian-election-corpus, pinned at commit `ffb0712` (2 Nov 2026). Ingest stops if the clone is at any other commit.
- Melaka state elections: SE-13 (2013, old 2003 boundaries), SE-14 (2018), SE-15 (2021), SE-16 (2026, 79 rows with `result == "pending"` and votes 0).
- Seat labels look like `"N.01 Kuala Linggi"`. Always join on the code (`N.01`), never on the name.
- Checked: in 2018 and 2021, candidate votes add up exactly to `votes_valid` in every seat.
- 2021 statewide: BN 38.4%, PH 35.8%, PN 24.3%, OTHER 1.5%. Seats won: BN 21, PH 5, PN 2.
- 2018 statewide: BN 37.8%, PH 51.1% (Bersatu inside PH), PAS 10.8%. Seats won: PH 15, BN 13.
- In 2018 and 2021, the bloc with the largest share is the actual winner in every seat.

### 2026 line-up (from MECo, authoritative)
- **Camps:** MUAFAKAT (BN + PN) 28 candidates, PH 24, BERSATU 7, BERSAMA 16, OTHER (PUTRA + independents) 4. No seat has two candidates from one camp.
- **No PH candidate:** N.04 Lendu, N.11 Sungai Udang, N.12 Pantai Kundor, N.24 Bemban. Bersatu stands in all four.
- **PH-Bersatu clash seats:** N.14 Kelebang, N.15 Pengkalan Batu, N.16 Ayer Keroh. That's 3, not the 4 reported by Malay Mail: Gadek (N.07) has DAP, BERSAMA, PUTRA and MIC candidates, no Bersatu.
- **Incumbents:** 18 of the 2021 winners stand again in the same seat (MUAFAKAT 13, PH 5).
- **Seat-mover and party-switcher:** the 2021 UMNO winner of N.13 Paya Rumput now stands in N.11 Sungai Udang. Bemban's (N.24) 2021 Bersatu winner now stands for Wawasan (MUAFAKAT).

### Seat demographics (`data/raw/demographics_manual.csv`)
- **25 seats:** DOSM Census 2020 by DUN (Kawasanku), citizens of all ages, `is_roll = False`. Taken from `github.com/Thevesh/analysis-election-msia` (`data/census_dun.csv`, commit `b20331b`). OpenDOSM's own `population_dun.csv` has no ethnicity.
- **3 seats with voter-roll figures** (`is_roll = True`, Q4 2024 roll, as quoted from The Vibes in the plan): N.14 Kelebang Malay about 69%, N.15 Pengkalan Batu about 65%, N.16 Ayer Keroh Malay 42.4% and Chinese 47.6%. The unpublished part of each split is the census split scaled to the remainder; each row's `notes` says so.
- **"Other" is left out** and Malay/Chinese/Indian are rescaled to 100 in each seat. This departs from the plan, which merges "other" into MALAY. Bandar Hilir (N.22) has 7.5% "other", and merging would lift its MALAY share from 18.1% to 25.6%.
- **Statewide, weighted by 2026 voters:** MALAY 70.1%, CHINESE 24.1%, INDIAN 5.7%. That's within 5 points of The Star's population figures (73.2 / 21.2 / 5.5 after rescaling).
- **Known bias:** the census overstates the Malay share of voters in mixed seats by 6 to 12 points against the three roll figures (Ayer Keroh: census 54.6% vs roll 42.4%). Correcting for age closes only 2 to 3 points. The rest is probably registration address versus where people live: Bandar Hilir has 1.39 voters per census citizen, Paya Rumput 0.54.
- **Least-Malay seats:** N.22 Bandar Hilir, N.20 Kota Laksamana, N.19 Kesidang, N.16 Ayer Keroh.

### Sources tried
- **Sinar Project, 2021 Melaka voter demographics** (`data.sinarproject.org`): the server returned 503 on every page, 10 and 11 Nov. Worth retrying before the freeze; if it has per-seat roll figures, swap them in and re-run.
- **The Star, 30 Oct seat guide:** readable, but it uses DOSM population figures, not the roll. Nothing new.

## 5. Decisions you approved

Full list with reasons: `docs/decisions.md`. The main ones:

**Setup and data**
- Pin MECo at `ffb0712`; ingest stops if the clone is at a different commit.
- Pin `pymc>=5.16,<6` and `arviz<1`, because the plan's T8/T9 code uses the ArviZ 0.x API. Pinning ArviZ alone broke sampling: PyMC 6 returns ArviZ 1.x's DataTree.
- Generated parquet in `data/interim/` and `data/processed/` is git-ignored and rebuilt by `scripts/01_ingest.py`. The two backtest result CSVs are committed.
- Camp and bloc rules live in `config/bloc_map.yaml`, each with a reason, and config typos stop the run with an error.
- 2018 blocs: Bersatu stays in PH; PAS (Gagasan Sejahtera) is the PN precursor.
- `is_incumbent` = same candidate won the same seat in 2021 (the seat-mover isn't flagged).
- Zero-free shares use 0.5 votes per bloc, saved for 2018 and 2021.

**Backtest (pre-registered at `7d26bd7`, before any backtest code)**
- **Advance swing guess:** a mechanical rule from 2018 data only. Bersatu's 2018 vote (7.77% of valid votes) moves from PH to PN; nothing else changes. The ethnic rung takes the whole swing from Malay voters.
- **Seat noise:** sigma 0.05, 2,000 draws, seed 2026.
- **Design:** blocs with no candidate get share 0 (from nomination lists, not results); statewide shares are weighted by 2018 valid votes; the ten swing seats are listed by code.
- **No retuning after seeing the results.**

**T10 gate (pre-registered at `77ebd66`, before any Bayesian code)**
- Rungs 3 and 4 are both scored through the simulator mechanism (T11 steps 4-6 without the 2026-only parts).
- The swing guess becomes a Malay group swing by matching the statewide move.
- The rungs are compared at a **common sigma of 0.05**, and each is also reported at its own sigma.
- This departs from PLAN T10, which compares rung 4 with the T7 rung-3 score.

**Workflow and git**
- Commits are on feature branches; push the branch only. No pull request unless asked, and nothing pushed to `main` directly.
- **No AI attribution lines** in commit messages (your git-sync rule). They were stripped from every commit.
- Commit author is "Claude <noreply@anthropic.com>" (left as is).

## 6. Results so far: 2018 to 2021 backtest

| Rung | Seats called (of 28) | Brier | Log loss | Seat error | Share MAE |
|---|---|---|---|---|---|
| 0 previous winner holds | 17 | 0.685 | 1.588 | 20.96 | 8.8 pts |
| 1 uniform swing | 21 | 0.435 | 0.882 | 12.88 | 5.5 pts |
| 2 proportional swing | 20 | 0.444 | 0.851 | 13.28 | 5.8 pts |
| 3 ethnic swing | 21 | **0.430** | 0.872 | **12.50** | **5.0 pts** |

- Expected BN seats: 12.5 / 16.5 / 15.6 / 16.6, against 21 actual.
- **All rungs under-call BN** because the advance guess moved 7.8 points from PH to PN, while the real move was about twice that (PH fell 15.3).
- **Rung 3 narrowly wins** on Brier, seat error and share MAE, and did so on all 20 seeds the reviewer tried. Rung 2 has the best log loss.
- **Correction:** the rung-3 score doesn't depend on the estimated group support. The plan's formula `base + W x group swing` never uses it. That's why the T10 gate was pre-registered to score through the simulator instead.
- **2018 group support (NNLS):** Malay BN 54 / PH 30 / PAS 16; Chinese PH 98; Indian PH 87. The Chinese figure is the over-sharp split ecological regression is known to produce.

## 7. Reviews

- **Day 1 review** (independent reviewer agent): ready with fixes, no critical issues. Fixed: config typos fail loudly; `won_uncontested` counts as a win; a seat with 0 valid votes raises; strict 1e-9 sum checks; MECo pin check; library lock file.
- **Day 2 review** (independent reviewer agent): ready with fixes, no critical issues. Confirmed: census transcription exact, the pre-registration came first, no leakage, results reproduce byte for byte.
  - Fixed: a swing that leaves out a bloc now raises (it used to give that bloc 17 seats); the T10 gate was pre-registered; T9 can add rung 4 to the same results table; several silent failure paths now raise; win probabilities don't depend on row order.
  - New leakage test: it scrambles 2021 votes and turnout and checks the predictions don't move. It fails when a leak is planted.

## 8. Open items, by when they bite

**Before or during Day 3 (T8-T10)**
- [ ] **Define the calibration measure in config before any fit.** The gate's tie-break needs it.
- [ ] **Decide how absent blocs enter the Dirichlet likelihood.** The zero-adjusted share turns "didn't stand" into "about 2e-5 support", which drags κ down: about 56.6 without the four no-PAS 2018 seats, 11.3 with them. Suggested: fit only over the blocs that stood in each seat, renormalising both Y and μ.
- [ ] **Add a 2018→2021 remap path** for the Bayesian backtest; `remap_to_2026` only maps to the 2026 camps.
- [ ] **Check Pareto k against the threshold ArviZ 0.23 prints** (about 0.62, depending on sample size), not the plan's fixed 0.67, and also list any above 0.7.
- [ ] **Reindex Y to `W.index`** before converting to arrays; W is sorted by `dun_code`.
- [ ] **Run the prior predictive check first** (plan Session 3 prompt).

**Day 4 (T11-T13)**
- [ ] **Review one statewide λ for N.24 Bemban and N.11 Sungai Udang.** The 2021 PN vote there was Bersatu's, and Bemban's Bersatu winner now stands for Wawasan.
- [ ] **Guard `remap_to_2026` against λ shapes that line up with seats instead of draws.** It also reads a `pd.Series` by position.
- [ ] **Keep BERSAMA out of the proportional swing** and add it as its own layer (T11 step 8).
- [ ] **Run the scenario predictive check before looking at seat output** (plan 7.3).
- [ ] **Write the README limitations:** census proxy, the Malay overstatement, one W for all years, small sample, no Melaka poll.
- [ ] **Disclosure and publication:** disclose the parliamentary-office affiliation in any write-up, and keep the forecast private until polls close (plan Section 11). Whether forecasts may be published during the campaign is unresolved.

**Deferred minors (low priority)**
- [ ] `is_roll` accepts any value ("no" or a blank cell becomes True).
- [ ] Demographics loading re-reads the full MECo stats file each time.
- [ ] Missing numeric tests of rungs 2 and 3 through `run_rungs`, and of presence in a different order from the shares.
- [ ] Document how share MAE (averages over absent-bloc cells) and seat error (counts each misallocated seat twice) are calculated, and score rung 4 the same way.
- [ ] SE-13 rows carry a `dun_code` but use the 2003 boundaries (N.08, N.15 and N.17 are different seats). Mark them before anything uses 2013.
- [ ] `seat_code` gives object dtype under pandas 3; `presence_matrix` only knows the 2026 camps; the ingest script reads each CSV twice.
- [ ] Cosmetic: one misplaced row in the decision log; `-0.0` in the printout.
- [ ] Retry the Sinar Project roll data.

## 9. Your working preferences

- **Decision checks:** ask questions to verify decisions, batched at the end of each task, before committing it.
- **Skills:** use the Superpowers skills for coding and everything else (plan execution, test first, debugging, verification).
- **Independent reviews:** run an independent reviewer agent at the end of each day's work, then fix critical and important findings with a failing test first. Bring minor findings to you.
- **Git:** push feature branches only, with no AI attribution lines in commits. No pull request unless asked; nothing pushed to `main`.

## 10. Environment notes (cloud session)

- **Cloud environment:** `election-forecast` (personal), created for this project. Allowed hosts: `storage.dosm.gov.my`, `data.sinarproject.org`, `www.thestar.com.my`, plus package registries.
- **Web fetching:** `curl` through the session proxy reaches those hosts. The WebFetch tool could not resolve them.
- **The cloud container is temporary.** Anything not pushed to GitHub can be lost. The session's worker restarted once during Day 2 with no loss.
- **A plugin safety hook blocks any command whose text contains `origin/main` together with a push**, even when it's not a push to `main`. Run pushes as separate commands.
- **Temporary data locations:**
  - The census source table: `/tmp/claude-0/-home-user/265f0b06-d349-50ba-8223-95ba3c7c3015/scratchpad/src/analysis-election-msia/data/census_dun.csv`.
  - OpenDOSM downloads: `/tmp/claude-0/-home-user/265f0b06-d349-50ba-8223-95ba3c7c3015/scratchpad/dosm/`.
  - Both can be rebuilt: clone `Thevesh/analysis-election-msia`, or download from `storage.dosm.gov.my/population/`.
- **Obsidian:** no vault is reachable from the cloud session. To write to it directly, share the vault folder via the Claude desktop app (Settings → Claude Code → Remote Control). This is not available to every account.

## 11. Next action

Start Day 3 in a session on this repo:

```text
Resume the PRN Melaka forecast in K-yoe/election-forecast; main is 57a2a8c (Initial commit only).
1. git fetch origin && git checkout day2-baselines; git branch --show-current must print day2-baselines
   and HEAD must be 58a2658 or later. Then create branch day3-bayes from it.
2. Set up: python3 -m venv .venv; pip install -r requirements-lock.txt; pip install -e ".[dev]";
   clone MECo into data/raw/meco and check out data/raw/meco_commit.txt; python scripts/01_ingest.py; pytest -q (136 pass).
3. Read docs/PLAN.md T8-T10, CLAUDE.md, docs/decisions.md (rows marked "Review at T8/T9", "T9", "T10")
   and config/backtest.yaml section gate.
4. First action: before any fit, add the calibration measure and the absent-bloc likelihood rule to config
   (ask the owner to confirm), then run the prior predictive check and show it before fitting.
Recommended model: opus. The Bayesian model and the gate decision carry the forecast.
```
