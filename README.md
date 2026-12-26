# PRN Melaka 2026 seat forecast

A probabilistic forecast of the 28 Melaka state assembly (DUN) seats for polling day, 14 November 2026. For each seat it estimates the probability that each camp wins, and from that the distribution of seats won and the probability that any camp reaches the 15-seat majority.

The full method and task list are in [docs/PLAN.md](docs/PLAN.md). Judgement calls, errata and review outcomes are logged in [docs/decisions.md](docs/decisions.md); a resumption summary is in [docs/PROJECT_MEMORY.md](docs/PROJECT_MEMORY.md). The forecast itself is [outputs/forecast/REPORT.md](outputs/forecast/REPORT.md) with [METHODS.md](outputs/forecast/METHODS.md).

## Result

BN won 21 seats, PN won 3 and PH won 4. The model groups BN and PN as MUAFAKAT, giving a **24-4 split**. Both forecast versions and the simple 2021 baseline correctly identified the winning bloc in all 28 seats.

### LinkedIn carousel results

The carousel uses **v2**, a revision committed after polling. Only [v1](https://github.com/K-yoe/Election-Forecast/commit/3cdb012) has a verifiable pre-election timestamp.

- **Vote shares.** Across 79 contested bloc-seat pairs, mean absolute error was **4.27 percentage points** for v2 and **6.58** for the baseline. That is a **35.1% reduction** using unrounded values. The baseline combines BN and PN's 2021 votes and adjusts for which blocs stood in 2026.
- **Seat totals.** BN and PN averaged **22.08 seats** across 10,000 simulations. They won exactly 24 in 3,987 runs. PH took the other four in 3,974 of those runs, making the full 24-4 split the most frequent outcome (39.74% of all runs).
- **Closest forecast call.** Bukit Katil had the lowest probability assigned to a winning bloc (62.64%). PAS won by 26.18 percentage points.

See the [seat probabilities](outputs/forecast/seat_table.csv), [simulated seat counts](outputs/forecast/seat_counts.parquet), [seat-level results](outputs/scoring/seat_by_seat.csv) and [model scores](outputs/scoring/scores.csv). The overall error is recorded in `share_mae_standing_pts`.

### Comparison by version

| | v1 | v2 | Naive: 2021 BN and PN votes added, PH as 2021 |
|---|---|---|---|
| Seats called (of 28) | 28 | 28 | 28 |
| P(MUAFAKAT >= 15) | 99.5% | 92.9% | - |
| Expected MUAFAKAT seats (actual 24) | 23.1 | 22.1 | 24 |
| Brier score (lower is better) | 0.018 | 0.031 | 0 |
| All contested bloc-seat pairs, MAE (points) | 3.80 | 4.27 | 6.58 |
| MUAFAKAT vote-share error, points | 3.35 | 4.27 | 3.80 |
| PH vote-share error, points | 2.92 | 3.61 | 4.49 |

The final two rows measure each bloc separately in the 24 seats PH contested. The overall row includes every bloc wherever it stood. The two v2 figures of 4.27 are equal after rounding.

- **v1** is commit `3cdb012`, pushed on 11 November 2026, three days before polling day.
- **v2** is a revision made later the same day, after v1 was judged too confident. It was not pre-registered and was committed only after the election, so its timing cannot be verified.
- This is one election. It does not show that the probabilities are well calibrated; the vote-share intervals were too wide (92% to 96% coverage at a nominal 80%).

The full comparison, the errors in the assumptions and the improvements for a next model are in [outputs/scoring/SCORING.md](outputs/scoring/SCORING.md).

## Status

- [x] Day 1: data foundation (T1 to T4)
- [x] Day 2: demographics, baselines, backtest (T5 to T7)
- [x] Day 3: Bayesian model and quality gate (T8 to T10). The Bayesian rung was selected by the pre-registered gate; note that the deciding margin is inside the simulation noise and the rung-3 score does not depend on the estimated group support under the registered swing (see the two errata in `docs/decisions.md`).
- [x] Day 4: simulator and report (T11, T12). Headline of the revised run (v2): MUAFAKAT 22.1 expected seats, PH 5.5, P(MUAFAKAT >= 15) = 92.9%, conditional on the model. The first run gave 99.5%; a shared statewide error and a BN-defection parameter were added after that run was judged too confident (`docs/decisions.md`).
- [ ] Freeze (T13): not done before the 13 November deadline. There is no tag or frozen output; the pushed v1 commit is the pre-election record.
- [x] Scoring against the official result (15 November), with `scripts/06_score_results.py`.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-lock.txt   # exact library versions used for the forecast
pip install -e ".[dev]"
git clone https://github.com/Thevesh/paper-malaysian-election-corpus data/raw/meco
git -C data/raw/meco checkout "$(cat data/raw/meco_commit.txt)"
python scripts/01_ingest.py
pytest -q
```

## Data

- **Malaysian Election Corpus (MECo)**, CC0, by Thevesh Thevananthan: https://github.com/Thevesh/paper-malaysian-election-corpus. The commit used is pinned in `data/raw/meco_commit.txt`. MECo is not stored in this repository; clone it as shown above.
- **Seat demographics** (`data/raw/demographics_manual.csv`): DOSM Census 2020 by DUN (Kawasanku, CC BY 4.0), taken from https://github.com/Thevesh/analysis-election-msia, with voter-roll figures for three seats as reported by The Vibes. `scripts/00_draft_demographics.py` rebuilds the census draft; it does not overwrite hand-entered figures unless forced.
- Files in `data/interim/` and `data/processed/` are generated by `scripts/01_ingest.py` and are not committed. The script stops if the MECo clone is not at the pinned commit.

## Camps

Five camps for 2026, each given the same neutral treatment in all outputs: `MUAFAKAT` (BN and PN candidates), `PH`, `BERSATU`, `BERSAMA` and `OTHER`. The rules are in `config/bloc_map.yaml`.

## Limitations and disclosure

- **Small sample.** About 56 boundary-consistent seat results across three different coalition systems, and only one Melaka backtest (2018 to 2021) shares today's boundaries. The backtest is a sanity check, not proof.
- **Ethnic composition is mostly a census proxy, not the voter roll.** The DOSM census covers citizens of all ages; only three seats carry voter-roll figures. The census overstates the Malay share of voters in mixed seats by 6 to 12 points against those three roll figures. Fast-growing seats such as Paya Rumput, where the electorate grew about 76% since 2021, are the most exposed.
- **Ecological inference overstates how sharply groups split.** The Chinese estimates come out near-total for PH, which is the known over-sharpening of this method; the Indian estimates are weakly identified at about 5.7% of voters and carry very wide intervals.
- **The electorate changed.** 2021 was a low-turnout election at 65.85% before Undi18 and automatic registration, and the electorate has grown about 39%. One set of group shares is used for every year.
- **No Melaka-specific opinion poll.** The scenario parameters carry the forecast, and the tornado chart in `outputs/forecast/tornado.png` shows how much each assumption matters. In this run the scenario choice dominated and no single parameter moved the majority probability.
- **Model error is only partly included.** The draws combine posterior uncertainty, scenario uncertainty, seat noise, a shared statewide error (sd 7.5 points, the size of the backtest's statewide miss) and a BN-defection parameter; the last two were added after the first run and are not pre-registered. They do not include every way the model can be wrong: in the 2018 to 2021 backtest the expected seat counts were 12.5 seats away in total (about 6 seats misplaced; 21 of 28 called correctly), which is far wider than the reported intervals. Treat the probabilities as conditional on the model.
- **Postal voters** (military and police) cluster in seats such as Sungai Udang.

**Disclosure.** This project was produced in a parliamentary office. That affiliation should be disclosed in any write-up and the project is kept separate from office channels so that it is not read as an office or party position. Every camp gets the same neutral treatment and the same presentation in all outputs.

**Publication timing.** The plan was to keep the forecast private until after polling day, because it was not established whether Malaysian law or SPR rules restrict publishing election forecasts during the campaign or on polling day.
