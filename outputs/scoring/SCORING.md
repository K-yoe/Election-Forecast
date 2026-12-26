# PRN Melaka 2026: forecast vs official result

Scored 15 Nov 2026 against the official SPR results as compiled in MECo commit
`9f2f7f3` ("Complete: Melaka SE-16"). The forecast's pinned MECo clone (`ffb0712`) was
not moved. Regenerate everything here with `scripts/06_score_results.py` (instructions in
its docstring). Tables: `scores.csv`, `seat_by_seat.csv`; full console output:
`score_output.txt`.

## 1. The result

| | Seats | Statewide share |
|---|---|---|
| MUAFAKAT | **24** (UMNO 18, MCA 2, MIC 1, PAS 2, Wawasan 1) | 63.2% |
| PH | **4** (all DAP: N.16, N.19, N.20, N.22) | 29.3% |
| BERSATU | 0 (7 seats contested) | 3.2% |
| BERSAMA | 0 (16 seats contested) | 3.9% |
| OTHER | 0 | 0.5% |

Turnout 71.77% (493,573 of 687,697), up from 65.85% in 2021. For reference, BN + PN
took 62.7% in 2021, so the pact's combined vote held almost exactly (+0.5 points)
while PH fell 6.5 points.

## 2. Which forecast is being scored

**The T13 freeze was never run.** There is no tag `v-forecast-2026-11-13` and
`outputs/forecast_frozen/` is empty, so neither version is formally frozen. Two
pre-election versions exist:

| | v1 | v2 |
|---|---|---|
| Where | commit `3cdb012`, pushed to GitHub 11 Nov | uncommitted working copy, files dated 11 Nov 17:24 |
| P(MUAFAKAT >= 15) | 99.5% | 92.9% |
| Verifiable by a third party | yes (GitHub push record) | no (local file times only) |

v2 added a shared statewide error and a BN-defection term after v1 was judged too
confident (see `docs/decisions.md`, 11 Nov). If the forecast is published, v1 is the one
whose timing can be proven; v2 should only be shown as a disclosed revision.

## 3. Scorecard

| Measure | v1 | v2 | Naive: 2021 BN+PN added, PH as 2021 | Naive: 2021 winner's camp holds |
|---|---|---|---|---|
| Seats called (of 28) | **28** | **28** | 28 | 27 |
| Expected MUAFAKAT seats (actual 24) | 23.1 | 22.1 | 24 | 23 |
| Most likely MUAFAKAT seat count | **24** | **24** | 24 | 23 |
| P(exactly 24) | 54% | 40% | - | - |
| Actual inside 80% seat interval | yes (21-25) | yes (17-25) | - | - |
| Brier (lower is better) | **0.018** | 0.031 | 0 (deterministic, all right) | 0.071 |
| Log loss | **0.050** | 0.098 | - | 0.247 |
| Mean P given to the actual winner | 95.6% | 91.1% | - | - |
| Majority log score, -ln P(MUAFAKAT >= 15) | **0.005** | 0.073 | - | - |
| MUAFAKAT share MAE, 24 seats PH contested (pts) | **3.35** | 4.27 | 3.80 | - |
| PH share MAE, same seats (pts) | **2.92** | 3.61 | 4.49 | - |
| Share cells inside their 80% interval | 92% | 96% | - | - |

What this says:

- **Both versions called every seat and put the most likely outcome at exactly 24-4.**
- **v1 scored better than v2 on every probabilistic measure.** The uncertainty added on
  11 Nov cost accuracy on this outcome. One election cannot show that v2's spread was
  wrong, but the share-interval coverage (92% and 96% against a nominal 80%) says the
  intervals were already somewhat too wide in v1, not too narrow.
- **A perfect 28 of 28 was not guaranteed.** Under v1's own probabilities it had a 25%
  chance (expected 1.2 misses); under v2, 6% (expected 2.5 misses). Getting all 28 is
  consistent with v1 and a little lucky for v2.
- **The naive arithmetic is a hard benchmark.** Simply adding 2021 BN and PN votes and
  holding PH at 2021 called all 28 seats too. The model's value over it is in the vote
  shares and probabilities: v1 beat it on both MUAFAKAT (3.35 vs 3.80 points) and PH
  (2.92 vs 4.49) shares. v2 did not beat it on MUAFAKAT share.

## 4. Statewide shares against the scenarios

From the pre-run scenario predictive check (median and 80% interval):

| Camp | Actual | base (v1) | consolidation (v1) | weak_transfer (v1) | abstention (v1) |
|---|---|---|---|---|---|
| MUAFAKAT | **63.2** | 62.0 (56.4-66.1) | 65.3 (61.8-68.4) | 48.6 (43.4-53.6) | 67.0 (59.3-73.2) |
| PH | **29.3** | 31.5 (28.1-35.3) | 29.9 (27.1-32.8) | 40.5 (37.4-44.0) | 27.1 (21.1-32.5) |
| BERSATU | **3.2** | 3.1 (2.1-5.0) | 1.7 (1.3-2.4) | 6.7 (4.5-9.7) | 3.0 (1.8-5.5) |
| BERSAMA | **3.9** | 2.5 (0.8-5.7) | 2.5 (0.8-5.4) | 2.8 (0.9-6.9) | 2.3 (0.8-5.4) |

The outcome sits between **base** and **consolidation**; **weak_transfer was clearly
wrong** (it put PH 11 points too high) and carried almost all of v2's non-majority risk.
By seat, the scenarios score: consolidation Brier 0.000, base 0.003, abstention 0.013,
weak_transfer 0.195 (v1).

## 5. Seat by seat

![MUAFAKAT share by seat](seat_shares_vs_actual.png)

![Seat distribution](seat_count_vs_actual.png)

The closest real contests and how sure the forecast was of the winner (v1 / v2):

| Seat | Winner | Margin | P(winner) v1 / v2 |
|---|---|---|---|
| N.12 Pantai Kundor | UMNO over BERSATU | 18.4 | 0.95 / 0.91 |
| N.08 Machap Jaya | MCA over PH | 19.6 | 0.99 / 0.88 |
| N.13 Paya Rumput | PAS over PH | 21.4 | 0.74 / 0.73 |
| N.16 Ayer Keroh | DAP over MUAFAKAT | 21.9 | 0.89 / 0.83 |
| N.19 Kesidang | DAP over MUAFAKAT | 25.5 | 0.95 / 0.91 |
| N.17 Bukit Katil | PAS over PH | 26.2 | 0.68 / 0.63 |

No seat was close in absolute terms: the narrowest margin was 18 points. The forecast's
"Lean" seats (N.13, N.17, N.24) were all won by the favourite by 21 to 42 points.

Largest vote-share misses (v2 median against actual):

| Seat | Miss | What happened |
|---|---|---|
| N.12 Pantai Kundor | MUAFAKAT 15 pts too high | BERSATU took 40.8% against a forecast 25.8%; PH did not stand, and the result is consistent with more of its 2021 vote (28.3%) going to BERSATU than the fixed 60% rule allowed |
| N.24 Bemban | BERSAMA 22.5% vs 6.8% | PH did not stand and BERSAMA, not BERSATU, inherited its vote (BERSATU 11.5% vs 24.1%) |
| N.21 Duyong | MUAFAKAT 12 pts too low | PH 25.0% against 37.4%: a much larger Malay-area PH drop than modelled |
| N.17 Bukit Katil | MUAFAKAT 10 pts too low | no transfer friction (see below) |
| N.10 Asahan | MUAFAKAT 10 pts too low | PH 18.0% against 28.1% |
| N.11 Sungai Udang | MUAFAKAT 9 pts too low | BERSATU 9.7% against 17.7% |

## 6. What the result says about each assumption

| Assumption | Forecast | What the result implies | Verdict |
|---|---|---|---|
| Pact voters add up (`lambda`, share of 2021 PN voters who back the pact) | base mean 0.70 | 0.73 to 0.84 in the three seats where both PH and BERSATU stood | about right, slightly low |
| Friction in PAS/Wawasan/Gerakan seats (`transfer_umno_to_pn`) | base mean 0.80 | MUAFAKAT share / 2021 BN+PN = 0.96 on average (0.83 to 1.05) | **too pessimistic**; the biggest systematic error in the transfer seats |
| Where PH's vote goes when PH does not stand | fixed BERSATU 60 / MUAFAKAT 10 / abstain 30 | varies by seat: mostly BERSATU in N.04 and N.12, mostly BERSAMA in N.24, little to either in N.11 | **wrong as one fixed rule**; seat-specific |
| BERSAMA | Beta mean 4%, same everywhere | average right (5.9% vs 5.7% where it stood), but 2.5 to 22.5% by seat | right on average, no seat-level skill |
| BERSATU | from lambda | 3.2% statewide vs 3.1% (base) | right |
| Turnout, relative to Malay | Chinese 0.85, Indian 0.80 (base) | ecological estimate Malay 78%, Chinese 59%, Indian 44%: ratios 0.75 and 0.57 | **non-Malay turnout lower than modelled**; the abstention scenario was partly right |
| Group swing | Malay +0.3 to the pact, Chinese and Indian about 0 | the pact's share barely moved in any group; PH lost in every group (largest in the Chinese and Indian vote, partly to BERSAMA and MCA/MIC) | PH's drop was spread wider than modelled |
| Shared statewide error (v2) | sd 7.5 points | statewide miss of the base scenario: MUAFAKAT +1.2, PH -2.2 points | not needed this time; one election cannot calibrate it |
| BN defection (v2) | mean 0.10 base, 0.25 weak_transfer | BN seats: MUAFAKAT share +0.1 points against 2021 BN+PN | no defection seen |
| Ethnic structure of the errors | - | seat error uncorrelated with Malay share (r = 0.02) | the group-support model did its job |

## 7. Verdict on 99.5% vs 92.9%

The outcome was the model's central case, and the version with less uncertainty (v1)
scored better on every measure. The 11 Nov revision was a reasonable worry at the time
(one backtest showed a 7.5-point statewide miss), but the evidence now points the other
way: the share intervals were already wider than needed, the transfer friction prior was
too pessimistic, and the weak_transfer scenario that carried the risk did not happen.

That does not prove 99.5% was right: a forecast that says 99.5% and one that says 93%
are both "right" when the favourite wins. What can be said is that this one result gives
no support for widening the uncertainty, and some evidence that parts of it were already
too wide. It also shows that the uncertainty structure should be set in advance, not
after seeing the headline number.

## 8. How to improve the model next time

Ranked by how much the evidence above says they matter.

1. **Learn the pact parameters from the same election cycle.** MECo holds complete 2026
   results for Johor (11 Jul, 56 seats) and Negeri Sembilan (1 Aug, 36 seats), both
   before the Melaka freeze. Both were already in the pinned MECo clone (`ffb0712`, 2 Nov)
   that this forecast used; `ingest.load_ballots` filters to Melaka, so 92 seats of
   same-cycle evidence sat in the repo unused.
   Fit `lambda`, the transfer friction and the group swings jointly across states
   (a hierarchical model with a state effect) instead of setting them by judgement. The
   two biggest misses here (friction 0.80 vs about 0.96, and PH's wider drop) are
   exactly what those elections would have taught.
2. **Make the absent-camp transfer seat-specific and uncertain.** Replace the fixed
   60/10/30 PH rule with a Dirichlet over destinations per seat, informed by who stands:
   incumbency, a defector candidate (Bemban's 2021 Bersatu winner now stood for
   Wawasan), and whether BERSAMA stands. This one rule caused the two largest misses.
3. **Model turnout by group explicitly.** Non-Malay turnout was 0.57 to 0.75 of Malay
   turnout, below every scenario except abstention. Estimate it from the 2026 NS and
   Johor elections and the 2022 general election, rather than as a scenario multiplier.
4. **Calibrate uncertainty on several backtests, not one.** Treat each 2026 state
   election as a backtest of the full pipeline (with only pre-election inputs), check
   80% interval coverage, and set the seat noise and any shared error from that. Here
   the intervals were too wide (92 to 96% coverage at a nominal 80%).
5. **Add the naive "coalition arithmetic" benchmark to the model ladder.** It called all
   28 seats. Any future model has to beat it on shares and probabilities to earn its
   complexity, and the gate should say so.
6. **Seat-level BERSAMA and candidate effects.** BERSAMA ranged from 2.5 to 22.5% across the 16 seats it contested; a flat
   4% has no seat skill. Candidate features (incumbent, local profile, party switch)
   would help BERSAMA, BERSATU and the transfer seats.
7. **Fix the process gaps.** Run the freeze (`scripts/05_freeze.py` was never written),
   commit the posterior draws so a fresh clone can rebuild the forecast, and pre-register
   the uncertainty structure, including any error term, before the first full run.
8. **Better inputs where available:** voter-roll ethnic composition instead of the
   census proxy (it overstates the Malay share of voters in mixed seats by 6 to 12
   points), and any Melaka-specific poll.

## 9. Sources

Official results: MECo (Thevesh Thevananthan, CC0),
https://github.com/Thevesh/paper-malaysian-election-corpus, commit `9f2f7f3`. Seat totals
cross-checked against press reports of the official count (BN 21, PN 3, PH 4; turnout
71.77%), e.g. https://www.nst.com.my/news/nation/2026/11/1577916/bn-pn-officially-win-24-seats-melaka-election-ph-takes-four
and https://lifenewsagency.com/melaka-election-full-official-results-bn-21-ph-4-pn-3/.
