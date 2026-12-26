# PRN Melaka 2026 seat forecast: methods

A probabilistic forecast of Melaka's 28 state seats for polling day 14 Nov 2026.
It reports probabilities and intervals, never a claim that a camp will win.

## Data

- Election results: Malaysian Election Corpus (MECo), CC0, pinned at commit
  `ffb0712`. Melaka state elections SE-13 to SE-16.
- Seat demographics: DOSM Census 2020 by DUN for 25 seats, plus Q4 2024 voter-roll
  figures for N.14, N.15 and N.16. Census figures are a proxy for the roll.

## Model

Group support S (3 voter groups x 4 2021 blocs) is estimated by a Bayesian
Dirichlet model fitted on 2021 seat shares, with absent blocs excluded from the
likelihood. The 2026 simulation remaps those blocs to the five 2026 camps
through a scenario lambda, applies group swings on a log-ratio scale, adds seat
noise, transfers the share of camps that did not stand, and adds BERSAMA as its
own layer.

- Sampling: 1000 draws, 1000 tune,
  4 chains, seed 2026.
- Simulation: 10,000 draws, seed 2026, seat noise sigma
  0.0606.
- Scenario mixture weights: base 0.25, consolidation 0.25, weak_transfer 0.25, abstention 0.25.

## Priors

Dirichlet concentrations on each group's support over [BN, PH, PN, OTHER]:

| Group | alpha |
|---|---|
| MALAY | [3.0, 2.0, 3.0, 0.5] |
| CHINESE | [1.5, 6.0, 1.0, 0.5] |
| INDIAN | [2.0, 3.0, 1.0, 0.5] |

## Scenario parameters (medians)

| Parameter | base | consolidation | weak_transfer | abstention |
|---|---|---|---|---|
| lambda | 0.712 | 0.926 | 0.503 | 0.712 |
| transfer_umno_to_pn | 0.821 | 0.926 | 0.287 | 0.821 |
| delta_malay | 0.297 | 0.546 | -0.103 | 0.197 |
| delta_chinese | 0.001 | -0.101 | 0.101 | -0.099 |
| delta_indian | 0.095 | 0.103 | 0.095 | 0.045 |
| delta_bersatu_malay | -0.298 | -0.499 | 0.002 | -0.298 |
| turnout_chinese | 0.862 | 0.964 | 0.964 | 0.497 |
| turnout_indian | 0.811 | 0.861 | 0.911 | 0.497 |
| bersama_share | 0.034 | 0.034 | 0.034 | 0.034 |
| bersama_from_ph | 0.607 | 0.608 | 0.498 | 0.607 |
| bn_defection | 0.083 | 0.036 | 0.233 | 0.083 |
| statewide_error | 0.001 | -0.000 | 0.002 | 0.001 |

Independent variables in the seat table are point probabilities per camp;
the 80% interval is that camp's own share interval, not a joint region, so a
seat's camp intervals need not add up.

## Model selection

The Bayesian rung was selected by the pre-registered T10 gate, not because it
is clearly better. At the registered settings it passed condition 3 by 0.0019
Brier with the better calibration, but that margin is inside the simulation
noise: the comparison changes sign with the draw count and the seed, and the
rung-3 score does not depend on the estimated group support under the
registered single-group swing. Rungs 3 and 4 are therefore indistinguishable
on the one Melaka backtest, and either produces an essentially identical
forecast. See docs/decisions.md for the two errata.

## Result

| Camp | Expected seats | P(reach 15 seats) |
|---|---|---|
| MUAFAKAT | 22.1 | 92.9% |
| PH | 5.5 | 4.1% |
| BERSATU | 0.4 | n/a |
| BERSAMA | 0.0 | n/a |
| OTHER | 0.0 | n/a |
| PH + BERSATU (post-election combination) | - | 5.8% |

P(no camp reaches 15): 3.0%.

## Limitations

- Small sample: about 56 boundary-consistent seat results across three different
  coalition systems. One Melaka backtest only.
- Seat demographics are mostly census proxies, and the census overstates the Malay
  share of voters in mixed seats by 6 to 12 points against the three roll figures.
- Ecological inference overstates how sharply groups split; Indian estimates are
  weakly identified (about 5.7% of voters).
- 2021 was a low-turnout election before Undi18 and automatic registration; the
  electorate has grown about 39%.
- No Melaka-specific opinion poll. The scenario parameters carry the forecast and
  the tornado chart shows which assumptions matter.
- Model error is only partly included. Since 2026-11-11 the draws carry a shared
  statewide error (sd 7.5 points, the 2018 to 2021 backtest's statewide miss) and
  a BN-defection parameter, added after the first run was judged too confident
  and not pre-registered. In that backtest the expected seat counts were 12.5
  seats away in total (about 6 seats misplaced, 21 of 28 called correctly).

## Disclosure

This project was produced in a parliamentary office. That affiliation is disclosed
in any write-up, and the project is kept separate from office channels so it is
not read as an office or party position. The forecast is private until polls
close on 14 Nov 2026.
