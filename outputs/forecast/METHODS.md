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

## Result

| Camp | Expected seats | P(reach 15 seats) |
|---|---|---|
| MUAFAKAT | 23.1 | 99.5% |
| PH | 4.6 | 0.2% |
| BERSATU | 0.3 | n/a |
| BERSAMA | 0.0 | n/a |
| OTHER | 0.0 | n/a |
| PH + BERSATU (post-election combination) | - | 0.3% |

P(no camp reaches 15): 0.3%.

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
- The intervals do not include model error: in the 2018 to 2021 backtest the
  expected seat error was about 12.5 seats, far wider than the 80% intervals here.

## Disclosure

This project was produced in a parliamentary office. That affiliation is disclosed
in any write-up, and the project is kept separate from office channels so it is
not read as an office or party position. The forecast is private until polls
close on 14 Nov 2026.
