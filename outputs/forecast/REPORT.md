# PRN Melaka 2026 forecast: report

10,000 draws, seed 2026, 4 scenarios equally weighted.

## Majority probabilities

| Outcome | Probability |
|---|---|
| P(MUAFAKAT>=15) | 92.9% |
| P(PH>=15) | 4.1% |
| P(PH+BERSATU>=15) | 5.8% |
| P(no camp>=15) | 3.0% |

PH + BERSATU is a post-election combination, not a declared coalition.

**Conditional on the model.** The draws include a shared statewide error
(sd 7.5 points, the size of the 2018 to 2021 backtest's statewide miss) and
a BN-defection parameter. Both were added on 2026-11-11 after the first run
(99.5%) was judged too confident, and are not pre-registered; see
docs/decisions.md. They do not cover every way the model can be wrong: in
that backtest the expected seat counts were 12.5 seats away in total, about
6 seats misplaced, with 21 of 28 called correctly. The forecast starts from
each seat's 2021 result, so it largely restates the 2021 combined result for
the pact's parties plus the assumed changes. P(MUAFAKAT >= 15) by scenario:
base 98.9%, consolidation 99.6%, weak_transfer 74.0%, abstention 99.2%.

## Expected seats

| Camp | Expected |
|---|---|
| MUAFAKAT | 22.1 |
| PH | 5.5 |
| BERSATU | 0.4 |
| BERSAMA | 0.0 |
| OTHER | 0.0 |

## Per-scenario expected seats

| Scenario | MUAFAKAT | PH | Others |
|---|---|---|---|
| base | 23.2 | 4.8 | 0.1 |
| consolidation | 23.8 | 4.2 | 0.0 |
| weak_transfer | 17.2 | 9.2 | 1.6 |
| abstention | 24.2 | 3.7 | 0.1 |

## Ratings

- Safe: 13 seats
- Likely: 12 seats
- Lean: 3 seats

## Seats where one lambda may misstate the 2021 PN vote

In these two seats the 2021 PN vote was Bersatu's. The forecast applies
the same statewide lambda as everywhere else and reports them separately
rather than inventing a second unregistered assumption.

| Seat | P(MUAFAKAT) | P(PH) | P(BERSATU) |
|---|---|---|---|
| N.11 | 93.7% | 0.0% | 6.3% |
| N.24 | 76.9% | 0.0% | 22.8% |

## Seat table

| Seat | Stands | P(MUAFAKAT) | P(PH) | P(BERSATU) | P(BERSAMA) | P(OTHER) | Leader | Leader share, 80% interval | Rating |
|---|---|---|---|---|---|---|---|---|---|
| N.01 | MUAFAKAT PH BERSAMA | 95.9% | 4.1% | 0.0% | 0.0% | 0.0% | MUAFAKAT | 0.7 (0.5-0.8) | Safe |
| N.02 | MUAFAKAT PH | 99.8% | 0.2% | 0.0% | 0.0% | 0.0% | MUAFAKAT | 0.9 (0.7-1.0) | Safe |
| N.03 | MUAFAKAT PH | 99.5% | 0.5% | 0.0% | 0.0% | 0.0% | MUAFAKAT | 0.9 (0.7-1.0) | Safe |
| N.04 | MUAFAKAT BERSATU | 97.6% | 0.0% | 2.4% | 0.0% | 0.0% | MUAFAKAT | 0.8 (0.6-0.9) | Safe |
| N.05 | MUAFAKAT PH | 98.3% | 1.7% | 0.0% | 0.0% | 0.0% | MUAFAKAT | 0.8 (0.6-0.9) | Safe |
| N.06 | MUAFAKAT PH BERSAMA | 89.6% | 10.4% | 0.0% | 0.0% | 0.0% | MUAFAKAT | 0.6 (0.5-0.8) | Likely |
| N.07 | MUAFAKAT PH BERSAMA OTHER | 90.9% | 9.1% | 0.0% | 0.0% | 0.0% | MUAFAKAT | 0.6 (0.5-0.8) | Likely |
| N.08 | MUAFAKAT PH BERSAMA | 87.7% | 12.3% | 0.0% | 0.0% | 0.0% | MUAFAKAT | 0.6 (0.4-0.8) | Likely |
| N.09 | MUAFAKAT PH | 88.9% | 11.1% | 0.0% | 0.0% | 0.0% | MUAFAKAT | 0.7 (0.5-0.8) | Likely |
| N.10 | MUAFAKAT PH | 95.1% | 4.9% | 0.0% | 0.0% | 0.0% | MUAFAKAT | 0.7 (0.6-0.9) | Safe |
| N.11 | MUAFAKAT BERSATU BERSAMA | 93.7% | 0.0% | 6.3% | 0.0% | 0.0% | MUAFAKAT | 0.8 (0.5-0.9) | Likely |
| N.12 | MUAFAKAT BERSATU | 91.0% | 0.0% | 9.0% | 0.0% | 0.0% | MUAFAKAT | 0.7 (0.5-0.8) | Likely |
| N.13 | MUAFAKAT PH BERSAMA | 72.8% | 27.1% | 0.0% | 0.1% | 0.0% | MUAFAKAT | 0.6 (0.3-0.7) | Lean |
| N.14 | MUAFAKAT PH BERSATU BERSAMA | 89.3% | 9.0% | 1.7% | 0.0% | 0.0% | MUAFAKAT | 0.6 (0.4-0.8) | Likely |
| N.15 | MUAFAKAT PH BERSATU BERSAMA | 81.8% | 17.4% | 0.8% | 0.0% | 0.0% | MUAFAKAT | 0.5 (0.3-0.7) | Likely |
| N.16 | MUAFAKAT PH BERSATU BERSAMA | 16.5% | 83.5% | 0.0% | 0.0% | 0.0% | PH | 0.6 (0.4-0.8) | Likely |
| N.17 | MUAFAKAT PH BERSAMA OTHER | 62.6% | 37.4% | 0.0% | 0.0% | 0.0% | MUAFAKAT | 0.5 (0.2-0.7) | Lean |
| N.18 | MUAFAKAT PH | 97.9% | 2.1% | 0.0% | 0.0% | 0.0% | MUAFAKAT | 0.8 (0.6-0.9) | Safe |
| N.19 | MUAFAKAT PH BERSAMA | 8.9% | 91.1% | 0.0% | 0.0% | 0.0% | PH | 0.6 (0.5-0.8) | Likely |
| N.20 | MUAFAKAT PH BERSAMA | 1.6% | 98.4% | 0.0% | 0.0% | 0.0% | PH | 0.7 (0.6-0.9) | Safe |
| N.21 | MUAFAKAT PH | 85.2% | 14.8% | 0.0% | 0.0% | 0.0% | MUAFAKAT | 0.6 (0.5-0.8) | Likely |
| N.22 | MUAFAKAT PH BERSAMA | 1.0% | 99.0% | 0.0% | 0.0% | 0.0% | PH | 0.8 (0.6-0.9) | Safe |
| N.23 | MUAFAKAT PH BERSAMA | 94.8% | 5.2% | 0.0% | 0.0% | 0.0% | MUAFAKAT | 0.7 (0.5-0.8) | Likely |
| N.24 | MUAFAKAT BERSATU BERSAMA OTHER | 76.9% | 0.0% | 22.8% | 0.2% | 0.1% | MUAFAKAT | 0.6 (0.2-0.7) | Lean |
| N.25 | MUAFAKAT PH | 97.0% | 3.0% | 0.0% | 0.0% | 0.0% | MUAFAKAT | 0.7 (0.6-0.9) | Safe |
| N.26 | MUAFAKAT PH BERSAMA | 99.1% | 0.9% | 0.0% | 0.0% | 0.0% | MUAFAKAT | 0.8 (0.6-0.9) | Safe |
| N.27 | MUAFAKAT PH | 96.5% | 3.5% | 0.0% | 0.0% | 0.0% | MUAFAKAT | 0.7 (0.6-0.9) | Safe |
| N.28 | MUAFAKAT PH OTHER | 98.4% | 1.6% | 0.0% | 0.0% | 0.0% | MUAFAKAT | 0.8 (0.6-0.9) | Safe |

## Assumption sensitivity

Tornado chart: `tornado.png`, base scenario. P(MUAFAKAT reaches 15) is 100.0% with every parameter at its median; moving one assumption at a time to its own 10th or 90th percentile (or switching scenario) takes it as low as 100.0%. The majority comes from combinations of assumptions, so the chart varies expected seats; largest swings:

- scenario: weak_transfer: 19.3 seats (point estimate)
- statewide_error: 24.5 to 22.1 seats
- transfer_umno_to_pn: 23.5 to 24.0 seats
- scenario: abstention: 24.3 seats (point estimate)
- delta_malay: 23.6 to 24.0 seats

See METHODS.md for data, model, priors, scenario weights and limitations.
