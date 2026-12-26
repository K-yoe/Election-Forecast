# Bayesian group-support model: diagnostics (T9) - fit on 2021

Fit on the 2021 Melaka state election (SE-15): 28 seats, 4 blocs, 3 voter groups.
Absent blocs are fitted only over the blocs that stood in each seat, with Y and mu
renormalised over them (`config/priors.yaml`, `likelihood.absent_bloc`).

## Run

- Sampling (config/priors.yaml): 1000 draws, 1000 tune, 4 chains, target_accept 0.9, seed 2026.
- Wall time: reused the saved trace, so the sampling time is not recorded here.
- Versions: python 3.12.10, pymc 5.28.5, arviz 0.23.4, pandas 3.1.1, numpy 2.5.4.

## PLAN T9 quality gate

| Condition | Threshold | Observed | Pass |
|---|---|---|---|
| R-hat | < 1.01 | max 1.0017 | yes |
| ESS bulk | > 400 | min 1031 | yes |
| Divergences | < 1% | 0 of 4000 (0.00%) | yes |

## Prior predictive check (run before the fit)

Statewide bloc shares implied by the priors, weighted by each group's share of the
2021 electorate, against the real result.

|  | prior_5pct | prior_50pct | prior_95pct | width_90pct | actual_2021 | covered | width_ok |
|---|---|---|---|---|---|---|---|
| BN | 13.11 | 29.88 | 50.53 | 37.42 | 38.39 | True | True |
| PH | 20.17 | 33.79 | 54.23 | 34.06 | 35.80 | True | True |
| PN | 11.53 | 27.64 | 48.28 | 36.76 | 24.31 | True | True |
| OTHER | 0.53 | 4.09 | 17.66 | 17.13 | 1.49 | True | True |

All blocs covered: yes; no 90% interval wider than 50 points: yes.

## Posterior group support S, % (mean and 90% interval)

Each row is one voter group and sums to 100.

| Group | BN | PH | PN | OTHER |
|---|---|---|---|---|
| MALAY | 53.3 (50.0-56.7) | 11.8 (9.0-14.7) | 32.9 (30.1-35.6) | 2.0 (0.7-3.4) |
| CHINESE | 2.9 (0.4-7.0) | 93.6 (88.1-97.9) | 1.7 (0.1-4.7) | 1.8 (0.0-5.3) |
| INDIAN | 22.6 (5.3-44.4) | 57.3 (33.0-79.1) | 7.9 (0.4-22.4) | 12.2 (0.4-27.1) |

Dirichlet concentration kappa: mean 48.4 (90% 35.5 to 62.6).

## Posterior predictive check

Mean absolute error of the expected seat shares over the standing cells: 4.5 points.

Seats with an expected share more than 10 points from the result: N.02 (13.1 pts), N.04 (14.8 pts), N.10 (12.9 pts), N.11 (14.6 pts), N.19 (12.1 pts), N.20 (15.1 pts), N.26 (11.1 pts), N.27 (11.6 pts).

## Pareto k (ArviZ 0.23)

Threshold ArviZ prints (`good_k`): 0.7.

Seats above it: 0.
Seats above 0.7: 0.

## Seat residual SD for the simulator

sd(Y - E[mu]) over the standing cells, floored at 0.03: **0.0606**.

## Gate condition 2: systematic bias by ethnic mix

corr(Malay share, signed seat error) = -0.129; near 0 means no systematic bias.
