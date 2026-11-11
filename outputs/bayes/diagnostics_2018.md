# Bayesian group-support model: diagnostics (T9) - fit on 2018

Fit on the 2018 Melaka state election (SE-14): 28 seats, 4 blocs, 3 voter groups.
Absent blocs are fitted only over the blocs that stood in each seat, with Y and mu
renormalised over them (`config/priors.yaml`, `likelihood.absent_bloc`).

## Run

- Sampling (config/priors.yaml): 1000 draws, 1000 tune, 4 chains, target_accept 0.9, seed 2026.
- Wall time: reused the saved trace, so the sampling time is not recorded here.
- Versions: python 3.12.10, pymc 5.28.5, arviz 0.23.4, pandas 3.1.1, numpy 2.5.4.

## PLAN T9 quality gate

| Condition | Threshold | Observed | Pass |
|---|---|---|---|
| R-hat | < 1.01 | max 1.0098 | yes |
| ESS bulk | > 400 | min 446 | yes |
| Divergences | < 1% | 0 of 4000 (0.00%) | yes |

## Prior predictive check (run before the fit)

Statewide bloc shares implied by the priors, weighted by each group's share of the
2018 electorate, against the real result.

|  | prior_5pct | prior_50pct | prior_95pct | width_90pct | actual_2018 | covered | width_ok |
|---|---|---|---|---|---|---|---|
| BN | 13.10 | 29.70 | 50.09 | 36.99 | 37.84 | True | True |
| PH | 20.73 | 34.33 | 54.49 | 33.76 | 51.11 | True | True |
| PN | 11.48 | 27.35 | 47.70 | 36.22 | 10.78 | False | True |
| OTHER | 0.53 | 4.13 | 17.48 | 16.95 | 0.28 | False | True |

All blocs covered: NO; no 90% interval wider than 50 points: yes.

## Posterior group support S, % (mean and 90% interval)

Each row is one voter group and sums to 100.

| Group | BN | PH | PN | OTHER |
|---|---|---|---|---|
| MALAY | 51.6 (49.1-54.0) | 31.2 (28.6-33.8) | 16.4 (14.5-18.1) | 0.8 (0.0-2.1) |
| CHINESE | 3.0 (0.5-6.8) | 92.0 (86.0-97.0) | 3.6 (0.3-8.9) | 1.4 (0.0-3.3) |
| INDIAN | 18.0 (4.2-36.1) | 68.0 (45.9-87.6) | 7.1 (0.4-19.0) | 6.9 (0.0-22.4) |

Dirichlet concentration kappa: mean 100.9 (90% 71.5 to 135.1).

## Posterior predictive check

Mean absolute error of the expected seat shares over the standing cells: 2.9 points.

Seats with an expected share more than 10 points from the result: N.02 (12.3 pts), N.06 (10.5 pts).

## Pareto k (ArviZ 0.23)

Threshold ArviZ prints (`good_k`): 0.7.

Seats above it: 0.
Seats above 0.7: 0.

## Seat residual SD for the simulator

sd(Y - E[mu]) over the standing cells, floored at 0.03: **0.0388**.

## Gate condition 2: systematic bias by ethnic mix

corr(Malay share, signed seat error) = +0.182; near 0 means no systematic bias.
