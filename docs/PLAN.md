# PRN Melaka 2026 Seat Forecast: Build Plan v2 (with Bayesian model)

**Version:** 2.0, 10 Nov 2026 &nbsp;|&nbsp; **Polling day:** Sat 14 Nov 2026 &nbsp;|&nbsp; **Forecast freeze:** Fri 13 Nov 2026, 23:59 MYT

This is an execution plan written for Claude Code. Each task has a goal, the files it touches, a specification or code skeleton, a verify command, and a "done when" check. Work through the tasks in order and do not skip the verify steps.

---

## 1. What we are building

**Output:** for each of Melaka's 28 DUN seats, the probability that each camp wins. From those, the distribution of seats won by each camp and the probability that any camp reaches the **15-seat majority**.

**Final forecast model:** ethnic-composition swing, with **group support estimated by a Bayesian model in PyMC**, pushed through a **Monte Carlo simulation** (10,000 runs) under four named scenarios.

**Fallback:** if the Bayesian model fails its quality gate by Thursday night (Section 9), freeze the plain ethnic-swing version with regression estimates instead. A forecast is still produced either way.

### 1.1 Why this design

- **Too little data for a classifier.** Only about 56 seat-results share today's boundaries (2018 and 2021). XGBoost-style "who won" models need far more rows.
- **The camps are new.** BN+PN together ("Muafakat Melaka") never existed in Melaka before. A model can't learn a team it has never seen. Vote shares *can* be regrouped into new camps; win/lose labels can't.
- **Vote share keeps the margin.** Serkam was won by 79 votes in 2021, Bandar Hilir by a landslide. A classifier treats both as "win".
- **Voters move as ethnic groups.** In Johor 2026, Malay support for BN rose from about 36.5% to 64.1% versus GE15 (Thevananthan & Ong, arXiv 2607.27864). Seats with different ethnic mixes react very differently to the same group swing.
- **Why Bayesian.** With only 28 seats, a plain regression gives one fragile number per group. A Bayesian model gives a *range*, lets us add outside knowledge through priors, and its posterior draws feed straight into the simulation, so the uncertainty in the forecast is honest.

### 1.2 The model ladder (how many models)

| # | Model | Role | Day |
|---|---|---|---|
| 0 | Previous winner holds | Benchmark | Wed |
| 1 | Uniform swing | Benchmark | Wed |
| 2 | Proportional swing | Benchmark | Wed |
| 3 | Ethnic swing, regression group support | Fallback forecast | Wed |
| **4** | **Ethnic swing, Bayesian group support + simulation** | **Main forecast** | **Thu** |

Rule: one forecast, plus benchmarks to prove it is worth using. A model is kept only if it beats the rung below it.

---

## 2. Verified facts about the data (checked 10 Nov 2026)

Source: **Malaysian Election Corpus (MECo)**, CC0, https://github.com/Thevesh/paper-malaysian-election-corpus (commit `ffb0712`, 2 Nov 2026).

**Files** in `data/`: `consol_ballots.csv`, `consol_stats.csv`, `lookup_dun_parlimen.csv`, `lookup_party.csv`, `lookup_party_succession.csv`, `lookup_coalition.csv`, `lookup_coalition_succession.csv`, `lookup_candidate.csv`, `lookup_dates.csv`. Parquet copies also exist (needs `pyarrow`).

**`consol_ballots` columns:** `date, election, state, seat, ballot_order, candidate_uid, name_on_ballot, name, sex, ethnicity, age, party_on_ballot, party_uid, party, coalition_uid, coalition, votes, votes_perc, rank, result`

**`consol_stats` columns:** `date, election, state, seat, voters_total, ballots_issued, ballots_not_returned, votes_rejected, votes_valid, majority, n_candidates, voter_turnout, majority_perc, votes_rejected_perc, ballots_not_returned_perc`

**Key facts:**

- `state == "Melaka"`. Seat format is `"N.01 Kuala Linggi"`; the seat code is the first token (`N.01`). Always join on the code, never the name.
- Melaka state elections: `SE-13` (2013-05-05), `SE-14` (2018-05-09), `SE-15` (2021-11-20), **`SE-16` (2026-11-14), 79 rows with `result == "pending"` and `votes == 0`**. These rows are the prediction set.
- `consol_stats` already has `voters_total` for each 2026 seat.
- **2026 line-up in MECo:** BN = UMNO 18, MCA 4, MIC 1. PN = PAS 2, WAWASAN 2, GERAKAN 1. PH = PKR 10, DAP 7, AMANAH 7. **BERSATU 7 is coded `coalition = "ALONE"`**, as are BERSAMA 16, PUTRA 1 and BEBAS (independent) 3.
- **2021 line-up:** BN (UMNO 20, MCA 7, MIC 1), PH (PKR 11, AMANAH 9, DAP 8), PN (BERSATU 15, PAS 8, GERAKAN 5), ALONE (BEBAS 22, PUTRA 5, IMAN 1). Winners: BN 21, PH 5, PN 2.
- **Confirmed from MECo:** camp counts MUAFAKAT 28, PH 24, BERSATU 7, BERSAMA 16, OTHER 4; no seat has two candidates from the same camp. **No PH candidate** in Lendu (N.04), Sungai Udang (N.11), Pantai Kundor (N.12) and Bemban (N.24); Bersatu stands in all four. **PH–Bersatu clash seats:** Kelebang (N.14), Pengkalan Batu (N.15), Ayer Keroh (N.16), so 3, not 4.
- **Johor SE-16 (2026-07-11) and Negeri Sembilan SE-16 (2026-08-01) results are complete** in MECo (Johor: BN 48, PH 8; NS: BN 18, PH 11, PN 7). Useful for post-election pooling.
- Boundaries: unchanged since the April 2018 redelineation, so 2018, 2021 and 2026 line up seat for seat. 2013 used 2003 boundaries; down-weight or drop it.

**Data gaps:**

- No ethnic composition of each seat's voter roll in MECo. You must assemble it (Task T5).
- No GE15 results broken down by DUN. Not needed for the fast track.

---

## 3. Camps and bloc mapping

### 3.1 The five 2026 camps

| Camp | Rule (applied to SE-16 rows) |
|---|---|
| `MUAFAKAT` | `coalition in {"BN","PN"}` |
| `PH` | `coalition == "PH"` |
| `BERSATU` | `party == "BERSATU"` |
| `BERSAMA` | `party == "BERSAMA"` |
| `OTHER` | everything else (PUTRA, BEBAS) |

### 3.2 The four 2021 blocs

`BN`, `PH`, `PN`, `OTHER` (everything with `coalition == "ALONE"`).

### 3.3 How 2021 blocs turn into 2026 camps

For each voter group *g* (Malay, Chinese, Indian):

- `MUAFAKAT = BN + λ · PN`
- `BERSATU_pool = (1 − λ) · PN`
- `PH = PH`
- `OTHER = OTHER`

**λ (lambda)** is the share of 2021 PN voters who now vote Muafakat (PAS base plus Bersatu voters who follow the pact). It is a scenario parameter, not learned from data.

### 3.4 Absent camps

Not every camp stands in every seat. When a camp is absent, its share is moved by a **transfer rule** in `config/scenarios.yaml`:

| Absent camp | Default transfer (assumption, review it) |
|---|---|
| `BERSATU` (21 seats) | 50% → MUAFAKAT, 20% → PH, 30% → abstain |
| `PH` (4 seats: Lendu, Sungai Udang, Pantai Kundor, Bemban, all with BERSATU standing) | 60% → BERSATU, 10% → MUAFAKAT, 30% → abstain |
| `OTHER` | spread proportionally over standing camps |

`BERSAMA` is added as a separate layer (Section 7.4) because it did not exist in 2021.

> **Rule:** every number in this section and in Section 7.3 is *your* assumption. Write it in `config/` with a one-line reason **before** you look at any seat output.

---

## 4. Repository layout

```
prn-melaka-forecast/
├── CLAUDE.md                    # project rules for Claude Code (Appendix A)
├── README.md                    # method, data licences, limitations, disclosure
├── pyproject.toml
├── docs/PLAN.md                 # this plan
├── data/
│   ├── raw/meco/                # git clone of MECo (pinned commit)
│   ├── raw/demographics_manual.csv
│   ├── interim/                 # results_long.parquet, seat_stats.parquet, lineup_2026.parquet
│   └── processed/               # features.parquet, shares_2021.parquet, shares_2018.parquet
├── config/
│   ├── bloc_map.yaml
│   ├── priors.yaml              # Bayesian priors, with sources
│   └── scenarios.yaml           # 4 scenarios + mixture weights + transfer rules
├── src/melaka/
│   ├── __init__.py
│   ├── ingest.py                # MECo loaders, seat codes
│   ├── lineup.py                # 2026 line-up, presence matrix
│   ├── remap.py                 # 2021 blocs -> 2026 camps
│   ├── demographics.py          # load + validate ethnic shares
│   ├── baselines.py             # rungs 0-3
│   ├── bayes.py                 # PyMC group-support model (rung 4)
│   ├── simulate.py              # vectorised Monte Carlo
│   ├── evaluate.py              # Brier, log loss, calibration, seat error
│   └── report.py                # tables, histograms, tornado chart
├── scripts/
│   ├── 01_ingest.py
│   ├── 02_baselines.py
│   ├── 03_fit_bayes.py
│   ├── 04_simulate.py
│   └── 05_freeze.py
├── tests/
├── notebooks/                   # exploration only, no logic here
└── outputs/
    ├── backtest/
    ├── bayes/                   # trace.nc, diagnostics
    └── forecast_frozen/
```

---

## 5. Environment setup

```bash
mkdir prn-melaka-forecast && cd prn-melaka-forecast
git init
python3 -m venv .venv && source .venv/bin/activate
pip install "pandas>=2.2" numpy pyarrow pyyaml "pymc>=5.16" arviz \
            scikit-learn statsmodels matplotlib pytest
git clone --depth 1 https://github.com/Thevesh/paper-malaysian-election-corpus data/raw/meco
git -C data/raw/meco rev-parse HEAD > data/raw/meco_commit.txt
```

Add `data/raw/meco/` to `.gitignore`; keep `meco_commit.txt` committed so the data version is recorded.

**Verify:**

```bash
python -c "import pymc, arviz; print(pymc.__version__, arviz.__version__)"
python -c "import pandas as pd; b=pd.read_csv('data/raw/meco/data/consol_ballots.csv', low_memory=False); print(((b.state=='Melaka')&(b.election=='SE-16')).sum())"
```

**Done when:** PyMC imports and the second command prints `79`.

---

## 6. Day-by-day tasks

### Day 1 (Tue 10 Nov, evening): data foundation

#### T1. Project skeleton

- **Goal:** repo layout from Section 4, `CLAUDE.md` from Appendix A, empty modules, `pyproject.toml` with the package `melaka` under `src/`.
- **Verify:** `pip install -e . && python -c "import melaka"`
- **Done when:** import works and `pytest` runs (0 tests is fine).

#### T2. Ingest MECo (`src/melaka/ingest.py`, `scripts/01_ingest.py`)

- **Goal:** tidy tables for Melaka SE-13, SE-14, SE-15, SE-16.
- **Spec:**

```python
from pathlib import Path
import pandas as pd

MECO = Path("data/raw/meco/data")
ELECTIONS = ["SE-13", "SE-14", "SE-15", "SE-16"]

def seat_code(seat: pd.Series) -> pd.Series:
    return seat.str.split(" ", n=1).str[0]          # "N.01 Kuala Linggi" -> "N.01"

def load_ballots(state: str = "Melaka") -> pd.DataFrame:
    b = pd.read_csv(MECO / "consol_ballots.csv", low_memory=False)
    b = b[(b.state == state) & (b.election.isin(ELECTIONS))].copy()
    b["dun_code"] = seat_code(b.seat)
    b["dun_name"] = b.seat.str.split(" ", n=1).str[1]
    return b

def load_stats(state: str = "Melaka") -> pd.DataFrame:
    s = pd.read_csv(MECO / "consol_stats.csv", low_memory=False)
    s = s[(s.state == state) & (s.election.isin(ELECTIONS))].copy()
    s["dun_code"] = seat_code(s.seat)
    return s
```

- Write `data/interim/results_long.parquet` and `data/interim/seat_stats.parquet`.
- **Tests (`tests/test_ingest.py`):**
  - 28 unique `dun_code` values for SE-14, SE-15 and SE-16.
  - SE-15 winners: BN 21, PH 5, PN 2.
  - SE-16 has 79 rows, all `result == "pending"`.
  - Every SE-16 seat has `voters_total > 0` in stats.
- **Done when:** `pytest tests/test_ingest.py` passes.

#### T3. 2026 line-up (`src/melaka/lineup.py`)

- **Goal:** `lineup_2026.parquet` (one row per candidate with `camp`) and a **presence matrix** (28 seats × 5 camps, boolean).
- **Spec:** apply the camp rules in Section 3.1. Add `is_incumbent` by matching `candidate_uid` to SE-15 winners in the same seat, and `clash_flag` where both PH and BERSATU stand.
- **Checks to print:**
  - Camp counts: MUAFAKAT 28, PH 24, BERSATU 7, BERSAMA 16, OTHER 4.
  - List the 4 seats with no PH candidate.
  - List the PH–BERSATU clash seats. Expected from MECo: Kelebang, Pengkalan Batu, Ayer Keroh (Malay Mail's claimed 4th clash in Gadek is not in MECo). **MECo is authoritative.** Log the result in `docs/decisions.md`.
- **Tests:** MUAFAKAT present in all 28 seats; no seat has two candidates from the same camp **except** where the data says so (log any).
- **Done when:** tests pass and the decision log is written.

#### T4. 2021 shares and remap (`src/melaka/remap.py`)

- **Goal:** `shares_2021.parquet` (28 × 4 blocs) and `shares_2018.parquet` for the backtest.
- **Spec:**
  - Bloc = `coalition` if in {BN, PH, PN}, else OTHER.
  - Share = bloc votes / `votes_valid`. Rows sum to 1.
  - For the Bayesian model, also save a version with zeros replaced: `(votes + 0.5) / (votes_valid + 2)`, then renormalise.
  - Function `remap_to_2026(shares_2021, lam) -> (28 × 5)` implementing Section 3.3. Absent-camp transfers happen later in the simulator.
- **2018 blocs** for the backtest: BN; PH (incl. Bersatu, which was in PH in 2018); PAS → treat as the PN-precursor bloc; OTHER. Put this mapping in `config/bloc_map.yaml` with a comment.
- **Tests:** rows sum to 1 (tolerance 1e-9); `remap_to_2026` with `lam=1` gives `BERSATU == 0` everywhere.
- **Done when:** tests pass. Commit.

### Day 2 (Wed 11 Nov): demographics and baselines

#### T5. Ethnic composition for 28 seats (manual, 2–3 hours)

- **Goal:** `data/raw/demographics_manual.csv` with columns:
  `dun_code, dun_name, pct_malay, pct_chinese, pct_indian, pct_other, source, is_roll, as_of, notes`
- **Where to look, in order:**
  1. **The Star interactive** "A closer look at Melaka's 28 state seats" (30 Oct 2026). Check first; it may give roll ethnicity for every seat.
  2. News roll figures for single seats (e.g. The Vibes: Kelebang ~69% Malay, Pengkalan Batu ~65% Malay, Ayer Keroh 47.6% Chinese / 42.4% Malay).
  3. **OpenDOSM Kawasanku** census 2020 profile for each DUN: https://open.dosm.gov.my/ms-MY/dashboard/kawasanku. Census counts include non-citizens and under-18s, so mark `is_roll = False`.
- Merge "Bumiputera" and "other" into `pct_malay` for modelling (Melaka's "other" is tiny); keep the raw columns in the CSV.
- **`src/melaka/demographics.py`:** load, validate, return `W` as a (28 × 3) array in seat-code order [MALAY, CHINESE, INDIAN], rows summing to 1.
- **Tests:** 28 rows; every row sums to 100 ± 1.5; no missing seat codes; statewide electorate-weighted average is within ~5 pts of the state figures (72.8% Bumi, 21.1% Chinese, 5.5% Indian, per The Star).
- **Done when:** tests pass. If you only manage census proxies, that's acceptable; note it in the README limitations.

#### T6. Baselines (`src/melaka/baselines.py`)

Implement all of these to predict a target election from a base election:

- **Rung 0, previous winner holds:** winner's bloc in base election, mapped to the target camp.
- **Rung 1, uniform swing:** `share_ik = base_ik + (statewide_target_k − statewide_base_k)`, clip at 0, renormalise.
- **Rung 2, proportional swing:** `share_ik = base_ik · statewide_target_k / statewide_base_k`, renormalise.
- **Rung 3, ethnic swing (regression):** estimate group support with constrained least squares (`scipy.optimize.nnls` per bloc, then normalise each group row to sum to 1). Swing each group by Δ_g and recompose: `share_i = remap(base_i) + Σ_g W_ig · Δ_gk`.

For the backtest, the statewide target shares are a scenario input (what you would have assumed in advance), **not** the true result. Give the backtest the same kind of guess you're making for 2026.

Each baseline returns a (28 × K) share array plus a winner. For probabilities, wrap with seat noise: draw `N(0, σ)` per seat and camp, 2,000 times, and count wins.

#### T7. Evaluation harness (`src/melaka/evaluate.py`) and 2018→2021 backtest

```python
import numpy as np

def brier_multiclass(P, winner_idx):
    """P: (n_seats, K) win probabilities; winner_idx: (n_seats,) int."""
    O = np.zeros_like(P); O[np.arange(len(P)), winner_idx] = 1
    return float(np.mean(np.sum((P - O) ** 2, axis=1)))

def log_loss(P, winner_idx, eps=1e-3):
    p = np.clip(P[np.arange(len(P)), winner_idx], eps, 1)
    return float(-np.mean(np.log(p)))

def seat_error(P, winner_idx, K):
    expected = P.sum(axis=0)
    actual = np.bincount(winner_idx, minlength=K)
    return expected, actual, np.abs(expected - actual)
```

- Also report **share MAE**, and score the **swing seats separately**: Rembia, Gadek, Machap Jaya, Durian Tunggal, Paya Rumput, Kelebang, Pengkalan Batu, Duyong, Telok Mas, Bemban.
- Run rungs 0–3 on 2018 → 2021. Save `outputs/backtest/baselines_2018_2021.csv`.
- **Leakage rules:** no 2021 turnout or 2021 results inside the features; coalition labels as they were at nomination.
- **Done when:** the table exists with Brier, log loss, seat error and share MAE for each rung.

### Day 3 (Thu 12 Nov): the Bayesian model

#### T8. Bayesian group-support model (`src/melaka/bayes.py`)

**What it estimates:** for each voter group *g* ∈ {Malay, Chinese, Indian}, the share supporting each 2021 bloc *k* ∈ {BN, PH, PN, OTHER}. Call this matrix **S** (3 × 4); each row sums to 1.

**Model:**

- `S[g, :] ~ Dirichlet(α_g)` with priors from `config/priors.yaml`
- Expected seat share: `μ_i = Σ_g W_ig · S[g, :]`
- Concentration: `κ ~ Gamma(2, 0.02)` (mean ≈ 100)
- Likelihood: `Y_i ~ Dirichlet(κ · μ_i)`, where `Y_i` is the zero-adjusted 2021 share vector

```python
import numpy as np
import pymc as pm
import arviz as az

def fit_group_support(W, Y, alpha, draws=2000, tune=2000, chains=4, seed=2026):
    """W: (n_seats, G) electorate shares; Y: (n_seats, K) vote shares, no zeros;
    alpha: (G, K) Dirichlet prior concentrations."""
    G, K = alpha.shape
    with pm.Model() as model:
        S = pm.Dirichlet("S", a=alpha, shape=(G, K))
        mu = pm.math.dot(W, S)
        kappa = pm.Gamma("kappa", alpha=2.0, beta=0.02)
        pm.Dirichlet("Y", a=kappa * mu, observed=Y)
        idata = pm.sample(draws=draws, tune=tune, chains=chains,
                          target_accept=0.95, random_seed=seed,
                          idata_kwargs={"log_likelihood": True})
        pm.sample_posterior_predictive(idata, extend_inferencedata=True,
                                       random_seed=seed)
    return model, idata
```

**Priors (`config/priors.yaml`), starting values to review:**

| Group | α over [BN, PH, PN, OTHER] | Prior mean | Reasoning |
|---|---|---|---|
| Malay | [3, 2, 3, 0.5] | ~35 / 24 / 35 / 6 % | Weakly informative; Malay vote split three ways in 2021 |
| Chinese | [1.5, 6, 1, 0.5] | ~17 / 67 / 11 / 6 % | Long-running PH lean; keep wide |
| Indian | [2, 3, 1, 0.5] | ~31 / 46 / 15 / 8 % | Weakly informative; small group, poorly identified |

These are your assumptions, not sourced estimates. Before fitting, run a **prior predictive check**: sample from the priors, compute statewide bloc shares, and confirm they cover the real 2021 result (BN 38.4%, PH 35.8%, PN 24.3%) without being absurdly wide.

**Indian support will be weakly identified** (≈5.5% of voters). Expect wide posteriors. That is correct, not a bug.

#### T9. Diagnostics and the quality gate (`scripts/03_fit_bayes.py`)

Save `outputs/bayes/trace.nc` and `outputs/bayes/diagnostics.md` containing:

- `az.summary(idata)`: **R-hat < 1.01** and **ESS bulk > 400** for every parameter.
- Divergences: **< 1% of draws** (`idata.sample_stats.diverging.sum()`).
- Posterior predictive check: predicted vs actual 2021 bloc shares per seat. Plot and list seats with |error| > 10 pts.
- `az.loo(idata)`: list any seat ArviZ flags as "bad" Pareto k (> 0.67 in current ArviZ). One or two is normal, usually a candidate-specific outlier; many means the model is wrong.
- **Tested:** this exact model was run on synthetic data shaped like Melaka (28 seats, 3 groups, 4 blocs): 0 divergences, R-hat ≤ 1.01, and it recovered the true group support for Malay and Chinese voters; Indian estimates were the least precise, as expected.
- Seat residual SD: `σ_seat = sd(Y − E[μ])`, floored at 0.03. The simulator uses this.

If divergences appear: raise `target_accept` to 0.99, then try a non-centred logistic-normal version (`S = softmax(β_g)`, `β_g ~ Normal(m_g, 1)`).

**Backtest the Bayesian rung (same harness as T7):** fit on **2018** shares, predict 2021 using the same simulator machinery as the forecast, score with Brier and log loss. Compare against rungs 0–3.

#### T10. Gate decision (Thursday 22:00 latest)

The Bayesian model (rung 4) becomes the final forecast **only if all** of these hold:

1. R-hat < 1.01, ESS > 400, divergences < 1%.
2. Posterior predictive error looks sane (no systematic bias by ethnic mix).
3. 2018→2021 Brier score ≤ rung 3 (or within 0.01 of it with better calibration).

If any fails: freeze rung 3 and note why in `docs/decisions.md`. Write the decision down **before** running the final simulation.

### Day 4 (Fri 13 Nov): simulate, report, freeze

#### T11. Simulator (`src/melaka/simulate.py`)

Vectorised in NumPy, arrays of shape (draws × seats × camps). N = 10,000 draws (resample the posterior S with replacement).

**For each draw:**

1. **Pick a scenario** using the mixture weights.
2. **Take a posterior draw of S** (3 × 4) from the Bayesian trace (or the rung-3 point estimate plus noise in fallback mode).
3. **Draw scenario parameters** (Section 7.3): λ, δ (group swing), turnout multipliers, Bersama share, transfer rates.
4. **Group support in 2021 vs 2026 camps:**
   - `base_g = remap(S[g], λ)` → 5 camps (Bersama = 0)
   - `new_g = softmax(log(base_g + 1e-6) + δ_g)` over present camps, with PH as reference (δ_PH = 0)
5. **Group-driven change in each seat:**
   - `pred21_i = Σ_g W_ig · t21_g · base_g / Σ_g W_ig · t21_g` (t21 = 1 for all groups)
   - `pred26_i = Σ_g W_ig · t_g · new_g / Σ_g W_ig · t_g`
   - `change_i = pred26_i − pred21_i`
6. **Seat share:** `share_i = remap(Y21_i, λ) + change_i + ε_i`, with `ε_i ~ N(0, σ_seat)` per camp. This keeps each seat's local 2021 result (candidate effects) and only moves it by the group-driven change.
7. **Absent camps:** apply the transfer rules (Section 3.4) using the presence matrix; abstain share is dropped.
8. **Bersama layer:** in its 16 seats, draw `b_i`; take `d · b_i` from PH and `(1 − d) · b_i` proportionally from the other standing camps.
9. **Clip at 0, renormalise, take the winner.**

**Outputs:**

- `P_win` (28 × 5), share median and 10th/90th percentiles per seat and camp
- Seat-count distribution per camp
- `P(MUAFAKAT ≥ 15)`, `P(PH ≥ 15)`, `P(PH + BERSATU ≥ 15)` (label: post-election combination, not a declared coalition), `P(no camp ≥ 15)`
- Results per scenario and for the mixture

**Tests:**

- Shares sum to 1; absent camps are exactly 0.
- With all swings = 0, λ = 1, no Bersama and σ = 0, winners equal the 2021 winners remapped.
- Safe DAP seats (Kesidang, Kota Laksamana, Bandar Hilir, Ayer Keroh) should come out PH > 0.8 in the base scenario. If not, investigate before trusting anything else.
- Fixed seed reproduces identical output.

#### T12. Report (`src/melaka/report.py`)

- **Per-seat table:** seat, camps standing, P(win) per camp, median share, 80% interval, rating (Safe ≥ 0.95, Likely 0.80–0.95, Lean 0.60–0.80, Toss-up < 0.60).
- **Seat histogram** per camp, with the 15-seat line marked.
- **Tornado chart:** vary each parameter from its 10th to 90th percentile with the rest at the median; show the change in P(MUAFAKAT ≥ 15). This shows which assumption the answer depends on.
- **One-page methods note** (`outputs/forecast_frozen/METHODS.md`): data, model, priors, scenario weights, limitations, disclosure.
- Use neutral camp names and the same colour treatment for every camp.

#### T13. Freeze (`scripts/05_freeze.py`) by Friday 23:59

```bash
python scripts/04_simulate.py --seed 2026 --draws 10000 --out outputs/forecast_frozen/
sha256sum outputs/forecast_frozen/* > outputs/forecast_frozen/SHA256SUMS
git add -A && git commit -m "Frozen pre-election forecast"
git tag -a v-forecast-2026-11-13 -m "Frozen before polling 14 Nov 2026"
date -u >> outputs/forecast_frozen/FROZEN_AT.txt
```

**Do not change anything after the tag.** On Saturday, only record results.

---

## 7. Scenarios and parameters (`config/scenarios.yaml`)

### 7.1 The four scenarios

| Scenario | Story | Key settings |
|---|---|---|
| `base` | Pact works roughly as in recent state polls | Central values below |
| `consolidation` | Strong Malay consolidation behind the pact (Negeri Sembilan-like) | Higher λ, larger Malay δ to Muafakat, smooth UMNO→PN transfer |
| `weak_transfer` | Friction in the pact; non-Malay voters mobilise | Lower λ, transfer friction in PAS/Wawasan/Gerakan seats, non-Malay turnout ≈ 1 |
| `abstention` | Non-Malay voters stay home rather than switch (Johor-like) | Chinese and Indian turnout multipliers well below 1 |

**Mixture weights:** start equal (0.25 each). Change them only with a written reason, and before seeing the output.

### 7.2 What each parameter means

| Parameter | Meaning | Evidence behind the prior |
|---|---|---|
| `lambda` | Share of 2021 PN voters now voting Muafakat | Bersatu lost all 24 NS seats it contested; PN fell to 5.45% in Johor |
| `transfer_umno_to_pn` | Multiplier on Muafakat share in the 5 PAS/Wawasan/Gerakan seats | Analysts flag UMNO grassroots resentment of Wawasan |
| `delta_malay`, `delta_chinese`, `delta_indian` | Group swing to Muafakat (log-ratio vs PH) | Johor Malay BN support +27.6 pts GE15→2026 |
| `delta_bersatu_malay` | Malay swing to/from Bersatu | Bersatu collapse in NS and Johor |
| `turnout_chinese`, `turnout_indian` | Turnout relative to Malay voters | ~2/3 of Johor's Chinese PH drop came through turnout |
| `bersama_share`, `bersama_from_ph` | Bersama's seat share and how much comes from PH | Johor 1.54%; Melaka is its focus, so wider tail |

### 7.3 Starting distributions (examples, review before freezing)

```yaml
base:
  lambda:              {dist: beta,     a: 7,  b: 3}          # mean 0.70
  transfer_umno_to_pn: {dist: beta,     a: 8,  b: 2}          # mean 0.80
  delta_malay:         {dist: studentt, nu: 4, mu: 0.3, sigma: 0.3}
  delta_chinese:       {dist: studentt, nu: 4, mu: 0.0, sigma: 0.3}
  delta_indian:        {dist: studentt, nu: 4, mu: 0.1, sigma: 0.4}
  delta_bersatu_malay: {dist: studentt, nu: 4, mu: -0.3, sigma: 0.4}
  turnout_chinese:     {dist: beta,     a: 17, b: 3}          # mean 0.85
  turnout_indian:      {dist: beta,     a: 16, b: 4}          # mean 0.80
  bersama_share:       {dist: beta,     a: 2,  b: 48}         # mean 4%
  bersama_from_ph:     {dist: beta,     a: 6,  b: 4}          # mean 0.60
mixture_weights: {base: 0.25, consolidation: 0.25, weak_transfer: 0.25, abstention: 0.25}
```

The δ values are on a log-ratio scale and are hard to read directly. **Before freezing, run a scenario predictive check:** for each scenario, print the implied statewide camp shares and Malay support for Muafakat (median and 80% range). Adjust until each scenario tells the story in 7.1 and the base scenario's range is plausible given Johor and NS. **Do this without looking at seat results**, and record the final values with reasons in `docs/decisions.md`.

---

## 8. Validation summary

| Check | Where | Pass condition |
|---|---|---|
| Data integrity | `tests/` | 28 seats, 79 candidates, shares sum to 1 |
| Baseline backtest 2018→2021 | `outputs/backtest/` | Table for rungs 0–3 |
| Bayesian convergence | `outputs/bayes/diagnostics.md` | R-hat < 1.01, ESS > 400, divergences < 1% |
| Bayesian backtest | `outputs/backtest/` | Brier ≤ rung 3 |
| Simulator sanity | `tests/test_simulate.py` | Null-swing test; safe DAP seats > 0.8 PH |
| Scenario predictive check | `docs/decisions.md` | Each scenario matches its story |

**Honest caveat:** only one Melaka backtest (2018→2021) shares boundaries, so the backtest is a sanity check, not proof. The real test is 14 Nov, and one election is still a single draw.

---

## 9. Fallback rules

| If this happens | Do this |
|---|---|
| T5 demographics not finished by Wed night | Use census proxies only; mark `is_roll = False`; continue |
| PyMC won't converge by Thu 22:00 | Freeze rung 3 (regression ethnic swing) with the same simulator |
| Simulator not finished by Fri 20:00 | Freeze rung 3 point forecast with seat-noise probabilities from T6 |
| MECo line-up disagrees with news | MECo + official SPR list win; log it |

---

## 10. After polling (week of 15 Nov onward)

1. **Sat 14 Nov:** don't touch the model. Record official results as declared.
2. **15–21 Nov, scoring:** pull results (MECo update, ElectionData.MY or SPR). Score the frozen forecast: Brier, log loss, seat error, whether actual seats fall in the 80% interval.
3. **Post-mortem:** split the error into group swing, λ/transfer, turnout, Bersama and seat noise. This tells you which assumption was wrong.
4. **Full version (2–3 weeks):**
   - SPR polling-stream (saluran) results for GE15 and 2021, summed to DUN
   - Ecological inference on stream data (Goodman, raked logit)
   - Hierarchical PyMC model pooling Melaka, Johor 2026 and NS 2026 (already in MECo)
   - LightGBM only as a challenger, with `GroupKFold` by election
   - Add Melaka 2026 as a training election

---

## 11. Ethics, neutrality and publication

- Use neutral camp names and equal visual treatment for every camp.
- Publish probabilities and intervals, never "X will win".
- Write down priors, scenario weights and transfer rules **before** seeing results; never tune toward a preferred outcome.
- Cite partisan-affiliated sources with the affiliation noted (e.g. the Johor EI paper's disclosed DAP co-author).
- You work in a parliamentary office: disclose that affiliation in any write-up and keep this project separate from office channels, so it isn't read as an office or party position.
- **Publication timing:** it was not established whether Malaysian law or SPR rules restrict publishing election forecasts during the campaign or on polling day. Check with SPR guidance, your university's legal/ethics office or a lawyer. Until then, keep the forecast private in the tagged commit and publish it, with its hash, **only after polls close on 14 Nov**.

---

## 12. Limitations to state in the README

- Small sample: about 56 boundary-consistent seat-results across three different coalition systems.
- Ethnic composition may be census proxies, not the voter roll; fast-growing seats (e.g. Paya Rumput, +76% voters since 2021) are most affected.
- Ecological inference overstates how sharply groups split (Kuriwaki & McCartan, arXiv 2601.07668); Indian estimates are weakly identified.
- 2021 was a low-turnout (65.85%) election before Undi18 and automatic registration; the electorate has grown ~39%.
- No Melaka-specific opinion poll; the scenario parameters carry the forecast, and the tornado chart shows this.
- Postal voters (military and police) cluster in seats such as Sungai Udang.

---

## Appendix A: `CLAUDE.md` for the repo

```markdown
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
```

---

## Appendix B: Prompts to paste into Claude Code

**Session 1 (Tue):**

> Read docs/PLAN.md and CLAUDE.md. Do tasks T1–T4 only. Run each verify command and the tests. Show me the camp counts, the 4 seats with no PH candidate and the PH–BERSATU clash seats from T3. Stop after T4 and summarise.

**Session 2 (Wed):**

> Read docs/PLAN.md. I have filled data/raw/demographics_manual.csv. Do T5–T7: validate demographics, implement rungs 0–3 and the evaluation harness, run the 2018→2021 backtest and show me the results table. Stop after T7.

**Session 3 (Thu):**

> Read docs/PLAN.md. Do T8–T10. Run the prior predictive check first and show me the result before fitting. Then fit, write diagnostics.md, run the Bayesian backtest and tell me whether the gate in T10 passes. Do not start the simulator.

**Session 4 (Fri):**

> Read docs/PLAN.md and docs/decisions.md. Do T11–T12 using the model chosen at the T10 gate. Run the scenario predictive check (Section 7.3) and show me the implied statewide shares per scenario before running the full simulation. Then produce the report. Stop before T13; I will review and run the freeze myself.

---

## Sources

- MECo: https://github.com/Thevesh/paper-malaysian-election-corpus; paper: https://arxiv.org/html/2505.06564v3
- ElectionData.MY: https://electiondata.my
- OpenDOSM population by DUN: https://storage.dosm.gov.my/population/population_dun.csv
- OpenDOSM Kawasanku: https://open.dosm.gov.my/ms-MY/dashboard/kawasanku
- The Star, Melaka 28-seat guide: https://www.thestar.com.my/news/nation/2026/10/30/interactive-a-closer-look-at-melakas-28-state-seats
- The Vibes, seat ethnicity figures: https://www.thevibes.com/articles/news/129124/ph-bersatu-rivalry-puts-political-understanding-to-test-in-melaka-polls
- Bernama, 2026 line-up: https://www.bernama.com/en/general/news.php?id=2628149
- Malay Mail, contest structure: https://www.malaymail.com/news/malaysia/2026/10/31/friends-foes-and-four-awkward-clashes-whos-teaming-up-with-whom-in-the-melaka-polls/241283
- FMT, analysts on swing factors: https://www.freemalaysiatoday.com/category/nation/2026/11/02/new-alliances-reshape-melaka-polls-outlook
- Johor 2026 ecological inference (Thevananthan & Ong): https://arxiv.org/pdf/2607.27864
- EI bias (Kuriwaki & McCartan): https://arxiv.org/pdf/2601.07668
- Correlated uncertainty in forecasts (Gelman, Goodrich & Han, HDSR 2024): https://hdsr.mitpress.mit.edu/pub/yoa73r1m
- Dirichlet regression for constituency shares (Hanretty, IJF 2021): https://chrishanretty.co.uk/pubs/10.1016_j.ijforecast.2021.03.007/
- Wikipedia, 2021 and 2026 Malacca state elections: https://en.wikipedia.org/wiki/2021_Malacca_state_election, https://en.wikipedia.org/wiki/2026_Malacca_state_election
