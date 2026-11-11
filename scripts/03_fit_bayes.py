"""Fit the Bayesian group-support model (T8) and write its diagnostics (T9).

Steps, in the order the plan requires:
  1. the prior predictive check, before any fit (PLAN T8);
  2. fit on 2021 shares, the group support the 2026 forecast is built from;
  3. write outputs/bayes/diagnostics.md against the config/priors.yaml thresholds.

Run: python scripts/03_fit_bayes.py
     python scripts/03_fit_bayes.py --reuse   # reuse outputs/bayes/trace.nc
"""

import argparse
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from melaka import bayes, demographics, ingest, remap
from melaka.config import load_yaml

OUT = ingest.ROOT / "outputs" / "bayes"
TRACE = OUT / "trace.nc"
TARGET = "SE-15"          # 2021: the election whose group support drives 2026
TARGET_NAME = "2021"


def fit_inputs(election: str = TARGET) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """W, zero-adjusted Y and the nomination presence matrix, all in seat-code order."""
    ballots, stats = ingest.load_ballots(), ingest.load_stats()
    W = demographics.electorate_shares(demographics.load_demographics())
    Y = remap.bloc_shares(ballots, stats, election, zero_adjust=True)
    presence = remap.bloc_presence(ballots, election)
    return W, Y.reindex(W.index), presence.reindex(W.index)


def prior_predictive_check(W: pd.DataFrame, weights: pd.Series, draws: int = 20000,
                           seed: int = 2026) -> pd.DataFrame:
    """PLAN T8: do the priors cover the real 2021 statewide result, and are they sane?"""
    cfg = load_yaml("priors.yaml")
    packets = bayes.prior_statewide_draws(W, weights, draws=draws, seed=seed)
    ballots, stats = ingest.load_ballots(), ingest.load_stats()
    actual = remap.bloc_shares(ballots, stats, TARGET)
    statewide = actual.mul(weights.reindex(actual.index), axis=0).sum() / weights.sum()
    low, mid, high = np.percentile(packets, [5, 50, 95], axis=0)
    table = pd.DataFrame({
        "prior_5pct": 100 * low,
        "prior_50pct": 100 * mid,
        "prior_95pct": 100 * high,
        "width_90pct": 100 * (high - low),
        "actual_2021": 100 * statewide.reindex(remap.BLOCS).to_numpy(),
    }, index=list(remap.BLOCS))
    table["covered"] = (table.prior_5pct <= table.actual_2021) & (table.actual_2021 <= table.prior_95pct)
    table["width_ok"] = table.width_90pct < 50
    return table


def _markdown_table(frame: pd.DataFrame, digits: int = 2) -> str:
    """Markdown table from a DataFrame, without needing the tabulate package."""
    header = "| " + " | ".join([frame.index.name or ""] + [str(c) for c in frame.columns]) + " |"
    rule = "|" + "---|" * (len(frame.columns) + 1)
    rows = []
    for label, row in frame.iterrows():
        cells = [str(label)] + [f"{v:.{digits}f}" if isinstance(v, float) else str(v)
                                for v in row]
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, rule] + rows)


def _versions() -> dict:
    import arviz as az
    import pymc as pm

    return {"python": platform.python_version(), "pymc": pm.__version__,
            "arviz": az.__version__, "pandas": pd.__version__,
            "numpy": np.__version__, "platform": platform.platform()}


def posterior_tables(idata, W: pd.DataFrame):
    """Posterior mean of mu (seats x blocs) and of S (groups x blocs)."""
    mu = idata.posterior["mu"].mean(dim=["chain", "draw"])
    mu = pd.DataFrame(mu.values, index=list(W.index), columns=list(remap.BLOCS))
    return mu, bayes.posterior_mean_support(idata)


def pareto_k(idata, W: pd.DataFrame, Y: pd.DataFrame, presence: pd.DataFrame):
    """Pareto k per seat and standing bloc, plus the threshold ArviZ 0.23 prints."""
    import arviz as az

    rows, good_k = [], set()
    for pattern in bayes.likelihood_patterns(W, Y, presence, cfg=load_yaml("priors.yaml")):
        tag = "_".join(pattern.blocs)
        loo = az.loo(idata, var_names=[f"Y_{tag}"], pointwise=True)
        good_k.add(float(getattr(loo, "good_k", np.nan)))
        k = np.asarray(loo.pareto_k).reshape(len(pattern.seats), len(pattern.blocs))
        rows.append(pd.DataFrame(k, index=list(pattern.seats), columns=list(pattern.blocs)))
    table = pd.concat(rows).reindex(index=list(W.index))
    thresholds = {g for g in good_k if np.isfinite(g)}
    return table, (min(thresholds) if thresholds else None)


def _posterior_summary(idata, var: str):
    """Mean and 5th/95th percentiles over all draws, for a scalar or a matrix variable."""
    da = idata.posterior[var]
    values = da.values.reshape(-1, *da.shape[2:])
    q = np.percentile(values, [5, 95], axis=0)
    return values.mean(axis=0), q[0], q[1]


def diagnostics_markdown(idata, W, Y, presence, prior_table, mu, wall_time) -> str:
    import arviz as az

    cfg = load_yaml("priors.yaml")
    diag = cfg["diagnostics"]
    sampling = cfg["sampling"]

    rhat_max = float(az.rhat(idata, var_names=["S", "kappa"]).to_array().max())
    ess_min = float(az.ess(idata, var_names=["S", "kappa"], method="bulk").to_array().min())
    diverging = int(idata.sample_stats["diverging"].sum())
    n_draws = int(np.prod(idata.sample_stats["diverging"].shape))
    div_frac = diverging / n_draws
    s_mean, s_low, s_high = _posterior_summary(idata, "S")
    k_mean, k_low, k_high = _posterior_summary(idata, "kappa")

    ok_rhat = rhat_max < diag["r_hat_max"]
    ok_ess = ess_min > diag["ess_bulk_min"]
    ok_div = div_frac < diag["divergence_frac_max"]

    # Posterior predictive check: mu against the observed 2021 shares, standing cells only.
    ballots, stats = ingest.load_ballots(), ingest.load_stats()
    raw = remap.bloc_shares(ballots, stats, TARGET).reindex(index=W.index)
    errors = []
    for seat in W.index:
        standing = presence.loc[seat].to_numpy(dtype=bool)
        y = raw.loc[seat].to_numpy(dtype=float)
        y = y / y.sum() if y.sum() > 0 else y
        m = mu.loc[seat].to_numpy(dtype=float)[standing]
        m = m / m.sum()
        errors.append(np.abs(m - y[standing]))
    errors = np.concatenate(errors)
    big = []
    for seat in W.index:
        standing = presence.loc[seat].to_numpy(dtype=bool)
        y = raw.loc[seat].to_numpy(dtype=float)
        y = y / y.sum() if y.sum() > 0 else y
        m = mu.loc[seat].to_numpy(dtype=float)[standing]
        m = m / m.sum()
        worst = float(np.max(np.abs(m - y[standing])) * 100)
        if worst > 10:
            big.append((seat, round(worst, 1)))

    k_tab, good_k = pareto_k(idata, W, Y, presence)
    flagged = [(s, b, round(float(k_tab.at[s, b]), 2))
               for s in k_tab.index for b in k_tab.columns
               if np.isfinite(k_tab.at[s, b]) and good_k is not None and k_tab.at[s, b] > good_k]
    above_07 = [(s, b, round(float(k_tab.at[s, b]), 2))
                for s in k_tab.index for b in k_tab.columns
                if np.isfinite(k_tab.at[s, b]) and k_tab.at[s, b] > diag["pareto_k_list_above"]]

    sigma = bayes.seat_residual_sigma(Y, mu, presence)
    floored = sigma <= diag["sigma_floor"] + 1e-15

    group_support_lines = []
    for gi, group in enumerate(demographics.GROUPS):
        cells = []
        for bi, bloc in enumerate(remap.BLOCS):
            cells.append(f"{100 * s_mean[gi, bi]:.1f} "
                         f"({100 * s_low[gi, bi]:.1f}-{100 * s_high[gi, bi]:.1f})")
        group_support_lines.append(f"| {group} | " + " | ".join(cells) + " |")

    lines = [
        "# Bayesian group-support model: diagnostics (T9)",
        "",
        f"Fit on the {TARGET_NAME} Melaka state election ({TARGET}): 28 seats, "
        f"{len(remap.BLOCS)} blocs, {len(demographics.GROUPS)} voter groups.",
        "",
        "Absent blocs are fitted only over the blocs that stood in each seat, with Y and mu",
        "renormalised over them (`config/priors.yaml`, `likelihood.absent_bloc`).",
        "",
        "## Run",
        "",
        f"- Sampling (config/priors.yaml): {sampling['draws']} draws, {sampling['tune']} tune, "
        f"{sampling['chains']} chains, target_accept {sampling['target_accept']}, seed {sampling['seed']}.",
        f"- Wall time: {wall_time:.1f} s.",
        "- Versions: " + ", ".join(f"{k} {v}" for k, v in _versions().items()) + ".",
        "",
        "## PLAN T9 quality gate",
        "",
        "| Condition | Threshold | Observed | Pass |",
        "|---|---|---|---|",
        f"| R-hat | < {diag['r_hat_max']} | max {rhat_max:.4f} | {'yes' if ok_rhat else 'NO'} |",
        f"| ESS bulk | > {diag['ess_bulk_min']} | min {ess_min:.0f} | {'yes' if ok_ess else 'NO'} |",
        f"| Divergences | < {100 * diag['divergence_frac_max']:.0f}% of draws | "
        f"{diverging} of {n_draws} ({100 * div_frac:.2f}%) | {'yes' if ok_div else 'NO'} |",
        "",
        "## Prior predictive check (run before the fit)",
        "",
        "Statewide bloc shares implied by the priors, drawn by each group's share of the",
        "2021 electorate, against the real result. Passed before fitting.",
        "",
        _markdown_table(prior_table),
        "",
        "## Posterior group support S, % (mean and 90% interval)",
        "",
        "Each row is one voter group and sums to 100.",
        "",
        "| Group | " + " | ".join(remap.BLOCS) + " |",
        "|---" * (len(remap.BLOCS) + 1) + "|",
    ]
    for row in group_support_lines:
        lines.append(row)

    lines += [
        "",
        f"Dirichlet concentration kappa: mean {float(k_mean):.1f} "
        f"(90% {float(k_low):.1f} to {float(k_high):.1f}).",
        "",
        "## Posterior predictive check",
        "",
        f"Mean absolute error of the expected seat shares over the standing cells: "
        f"{100 * errors.mean():.1f} points.",
        "",
        (f"Seats with an expected share more than 10 points from the result: "
         + (", ".join(f"{s} ({e} pts)" for s, e in big) if big else "none") + "."),
        "",
        "## Pareto k (ArviZ 0.23)",
        "",
        f"Threshold ArviZ prints (`good_k`): {good_k if good_k is None else round(good_k, 3)}.",
        "",
        (f"Cells above it: {len(flagged)}"
         + (": " + "; ".join(f"{s}/{b} k={k}" for s, b, k in flagged) if flagged else ".")),
        "",
        (f"Cells above {diag['pareto_k_list_above']}: {len(above_07)}"
         + (": " + "; ".join(f"{s}/{b} k={k}" for s, b, k in above_07) if above_07 else ".")),
        "",
        "## Seat residual SD for the simulator",
        "",
        f"sd(Y - E[mu]) over standing cells, floored at {diag['sigma_floor']}: "
        f"**{sigma:.4f}**" + (" (the floor bound)" if floored else "")
        + ".",
        "",
        "## Gate condition 2: no systematic bias by ethnic mix",
        "",
        "Correlation between a seat's Malay share and its signed seat error (standing cells,",
        "mean over blocs):",
        "",
        _bias_by_ethnic_mix(W, raw, mu, presence),
        "",
    ]
    return "\n".join(lines)


def _bias_by_ethnic_mix(W: pd.DataFrame, raw: pd.DataFrame, mu: pd.DataFrame,
                        presence: pd.DataFrame) -> str:
    rows = []
    for seat in W.index:
        standing = presence.loc[seat].to_numpy(dtype=bool)
        y = raw.loc[seat].to_numpy(dtype=float)
        y = y / y.sum() if y.sum() > 0 else y
        m = mu.loc[seat].to_numpy(dtype=float)[standing]
        m = m / m.sum()
        rows.append(float(np.mean(m - y[standing])))
    signed = pd.Series(rows, index=W.index)
    malay = W["MALAY"].reindex(W.index)
    corr = float(np.corrcoef(malay.to_numpy(), signed.to_numpy())[0, 1])
    return (f"corr(Malay share, signed error) = {corr:+.3f} "
            f"(near 0 means no systematic bias by ethnic mix).")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse", action="store_true", help="reuse outputs/bayes/trace.nc")
    parser.add_argument("--cores", type=int, default=1,
                        help="chains run in one process by default (reliable under the Windows sandbox)")
    args = parser.parse_args(argv)

    OUT.mkdir(parents=True, exist_ok=True)
    W, Y, presence = fit_inputs()
    ballots, stats = ingest.load_ballots(), ingest.load_stats()
    weights = stats[stats.election == TARGET].set_index("dun_code").votes_valid.sort_index()

    print("== 1. Prior predictive check (before any fit) ==")
    prior_table = prior_predictive_check(W, weights)
    prior_table.to_csv(OUT / "prior_predictive.csv", float_format="%.4f")
    print(prior_table.round(2).to_string())
    if not prior_table.covered.all() or not prior_table.width_ok.all():
        print("\nFAILED: the priors do not cover the 2021 result, or are absurdly wide.")
        return 1
    print("\npassed: the priors cover the 2021 result for every bloc and no 90% interval "
          "exceeds 50 points.\n")

    if args.reuse and TRACE.exists():
        import arviz as az

        print(f"== 2. Reusing {TRACE.relative_to(ingest.ROOT)} ==")
        idata = az.from_netcdf(TRACE)
        wall_time = float("nan")
    else:
        print("== 2. Fitting on 2021 shares ==")
        start = time.perf_counter()
        _, idata = bayes.fit_group_support(W, Y, presence, cores=args.cores)
        wall_time = time.perf_counter() - start
        idata.to_netcdf(TRACE)
        print(f"wrote {TRACE.relative_to(ingest.ROOT)} in {wall_time:.1f} s")

    print("== 3. Diagnostics ==")
    mu, S = posterior_tables(idata, W)
    markdown = diagnostics_markdown(idata, W, Y, presence, prior_table, mu, wall_time)
    (OUT / "diagnostics.md").write_text(markdown, encoding="utf-8")
    print(f"wrote {(OUT / 'diagnostics.md').relative_to(ingest.ROOT)}")
    print("\n".join(markdown.splitlines()[10:26]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
