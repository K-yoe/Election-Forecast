"""Fit the Bayesian group-support model (T8) and write its diagnostics (T9).

Steps, in the order the plan requires:
  1. the prior predictive check, before any fit (PLAN T8);
  2. fit on 2021 shares, the group support the 2026 forecast is built from;
  3. write outputs/bayes/diagnostics.md against the config/priors.yaml thresholds.

The T9 backtest refits the same model on 2018 and predicts 2021 through the
pre-registered gate mechanism (config/backtest.yaml, `gate`).

Commands:
  python scripts/03_fit_bayes.py main          # 2021 fit + diagnostics (T8, T9)
  python scripts/03_fit_bayes.py backtest      # 2018 fit for the gate
  python scripts/03_fit_bayes.py gate          # gate comparison table (T10 input)
  python scripts/03_fit_bayes.py main --reuse  # reuse outputs/bayes/trace.nc
"""

import argparse
import platform
import sys
import time

import numpy as np
import pandas as pd

from melaka import baselines, bayes, demographics, evaluate, ingest, remap, simulate
from melaka.config import load_yaml

OUT = ingest.ROOT / "outputs" / "bayes"
BACKTEST_OUT = ingest.ROOT / "outputs" / "backtest"
MAIN_ELECTION, BACKTEST_BASE, BACKTEST_TARGET = "SE-15", "SE-14", "SE-15"
YEARS = {"SE-13": "2013", "SE-14": "2018", "SE-15": "2021", "SE-16": "2026"}


# ---------------------------------------------------------------- inputs

def fit_inputs(election: str):
    """W, zero-adjusted Y and the nomination presence matrix, all in seat-code order."""
    ballots, stats = ingest.load_ballots(), ingest.load_stats()
    W = demographics.electorate_shares(demographics.load_demographics())
    Y = remap.bloc_shares(ballots, stats, election, zero_adjust=True)
    presence = remap.bloc_presence(ballots, election)
    return W, Y.reindex(W.index), presence.reindex(W.index)


def valid_votes(election: str) -> pd.Series:
    stats = ingest.load_stats()
    return stats[stats.election == election].set_index("dun_code").votes_valid.sort_index()


def actual_shares(election: str) -> pd.DataFrame:
    ballots, stats = ingest.load_ballots(), ingest.load_stats()
    return remap.bloc_shares(ballots, stats, election)


# ---------------------------------------------------------------- prior predictive check

def prior_predictive_check(W, weights, election, draws=20000, seed=2026):
    """PLAN T8: do the priors cover the real statewide result, and are they sane?"""
    packets = bayes.prior_statewide_draws(W, weights, draws=draws, seed=seed)
    actual = actual_shares(election)
    statewide = actual.mul(weights.reindex(actual.index), axis=0).sum() / weights.sum()
    low, mid, high = np.percentile(packets, [5, 50, 95], axis=0)
    table = pd.DataFrame({
        "prior_5pct": 100 * low,
        "prior_50pct": 100 * mid,
        "prior_95pct": 100 * high,
        "width_90pct": 100 * (high - low),
        f"actual_{YEARS[election]}": 100 * statewide.reindex(remap.BLOCS).to_numpy(),
    }, index=list(remap.BLOCS))
    actual_col = f"actual_{YEARS[election]}"
    table["covered"] = (table.prior_5pct <= table[actual_col]) & (table[actual_col] <= table.prior_95pct)
    table["width_ok"] = table.width_90pct < 50
    return table


# ---------------------------------------------------------------- summaries

def diagnostic_checks(idata) -> dict:
    """PLAN T9's thresholds, as a machine-checkable pass, not only a rendered NO."""
    import arviz as az

    diag = load_yaml("priors.yaml")["diagnostics"]
    r_hat = float(az.rhat(idata, var_names=["S", "kappa"]).to_array().max())
    ess = float(az.ess(idata, var_names=["S", "kappa"], method="bulk").to_array().min())
    diverging = int(idata.sample_stats["diverging"].sum())
    n_draws = int(np.prod(idata.sample_stats["diverging"].shape))
    frac = diverging / n_draws
    detail = {"r_hat": r_hat < diag["r_hat_max"], "ess_bulk": ess > diag["ess_bulk_min"],
              "divergences": frac < diag["divergence_frac_max"]}
    return {"r_hat": r_hat, "ess_bulk": ess, "divergence_frac": frac,
            "pass": all(detail.values()), "detail": detail}


def _posterior_summary(idata, var):
    """Mean and 5th/95th percentiles over all draws, for a scalar or a matrix variable."""
    da = idata.posterior[var]
    values = da.values.reshape(-1, *da.shape[2:])
    q = np.percentile(values, [5, 95], axis=0)
    return values.mean(axis=0), q[0], q[1]


def posterior_draws_S(idata) -> np.ndarray:
    """All posterior draws of S as (draws, groups, blocs)."""
    da = idata.posterior["S"]
    return da.values.reshape(-1, *da.shape[2:])


def posterior_mu(idata, W) -> pd.DataFrame:
    mu = idata.posterior["mu"].mean(dim=["chain", "draw"])
    return pd.DataFrame(mu.values, index=list(W.index), columns=list(remap.BLOCS))


def posterior_predictive_plot(mu, actual, path) -> "pathlib.Path":
    """PLAN T9: expected vs actual seat shares, one panel per bloc."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    blocs = list(remap.BLOCS)
    seats = list(mu.index)
    fig, axes = plt.subplots(len(blocs), 1, figsize=(11, 2.1 * len(blocs)), sharex=True)
    for ax, bloc in zip(axes, blocs):
        y = 100 * mu[bloc].reindex(seats).to_numpy()
        a = 100 * actual[bloc].reindex(seats).to_numpy()
        ax.bar(range(len(seats)), a, color="0.75", label="actual")
        ax.scatter(range(len(seats)), y, s=14, color="black", zorder=3, label="expected")
        ax.set_ylabel(bloc, rotation=0, ha="right", va="center")
        ax.set_ylim(0, 100)
        ax.grid(axis="y", color="0.9")
    axes[0].legend(loc="upper right", fontsize=8, frameon=False)
    axes[-1].set_xticks(range(len(seats)))
    axes[-1].set_xticklabels(seats, rotation=90, fontsize=6)
    fig.suptitle("Expected (dot) vs actual (bar) seat share by bloc, %", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def _versions() -> dict:
    import arviz as az
    import pymc as pm

    return {"python": platform.python_version(), "pymc": pm.__version__,
            "arviz": az.__version__, "pandas": pd.__version__,
            "numpy": np.__version__}


def _markdown_table(frame: pd.DataFrame, digits: int = 2) -> str:
    header = "| " + " | ".join([frame.index.name or ""] + [str(c) for c in frame.columns]) + " |"
    rule = "|" + "---|" * (len(frame.columns) + 1)
    rows = []
    for label, row in frame.iterrows():
        cells = [str(label)] + [f"{v:.{digits}f}" if isinstance(v, (float, np.floating)) else str(v)
                                for v in row]
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, rule] + rows)


# ---------------------------------------------------------------- diagnostics

def _pareto_series(values, seats) -> pd.Series:
    """One Pareto k per seat: PyMC treats the Dirichlet's bloc axis as the event dim."""
    values = np.asarray(values, dtype=float).reshape(-1)
    if len(values) != len(seats):
        raise ValueError(f"expected one Pareto k per seat ({len(seats)}), got {len(values)}")
    return pd.Series(values, index=list(seats), name="pareto_k")


def pareto_k(idata, W, Y, presence):
    """Pareto k per seat, plus the threshold ArviZ 0.23 prints."""
    import arviz as az

    rows, good_k = [], set()
    for pattern in bayes.likelihood_patterns(W, Y, presence, cfg=load_yaml("priors.yaml")):
        tag = "_".join(pattern.blocs)
        loo = az.loo(idata, var_name=f"Y_{tag}", pointwise=True)
        threshold = float(getattr(loo, "good_k", np.nan))
        if np.isfinite(threshold):
            good_k.add(threshold)
        rows.append(_pareto_series(loo.pareto_k, pattern.seats))
    table = pd.concat(rows).reindex(index=list(W.index))
    return table, (min(good_k) if good_k else None)


def check_gate_config(gate: dict) -> None:
    """Refuse a gate config whose registered choices this code does not implement."""
    if gate["mechanism"] != "simulator":
        raise ValueError(f"unsupported gate mechanism {gate['mechanism']!r}")
    if gate["delta_from_swing"] != "match_statewide_swing":
        raise ValueError(f"unsupported delta_from_swing {gate['delta_from_swing']!r}")
    cal = gate["calibration"]
    if cal["measure"] != "brier_reliability":
        raise ValueError(f"unsupported calibration measure {cal['measure']!r}")
    if cal["cells"] != "standing_blocs_only":
        raise ValueError(f"unsupported calibration cells {cal['cells']!r}")
    if not cal["lower_is_better"]:
        raise ValueError("this code assumes calibration is lower-is-better")


def seat_errors(W, Y, presence, mu) -> pd.Series:
    """Signed mean error per seat over its standing cells, expected minus actual."""
    raw = Y.copy()
    out = {}
    for seat in W.index:
        standing = presence.loc[seat].to_numpy(dtype=bool)
        y = raw.loc[seat].to_numpy(dtype=float)[standing]
        m = mu.loc[seat].to_numpy(dtype=float)[standing]
        out[seat] = float(np.mean(m / m.sum() - y / y.sum()))
    return pd.Series(out, index=W.index)


def diagnostics_markdown(idata, W, Y, presence, election, prior_table, wall_time) -> str:
    import arviz as az

    cfg = load_yaml("priors.yaml")
    diag, sampling = cfg["diagnostics"], cfg["sampling"]
    rhat_max = float(az.rhat(idata, var_names=["S", "kappa"]).to_array().max())
    ess_min = float(az.ess(idata, var_names=["S", "kappa"], method="bulk").to_array().min())
    diverging = int(idata.sample_stats["diverging"].sum())
    n_draws = int(np.prod(idata.sample_stats["diverging"].shape))
    div_frac = diverging / n_draws
    ok = (rhat_max < diag["r_hat_max"], ess_min > diag["ess_bulk_min"],
          div_frac < diag["divergence_frac_max"])

    s_mean, s_low, s_high = _posterior_summary(idata, "S")
    k_mean, k_low, k_high = _posterior_summary(idata, "kappa")
    mu = posterior_mu(idata, W)

    raw = actual_shares(election).reindex(index=W.index)
    errors, big = [], []
    for seat in W.index:
        standing = presence.loc[seat].to_numpy(dtype=bool)
        y = raw.loc[seat].to_numpy(dtype=float)[standing]
        y = y / y.sum()
        m = mu.loc[seat].to_numpy(dtype=float)[standing]
        m = m / m.sum()
        errors.append(np.abs(m - y))
        worst = float(np.max(np.abs(m - y)) * 100)
        if worst > 10:
            big.append((seat, round(worst, 1)))
    errors = np.concatenate(errors)

    k_tab, good_k = pareto_k(idata, W, Y, presence)
    flagged = [(s, round(float(k_tab.at[s]), 2)) for s in k_tab.index
               if np.isfinite(k_tab.at[s]) and good_k is not None and k_tab.at[s] > good_k]
    above = [(s, round(float(k_tab.at[s]), 2)) for s in k_tab.index
             if np.isfinite(k_tab.at[s]) and k_tab.at[s] > diag["pareto_k_list_above"]]
    sigma = bayes.seat_residual_sigma(Y, mu, presence)

    signed = seat_errors(W, Y, presence, mu)
    corr = float(np.corrcoef(W["MALAY"].reindex(W.index).to_numpy(), signed.to_numpy())[0, 1])

    lines = [
        f"# Bayesian group-support model: diagnostics (T9) - fit on {YEARS[election]}",
        "",
        f"Fit on the {YEARS[election]} Melaka state election ({election}): 28 seats, "
        f"{len(remap.BLOCS)} blocs, {len(demographics.GROUPS)} voter groups.",
        "Absent blocs are fitted only over the blocs that stood in each seat, with Y and mu",
        "renormalised over them (`config/priors.yaml`, `likelihood.absent_bloc`).",
        "",
        "## Run",
        "",
        f"- Sampling (config/priors.yaml): {sampling['draws']} draws, {sampling['tune']} tune, "
        f"{sampling['chains']} chains, target_accept {sampling['target_accept']}, seed {sampling['seed']}.",
        ("- Wall time: reused the saved trace, so the sampling time is not recorded here."
         if not np.isfinite(wall_time) else
         f"- Wall time: {wall_time:.0f} s (no C++ compiler on this machine, so PyTensor runs in Python)."),
        "- Versions: " + ", ".join(f"{k} {v}" for k, v in _versions().items()) + ".",
        "",
        "## PLAN T9 quality gate",
        "",
        "| Condition | Threshold | Observed | Pass |",
        "|---|---|---|---|",
        f"| R-hat | < {diag['r_hat_max']} | max {rhat_max:.4f} | {'yes' if ok[0] else 'NO'} |",
        f"| ESS bulk | > {diag['ess_bulk_min']} | min {ess_min:.0f} | {'yes' if ok[1] else 'NO'} |",
        f"| Divergences | < {100 * diag['divergence_frac_max']:.0f}% | {diverging} of {n_draws} "
        f"({100 * div_frac:.2f}%) | {'yes' if ok[2] else 'NO'} |",
        "",
        "## Prior predictive check (run before the fit)",
        "",
        "Statewide bloc shares implied by the priors, weighted by each group's share of the",
        f"{YEARS[election]} electorate, against the real result.",
        "",
        _markdown_table(prior_table),
        "",
        f"All blocs covered: {'yes' if prior_table.covered.all() else 'NO'}; "
        f"no 90% interval wider than 50 points: {'yes' if prior_table.width_ok.all() else 'NO'}.",
        "",
        "## Posterior group support S, % (mean and 90% interval)",
        "",
        "Each row is one voter group and sums to 100.",
        "",
        "| Group | " + " | ".join(remap.BLOCS) + " |",
        "|---" * (len(remap.BLOCS) + 1) + "|",
    ]
    for gi, group in enumerate(demographics.GROUPS):
        cells = [f"{100 * s_mean[gi, bi]:.1f} ({100 * s_low[gi, bi]:.1f}-{100 * s_high[gi, bi]:.1f})"
                 for bi in range(len(remap.BLOCS))]
        lines.append(f"| {group} | " + " | ".join(cells) + " |")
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
        "Seats with an expected share more than 10 points from the result: "
        + (", ".join(f"{s} ({e} pts)" for s, e in big) if big else "none") + ".",
        "",
        "## Pareto k (ArviZ 0.23)",
        "",
        f"Threshold ArviZ prints (`good_k`): {good_k if good_k is None else round(good_k, 3)}.",
        "",
        f"Seats above it: {len(flagged)}"
        + (": " + "; ".join(f"{s} k={k}" for s, k in flagged) if flagged else "."),
        f"Seats above {diag['pareto_k_list_above']}: {len(above)}"
        + (": " + "; ".join(f"{s} k={k}" for s, k in above) if above else "."),
        "",
        "## Seat residual SD for the simulator",
        "",
        f"sd(Y - E[mu]) over the standing cells, floored at {diag['sigma_floor']}: "
        f"**{sigma:.4f}**.",
        "",
        "## Gate condition 2: systematic bias by ethnic mix",
        "",
        f"corr(Malay share, signed seat error) = {corr:+.3f}; near 0 means no systematic bias.",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------- the gate (T10 input)

def _w_bar(W, weights) -> pd.Series:
    return baselines.statewide(W, weights)


def gate_comparison(idata_base, W, Y_target, presence_target) -> tuple[pd.DataFrame, dict]:
    """Score rungs 3 and 4 through the pre-registered gate mechanism."""
    cfg = load_yaml("backtest.yaml")
    gate = cfg["gate"]
    check_gate_config(gate)
    bt = cfg["backtests"][gate["backtest"]]
    ballots, stats = ingest.load_ballots(), ingest.load_stats()
    base = remap.bloc_shares(ballots, stats, bt["base"]).reindex(W.index)
    actual = remap.bloc_shares(ballots, stats, bt["target"]).reindex(W.index)
    weights = valid_votes(bt["base"])
    swing = pd.Series(bt["statewide_swing"], dtype=float)
    affected = [g for g, share in bt["swing_from_groups"].items() if share > 0]
    w_bar = _w_bar(W, weights)
    draws, seed = int(gate["draws"]), int(gate["seed"])
    common = float(gate["common_sigma"])

    # rung 3: the NNLS point estimate, as before
    S3 = baselines.group_support_nnls(W, base)
    delta3 = simulate.solve_group_swing(S3, swing, w_bar, groups=affected)
    shares3 = simulate.rung_shares(base, W, presence_target, S3, delta3,
                                   sigma=common, draws=draws, seed=seed)

    # rung 4: the posterior draws, with one delta solved at the posterior mean
    S4_draws = posterior_draws_S(idata_base)
    S4_mean = pd.DataFrame(S4_draws.mean(axis=0), index=list(demographics.GROUPS),
                           columns=list(remap.BLOCS))
    delta4 = simulate.solve_group_swing(S4_mean, swing, w_bar, groups=affected)
    # Rung 4's fitted sigma comes from its own (2018) fit only: using 2021 shares here
    # would put the target election's results inside a scored quantity.
    _, Y_base, presence_base = fit_inputs(bt["base"])
    own4 = bayes.seat_residual_sigma(Y_base, posterior_mu(idata_base, W), presence_base)
    shares4_common = simulate.rung_shares(base, W, presence_target, S4_draws, delta4,
                                          sigma=common, draws=draws, seed=seed)
    shares4_own = simulate.rung_shares(base, W, presence_target, S4_draws, delta4,
                                       sigma=own4, draws=draws, seed=seed)

    winner = actual.to_numpy().argmax(axis=1)
    standing = presence_target.reindex(index=W.index, columns=list(remap.BLOCS)).to_numpy(bool)
    rows, models = {}, {}
    for label, shares in (("3 ethnic swing (NNLS)", shares3),
                          ("4 bayes, common sigma", shares4_common),
                          ("4 bayes, own sigma", shares4_own)):
        P = simulate.win_fractions(shares, index=W.index)
        pred = pd.DataFrame(shares.mean(axis=0), index=W.index, columns=list(remap.BLOCS))
        models[label] = (P, pred)
        score = evaluate.score(P, pred, actual)
        cal = evaluate.calibration(P.to_numpy(), winner, standing=standing)
        rows[label] = {
            "sigma": common if "common" in label or label.startswith("3") else own4,
            "brier": score["brier"], "log_loss": score["log_loss"],
            "seat_error": score["seat_error"], "share_mae": score["share_mae"],
            "seats_called": score["seats_called"],
            "reliability": cal["reliability"], "resolution": cal["resolution"],
            "ece": cal["expected_calibration_error"],
        }
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index.name = "rung"
    return table, {"draws": draws, "seed": seed, "own_sigma": own4, "affected": affected,
                   "delta3": delta3, "delta4": delta4, "S3": S3, "S4_mean": S4_mean,
                   "models": models, "actual": actual}


# ---------------------------------------------------------------- commands

def _fit(election: str, trace, cores: int, reuse: bool, label: str):
    W, Y, presence = fit_inputs(election)
    weights = valid_votes(election)
    print(f"== prior predictive check before the fit ({YEARS[election]}) ==")
    prior_table = prior_predictive_check(W, weights, election)
    prior_table.to_csv(OUT / f"prior_predictive{label}.csv", float_format="%.4f")
    print(prior_table.round(2).to_string())
    if election == MAIN_ELECTION and not (prior_table.covered.all() and prior_table.width_ok.all()):
        print("\nFAILED: the priors do not cover the 2021 result, or are absurdly wide.")
        return None, prior_table, W, Y, presence

    if reuse and trace.exists():
        import arviz as az

        print(f"\n== reusing {trace.relative_to(ingest.ROOT)} ==")
        idata, wall = az.from_netcdf(trace), float("nan")
    else:
        print(f"\n== fitting on {YEARS[election]} shares ==")
        start = time.perf_counter()
        _, idata = bayes.fit_group_support(W, Y, presence, cores=cores)
        wall = time.perf_counter() - start
        idata.to_netcdf(trace)
        print(f"wrote {trace.relative_to(ingest.ROOT)} in {wall:.0f} s")

    print("\n== diagnostics ==")
    checks = diagnostic_checks(idata)
    (OUT / f"diagnostics_verdict{label}.json").write_text(
        __import__("json").dumps(checks, indent=2), encoding="utf-8")
    print(f"quality gate: {'PASS' if checks['pass'] else 'FAIL'} {checks['detail']}")
    markdown = diagnostics_markdown(idata, W, Y, presence, election, prior_table, wall)
    path = OUT / f"diagnostics{label}.md"
    path.write_text(markdown, encoding="utf-8")
    actual = actual_shares(election).reindex(index=W.index)
    posterior_predictive_plot(posterior_mu(idata, W), actual,
                              OUT / f"posterior_predictive{label}.png")
    print(f"wrote {path.relative_to(ingest.ROOT)}")
    print("\n".join(markdown.splitlines()[12:20]))
    return {"idata": idata, "prior_table": prior_table, "W": W, "Y": Y,
            "presence": presence, "checks": checks}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["main", "backtest", "gate"])
    parser.add_argument("--reuse", action="store_true")
    parser.add_argument("--cores", type=int, default=int(load_yaml("priors.yaml")["sampling"]["cores"]))
    args = parser.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)

    if args.command == "main":
        fit = _fit(MAIN_ELECTION, OUT / "trace.nc", args.cores, args.reuse, "")
        if fit is None or not fit["checks"]["pass"]:
            print("\nFAILED: the T9 quality gate did not pass; not reporting success.")
            return 1
        return 0

    if args.command == "backtest":
        fit = _fit(BACKTEST_BASE, OUT / "trace_2018.nc", args.cores, args.reuse, "_2018")
        if fit is None or not fit["checks"]["pass"]:
            print("\nFAILED: the T9 quality gate did not pass on the backtest fit.")
            return 1
        return 0

    import arviz as az

    main_trace, base_trace = OUT / "trace.nc", OUT / "trace_2018.nc"
    if not main_trace.exists() or not base_trace.exists():
        print(f"need both traces: {main_trace.name} and {base_trace.name}")
        return 1
    W, Y_target, presence_target = fit_inputs(BACKTEST_TARGET)
    idata_base = az.from_netcdf(base_trace)
    table, extra = gate_comparison(idata_base, W, Y_target, presence_target)
    verdict = evaluate.gate_verdict(table)
    BACKTEST_OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(BACKTEST_OUT / "bayes_gate.csv", float_format="%.6f")

    pd.set_option("display.width", 200)
    print(f"== T10 gate: 2018 -> 2021, both rungs through the simulator mechanism ==")
    print(f"draws {extra['draws']}, seed {extra['seed']}, swing from groups {extra['affected']}, "
          f"rung-4 fitted sigma {extra['own_sigma']:.4f}\n")
    print(table.round(4).to_string())
    print("\nSolved group swings (log-ratio, MALAY):")
    print("  rung 3:", {b: round(float(extra['delta3'][demographics.GROUPS.index('MALAY'), i]), 4)
                       for i, b in enumerate(remap.BLOCS)})
    print("  rung 4:", {b: round(float(extra['delta4'][demographics.GROUPS.index('MALAY'), i]), 4)
                       for i, b in enumerate(remap.BLOCS)})
    print("\nPLAN T10 condition 3 (Brier, common sigma 0.05):")
    print(f"  rung 3 {verdict['r3_brier']:.4f}, rung 4 {verdict['r4_brier']:.4f}, "
          f"difference {verdict['diff']:+.4f}")
    print(f"  within 0.01: {verdict['within_0.01']}; reliability rung3 {verdict['rel3']:.4f} "
          f"vs rung4 {verdict['rel4']:.4f} -> calibration better: {verdict['calibration_better']}")
    print(f"  condition 3 passes: {verdict['condition3']}")
    (BACKTEST_OUT / "bayes_gate_verdict.json").write_text(
        __import__("json").dumps({"table": table.reset_index().to_dict(orient="records"),
                                  "verdict": verdict}, indent=2), encoding="utf-8")
    print(f"\nwrote {(BACKTEST_OUT / 'bayes_gate.csv').relative_to(ingest.ROOT)} and "
          f"bayes_gate_verdict.json")

    # T9 also asks for rung 4 in the same results table as rungs 0-3. Its mechanism
    # differs from rungs 0-2 (simulator vs point shares plus noise), which is exactly
    # why the gate above exists; this table is for comparison, not for the decision.
    data = evaluate.load_backtest("SE-14_to_SE-15")
    baseline = evaluate.baseline_backtest(data)
    models = dict(baseline["models"])
    models["4 bayes, own sigma"] = extra["models"]["4 bayes, own sigma"]
    combined = evaluate.score_table(models, data["actual"], subsets={"swing": data["swing_seats"]})
    path = BACKTEST_OUT / "baselines_2018_2021_with_rung4.csv"
    combined.to_csv(path, float_format="%.6f")
    print(f"wrote {path.relative_to(ingest.ROOT)} (rungs 0-3 plus rung 4 at its own sigma)")
    # Condition 3 is a knife-edge comparison (see docs/decisions.md erratum of
    # 2026-11-11): its sign moves with the draw count and the seed at the registered
    # settings, so it is reported, not enforced. The T9 diagnostics, which are not
    # noise-dominated, still fail the command.
    if not verdict["within_0.01"]:
        print("NOTE: rung 4 is outside the 0.01 margin; the gate's own record says so.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
