"""Run the T11 forecast simulation and the PLAN 7.3 scenario predictive check.

  python scripts/04_simulate.py --check     # scenario predictive check only (no seat output)
  python scripts/04_simulate.py --draws 10000 --seed 2026 --out outputs/forecast

The scenario check prints the implied statewide camp shares and Malay support for
MUAFAKAT per scenario. PLAN 7.3 requires it to be run and reviewed BEFORE the full
simulation, so nothing here reports seat-level results in --check mode.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from melaka import bayes, demographics, ingest, lineup, remap, report, simulate
from melaka.config import load_yaml

GROUPS = list(demographics.GROUPS)
TRANSFER_PARTIES = ("PAS", "WAWASAN", "GERAKAN")


def forecast_inputs(trace_path):
    """Everything the simulator needs, in dun_code order."""
    import arviz as az

    ballots, stats = ingest.load_ballots(), ingest.load_stats()
    W = demographics.electorate_shares(demographics.load_demographics())
    y21 = remap.bloc_shares(ballots, stats, "SE-15").reindex(W.index)
    presence = lineup.presence_matrix(lineup.build_lineup(ballots)).reindex(W.index)
    lu = lineup.build_lineup(ballots)
    boost_codes = sorted(lu[(lu.camp == "MUAFAKAT") & lu.party.isin(TRANSFER_PARTIES)].dun_code)
    boost_seats = [W.index.get_loc(code) for code in boost_codes]
    voters = stats[stats.election == "SE-16"].set_index("dun_code").voters_total.reindex(W.index)
    if voters.isna().any():
        raise ValueError(f"no 2026 electorate for seats {voters.index[voters.isna()].tolist()}")

    idata = az.from_netcdf(trace_path)
    S_draws = idata.posterior["S"].values.reshape(-1, len(GROUPS), len(remap.BLOCS))
    actual = remap.bloc_shares(ballots, stats, "SE-15").reindex(W.index)
    mu = pd.DataFrame(idata.posterior["mu"].mean(dim=["chain", "draw"]).values,
                      index=list(W.index), columns=list(remap.BLOCS))
    sigma = bayes.seat_residual_sigma(remap.bloc_shares(ballots, stats, "SE-15", zero_adjust=True),
                                      mu, presence_2018_or_2021(ballots, "SE-15"))
    return {"W": W, "presence": presence, "y21": y21, "boost_seats": boost_seats,
            "voters": voters, "S_draws": S_draws, "sigma": sigma, "actual": actual}


def presence_2018_or_2021(ballots, election):
    return remap.bloc_presence(ballots, election)


def statewide(params, S, W, presence, y21, boost_seats, voters, camps):
    """Statewide camp shares for one draw, weighted by the 2026 electorate, sigma 0."""
    from melaka import simulate as sim

    share = sim.seat_shares(S, params, 0, W, presence, y21, boost_seats,
                            sigma=0.0, rng=np.random.default_rng(0))
    w = voters.reindex(W.index).to_numpy()
    return (share * w[:, None]).sum(axis=0) / w.sum()


def scenario_check(inputs, samples=400, seed=2026):
    """PLAN 7.3: implied statewide shares and Malay MUAFAKAT support per scenario."""
    cfg = simulate.scenario_config()
    camps = list(cfg["camps"])
    rng = np.random.default_rng(seed)
    rows = []
    for name, scenario in cfg["scenarios"].items():
        params = simulate.draw_scenario_params(scenario, samples, rng)
        picked = rng.integers(0, len(inputs["S_draws"]), size=samples)
        shares, malay = [], []
        for d in range(samples):
            S = inputs["S_draws"][picked[d]]
            shares.append(statewide(_one(params, d), S, inputs["W"], inputs["presence"],
                                    inputs["y21"], inputs["boost_seats"], inputs["voters"], camps))
            base = remap.remap_to_2026(S, float(params["lambda"][d]))
            malay.append(simulate.swing_camps(base, params["delta"][d])[GROUPS.index("MALAY")])
        shares = np.array(shares)
        malay = np.array(malay)
        record = {"scenario": name, "story": scenario["story"]}
        for i, camp in enumerate(camps):
            record[f"{camp}_med"] = 100 * np.median(shares[:, i])
            record[f"{camp}_p10"] = 100 * np.percentile(shares[:, i], 10)
            record[f"{camp}_p90"] = 100 * np.percentile(shares[:, i], 90)
        record["MalayMuafakat_med"] = 100 * np.median(malay[:, camps.index("MUAFAKAT")])
        record["MalayMuafakat_p10"] = 100 * np.percentile(malay[:, camps.index("MUAFAKAT")], 10)
        record["MalayMuafakat_p90"] = 100 * np.percentile(malay[:, camps.index("MUAFAKAT")], 90)
        rows.append(record)
    return pd.DataFrame(rows).set_index("scenario")


def _one(params, d):
    return {key: (value[d:d + 1] if isinstance(value, np.ndarray) else value)
            for key, value in params.items()}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="scenario predictive check only")
    parser.add_argument("--report", action="store_true", help="build the T12 report artifacts")
    parser.add_argument("--samples", type=int, default=400, help="draws for --check")
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--trace", default=str(ingest.ROOT / "outputs" / "bayes" / "trace.nc"))
    parser.add_argument("--out", default=str(ingest.ROOT / "outputs" / "forecast"))
    args = parser.parse_args(argv)

    inputs = forecast_inputs(args.trace)
    pd.set_option("display.width", 250)

    print("== PLAN 7.3 scenario predictive check (no seat output) ==")
    print(f"sigma_seat {inputs['sigma']:.4f}, {args.samples} draws per scenario, seed {args.seed}\n")
    table = scenario_check(inputs, samples=args.samples, seed=args.seed)
    cols = ["MUAFAKAT_med", "MUAFAKAT_p10", "MUAFAKAT_p90", "PH_med", "PH_p10", "PH_p90",
            "BERSATU_med", "BERSATU_p10", "BERSATU_p90", "BERSAMA_med", "BERSAMA_p10",
            "BERSAMA_p90", "OTHER_med", "OTHER_p10", "OTHER_p90"]
    print("Statewide camp shares, % (median and 80% interval), weighted by the 2026 electorate:")
    print(table[cols].round(1).to_string())
    print("\nMalay support for MUAFAKAT, %:")
    print(table[["MalayMuafakat_med", "MalayMuafakat_p10", "MalayMuafakat_p90"]].round(1).to_string())
    for name, row in table.iterrows():
        print(f"\n{name}: {row['story']}")
    print("\n2021 actual statewide: BN 38.4, PH 35.8, PN 24.3, OTHER 1.5 (before any remap).")
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    import hashlib

    config_sha = hashlib.sha256(
        (ingest.ROOT / "config" / "scenarios.yaml").read_bytes()).hexdigest()
    if args.check:
        # A check must never overwrite the committed audit artifact, nor write any
        # seat-level output: the plan requires the check to precede the full run.
        path = out / "scenario_check_preview.csv"
        table.to_csv(path, float_format="%.3f")
        (out / "scenario_check_preview.json").write_text(json.dumps({
            "samples": args.samples, "seed": args.seed,
            "config_scenarios_sha256": config_sha,
        "trace_sha256": __import__("hashlib").sha256(Path(args.trace).read_bytes()).hexdigest(),
        "trace_path": str(Path(args.trace).name), "seat_output_written": False,
        }, indent=2), encoding="utf-8")
        print(f"\nwrote {path} (preview only; no seat output)")
        return 0
    table.to_csv(out / "scenario_check.csv", float_format="%.3f")
    print(f"\n== full simulation: {args.draws} draws, seed {args.seed} ==")
    result = simulate.simulate_forecast(inputs["S_draws"], inputs["W"], inputs["presence"],
                                        inputs["y21"], inputs["boost_seats"], inputs["sigma"],
                                        draws=args.draws, seed=args.seed)
    print("\nMixture, expected seats and majority probabilities:")
    print({k: (round(v, 1) if isinstance(v, float) else v) for k, v in result["majority"]["expected_seats"].items()})
    for key in ("P_MUAFAKAT>=15", "P_PH>=15", "P_PH+BERSATU>=15", "P_no_camp>=15"):
        print(f"  {key}: {result['majority'][key]:.3f}")
    for name, block in result["per_scenario"].items():
        print(f"\n[{name}] expected seats {block['majority']['expected_seats']}")

    result["P_win"].to_csv(out / "mixture_P_win.csv", float_format="%.4f")
    for kind in ("share_median", "share_p10", "share_p90"):
        result[kind].to_csv(out / f"mixture_{kind}.csv", float_format="%.4f")
    pd.DataFrame(result["counts"], columns=list(simulate.CAMPS)).astype("int16").to_parquet(
        out / "seat_counts.parquet")
    (out / "majority.json").write_text(json.dumps(result["majority"], indent=2), encoding="utf-8")
    for name, block in result["per_scenario"].items():
        block["P_win"].to_csv(out / f"scenario_{name}_P_win.csv", float_format="%.4f")
        block["share_median"].to_csv(out / f"scenario_{name}_shares.csv", float_format="%.4f")
    (out / "run.json").write_text(json.dumps({
        "draws": result["draws"], "seed": result["seed"], "sigma_seat": inputs["sigma"],
        "mixture_weights": simulate.scenario_config()["mixture_weights"],
        "scenarios": sorted(result["per_scenario"]),
        "camps": list(simulate.CAMPS),
        "check_samples": args.samples, "check_seed": args.seed,
        "config_scenarios_sha256": config_sha,
        "trace_sha256": __import__("hashlib").sha256(Path(args.trace).read_bytes()).hexdigest(),
        "trace_path": str(Path(args.trace).name),
        "tornado_draws": 1200,
    }, indent=2), encoding="utf-8")
    print(f"\nwrote {out}/ (P_win, shares, seat counts, majority, per scenario)")

    if args.report:
        print("\n== T12 report ==")
        presence = inputs["presence"].reindex(index=inputs["W"].index, columns=list(report.CAMPS))
        table = report.seat_table(result["P_win"], result["share_median"], result["share_p10"],
                                  result["share_p90"], presence)
        table.to_csv(out / "seat_table.csv", float_format="%.4f")
        report.seat_histogram(result["counts"], out / "seat_histogram.png")
        tornado = report.tornado(inputs, out / "tornado.png", draws=1200, seed=args.seed)
        tornado.to_csv(out / "tornado.csv", float_format="%.4f")
        (out / "METHODS.md").write_text(
            report.methods_note({"draws": result["draws"], "seed": result["seed"],
                                 "sigma_seat": inputs["sigma"]}, result["majority"], table),
            encoding="utf-8")
        ratings = table["rating"].value_counts()
        summary = [
            "# PRN Melaka 2026 forecast: report",
            "",
            f"{result['draws']:,} draws, seed {result['seed']}, "
            f"{len(result['per_scenario'])} scenarios equally weighted.",
            "",
            "## Majority probabilities",
            "",
            "| Outcome | Probability |",
            "|---|---|",
        ]
        for key in ("P_MUAFAKAT>=15", "P_PH>=15", "P_PH+BERSATU>=15", "P_no_camp>=15"):
            summary.append(f"| {key.replace('_', ' ').replace('P ', 'P(')}) | "
                           f"{100 * result['majority'][key]:.1f}% |")
        per_scenario_majority = ", ".join(
            f"{name} {100 * block['majority']['P_MUAFAKAT>=15']:.1f}%"
            for name, block in result["per_scenario"].items())
        summary += [
            "",
            "PH + BERSATU is a post-election combination, not a declared coalition.",
            "",
            "**Conditional on the model.** The draws include a shared statewide error",
            "(sd 7.5 points, the size of the 2018 to 2021 backtest's statewide miss) and",
            "a BN-defection parameter. Both were added on 2026-11-11 after the first run",
            "(99.5%) was judged too confident, and are not pre-registered; see",
            "docs/decisions.md. They do not cover every way the model can be wrong: in",
            "that backtest the expected seat counts were 12.5 seats away in total, about",
            "6 seats misplaced, with 21 of 28 called correctly. The forecast starts from",
            "each seat's 2021 result, so it largely restates the 2021 combined result for",
            "the pact's parties plus the assumed changes. P(MUAFAKAT >= 15) by scenario:",
            f"{per_scenario_majority}.",
        ]
        summary += ["", "## Expected seats", "", "| Camp | Expected |", "|---|---|"]
        for camp, seats in result["majority"]["expected_seats"].items():
            summary.append(f"| {camp} | {seats:.1f} |")
        summary += ["", "## Per-scenario expected seats", "", "| Scenario | MUAFAKAT | PH | Others |", "|---|---|---|---|"]
        for name, block in result["per_scenario"].items():
            seats = block["majority"]["expected_seats"]
            others = sum(v for k, v in seats.items() if k not in ("MUAFAKAT", "PH"))
            summary.append(f"| {name} | {seats['MUAFAKAT']:.1f} | {seats['PH']:.1f} | {others:.1f} |")
        summary += ["", "## Ratings", ""]
        for label, count in ratings.items():
            summary.append(f"- {label}: {int(count)} seats")
        review_seats = simulate.scenario_config().get("lambda_review", {}).get("seats", [])
        if review_seats:
            summary += ["", "## Seats where one lambda may misstate the 2021 PN vote", "",
                        "In these two seats the 2021 PN vote was Bersatu's. The forecast applies",
                        "the same statewide lambda as everywhere else and reports them separately",
                        "rather than inventing a second unregistered assumption.", "",
                        "| Seat | P(MUAFAKAT) | P(PH) | P(BERSATU) |", "|---|---|---|---|"]
            for seat in review_seats:
                row = table.loc[seat]
                summary.append(f"| {seat} | {100 * row['P_MUAFAKAT']:.1f}% | "
                               f"{100 * row['P_PH']:.1f}% | {100 * row['P_BERSATU']:.1f}% |")
        moved = pd.concat([tornado["prob_p10"], tornado["prob_p90"]]).dropna()
        lowest = float(moved.min()) if len(moved) else float("nan")
        summary += ["", "## Seat table", "", report.seat_table_markdown(table),
                    "", "## Assumption sensitivity", "",
                    "Tornado chart: `tornado.png`, base scenario. P(MUAFAKAT reaches 15) is "
                    f"{100 * float(tornado['base_probability'].iloc[0]):.1f}% with every parameter at its median; "
                    "moving one assumption at a time to its own 10th or 90th percentile (or "
                    f"switching scenario) takes it as low as {100 * lowest:.1f}%. "
                    "The majority comes from combinations of assumptions, so the chart varies "
                    "expected seats; largest swings:", ""]
        for row in tornado.head(5).itertuples():
            if np.isfinite(row.seats_p90):
                summary.append(f"- {row.parameter}: {row.seats_p10:.1f} to "
                               f"{row.seats_p90:.1f} seats")
            else:
                summary.append(f"- {row.parameter}: {row.seats_p10:.1f} seats (point estimate)")
        summary += ["", "See METHODS.md for data, model, priors, scenario weights and limitations."]
        (out / "REPORT.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
        print(f"ratings: {dict(ratings)}")
        print(f"largest tornado swings (seats): "
              f"{[(r.parameter, round(r.seat_swing, 1)) for r in tornado.head(4).itertuples()]}")
        print(f"wrote REPORT.md, METHODS.md, seat_table.csv, seat_histogram.png, tornado.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
