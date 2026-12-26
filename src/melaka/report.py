"""Tables, histograms and the tornado chart (T12).

Neutral presentation: the same table shape, colour treatment and rating scale for
every camp, and probabilities with intervals rather than "X will win".
"""

import numpy as np
import pandas as pd

from melaka import simulate
from melaka.config import load_yaml
from melaka.lineup import CAMPS

MAJORITY_LINE = 15
RATINGS = ((0.95, "Safe"), (0.80, "Likely"), (0.60, "Lean"), (0.0, "Toss-up"))
BAR_COLOURS = {camp: colour for camp, colour in zip(
    CAMPS, ("#1f4e79", "#c00000", "#7f7f7f", "#548235", "#bf9000"))}


def rating(probability: float) -> str:
    """PLAN T12 rating scale, applied to the likely winner's probability."""
    probability = float(probability)
    if not 0.0 <= probability <= 1.0:
        raise ValueError(f"probability {probability} is outside [0, 1]")
    for threshold, label in RATINGS:
        if probability >= threshold:
            return label
    raise AssertionError("RATINGS must end at 0.0")


def seat_table(P_win: pd.DataFrame, share_median: pd.DataFrame, share_p10: pd.DataFrame,
               share_p90: pd.DataFrame, presence) -> pd.DataFrame:
    """One row per seat: who stands, P(win) per camp, median share and 80% interval."""
    camps = list(CAMPS)
    seats = list(P_win.index)
    if not (list(share_median.index) == seats == list(presence.index)):
        raise ValueError("the P(win), share and presence tables must cover the same seats")
    rows = []
    for seat in seats:
        standing = [c for c in camps if bool(presence.at[seat, c])]
        record = {"seat": seat, "name": standing, "stands": " ".join(standing)}
        for camp in camps:
            record[f"P_{camp}"] = float(P_win.at[seat, camp])
            record[f"share_{camp}"] = float(share_median.at[seat, camp])
            record[f"p10_{camp}"] = float(share_p10.at[seat, camp])
            record[f"p90_{camp}"] = float(share_p90.at[seat, camp])
        leader = max(camps, key=lambda c: P_win.at[seat, c])
        record["likely"] = leader
        record["rating"] = rating(float(P_win.at[seat, leader]))
        rows.append(record)
    table = pd.DataFrame(rows).set_index("seat")
    return table.drop(columns=["name"])


def seat_table_markdown(table: pd.DataFrame, camps=tuple(CAMPS)) -> str:
    """A readable per-seat table: P(win) per camp and the leading camp's interval."""
    header = ("| Seat | Stands | " + " | ".join(f"P({c})" for c in camps)
              + " | Leader | Leader share, 80% interval | Rating |")
    rule = "|" + "---|" * (len(camps) + 5)
    lines = [header, rule]
    for seat, row in table.iterrows():
        probs = " | ".join(f"{100 * row[f'P_{c}']:.1f}%" for c in camps)
        leader = row["likely"]
        interval = f"{row[f'share_{leader}']:.1f} ({row[f'p10_{leader}']:.1f}-{row[f'p90_{leader}']:.1f})"
        lines.append(f"| {seat} | {row['stands']} | {probs} | {leader} | {interval} | {row['rating']} |")
    return "\n".join(lines)


def seat_histogram(counts: np.ndarray, path, camps=tuple(CAMPS)) -> str:
    """PLAN T12: the seat-count distribution per camp, with the majority line marked."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    counts = np.asarray(counts)
    fig, axes = plt.subplots(1, len(camps), figsize=(3.1 * len(camps), 2.6), sharey=True)
    for ax, camp, index in zip(axes, camps, range(len(camps))):
        values = counts[:, index]
        bins = np.arange(values.min() - 0.5, values.max() + 1.5, 1)
        ax.hist(values, bins=bins, color=BAR_COLOURS[camp], alpha=0.85)
        ax.axvline(MAJORITY_LINE - 0.5, color="black", lw=1, ls="--")
        ax.set_title(f"{camp}\nmean {values.mean():.1f}", fontsize=9)
        ax.set_xlabel("seats won", fontsize=8)
        ax.tick_params(labelsize=7)
    axes[0].set_ylabel("draws", fontsize=8)
    fig.suptitle(f"Seat-count distribution over {len(counts):,} draws; dashed line = {MAJORITY_LINE} seats",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return str(path)


def parameter_quantiles(scenario: dict, draws: int = 8000, seed: int = 2026) -> pd.DataFrame:
    """10th, 50th and 90th percentile of every scenario parameter."""
    import numpy as _np

    rng = _np.random.default_rng(seed)
    params = simulate.draw_scenario_params(scenario, draws, rng)
    rows = {}
    rows["lambda"] = params["lambda"]
    rows["transfer_umno_to_pn"] = params["transfer_umno_to_pn"]
    rows["bersama_share"] = params["bersama_share"]
    rows["bersama_from_ph"] = params["bersama_from_ph"]
    rows["bn_defection"] = params["bn_defection"]
    rows["statewide_error"] = params["statewide_error"]
    for i, group in enumerate(("malay", "chinese", "indian")):
        rows[f"delta_{group}"] = params["delta"][:, i, list(CAMPS).index("MUAFAKAT")]
    rows["delta_bersatu_malay"] = params["delta"][:, 0, list(CAMPS).index("BERSATU")]
    rows["turnout_chinese"] = params["turnout"][:, 1]
    rows["turnout_indian"] = params["turnout"][:, 2]
    table = pd.DataFrame({
        name: [float(np.percentile(values, 10)), float(np.percentile(values, 50)),
               float(np.percentile(values, 90))]
        for name, values in rows.items()
    }, index=["p10", "p50", "p90"]).T
    return table


def params_from(values: dict, draws: int = 1) -> dict:
    """A fixed parameter set as draw arrays, from named scalars."""
    camps = list(CAMPS)
    groups = list(("MALAY", "CHINESE", "INDIAN"))
    delta = np.zeros((draws, len(groups), len(camps)))
    for i, group in enumerate(("malay", "chinese", "indian")):
        delta[:, i, camps.index("MUAFAKAT")] = float(values[f"delta_{group}"])
    delta[:, groups.index("MALAY"), camps.index("BERSATU")] = float(values["delta_bersatu_malay"])
    turnout = np.ones((draws, len(groups)))
    turnout[:, groups.index("CHINESE")] = float(values["turnout_chinese"])
    turnout[:, groups.index("INDIAN")] = float(values["turnout_indian"])
    return {
        "lambda": np.full(draws, float(values["lambda"])),
        "delta": delta,
        "turnout": turnout,
        "transfer_umno_to_pn": np.full(draws, float(values["transfer_umno_to_pn"])),
        "bersama_share": np.full(draws, float(values["bersama_share"])),
        "bersama_from_ph": np.full(draws, float(values["bersama_from_ph"])),
        "bn_defection": np.full(draws, float(values["bn_defection"])),
        "statewide_error": np.full(draws, float(values["statewide_error"])),
    }


def tornado(inputs: dict, path, scenario: str = "base", draws: int = 1500,
            seed: int = 2026) -> pd.DataFrame:
    """PLAN T12: how far the answer moves when one assumption is varied.

    Every parameter is held at its median and moved to its own 10th and 90th
    percentile, one at a time. The scenario itself is included as a row: the same
    table for each other scenario with its parameters at their medians.

    The chart is drawn on expected MUAFAKAT seats rather than on P(MUAFAKAT >= 15),
    because in the base scenario that probability sits near 1 and one assumption at a
    time barely moves it; the majority risk comes from combinations. Seat counts are
    continuous, so the chart can still show which assumption matters.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cfg = simulate.scenario_config()
    campaign = cfg["scenarios"][scenario]
    quantiles = parameter_quantiles(campaign, seed=seed)
    median = {name: float(quantiles.at[name, "p50"]) for name in quantiles.index}

    def run(values):
        params = params_from(values, draws=draws)
        result = simulate.run_fixed(params, inputs["S_draws"], inputs["W"], inputs["presence"],
                                    inputs["y21"], inputs["boost_seats"], inputs["sigma"],
                                    draws, seed)["majority"]
        return result["P_MUAFAKAT>=15"], result["expected_seats"]["MUAFAKAT"]

    base_probability, base_seats = run(median)
    rows = []
    for name in quantiles.index:
        low_probability, low_seats = run({**median, name: float(quantiles.at[name, "p10"])})
        high_probability, high_seats = run({**median, name: float(quantiles.at[name, "p90"])})
        rows.append({"parameter": name, "prob_p10": low_probability, "prob_p90": high_probability,
                     "seats_p10": low_seats, "seats_p90": high_seats,
                     "seat_swing": abs(high_seats - low_seats)})
    for name in cfg["scenarios"]:
        if name == scenario:
            continue
        other = parameter_quantiles(cfg["scenarios"][name], seed=seed)
        values = {key: float(other.at[key, "p50"]) for key in other.index}
        probability, seats = run(values)
        rows.append({"parameter": f"scenario: {name}", "prob_p10": probability, "prob_p90": np.nan,
                     "seats_p10": seats, "seats_p90": np.nan,
                     "seat_swing": abs(seats - base_seats)})
    table = pd.DataFrame(rows).sort_values("seat_swing", ascending=False).reset_index(drop=True)
    table["base_seats"] = base_seats
    table["base_probability"] = base_probability

    fig, ax = plt.subplots(figsize=(8.0, 0.42 * len(table) + 1.7))
    positions = np.arange(len(table))
    for position, row in zip(positions, table.itertuples()):
        if np.isfinite(row.seats_p90):
            low, high = min(row.seats_p10, row.seats_p90), max(row.seats_p10, row.seats_p90)
            ax.barh(position, high - low, left=low, color=BAR_COLOURS["MUAFAKAT"],
                    alpha=0.75, height=0.6)
        else:
            ax.plot([row.seats_p10], [position], marker="o", color=BAR_COLOURS["PH"])
    ax.axvline(base_seats, color="black", lw=1, ls="--")
    ax.axvline(MAJORITY_LINE, color="red", lw=1, ls=":")
    ax.set_yticks(positions)
    ax.set_yticklabels(table["parameter"], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("expected MUAFAKAT seats", fontsize=9)
    ax.set_title(f"Tornado: one assumption at a time, {scenario} scenario.\n"
                 f"Dashed = all at median ({base_seats:.1f}); dotted = {MAJORITY_LINE}-seat line",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return table


def methods_note(run: dict, majority: dict, table: pd.DataFrame) -> str:
    """PLAN T12: the one-page methods note (data, model, priors, scenarios, limits)."""
    cfg = simulate.scenario_config()
    priors = load_yaml("priors.yaml")
    weights = ", ".join(f"{name} {weight:.2f}" for name, weight in cfg["mixture_weights"].items())
    lines = [
        "# PRN Melaka 2026 seat forecast: methods",
        "",
        "A probabilistic forecast of Melaka's 28 state seats for polling day 14 Nov 2026.",
        "It reports probabilities and intervals, never a claim that a camp will win.",
        "",
        "## Data",
        "",
        "- Election results: Malaysian Election Corpus (MECo), CC0, pinned at commit",
        "  `ffb0712`. Melaka state elections SE-13 to SE-16.",
        "- Seat demographics: DOSM Census 2020 by DUN for 25 seats, plus Q4 2024 voter-roll",
        "  figures for N.14, N.15 and N.16. Census figures are a proxy for the roll.",
        "",
        "## Model",
        "",
        "Group support S (3 voter groups x 4 2021 blocs) is estimated by a Bayesian",
        "Dirichlet model fitted on 2021 seat shares, with absent blocs excluded from the",
        "likelihood. The 2026 simulation remaps those blocs to the five 2026 camps",
        "through a scenario lambda, applies group swings on a log-ratio scale, adds seat",
        "noise, transfers the share of camps that did not stand, and adds BERSAMA as its",
        "own layer.",
        "",
        f"- Sampling: {priors['sampling']['draws']} draws, {priors['sampling']['tune']} tune,",
        f"  {priors['sampling']['chains']} chains, seed {priors['sampling']['seed']}.",
        f"- Simulation: {run['draws']:,} draws, seed {run['seed']}, seat noise sigma",
        f"  {run['sigma_seat']:.4f}.",
        f"- Scenario mixture weights: {weights}.",
        "",
        "## Priors",
        "",
        "Dirichlet concentrations on each group's support over [BN, PH, PN, OTHER]:",
        "",
        "| Group | alpha |",
        "|---|---|",
        *[f"| {group} | {values} |" for group, values in priors["alpha"].items()],
        "",
        "## Scenario parameters (medians)",
        "",
        "| Parameter | " + " | ".join(cfg["scenarios"]) + " |",
        "|---" * (len(cfg["scenarios"]) + 1) + "|",
        *[f"| {name} | " + " | ".join(
            f"{float(parameter_quantiles(cfg['scenarios'][sc], seed=2026).at[name, 'p50']):.3f}"
            for sc in cfg["scenarios"]) + " |"
          for name in ("lambda", "transfer_umno_to_pn", "delta_malay", "delta_chinese",
                       "delta_indian", "delta_bersatu_malay", "turnout_chinese",
                       "turnout_indian", "bersama_share", "bersama_from_ph", "bn_defection",
                       "statewide_error")],
        "",
        "Independent variables in the seat table are point probabilities per camp;",
        "the 80% interval is that camp's own share interval, not a joint region, so a",
        "seat's camp intervals need not add up.",
        "",
        "## Model selection",
        "",
        "The Bayesian rung was selected by the pre-registered T10 gate, not because it",
        "is clearly better. At the registered settings it passed condition 3 by 0.0019",
        "Brier with the better calibration, but that margin is inside the simulation",
        "noise: the comparison changes sign with the draw count and the seed, and the",
        "rung-3 score does not depend on the estimated group support under the",
        "registered single-group swing. Rungs 3 and 4 are therefore indistinguishable",
        "on the one Melaka backtest, and either produces an essentially identical",
        "forecast. See docs/decisions.md for the two errata.",
        "",
        "## Result",
        "",
        "| Camp | Expected seats | P(reach 15 seats) |",
        "|---|---|---|",
    ]
    for camp, seats in majority["expected_seats"].items():
        key = {"MUAFAKAT": "P_MUAFAKAT>=15", "PH": "P_PH>=15"}.get(camp)
        probability = f"{100 * majority[key]:.1f}%" if key else "n/a"
        lines.append(f"| {camp} | {seats:.1f} | {probability} |")
    lines += [
        f"| PH + BERSATU (post-election combination) | - | {100 * majority['P_PH+BERSATU>=15']:.1f}% |",
        "",
        f"P(no camp reaches {MAJORITY_LINE}): {100 * majority['P_no_camp>=15']:.1f}%.",
        "",
        "## Limitations",
        "",
        "- Small sample: about 56 boundary-consistent seat results across three different",
        "  coalition systems. One Melaka backtest only.",
        "- Seat demographics are mostly census proxies, and the census overstates the Malay",
        "  share of voters in mixed seats by 6 to 12 points against the three roll figures.",
        "- Ecological inference overstates how sharply groups split; Indian estimates are",
        "  weakly identified (about 5.7% of voters).",
        "- 2021 was a low-turnout election before Undi18 and automatic registration; the",
        "  electorate has grown about 39%.",
        "- No Melaka-specific opinion poll. The scenario parameters carry the forecast and",
        "  the tornado chart shows which assumptions matter.",
        "- Model error is only partly included. Since 2026-11-11 the draws carry a shared",
        "  statewide error (sd 7.5 points, the 2018 to 2021 backtest's statewide miss) and",
        "  a BN-defection parameter, added after the first run was judged too confident",
        "  and not pre-registered. In that backtest the expected seat counts were 12.5",
        "  seats away in total (about 6 seats misplaced, 21 of 28 called correctly).",
        "",
        "## Disclosure",
        "",
        "This project was produced in a parliamentary office. That affiliation is disclosed",
        "in any write-up, and the project is kept separate from office channels so it is",
        "not read as an office or party position. The forecast is private until polls",
        "close on 14 Nov 2026.",
        "",
    ]
    return "\n".join(lines)
