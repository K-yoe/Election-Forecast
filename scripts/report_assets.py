"""Build the charts and the data bundle for the Word report (not part of the T11-T13 pipeline)."""

import json
import pathlib
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
FORECAST = ROOT / "outputs" / "forecast"
BAYES = ROOT / "outputs" / "bayes"
BACKTEST = ROOT / "outputs" / "backtest"
ASSETS = ROOT / "outputs" / "report_assets"
ASSETS.mkdir(parents=True, exist_ok=True)

CAMPS = ["MUAFAKAT", "PH", "BERSATU", "BERSAMA", "OTHER"]
COLOURS = {"MUAFAKAT": "#1f4e79", "PH": "#c00000", "BERSATU": "#7f7f7f",
           "BERSAMA": "#548235", "OTHER": "#bf9000"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def read_diagnostics(path):
    text = pathlib.Path(path).read_text(encoding="utf-8")

    def grab(pattern, cast=float):
        match = re.search(pattern, text)
        return cast(match.group(1)) if match else None

    rows = {}
    for group in ("MALAY", "CHINESE", "INDIAN"):
        line = re.search(rf"^\| {group} \| (.+) \|$", text, re.M)
        if line:
            cells = [cell.strip() for cell in line.group(1).split("|")]
            rows[group] = []
            for cell in cells:
                mean, interval = cell.split("(")
                low, high = interval.replace(")", "").split("-")
                rows[group].append([float(mean), float(low), float(high)])
    return {
        "r_hat": grab(r"\| R-hat \| < [\d.]+ \| max ([\d.]+) \|"),
        "ess": grab(r"\| ESS bulk \| > \d+ \| min (\d+) \|", int),
        "divergences": re.search(r"\| Divergences \|.*?\| (\d+) of (\d+)", text).group(1) + " of "
                        + re.search(r"\| Divergences \|.*?\| (\d+) of (\d+)", text).group(2),
        "kappa": grab(r"kappa: mean ([\d.]+)"),
        "kappa_low": grab(r"kappa: mean [\d.]+ \(90% ([\d.]+)"),
        "kappa_high": grab(r"kappa: mean [\d.]+ \(90% [\d.]+ to ([\d.]+)"),
        "sigma": grab(r"floored at [\d.]+: \*\*([\d.]+)\*\*"),
        "ppc_mae": grab(r"standing cells: ([\d.]+) points"),
        "corr": grab(r"signed seat error\) = ([+-]?[\d.]+)"),
        "pareto": grab(r"Seats above it: (\d+)", int),
        "support": rows,
    }


def chart_seat_probabilities(table):
    fig, ax = plt.subplots(figsize=(7.4, 6.4))
    ordered = table.sort_values("P_MUAFAKAT")
    left = np.zeros(len(ordered))
    for camp in CAMPS:
        values = 100 * ordered[f"P_{camp}"].to_numpy()
        ax.barh(range(len(ordered)), values, left=left, color=COLOURS[camp], label=camp, height=0.82)
        left += values
    ax.set_yticks(range(len(ordered)))
    ax.set_yticklabels([f"{seat} {row['likely'][:3]}" for seat, row in ordered.iterrows()], fontsize=7)
    ax.set_xlabel("probability each camp wins the seat, %")
    ax.set_xlim(0, 100)
    ax.axvline(50, color="black", lw=0.8, ls="--")
    ax.set_title("Win probability by seat, ranked (label = seat and current leader)", fontsize=10)
    ax.legend(ncol=5, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.06), frameon=False)
    fig.tight_layout()
    fig.savefig(ASSETS / "chart_seat_probabilities.png", dpi=150)
    plt.close(fig)


def chart_scenarios(scenario_rows):
    fig, ax = plt.subplots(figsize=(7.4, 3.0))
    names = [row["scenario"] for row in scenario_rows]
    x = np.arange(len(names))
    width = 0.36
    ax.bar(x - width / 2, [row["MUAFAKAT"] for row in scenario_rows], width,
           color=COLOURS["MUAFAKAT"], label="MUAFAKAT")
    ax.bar(x + width / 2, [row["PH"] for row in scenario_rows], width, color=COLOURS["PH"], label="PH")
    ax.axhline(15, color="black", lw=0.9, ls=":")
    ax.annotate("15-seat majority line", (len(names) - 0.55, 15.4), fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("expected seats")
    ax.set_title("Expected seats by scenario, with the majority line", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(ASSETS / "chart_scenarios.png", dpi=150)
    plt.close(fig)


def chart_seat_distribution(counts):
    fig, ax = plt.subplots(figsize=(7.4, 2.8))
    values = counts["MUAFAKAT"]
    bins = np.arange(values.min() - 0.5, values.max() + 1.5)
    ax.hist(values, bins=bins, color=COLOURS["MUAFAKAT"], alpha=0.85)
    ax.axvline(14.5, color="red", lw=1, ls="--")
    ax.annotate(f"15-seat majority: {100 * (values >= 15).mean():.1f}% of draws",
                (15.0, ax.get_ylim()[1] * 0.9), fontsize=8, color="red")
    ax.set_xlabel("MUAFAKAT seats")
    ax.set_ylabel("draws")
    ax.set_title(f"MUAFAKAT seat-count distribution over {len(values):,} simulation draws", fontsize=10)
    fig.tight_layout()
    fig.savefig(ASSETS / "chart_seat_distribution.png", dpi=150)
    plt.close(fig)


def chart_group_support(support):
    fig, ax = plt.subplots(figsize=(7.4, 2.8))
    groups = list(support)
    bottom = np.zeros(len(groups))
    width = 0.5
    for index, camp in enumerate([c for c in CAMPS if c != "BERSAMA"]):
        values = np.array([support[g][index][0] for g in groups])
        ax.bar(groups, values, width, bottom=bottom, color=COLOURS[camp], label=camp)
        bottom += values
    ax.set_ylabel("% of the group")
    ax.set_title("Estimated 2021 group support, posterior mean (PH reference)", fontsize=10)
    ax.legend(ncol=4, fontsize=7, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.35))
    fig.tight_layout()
    fig.savefig(ASSETS / "chart_group_support.png", dpi=150)
    plt.close(fig)


def main():
    table = pd.read_csv(FORECAST / "seat_table.csv", index_col=0)
    counts = pd.read_parquet(FORECAST / "seat_counts.parquet")
    majority = json.loads((FORECAST / "majority.json").read_text())
    run = json.loads((FORECAST / "run.json").read_text())
    scenario_check = pd.read_csv(FORECAST / "scenario_check.csv", index_col=0)
    diagnostics = read_diagnostics(BAYES / "diagnostics.md")
    gate = pd.read_csv(BACKTEST / "bayes_gate.csv", index_col=0)
    sensitivity_path = BACKTEST / "bayes_gate_sensitivity.csv"
    sensitivity = (pd.read_csv(sensitivity_path).to_dict(orient="records")
                   if sensitivity_path.exists() else [])

    scenario_rows = []
    for name in run["scenarios"]:
        block = pd.read_csv(FORECAST / f"scenario_{name}_P_win.csv", index_col=0)
        scenario_rows.append({"scenario": name,
                              "MUAFAKAT": float(block["MUAFAKAT"].sum()),
                              "PH": float(block["PH"].sum())})
    scenario_rows.append({"scenario": "mixture", "MUAFAKAT": majority["expected_seats"]["MUAFAKAT"],
                          "PH": majority["expected_seats"]["PH"]})

    chart_seat_probabilities(table)
    chart_scenarios(scenario_rows)
    chart_seat_distribution(counts)
    chart_group_support(diagnostics["support"])

    seat_rows = []
    for seat, row in table.iterrows():
        leader = row["likely"]
        seat_rows.append({
            "seat": seat, "stands": row["stands"],
            "P": {camp: float(row[f"P_{camp}"]) for camp in CAMPS},
            "leader": leader,
            "share": float(row[f"share_{leader}"]),
            "p10": float(row[f"p10_{leader}"]),
            "p90": float(row[f"p90_{leader}"]),
            "rating": row["rating"],
        })

    bundle = {
        "run": run, "majority": majority, "scenarios": scenario_rows,
        "scenario_check": scenario_check.reset_index().to_dict(orient="records"),
        "seats": seat_rows, "diagnostics": diagnostics,
        "gate": gate.reset_index().to_dict(orient="records"),
        "gate_sensitivity": sensitivity,
        "counts_summary": {"mean": float(counts["MUAFAKAT"].mean()),
                           "p10": float(counts["MUAFAKAT"].quantile(0.10)),
                           "p90": float(counts["MUAFAKAT"].quantile(0.90)),
                           "min": int(counts["MUAFAKAT"].min())},
    }
    (ASSETS / "report_data.json").write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    for image in ("seat_histogram", "tornado"):
        source = FORECAST / f"{image}.png"
        if source.exists():
            (ASSETS / f"chart_{image}_original.png").write_bytes(source.read_bytes())
    print("assets written to", ASSETS)
    print("seats", len(seat_rows), "| charts", 4)


if __name__ == "__main__":
    main()
