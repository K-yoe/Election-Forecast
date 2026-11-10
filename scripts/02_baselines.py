"""Baselines (rungs 0-3) and the 2018 -> 2021 backtest (T6, T7).

Writes:
  outputs/backtest/baselines_2018_2021.csv        scores per rung
  outputs/backtest/baselines_2018_2021_seats.csv  predictions per rung, seat and bloc

The assumptions are in config/backtest.yaml and were fixed before any output was seen.
"""

import pandas as pd

from melaka import evaluate, ingest

NAME = "SE-14_to_SE-15"
OUT = ingest.ROOT / "outputs" / "backtest"


def main() -> None:
    data = evaluate.load_backtest(NAME)
    result = evaluate.baseline_backtest(data)
    OUT.mkdir(parents=True, exist_ok=True)
    result["table"].to_csv(OUT / "baselines_2018_2021.csv", float_format="%.6f")
    result["seats"].to_csv(OUT / "baselines_2018_2021_seats.csv", index=False, float_format="%.6f")

    pd.set_option("display.width", 200)
    noise = data["noise"]
    print(f"== Backtest {NAME}: assumptions (config/backtest.yaml) ==")
    print("Statewide swing, points:", (100 * data["swing"]).round(2).to_dict())
    print("Swing taken from groups:", data["from_groups"].to_dict())
    print(f"Seat noise sigma {noise['sigma']}, {noise['draws']} draws, seed {noise['seed']}")

    print("\n== 2018 group support by non-negative least squares, % ==")
    print((100 * result["group_support"]).round(1).to_string())
    print("\n== Group swing applied by the ethnic rung, points ==")
    print((100 * result["group_swing"]).round(1).to_string())

    t = result["table"]
    print("\n== Scores, all 28 seats (lower is better except seats called) ==")
    print(t[["seats_called", "brier", "log_loss", "seat_error", "share_mae"]].round(4).to_string())
    print("\n== Scores, 10 swing seats ==")
    swing_cols = ["seats_called_swing", "brier_swing", "log_loss_swing", "share_mae_swing"]
    print(t[swing_cols].round(4).to_string())
    blocs = list(data["actual"].columns)
    print("\n== Expected seats by bloc ==")
    seats = t[[f"exp_seats_{k}" for k in blocs]].round(1)
    seats.columns = blocs
    seats.loc["actual result"] = [int(t[f"actual_seats_{k}"].iloc[0]) for k in blocs]
    print(seats.to_string())
    print(f"\nwrote {OUT.relative_to(ingest.ROOT)}/baselines_2018_2021.csv and baselines_2018_2021_seats.csv")


if __name__ == "__main__":
    main()
