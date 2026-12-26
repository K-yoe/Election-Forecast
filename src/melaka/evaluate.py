"""Brier, log loss, seat error and share error (T7).

The three array functions follow PLAN T7. `score` and `score_table` apply them
to forecasts held as DataFrames indexed by dun_code.
"""

import numpy as np
import pandas as pd

from melaka import baselines, demographics, ingest, remap
from melaka.config import load_yaml


def brier_multiclass(P, winner_idx):
    """P: (n_seats, K) win probabilities; winner_idx: (n_seats,) int."""
    O = np.zeros_like(P)
    O[np.arange(len(P)), winner_idx] = 1
    return float(np.mean(np.sum((P - O) ** 2, axis=1)))


def log_loss(P, winner_idx, eps=1e-3):
    p = np.clip(P[np.arange(len(P)), winner_idx], eps, 1)
    return float(-np.mean(np.log(p)))


def seat_error(P, winner_idx, K):
    expected = P.sum(axis=0)
    actual = np.bincount(winner_idx, minlength=K)
    return expected, actual, np.abs(expected - actual)


def share_mae(pred: pd.DataFrame, actual: pd.DataFrame) -> float:
    """Mean absolute error of predicted vote shares over all seats and blocs.

    Averages over every cell including the blocs that did not stand, so it is not
    comparable with an error computed over standing cells only.
    """
    aligned = actual.reindex(index=pred.index, columns=pred.columns)
    if aligned.isna().any().any():
        raise ValueError("pred and actual cover different seats or blocs")
    return float((pred - aligned).abs().to_numpy().mean())


def score(P: pd.DataFrame, pred: pd.DataFrame, actual: pd.DataFrame, seats: list[str] | None = None) -> dict:
    """Score win probabilities P and predicted shares against actual shares.

    The winner of a seat is the bloc with the largest actual share.
    """
    for name, df in (("P", P), ("pred", pred)):
        if df.isna().any().any():
            bad = df.index[df.isna().any(axis=1)].tolist()
            raise ValueError(f"{name} has missing values in seats {bad}")
        if set(df.columns) != set(actual.columns):
            diff = sorted(set(df.columns) ^ set(actual.columns))
            raise ValueError(f"{name} and the actual results have different blocs: {diff}")
        if set(df.index) != set(actual.index):
            diff = sorted(set(df.index) ^ set(actual.index))
            raise ValueError(f"{name} and the actual results cover different seats: {diff}")
    index = sorted(actual.index) if seats is None else list(seats)
    cols = list(actual.columns)
    P, pred, actual = P.loc[index, cols], pred.loc[index, cols], actual.loc[index, cols]
    Pm = P.to_numpy(dtype=float)
    if (np.abs(Pm.sum(axis=1) - 1.0) > 1e-6).any():
        raise ValueError("win probabilities in each seat must sum to 1")
    winner = actual.to_numpy().argmax(axis=1)
    expected, won, err = seat_error(Pm, winner, len(cols))
    out = {
        "n_seats": len(index),
        "seats_called": int((Pm.argmax(axis=1) == winner).sum()),
        "brier": brier_multiclass(Pm, winner),
        "log_loss": log_loss(Pm, winner),
        "seat_error": float(err.sum()),
        "share_mae": share_mae(pred, actual),
    }
    out.update({f"exp_seats_{k}": float(e) for k, e in zip(cols, expected)})
    out.update({f"actual_seats_{k}": int(a) for k, a in zip(cols, won)})
    return out


def score_table(models: dict, actual: pd.DataFrame, subsets: dict[str, list[str]] | None = None) -> pd.DataFrame:
    """One row per model. models: name -> (P, predicted shares).

    Each subset (e.g. swing seats) adds its own columns with the suffix _<name>.
    """
    rows = {}
    for name, (P, pred) in models.items():
        row = score(P, pred, actual)
        for label, seats in (subsets or {}).items():
            sub = score(P, pred, actual, seats=seats)
            row.update({f"{k}_{label}": v for k, v in sub.items() if not k.startswith(("exp_", "actual_"))})
        rows[name] = row
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index.name = "model"
    return table


def _checked_noise(noise: dict) -> dict:
    """Reject a NaN sigma, a non-positive draw count or a non-integer seed."""
    sigma = float(noise["sigma"])
    draws = int(noise["draws"])
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError(f"seat noise sigma must be finite and >= 0, got {sigma!r}")
    if draws <= 0:
        raise ValueError(f"draws must be a positive integer, got {draws!r}")
    return {**noise, "sigma": sigma, "draws": draws, "seed": int(noise["seed"])}


def check_backtest_config(bt: dict) -> None:
    """Raise if a backtest's swing does not name every bloc, or names unknown groups."""
    blocs = set(remap.BLOCS)
    swing = set(bt["statewide_swing"])
    if swing != blocs:
        raise ValueError(f"statewide_swing must name exactly the blocs {sorted(blocs)}: "
                         f"missing {sorted(blocs - swing)}, unknown {sorted(swing - blocs)}")
    groups = set(load_yaml("demographics.yaml")["groups"]["order"])
    unknown = set(bt["swing_from_groups"]) - groups
    if unknown:
        raise ValueError(f"swing_from_groups names unknown groups {sorted(unknown)}")
    registered = sum(float(v) for v in bt["statewide_swing"].values())
    if abs(registered) > 1e-9:
        raise ValueError(f"statewide_swing must sum to zero across blocs, got {registered}")


def prediction_inputs(name: str) -> dict:
    """Everything a prediction may use for a backtest in config/backtest.yaml.

    Nothing here reads the target election's votes, results or turnout:
    `presence` comes from its nomination list only.
    """
    cfg = load_yaml("backtest.yaml")
    bt = cfg["backtests"][name]
    check_backtest_config(bt)
    ballots, stats = ingest.load_ballots(), ingest.load_stats()
    valid = stats[stats.election == bt["base"]].set_index("dun_code").votes_valid.sort_index()
    return {
        "name": name,
        "base": remap.bloc_shares(ballots, stats, bt["base"]),
        "presence": remap.bloc_presence(ballots, bt["target"]),
        "W": demographics.electorate_shares(demographics.load_demographics()),
        "weights": valid,
        "swing": pd.Series(bt["statewide_swing"], dtype=float),
        "from_groups": pd.Series(bt["swing_from_groups"], dtype=float),
        "noise": _checked_noise(cfg["seat_noise"]),
        "swing_seats": list(cfg["swing_seats"]),
    }


def load_backtest(name: str) -> dict:
    """prediction_inputs plus `actual`, the target results, used for scoring only."""
    data = prediction_inputs(name)
    target = load_yaml("backtest.yaml")["backtests"][name]["target"]
    data["actual"] = remap.bloc_shares(ingest.load_ballots(), ingest.load_stats(), target)
    return data


def seat_table(models: dict, actual: pd.DataFrame) -> pd.DataFrame:
    """Long table: one row per model, seat and bloc."""
    truth = actual.rename_axis(index="dun_code", columns="bloc").stack().rename("actual_share").reset_index()
    truth["won"] = truth.actual_share == truth.groupby("dun_code").actual_share.transform("max")
    parts = []
    for name, (P, pred) in models.items():
        long = pd.concat(
            [pred.rename_axis(index="dun_code", columns="bloc").stack().rename("pred_share"),
             P.rename_axis(index="dun_code", columns="bloc").stack().rename("p_win")], axis=1,
        ).reset_index()
        long.insert(0, "model", name)
        parts.append(long.merge(truth, on=["dun_code", "bloc"], how="left", sort=False))
    return pd.concat(parts, ignore_index=True)


def baseline_backtest(data: dict) -> dict:
    """Run rungs 0-3 on the inputs from `load_backtest` and score them."""
    rungs = baselines.run_rungs(data["base"], data["W"], data["weights"], data["swing"],
                                data["from_groups"], data["presence"])
    noise = data["noise"]
    models = {
        name: (baselines.win_probabilities(pred, noise["sigma"], noise["draws"], noise["seed"],
                                           data["presence"]), pred)
        for name, pred in rungs["shares"].items()
    }
    return {
        "models": models,
        "table": score_table(models, data["actual"], subsets={"swing": data["swing_seats"]}),
        "seats": seat_table(models, data["actual"]),
        "group_support": rungs["group_support"],
        "group_swing": rungs["group_swing"],
    }


def calibration(P, winner_idx, standing=None, bins: int | None = None) -> dict:
    """Reliability, resolution, uncertainty and ECE of win probabilities (T9).

    This is the measure pre-registered in config/backtest.yaml (gate.calibration) for
    the T10 tie-break. A cell is one seat and one standing bloc, binned by its
    predicted win probability; `reliability` is the binned mean squared gap between
    the forecast and the observed frequency (the Murphy decomposition term), and it is
    the tie-break. The Brier score decomposes into reliability, resolution and
    uncertainty (exactly so when the forecasts are constant within a bin), so two rungs
    within 0.01 of each other can still differ in how the error splits: one may be
    sharper, the other better calibrated.

    standing: boolean (seats x blocs) mask of the blocs that stood. Absent blocs are
    structurally 0 and never win, so they add 0 to both reliability and resolution and
    would only dilute the cell count.
    """
    cfg = load_yaml("backtest.yaml")["gate"]["calibration"]
    bins = int(cfg["bins"] if bins is None else bins)
    if bins < 1:
        raise ValueError(f"bins must be at least 1, got {bins}")
    P = np.asarray(P, dtype=float)
    winner_idx = np.asarray(winner_idx)
    if P.ndim != 2:
        raise ValueError(f"win probabilities must be a 2-D seats x blocs array, got {P.shape}")
    if len(winner_idx) != len(P):
        raise ValueError(f"{len(P)} seats of probabilities but {len(winner_idx)} winners")
    if not np.isfinite(P).all():
        raise ValueError("win probabilities have missing or non-finite values")
    if ((P < 0) | (P > 1)).any():
        raise ValueError("win probabilities must lie in [0, 1]")
    if standing is None:
        mask = np.ones(P.shape, dtype=bool)
    else:
        mask = np.asarray(standing, dtype=bool)
        if mask.shape != P.shape:
            raise ValueError(f"standing mask must have the same shape as the probabilities: "
                             f"{mask.shape} vs {P.shape}")
    observed = np.zeros(P.shape, dtype=bool)
    observed[np.arange(len(P)), winner_idx] = True

    p, o = P[mask], observed[mask]
    n = p.size
    if n == 0:
        raise ValueError("no cells to score")
    o_bar = float(o.mean())
    edges = np.linspace(0.0, 1.0, bins + 1)
    which = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)

    reliability = resolution = ece = 0.0
    for b in range(bins):
        sel = which == b
        n_b = int(sel.sum())
        if n_b == 0:
            continue
        p_bar, o_b = float(p[sel].mean()), float(o[sel].mean())
        reliability += n_b * (p_bar - o_b) ** 2
        resolution += n_b * (o_b - o_bar) ** 2
        ece += n_b * abs(p_bar - o_b)
    return {
        # All terms are on the per-cell scale: reliability - resolution + uncertainty
        # equals the mean squared error per cell, exactly. Two rungs share the same
        # cells, so their reliabilities are directly comparable.
        "reliability": reliability / n,
        "resolution": resolution / n,
        "uncertainty": o_bar * (1 - o_bar),
        "expected_calibration_error": ece / n,
        "n_cells": int(n),
        "bins": bins,
    }


GATE_RUNG3 = "3 ethnic swing (NNLS)"
GATE_RUNG4 = "4 bayes, common sigma"


def gate_verdict(table: pd.DataFrame) -> dict:
    """PLAN T10 condition 3 on the pre-registered gate table.

    Rung 4 passes if its Brier is no worse than rung 3's, or within 0.01 of it with
    the better calibration (config/backtest.yaml, `gate.pass_if` and
    `gate.calibration.tie_break`). Non-finite scores raise rather than quietly
    failing the condition.
    """
    scores = table[["brier", "reliability"]].to_numpy(dtype=float)
    if not np.isfinite(scores).all():
        raise ValueError(f"gate table has missing scores:\n{table}")
    r3, r4 = table.loc[GATE_RUNG3], table.loc[GATE_RUNG4]
    within = bool(r4["brier"] <= r3["brier"] + 0.01)
    calibration_better = bool(r4["reliability"] < r3["reliability"])
    return {
        "r3_brier": float(r3["brier"]), "r4_brier": float(r4["brier"]),
        "diff": float(r4["brier"] - r3["brier"]),
        "within_0.01": within,
        "rel3": float(r3["reliability"]), "rel4": float(r4["reliability"]),
        "calibration_better": calibration_better,
        "condition3": bool(r4["brier"] <= r3["brier"]
                           or (within and calibration_better)),
    }
