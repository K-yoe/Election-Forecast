"""Benchmark models, rungs 0-3 (T6).

Every function predicts seat vote shares for a target election from a base
election. Shares are DataFrames indexed by dun_code with one column per bloc
(or camp); the target election's results are never an input.

Rung 0  previous winner holds   base shares unchanged
Rung 1  uniform swing           base + statewide swing
Rung 2  proportional swing      base x (statewide target / statewide base)
Rung 3  ethnic swing            base + W @ group swing
"""

import numpy as np
import pandas as pd
from scipy.optimize import nnls

TOL = 1e-9


def _check_finite(shares: pd.DataFrame) -> None:
    bad = shares.isna()
    if bad.any().any():
        raise ValueError(f"missing values in seats {shares.index[bad.any(axis=1)].tolist()}, "
                         f"blocs {shares.columns[bad.any(axis=0)].tolist()}")


def _swing_for(base: pd.DataFrame, swing: pd.Series) -> pd.Series:
    missing = [k for k in base.columns if k not in swing.index]
    if missing:
        raise ValueError(f"statewide swing has no value for blocs {missing}")
    return swing.reindex(base.columns)


def _renormalise(shares: pd.DataFrame) -> pd.DataFrame:
    _check_finite(shares)
    shares = shares.clip(lower=0.0)
    total = shares.sum(axis=1)
    if (total <= 0).any():
        raise ValueError(f"no positive share left in seats {total.index[total <= 0].tolist()}")
    return shares.div(total, axis=0)


def statewide(shares: pd.DataFrame, weights: pd.Series) -> pd.Series:
    """Statewide share of each bloc: seat shares weighted by seat votes."""
    w = weights.reindex(shares.index)
    if w.isna().any():
        raise ValueError(f"no weight for seats {w.index[w.isna()].tolist()}")
    return shares.mul(w, axis=0).sum() / w.sum()


def winners(shares: pd.DataFrame) -> pd.Series:
    """Leading bloc in each seat."""
    return shares.idxmax(axis=1)


def previous_winner_holds(base: pd.DataFrame) -> pd.DataFrame:
    """Rung 0: nothing changes, so the previous winner leads again."""
    return base.copy()


def uniform_swing(base: pd.DataFrame, swing: pd.Series) -> pd.DataFrame:
    """Rung 1: add the statewide swing (target minus base) to every seat."""
    return _renormalise(base.add(_swing_for(base, swing), axis=1))


def proportional_swing(base: pd.DataFrame, swing: pd.Series, weights: pd.Series) -> pd.DataFrame:
    """Rung 2: scale each bloc by its statewide target / statewide base ratio."""
    swing = _swing_for(base, swing)
    state_base = statewide(base, weights)
    state_target = state_base + swing
    stuck = [k for k in base.columns if state_base[k] <= 0 and abs(swing[k]) > TOL]
    if stuck:
        raise ValueError(f"proportional swing cannot move blocs with no base share anywhere: {stuck}")
    ratio = (state_target / state_base.where(state_base > 0, 1.0)).where(state_base > 0, 1.0)
    return _renormalise(base.mul(ratio, axis=1))


def group_support_nnls(W: pd.DataFrame, Y: pd.DataFrame) -> pd.DataFrame:
    """Group support S (groups x blocs) by non-negative least squares.

    One regression per bloc (Y_k ~ W @ S_k, S_k >= 0), then each group's row is
    rescaled to sum to 1.
    """
    Y = Y.reindex(W.index)
    if Y.isna().any().any():
        raise ValueError("Y is missing seats that W has")
    S = np.column_stack([nnls(W.to_numpy(dtype=float), Y[k].to_numpy(dtype=float))[0] for k in Y.columns])
    S = pd.DataFrame(S, index=W.columns, columns=Y.columns)
    empty = S.index[S.sum(axis=1) <= 0].tolist()
    if empty:
        raise ValueError(f"NNLS found no support at all for groups {empty}")
    return S.div(S.sum(axis=1), axis=0)


def group_swing(swing: pd.Series, w_bar: pd.Series, from_groups: pd.Series) -> pd.DataFrame:
    """Group swing (groups x blocs) that adds up to the statewide swing.

    from_groups: share of the statewide swing coming from each group (sums to 1).
    w_bar: each group's share of the statewide electorate.
    """
    if abs(swing.sum()) > TOL:
        raise ValueError("statewide swing must sum to zero across blocs")
    from_groups = from_groups.reindex(w_bar.index).fillna(0.0)
    if abs(from_groups.sum() - 1.0) > TOL:
        raise ValueError("swing_from_groups must sum to 1")
    per_group = from_groups / w_bar
    return pd.DataFrame(np.outer(per_group, swing), index=w_bar.index, columns=swing.index)


def cap_group_swing(delta: pd.DataFrame, S: pd.DataFrame) -> pd.DataFrame:
    """Shrink a group's swing so that no bloc's support in that group goes below zero."""
    missing_blocs = [k for k in delta.columns if k not in S.columns]
    missing_groups = [g for g in delta.index if g not in S.index]
    if missing_blocs or missing_groups:
        raise ValueError(f"group support has no blocs {missing_blocs} or groups {missing_groups}")
    S = S.loc[delta.index, delta.columns]
    losing = delta < 0
    room = (S / -delta).where(losing)            # how much of the swing each loss can absorb
    factor = room.min(axis=1).clip(upper=1.0).fillna(1.0)
    return delta.mul(factor, axis=0)


def ethnic_swing(base: pd.DataFrame, W: pd.DataFrame, delta: pd.DataFrame) -> pd.DataFrame:
    """Rung 3: move each seat by its own group mix, share_i = base_i + W_i @ delta."""
    missing = sorted(set(base.index) - set(W.index))
    if missing:
        raise ValueError(f"no group shares (W) for seats {missing}")
    W = W.loc[base.index, list(delta.index)]
    change = pd.DataFrame(W.to_numpy() @ delta[base.columns].to_numpy(), index=base.index, columns=base.columns)
    return _renormalise(base + change)


def apply_presence(shares: pd.DataFrame, presence: pd.DataFrame) -> pd.DataFrame:
    """Blocs with no candidate in a seat get share 0; the rest are rescaled."""
    presence = presence.reindex(index=shares.index, columns=shares.columns)
    if presence.isna().any().any():
        raise ValueError("presence does not cover every seat and bloc")
    return _renormalise(shares.where(presence.astype(bool), 0.0))


def win_probabilities(shares: pd.DataFrame, sigma: float, draws: int, seed: int,
                      presence: pd.DataFrame | None = None) -> pd.DataFrame:
    """Share of noisy draws each bloc wins: N(0, sigma) noise per seat and bloc.

    Noise is drawn in dun_code order, so the result does not depend on row order.
    """
    sigma = float(sigma)
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError(f"seat noise sigma must be finite and >= 0, got {sigma!r}")
    draws = int(draws)
    if draws <= 0:
        raise ValueError(f"draws must be a positive integer, got {draws!r}")
    _check_finite(shares)
    order = shares.index
    shares = shares.sort_index()
    rng = np.random.default_rng(seed)
    noisy = shares.to_numpy(dtype=float) + sigma * rng.standard_normal((draws, *shares.shape))
    if presence is not None:
        standing = presence.reindex(index=shares.index, columns=shares.columns).to_numpy(dtype=bool)
        noisy = np.where(standing, noisy, -np.inf)
    lead = noisy.argmax(axis=2)                                   # draws x seats
    wins = (lead[:, :, None] == np.arange(shares.shape[1])).mean(axis=0)
    return pd.DataFrame(wins, index=shares.index, columns=shares.columns).loc[order]


def run_rungs(base: pd.DataFrame, W: pd.DataFrame, weights: pd.Series, swing: pd.Series,
              from_groups: pd.Series, presence: pd.DataFrame) -> dict:
    """Predicted shares for rungs 0-3, with blocs that do not stand set to zero.

    Returns {"shares": {rung name: DataFrame}, "group_support": S, "group_swing": delta}.
    """
    S = group_support_nnls(W, base)
    w_bar = statewide(W.loc[base.index], weights)
    delta = cap_group_swing(group_swing(swing.reindex(base.columns), w_bar, from_groups), S)
    shares = {
        "0 previous winner holds": previous_winner_holds(base),
        "1 uniform swing": uniform_swing(base, swing),
        "2 proportional swing": proportional_swing(base, swing, weights),
        "3 ethnic swing": ethnic_swing(base, W, delta),
    }
    shares = {name: apply_presence(pred, presence) for name, pred in shares.items()}
    return {"shares": shares, "group_support": S, "group_swing": delta}
