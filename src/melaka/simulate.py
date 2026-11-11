"""Vectorised Monte Carlo simulator (T11).

The T10 gate is pre-registered to score rungs 3 and 4 through the same machinery as
the forecast simulator, without the 2026-only parts (config/backtest.yaml, `gate`).
So the reusable pieces live here and T11 builds the scenario draws on top:

  new_group_support   group support after a log-ratio swing (PLAN T11 step 4)
  group_driven_change the seat-level change that swing implies (PLAN T11 step 5)
  solve_group_swing   the group swing that reproduces a registered statewide swing

Noise, scenario draws, lambda remapping, absent-camp transfers and the BERSAMA layer
are still to come in T11; they are not needed for the gate.
"""

import numpy as np
import pandas as pd

from melaka.remap import BLOCS

EPS = 1e-6
REFERENCE = "PH"     # delta for this bloc is fixed at 0; it absorbs the rest


def _as_array(S, blocs) -> tuple[np.ndarray, tuple[str, ...]]:
    if isinstance(S, pd.DataFrame):
        blocs = tuple(S.columns)
        values = S.to_numpy(dtype=float)
    else:
        blocs = tuple(blocs)
        values = np.asarray(S, dtype=float)
    if values.ndim != 2:
        raise ValueError(f"group support must be groups x blocs, got shape {values.shape}")
    if values.shape[1] != len(blocs):
        raise ValueError(f"group support has {values.shape[1]} columns but {len(blocs)} blocs {blocs}")
    return values, blocs


def new_group_support(S, delta, reference: str = REFERENCE, blocs=BLOCS) -> np.ndarray:
    """Softmax(log(S) + delta) per group, with PH held as the reference.

    Shares are moved on the log-ratio scale, so a group's row stays a share vector.
    log(0) is replaced by log(EPS): only a bloc with exactly no support at all needs
    that, and it keeps the function exact when delta is zero for a positive row.
    """
    S_arr, blocs = _as_array(S, blocs)
    delta = np.asarray(delta, dtype=float)
    if delta.shape != S_arr.shape:
        raise ValueError(f"delta must have the same shape as S ({S_arr.shape}), got {delta.shape}")
    if reference not in blocs:
        raise ValueError(f"reference bloc {reference} is not one of {blocs}")
    ref = blocs.index(reference)
    if np.any(delta[:, ref] != 0):
        raise ValueError(f"the group swing must leave the reference bloc {reference} at zero; "
                         f"got {delta[:, ref]}")
    logits = np.log(np.where(S_arr > 0, S_arr, EPS)) + delta
    logits -= logits.max(axis=1, keepdims=True)
    weights = np.exp(logits)
    return weights / weights.sum(axis=1, keepdims=True)


def group_driven_change(S, W, delta, reference: str = REFERENCE, blocs=BLOCS) -> np.ndarray:
    """Seat-level change implied by a group swing: W @ new - W @ S (PLAN T11 step 5)."""
    S_arr, blocs = _as_array(S, blocs)
    W_arr = np.asarray(W, dtype=float)
    if W_arr.ndim != 2 or W_arr.shape[1] != S_arr.shape[0]:
        raise ValueError(f"W must be seats x groups with {S_arr.shape[0]} groups, got {W_arr.shape}")
    new = new_group_support(S_arr, delta, reference=reference, blocs=blocs)
    return W_arr @ new - W_arr @ S_arr


def solve_group_swing(S, target_swing, w_bar, groups=None, reference: str = REFERENCE,
                      blocs=BLOCS, tol: float = 1e-6) -> np.ndarray:
    """The group swing delta that reproduces a registered statewide swing.

    The statewide group-driven change for bloc k is
        sum_g w_bar_g * (new_gk - S_gk)
    with new_g = softmax(log(S_g) + delta_g) and delta fixed at 0 for the reference
    bloc. Solve the delta of the affected groups so that change equals the registered
    swing, for every non-reference bloc whose support in those groups is above zero
    (config/backtest.yaml, `gate.delta_from_swing`). Blocs and groups that are not
    targeted keep delta = 0 and absorb whatever follows.

    Returns a (groups x blocs) array of zeros except at the solved cells.
    """
    from scipy.optimize import least_squares

    S_arr, blocs = _as_array(S, blocs)
    groups_list = list(S.index) if isinstance(S, pd.DataFrame) else (
        list(groups) if groups is not None else [f"G{i}" for i in range(S_arr.shape[0])])
    target = pd.Series(target_swing, dtype=float).reindex(list(blocs))
    if target.isna().any():
        raise ValueError(f"the statewide swing must name every bloc {list(blocs)}, "
                         f"missing {target.index[target.isna()].tolist()}")
    if abs(target.sum()) > 1e-9:
        raise ValueError(f"the statewide swing must sum to zero across blocs, got {target.sum():.6f}")
    w = pd.Series(w_bar, dtype=float).reindex(groups_list)
    if w.isna().any():
        raise ValueError(f"no electorate weight for groups "
                         f"{w.index[w.isna()].tolist()}")

    ref = list(blocs).index(reference)
    affected = [g for g in groups_list if groups is None or g in list(groups)]
    if not affected:
        raise ValueError(f"no group in {groups} carries the swing; groups are {groups_list}")

    matched = [k for k in range(len(blocs))
               if k != ref
               and (S_arr[[groups_list.index(g) for g in affected], k] > 0).any()]
    unknown = [(groups_list.index(g), k) for g in affected for k in matched
               if S_arr[groups_list.index(g), k] > 0]
    if not unknown:
        return np.zeros_like(S_arr)

    def delta_of(x: np.ndarray) -> np.ndarray:
        d = np.zeros_like(S_arr)
        for (gi, k), value in zip(unknown, x):
            d[gi, k] = value
        return d

    def residual(x: np.ndarray) -> np.ndarray:
        new = new_group_support(S_arr, delta_of(x), reference=reference, blocs=blocs)
        change = w.to_numpy() @ (new - S_arr)
        return np.array([change[k] - target.iloc[k] for k in matched])

    solution = least_squares(residual, np.zeros(len(unknown)),
                             xtol=1e-15, ftol=1e-15, gtol=1e-15)
    if np.max(np.abs(solution.fun)) > tol:
        raise RuntimeError("could not match the registered statewide swing: "
                           f"residual {np.round(solution.fun, 6).tolist()}")
    return delta_of(solution.x)
