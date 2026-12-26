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

from melaka import remap
from melaka.config import load_yaml
from melaka.demographics import GROUPS
from melaka.lineup import CAMPS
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


def rung_shares(base, W, presence, S_draws, delta, sigma: float, draws: int, seed: int,
                reference: str = REFERENCE, blocs=BLOCS) -> np.ndarray:
    """Share draws for one rung through the T10 gate mechanism, (draws, seats, blocs).

    share_i = base_i + (W_i @ new - W_i @ S) + noise, with the group support S resampled
    from its draws, blocks that did not stand set to 0, clipped at 0 and renormalised
    (config/backtest.yaml `gate.mechanism`). A point estimate is passed as one draw.
    """
    base_arr, blocs = _as_array(base, blocs)
    W_arr = np.asarray(W, dtype=float)
    standing = np.asarray(presence, dtype=bool)
    S_draws = np.asarray(S_draws, dtype=float)
    if S_draws.ndim == 2:
        S_draws = S_draws[None, ...]
    if S_draws.ndim != 3 or S_draws.shape[1:] != (W_arr.shape[1], len(blocs)):
        raise ValueError(f"S_draws must be draws x groups x blocs "
                         f"({W_arr.shape[1]}, {len(blocs)}), got {S_draws.shape}")
    if standing.shape != base_arr.shape:
        raise ValueError(f"presence must be seats x blocs {base_arr.shape}, got {standing.shape}")
    rng = np.random.default_rng(seed)
    which = (rng.integers(0, len(S_draws), size=draws) if len(S_draws) > 1
             else np.zeros(draws, dtype=int))
    out = np.empty((draws, *base_arr.shape))
    for d, i in enumerate(which):
        S = S_draws[i]
        change = W_arr @ new_group_support(S, delta, reference=reference, blocs=blocs) - W_arr @ S
        share = base_arr + change + sigma * rng.standard_normal(base_arr.shape)
        share = np.where(standing, share, 0.0).clip(min=0.0)
        total = share.sum(axis=1, keepdims=True)
        out[d] = share / total
    return out


def win_fractions(shares, index=None, blocs=BLOCS) -> pd.DataFrame:
    """Share of the draws each bloc wins, (seats x blocs).

    index labels the seats. Pass the seats' own index: the default RangeIndex must
    not be reindexed onto string seat codes, which silently turns every win
    probability into NaN.
    """
    values = np.asarray(shares, dtype=float)
    if values.ndim != 3:
        raise ValueError(f"shares must be draws x seats x blocs, got {values.shape}")
    if index is not None and len(index) != values.shape[1]:
        raise ValueError(f"{len(index)} seat labels for {values.shape[1]} seats of draws")
    lead = values.argmax(axis=2)
    wins = (lead[:, :, None] == np.arange(values.shape[2])).mean(axis=0)
    return pd.DataFrame(wins, index=index, columns=list(blocs))


# ---------------------------------------------------------------------------
# T11: the forecast simulator
# ---------------------------------------------------------------------------

SCENARIOS_CFG = "scenarios.yaml"
SCENARIO_KEYS = (
    "lambda", "transfer_umno_to_pn", "delta_malay", "delta_chinese", "delta_indian",
    "delta_bersatu_malay", "turnout_chinese", "turnout_indian", "bersama_share",
    "bersama_from_ph", "bn_defection", "statewide_error",
)


def _check_defection_split(split) -> dict:
    """bn_defection_split: known camps (not MUAFAKAT) or 'abstain', summing to 1."""
    if not isinstance(split, dict) or not split:
        raise ValueError("bn_defection_split must map camps (or 'abstain') to fractions")
    unknown = set(split) - set(CAMPS) - {"abstain"}
    if unknown:
        raise ValueError(f"bn_defection_split names unknown camps {sorted(unknown)}")
    if "MUAFAKAT" in split:
        raise ValueError("bn_defection_split cannot send defecting BN voters back to MUAFAKAT")
    total = sum(float(v) for v in split.values())
    if abs(total - 1.0) > 1e-9:
        raise ValueError(f"bn_defection_split must sum to 1, got {total}")
    return split


def scenario_config(scenarios_cfg: dict | None = None) -> dict:
    """Parsed config/scenarios.yaml, validated. Never hard-code a scenario in code."""
    cfg = scenarios_cfg if scenarios_cfg is not None else load_yaml(SCENARIOS_CFG)
    camps = list(cfg["camps"])
    if camps != list(CAMPS):
        raise ValueError(f"scenarios camps must be {list(CAMPS)}, got {camps}")
    weights = cfg["mixture_weights"]
    unknown = set(weights) ^ set(cfg["scenarios"])
    if unknown:
        raise ValueError(f"mixture_weights and scenarios disagree about {sorted(unknown)}")
    if abs(sum(float(w) for w in weights.values()) - 1.0) > 1e-9:
        raise ValueError(f"mixture weights must sum to 1, got {sum(weights.values())}")
    for name, scenario in cfg["scenarios"].items():
        missing = [k for k in SCENARIO_KEYS if k not in scenario]
        if missing:
            raise ValueError(f"scenario {name} is missing {missing}")
        if scenario["transfer_umno_to_pn"].get("dist") is None:
            raise ValueError(f"scenario {name} transfer_umno_to_pn has no distribution")
        if scenario["bn_defection"].get("dist") != "beta":
            raise ValueError(f"scenario {name} bn_defection must be a beta (a fraction in [0, 1])")
    _check_defection_split(cfg.get("bn_defection_split"))
    for absent, rule in cfg["transfers"].items():
        if absent == "reason":
            continue
        if absent not in camps:
            raise ValueError(f"transfer rule names absent camp {absent!r}, not one of {camps}")
        if absent != absent.strip():
            raise ValueError(f"transfer rule key {absent!r} has stray whitespace")
        if rule == "proportional":
            continue
        unknown_camps = set(rule) - set(camps) - {"abstain"}
        if unknown_camps:
            raise ValueError(f"transfer rule for absent {absent} names unknown camps "
                             f"{sorted(unknown_camps)}")
        total = sum(float(v) for v in rule.values())
        if abs(total - 1.0) > 1e-9:
            raise ValueError(f"transfer rule for absent {absent} must sum to 1, got {total}")
    return cfg


def _sample(spec: dict, rng, size: int) -> np.ndarray:
    dist = spec.get("dist")
    if dist == "beta":
        return rng.beta(float(spec["a"]), float(spec["b"]), size)
    if dist == "studentt":
        return float(spec["mu"]) + float(spec["sigma"]) * rng.standard_t(int(spec["nu"]), size)
    if dist == "normal":
        return float(spec["mu"]) + float(spec["sigma"]) * rng.standard_normal(size)
    raise ValueError(f"unsupported distribution {dist!r} in config/scenarios.yaml")


def draw_scenario_params(scenario: dict, draws: int, rng) -> dict:
    """Every scenario parameter for `draws` draws (PLAN T11 step 3)."""
    camps = list(CAMPS)
    groups = list(GROUPS)
    lam = _sample(scenario["lambda"], rng, draws)
    if (lam < 0).any() or (lam > 1).any():
        raise ValueError("lambda draws must lie in [0, 1]; check the beta parameters")
    delta = np.zeros((draws, len(groups), len(camps)))
    for gi, group in enumerate(groups):
        delta[:, gi, camps.index("MUAFAKAT")] = _sample(scenario[f"delta_{group.lower()}"], rng, draws)
    delta[:, groups.index("MALAY"), camps.index("BERSATU")] = _sample(
        scenario["delta_bersatu_malay"], rng, draws)
    turnout = np.ones((draws, len(groups)))
    turnout[:, groups.index("CHINESE")] = _sample(scenario["turnout_chinese"], rng, draws)
    turnout[:, groups.index("INDIAN")] = _sample(scenario["turnout_indian"], rng, draws)
    return {
        "lambda": lam,
        "delta": delta,
        "turnout": turnout,
        "transfer_umno_to_pn": _sample(scenario["transfer_umno_to_pn"], rng, draws),
        "bersama_share": _sample(scenario["bersama_share"], rng, draws),
        "bersama_from_ph": _sample(scenario["bersama_from_ph"], rng, draws),
        "bn_defection": _sample(scenario["bn_defection"], rng, draws),
        "statewide_error": _sample(scenario["statewide_error"], rng, draws),
    }


def swing_camps(base, delta) -> np.ndarray:
    """softmax(log(base) + delta) per group (PLAN T11 step 4), PH as the reference."""
    base = np.asarray(base, dtype=float)
    delta = np.asarray(delta, dtype=float)
    ref = list(CAMPS).index("PH")
    if np.any(delta[..., ref] != 0):
        raise ValueError("the group swing must leave the reference camp PH at zero")
    if base.shape != delta.shape:
        raise ValueError(f"base and delta must match, got {base.shape} and {delta.shape}")
    logits = np.log(np.where(base > 0, base, EPS)) + delta
    logits -= logits.max(axis=-1, keepdims=True)
    weights = np.exp(logits)
    return weights / weights.sum(axis=-1, keepdims=True)


def check_sim_inputs(sigma, draws, seed) -> tuple[float, int, int]:
    """Reject a NaN sigma, a non-positive draw count or a non-integer seed early.

    A NaN sigma silently produced an all-first-camp winner because argmax over NaN
    returns the first index, and that looked like a clean forecast.
    """
    sigma = float(sigma)
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError(f"seat noise sigma must be finite and >= 0, got {sigma!r}")
    draws = int(draws)
    if draws <= 0:
        raise ValueError(f"draws must be a positive integer, got {draws!r}")
    return sigma, draws, int(seed)


def transfer_absent(share, presence, rules: dict) -> np.ndarray:
    """Hand an absent camp's share on per config/scenarios.yaml `transfers` (step 7)."""
    share = np.array(share, dtype=float, copy=True)
    standing = np.asarray(presence, dtype=bool)
    camps = list(CAMPS)
    for absent in ("BERSATU", "PH"):
        rule = rules.get(absent)
        if rule is None or rule == "proportional":
            continue
        ai = camps.index(absent)
        gone = ~standing[:, ai]
        if not gone.any():
            continue
        moved = np.clip(share[gone, ai], 0.0, None).copy()
        for target, fraction in rule.items():
            if target == "abstain":
                continue
            ti = camps.index(target)
            orphans = gone & ~standing[:, ti]
            if orphans.any():
                raise ValueError(f"transfer rule for {absent} sends share to {target}, which "
                                 f"does not stand in the same seat; that share would be lost")
            share[gone, ti] += moved * float(fraction)
        share[gone, ai] = 0.0
    if rules.get("OTHER") == "proportional":
        oi = camps.index("OTHER")
        gone = ~standing[:, oi]
        if gone.any():
            moved = share[gone, oi].copy()
            spread = share[gone].copy()
            spread[:, oi] = 0.0
            total = spread.sum(axis=1)
            scale = np.where(total > 0, moved / np.where(total > 0, total, 1.0), 0.0)
            share[gone] = spread * (1.0 + scale[:, None])
            share[gone, oi] = 0.0
    return share


def bersama_layer(share, presence, bersama_share: float, bersama_from_ph: float) -> np.ndarray:
    """BERSAMA as its own layer: d*b from PH, the rest proportionally (PLAN step 8)."""
    share = np.array(share, dtype=float, copy=True)
    standing = np.asarray(presence, dtype=bool)
    camps = list(CAMPS)
    bi, phi = camps.index("BERSAMA"), camps.index("PH")
    rows = np.where(standing[:, bi])[0]
    if len(rows) == 0 or bersama_share <= 0:
        return share
    b = float(bersama_share)
    take = np.minimum(b * float(bersama_from_ph), share[rows, phi])
    share[rows, phi] -= take
    rest = b - take
    others = [k for k in range(len(camps)) if k not in (bi, phi)]
    spread = share[np.ix_(rows, others)]
    total = spread.sum(axis=1)
    fraction = np.where(total > 0, rest / np.where(total > 0, total, 1.0), 0.0)
    share[np.ix_(rows, others)] = spread * (1.0 - fraction[:, None])
    share[rows, bi] += b
    return share


def bn_defection(share, presence, bn21, fraction: float, skip_seats, split: dict) -> np.ndarray:
    """Move `fraction` of each seat's 2021 BN share off MUAFAKAT, by `split`.

    Seats in skip_seats (the PAS/Wawasan/Gerakan seats, already covered by
    transfer_umno_to_pn) are left alone. A target camp that does not stand in the
    seat, and the 'abstain' part, leave the seat; the caller renormalises.
    """
    share = np.array(share, dtype=float, copy=True)
    standing = np.asarray(presence, dtype=bool)
    camps = list(CAMPS)
    mu = camps.index("MUAFAKAT")
    active = np.ones(share.shape[0], dtype=bool)
    active[np.asarray(list(skip_seats), dtype=int)] = False
    lost = np.minimum(float(fraction) * np.asarray(bn21, dtype=float), share[:, mu]) * active
    share[:, mu] -= lost
    for target, part in split.items():
        if target == "abstain":
            continue
        ti = camps.index(target)
        share[:, ti] += lost * float(part) * standing[:, ti]
    return share


def statewide_shift(share, presence, error: float) -> np.ndarray:
    """Move `error` of share from MUAFAKAT to PH (negative: the other way) in every
    seat where both stand, clipped so neither share goes below zero."""
    share = np.array(share, dtype=float, copy=True)
    standing = np.asarray(presence, dtype=bool)
    camps = list(CAMPS)
    mu, ph = camps.index("MUAFAKAT"), camps.index("PH")
    both = standing[:, mu] & standing[:, ph]
    move = np.clip(float(error), -share[:, ph], share[:, mu]) * both
    share[:, mu] -= move
    share[:, ph] += move
    return share


def seat_shares(S, params, i, W, presence, y21, boost_seats, sigma, rng,
                rules: dict | None = None, defection_split: dict | None = None) -> np.ndarray:
    """One draw's seats x camps shares (PLAN T11 steps 4-9, plus the 2026-11-11
    BN defection and shared statewide error; see config/scenarios.yaml)."""
    camps = list(CAMPS)
    defection = float(params["bn_defection"][i])        # KeyError if a caller omits them
    error = float(params["statewide_error"][i])
    split = _check_defection_split(defection_split if defection_split is not None
                                   else scenario_config()["bn_defection_split"])
    lam = float(params["lambda"][i])
    base = remap.remap_to_2026(S, lam)
    new = swing_camps(base, params["delta"][i])
    W = np.asarray(W, dtype=float)
    weight = W * params["turnout"][i][None, :]
    pred21 = W @ base
    pred26 = weight @ new / weight.sum(axis=1, keepdims=True)
    share = remap.remap_to_2026(np.asarray(y21, dtype=float), lam) + (pred26 - pred21)
    share = np.clip(share + sigma * rng.standard_normal(share.shape), 0.0, None)
    if len(boost_seats):
        share[np.asarray(boost_seats), camps.index("MUAFAKAT")] *= float(
            params["transfer_umno_to_pn"][i])
    share = transfer_absent(share, presence,
                            rules if rules is not None else scenario_config()["transfers"])
    bn21 = np.asarray(y21, dtype=float)[:, list(remap.BLOCS).index("BN")]
    share = bn_defection(share, presence, bn21, defection, boost_seats, split)
    share = bersama_layer(share, presence, float(params["bersama_share"][i]),
                          float(params["bersama_from_ph"][i]))
    share = statewide_shift(share, presence, error)
    share = np.where(np.asarray(presence, dtype=bool), share, 0.0)
    share = np.clip(share, 0.0, None)
    total = share.sum(axis=1, keepdims=True)
    if (total <= 0).any():
        raise ValueError("a seat's shares collapsed to zero; check the transfers")
    return share / total


def seat_win_probabilities(shares) -> np.ndarray:
    """(seats, camps) share of draws in which each camp wins the seat."""
    shares = np.asarray(shares, dtype=float)
    lead = shares.argmax(axis=2)
    return (lead[:, :, None] == np.arange(shares.shape[2])).mean(axis=0)


def seat_counts(shares) -> np.ndarray:
    """(draws, camps) how many seats each camp wins in each draw."""
    shares = np.asarray(shares, dtype=float)
    lead = shares.argmax(axis=2)
    return (lead[:, :, None] == np.arange(shares.shape[2])).astype(np.int64).sum(axis=1)


def majority_probabilities(counts, line: int = 15) -> dict:
    """PLAN T11 output: the chance each camp, or the PH+BERSATU pair, reaches 15 seats."""
    camps = list(CAMPS)
    counts = np.asarray(counts)
    totals = counts.sum(axis=1)
    if len(set(totals.tolist())) != 1:
        raise ValueError("every draw must allocate the same number of seats")
    muafakat, ph, bersatu = (counts[:, camps.index(c)] for c in ("MUAFAKAT", "PH", "BERSATU"))
    return {
        "P_MUAFAKAT>=15": float((muafakat >= line).mean()),
        "P_PH>=15": float((ph >= line).mean()),
        "P_PH+BERSATU>=15": float(((ph + bersatu) >= line).mean()),
        "P_no_camp>=15": float((counts.max(axis=1) < line).mean()),
        "expected_seats": {c: float(counts[:, i].mean()) for i, c in enumerate(camps)},
        "n_seats": int(totals[0]),
    }


def simulate_forecast(S_draws, W, presence, y21, boost_seats, sigma, draws: int = 10000,
                      seed: int = 2026, scenarios_cfg: dict | None = None) -> dict:
    """The T11 simulation: per-scenario results and the mixture over all draws.

    S_draws: posterior draws of group support, (n, groups, blocs).
    W, presence, y21: seats x groups, seats x camps, seats x blocs (2021 shares).
    boost_seats: seat positions where the MUAFAKAT share is multiplied by
    transfer_umno_to_pn (the PAS/Wawasan/Gerakan seats).
    """
    cfg = scenario_config(scenarios_cfg)
    sigma, draws, seed = check_sim_inputs(sigma, draws, seed)
    camps = list(CAMPS)
    rng = np.random.default_rng(seed)
    S_draws = np.asarray(S_draws, dtype=float)
    if S_draws.ndim != 3 or S_draws.shape[1:] != (len(GROUPS), len(BLOCS)):
        raise ValueError(f"S_draws must be posterior x groups x blocs, got {S_draws.shape}")
    seats = list(presence.index) if hasattr(presence, "index") else None
    if seats is not None and hasattr(y21, "index") and list(y21.index) != seats:
        raise ValueError("presence and y21 must be in the same seat order; reindex both to W.index")
    presence = np.asarray(presence, dtype=bool)
    n_seats = W.shape[0]
    if presence.shape != (n_seats, len(camps)):
        raise ValueError(f"presence must be {n_seats} x {len(camps)}, got {presence.shape}")

    names = [n for n in cfg["scenarios"] if float(cfg["mixture_weights"][n]) > 0]
    weights = np.array([float(cfg["mixture_weights"][n]) for n in names])
    counts = np.floor(weights * draws).astype(int)
    counts[0] += draws - int(counts.sum())

    if seats is None:
        seats = [f"seat{i}" for i in range(n_seats)]
    all_shares = np.empty((draws, n_seats, len(camps)))
    per_scenario, position = {}, 0
    for name, n in zip(names, counts):
        params = draw_scenario_params(cfg["scenarios"][name], n, rng)
        picked = (rng.integers(0, len(S_draws), size=n) if len(S_draws) > 1
                  else np.zeros(n, dtype=int))
        block = np.empty((n, n_seats, len(camps)))
        for d in range(n):
            block[d] = seat_shares(S_draws[picked[d]], params, d, W, presence, y21,
                                   boost_seats, sigma, rng, cfg["transfers"],
                                   cfg["bn_defection_split"])
        all_shares[position:position + n] = block
        position += n
        counts_scenario = seat_counts(block)
        per_scenario[name] = {
            "draws": int(n),
            "P_win": pd.DataFrame(seat_win_probabilities(block), index=seats, columns=camps),
            "majority": majority_probabilities(counts_scenario),
            "share_median": pd.DataFrame(np.median(block, axis=0), index=seats, columns=camps),
        }

    mixture_counts = seat_counts(all_shares)
    return {
        "camps": camps,
        "draws": int(draws),
        "seed": int(seed),
        "P_win": pd.DataFrame(seat_win_probabilities(all_shares), index=seats, columns=camps),
        "share_median": pd.DataFrame(np.median(all_shares, axis=0), index=seats, columns=camps),
        "share_p10": pd.DataFrame(np.percentile(all_shares, 10, axis=0), index=seats, columns=camps),
        "share_p90": pd.DataFrame(np.percentile(all_shares, 90, axis=0), index=seats, columns=camps),
        "counts": mixture_counts,
        "majority": majority_probabilities(mixture_counts),
        "per_scenario": per_scenario,
        "shares": all_shares,
    }

def run_fixed(params: dict, S_draws, W, presence, y21, boost_seats, sigma,
              draws: int, seed: int, rules: dict | None = None) -> dict:
    """Run the forecast with one fixed parameter set (no mixture, no scenario draws).

    Used by the T12 tornado chart, which holds every parameter at its median and
    varies one at a time.
    """
    sigma, draws, seed = check_sim_inputs(sigma, draws, seed)
    rng = np.random.default_rng(seed)
    cfg = scenario_config()
    rules = rules if rules is not None else cfg["transfers"]
    presence_arr = np.asarray(presence, dtype=bool)
    seats = list(presence.index) if hasattr(presence, "index") else [
        f"seat{i}" for i in range(W.shape[0])]
    S_draws = np.asarray(S_draws, dtype=float)
    picked = (rng.integers(0, len(S_draws), size=draws) if len(S_draws) > 1
              else np.zeros(draws, dtype=int))
    block = np.empty((draws, W.shape[0], len(CAMPS)))
    for d in range(draws):
        single = {}
        for key, value in params.items():
            if isinstance(value, np.ndarray) and len(value) > 1:
                single[key] = value[d:d + 1]
            elif isinstance(value, np.ndarray):
                single[key] = value
            else:
                single[key] = value
        block[d] = seat_shares(S_draws[picked[d]], single, 0, W, presence_arr, y21,
                               boost_seats, sigma, rng, rules, cfg["bn_defection_split"])
    counts = seat_counts(block)
    return {
        "counts": counts,
        "majority": majority_probabilities(counts),
        "P_win": pd.DataFrame(seat_win_probabilities(block), index=seats, columns=list(CAMPS)),
        "share_median": pd.DataFrame(np.median(block, axis=0), index=seats, columns=list(CAMPS)),
        "shares": block,
    }
