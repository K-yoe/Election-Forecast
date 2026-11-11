"""Past-election bloc shares and the 2021-bloc to 2026-camp remap (T4).

Bloc rules come from config/bloc_map.yaml (section ``blocs``). The remap follows
PLAN Section 3.3; lambda is a scenario parameter supplied by the caller.
Absent-camp transfers happen later, in the simulator.
"""

import numpy as np
import pandas as pd

from melaka.config import bloc_map
from melaka.ingest import PROCESSED
from melaka.lineup import CAMPS

BLOCS: tuple[str, ...] = tuple(bloc_map()["blocs"]["order"])
SHARE_ELECTIONS = {"SE-15": "2021", "SE-14": "2018"}


def assign_bloc(df: pd.DataFrame, election: str, blocs_cfg: dict | None = None) -> pd.Series:
    """Bloc for each row, from the MECo coalition coded at nomination."""
    cfg = blocs_cfg or bloc_map()["blocs"]
    rules = cfg["by_election"][election]  # KeyError for elections with no rule
    unknown = (set(rules["coalition"].values()) | {cfg["default"]}) - set(cfg["order"])
    if unknown:
        raise ValueError(f"bloc rules for {election} use blocs not in blocs.order: {sorted(unknown)}")
    return df.coalition.map(rules["coalition"]).fillna(cfg["default"]).astype(object)


def bloc_votes(ballots: pd.DataFrame, election: str) -> pd.DataFrame:
    """Seats x blocs table of votes (int), indexed by dun_code."""
    b = ballots[ballots.election == election].copy()
    b["bloc"] = assign_bloc(b, election)
    votes = b.pivot_table(index="dun_code", columns="bloc", values="votes", aggfunc="sum", fill_value=0)
    votes = votes.reindex(columns=list(BLOCS), fill_value=0).sort_index().astype("int64")
    votes.columns.name = None
    return votes


def bloc_presence(ballots: pd.DataFrame, election: str) -> pd.DataFrame:
    """Boolean seats x blocs table: did the bloc have a candidate in the seat?

    Built from the nomination list only (who stood), not from votes.
    """
    b = ballots[ballots.election == election]
    counts = pd.crosstab(b.dun_code, assign_bloc(b, election))
    presence = counts.reindex(columns=list(BLOCS), fill_value=0).sort_index() > 0
    presence.index.name, presence.columns.name = "dun_code", None
    return presence


def shares_from_votes(votes: pd.DataFrame, valid: pd.Series, zero_adjust: bool = False) -> pd.DataFrame:
    """Bloc share = bloc votes / votes_valid. Rows sum to 1.

    zero_adjust: (votes + c) / (votes_valid + c * n_blocs), renormalised, with c
    from config. Gives zero-free shares for the Dirichlet likelihood.
    """
    valid = valid.reindex(votes.index)
    if not (valid > 0).all():
        bad = valid.index[~(valid > 0)].tolist()
        raise ValueError(f"votes_valid is missing or 0 in {bad} (uncontested or unknown seat)")
    gap = votes.sum(axis=1) - valid
    if (gap != 0).any():
        bad = gap[gap != 0].index.tolist()
        raise ValueError(f"candidate votes do not add up to votes_valid in {bad}")
    if zero_adjust:
        c = float(bloc_map()["blocs"]["zero_adjust_pseudo_count"])
        sh = (votes + c).div(valid + c * votes.shape[1], axis=0)
    else:
        sh = votes.div(valid, axis=0)
    return sh.div(sh.sum(axis=1), axis=0)


def bloc_shares(ballots: pd.DataFrame, stats: pd.DataFrame, election: str,
                zero_adjust: bool = False) -> pd.DataFrame:
    """Seats x blocs vote shares for one past election, indexed by dun_code."""
    votes = bloc_votes(ballots, election)
    valid = stats[stats.election == election].set_index("dun_code").votes_valid
    return shares_from_votes(votes, valid, zero_adjust=zero_adjust)


def _lambda_array(lam, arr: np.ndarray) -> np.ndarray:
    """Coerce lambda to something that means what the caller intended.

    One value applies to every seat. One value per draw is accepted when the shares
    carry a leading draw axis. A lambda per *seat* is refused: it broadcasts silently
    against a seats x blocs table and would pair every seat with its own draw, which
    is never what the forecast wants.
    """
    lam = np.asarray(lam, dtype=float)
    if lam.size == 1:
        return lam
    if arr.ndim > 2 and lam.size == arr.shape[0]:
        return lam.reshape((arr.shape[0],) + (1,) * (arr.ndim - 2))
    raise ValueError(
        f"lambda must be one value, or one per draw when the shares carry a draw axis; "
        f"a lambda per seat is not supported (shares {arr.shape}, lambda {lam.shape})")


def remap_to_2026(shares, lam):
    """2021 blocs [BN, PH, PN, OTHER] -> 2026 camps (PLAN Section 3.3).

    MUAFAKAT = BN + lam * PN; BERSATU = (1 - lam) * PN; PH = PH; OTHER = OTHER;
    BERSAMA = 0 (it did not exist in 2021).

    shares: DataFrame with the bloc columns (returns a DataFrame with camp
    columns), or an array whose last axis is the blocs in BLOCS order (returns an
    array whose last axis is the camps in CAMPS order). lam broadcasts against
    shares[..., 0], e.g. lam[:, None] for draws x seats x blocs.
    """
    for_validation = np.asarray(lam, dtype=float)
    if np.isnan(for_validation).any() or (for_validation < 0).any() or (for_validation > 1).any():
        raise ValueError("lambda must be in [0, 1]")
    if isinstance(shares, pd.DataFrame):
        values = shares[list(BLOCS)].to_numpy(dtype=float)
        out = _remap(values, _lambda_array(lam, values))
        return pd.DataFrame(out, index=shares.index, columns=list(CAMPS))
    values = np.asarray(shares, dtype=float)
    return _remap(values, _lambda_array(lam, values))


def _remap(arr: np.ndarray, lam: np.ndarray) -> np.ndarray:
    if arr.shape[-1] != len(BLOCS):
        raise ValueError(f"last axis must have {len(BLOCS)} blocs {BLOCS}, got {arr.shape[-1]}")
    bn, ph, pn, other = (arr[..., BLOCS.index(k)] for k in ("BN", "PH", "PN", "OTHER"))
    camp = {
        "MUAFAKAT": bn + lam * pn,
        "PH": ph,
        "BERSATU": (1.0 - lam) * pn,
        "BERSAMA": np.zeros_like(bn),
        "OTHER": other,
    }
    shape = np.broadcast_shapes(bn.shape, lam.shape)
    return np.stack([np.broadcast_to(camp[c], shape) for c in CAMPS], axis=-1)


def write_shares(ballots: pd.DataFrame, stats: pd.DataFrame) -> dict:
    """Write shares_<year>.parquet and shares_<year>_adj.parquet to data/processed/."""
    PROCESSED.mkdir(parents=True, exist_ok=True)
    paths, tables = {}, {}
    for election, year in SHARE_ELECTIONS.items():
        for adj, suffix in ((False, ""), (True, "_adj")):
            name = f"shares_{year}{suffix}"
            tables[name] = bloc_shares(ballots, stats, election, zero_adjust=adj)
            paths[name] = PROCESSED / f"{name}.parquet"
            tables[name].to_parquet(paths[name])
    return {"paths": paths, "tables": tables}
