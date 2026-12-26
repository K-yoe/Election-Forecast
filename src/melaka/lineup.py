"""2026 line-up, camps and presence matrix (T3).

Camp rules come from config/bloc_map.yaml (section ``camps``).
"""

import pandas as pd

from melaka.config import bloc_map
from melaka.ingest import INTERIM, WIN_RESULTS

TARGET = "SE-16"
PREVIOUS = "SE-15"
RULE_FIELDS = ("coalition", "party")
RULE_KEYS = {"camp", "reason", *RULE_FIELDS}

CAMPS: tuple[str, ...] = tuple(bloc_map()["camps"]["order"])

LINEUP_COLUMNS = [
    "dun_code", "dun_name", "ballot_order", "candidate_uid", "name_on_ballot",
    "sex", "ethnicity", "age", "party", "coalition",
]


def assign_camp(df: pd.DataFrame, camps_cfg: dict | None = None) -> pd.Series:
    """Camp for each row, using the ordered rules (first match wins)."""
    cfg = camps_cfg or bloc_map()["camps"]
    if cfg["default"] not in cfg["order"]:
        raise ValueError(f"default camp {cfg['default']} is not in camps.order")
    camp = pd.Series(cfg["default"], index=df.index, dtype=object)
    assigned = pd.Series(False, index=df.index)
    for rule in cfg["rules"]:
        unknown = set(rule) - RULE_KEYS
        if unknown:
            raise ValueError(f"camp rule for {rule.get('camp')} has unknown keys {sorted(unknown)}")
        fields = [f for f in RULE_FIELDS if f in rule]
        if not fields:
            raise ValueError(f"camp rule for {rule['camp']} lists no fields to match on")
        if rule["camp"] not in cfg["order"]:
            raise ValueError(f"camp {rule['camp']} is not in camps.order")
        match = ~assigned
        for field in fields:
            match &= df[field].isin(rule[field])
        camp[match] = rule["camp"]
        assigned |= match
    return camp


def build_lineup(ballots: pd.DataFrame) -> pd.DataFrame:
    """One row per 2026 candidate with camp, is_incumbent and clash_flag.

    is_incumbent: the same candidate_uid won the same dun_code in 2021.
    clash_flag: both a PH and a BERSATU candidate stand in the seat.
    """
    cols = [c for c in LINEUP_COLUMNS if c in ballots.columns]
    lu = ballots.loc[ballots.election == TARGET, cols].copy()
    lu["camp"] = assign_camp(ballots.loc[lu.index])

    prev = ballots[(ballots.election == PREVIOUS) & ballots.result.isin(WIN_RESULTS)]
    winners = set(zip(prev.dun_code, prev.candidate_uid))
    lu["is_incumbent"] = [k in winners for k in zip(lu.dun_code, lu.candidate_uid)]

    camps_in_seat = lu.groupby("dun_code").camp.agg(set)
    clash = camps_in_seat.map(lambda s: {"PH", "BERSATU"} <= s)
    lu["clash_flag"] = lu.dun_code.map(clash).astype(bool)

    sort_cols = [c for c in ("dun_code", "ballot_order") if c in lu.columns]
    return lu.sort_values(sort_cols).reset_index(drop=True)


def presence_matrix(lu: pd.DataFrame) -> pd.DataFrame:
    """Boolean seats x camps table: does the camp stand in the seat?"""
    unknown = set(lu.camp) - set(CAMPS)
    if unknown:
        raise ValueError(f"camp labels not in CAMPS: {sorted(unknown)}")
    counts = pd.crosstab(lu.dun_code, lu.camp)
    counts = counts.reindex(columns=list(CAMPS), fill_value=0).sort_index()
    pm = counts > 0
    pm.index.name, pm.columns.name = "dun_code", None
    return pm


def camp_duplicates(lu: pd.DataFrame) -> pd.DataFrame:
    """Seats where one camp has more than one candidate (expected: none)."""
    n = lu.groupby(["dun_code", "camp"]).size().rename("n").reset_index()
    return n[n.n > 1].reset_index(drop=True)


def check_lineup(lu: pd.DataFrame) -> None:
    """Raise if a configured camp has no candidate at all (usually a config typo)."""
    missing = [c for c in CAMPS if c not in set(lu.camp)]
    if missing:
        raise ValueError(f"no 2026 candidate assigned to camps {missing}; check config/bloc_map.yaml")


def write_lineup(ballots: pd.DataFrame) -> dict:
    """Write lineup_2026.parquet and presence_2026.parquet to data/interim/."""
    INTERIM.mkdir(parents=True, exist_ok=True)
    lu = build_lineup(ballots)
    check_lineup(lu)
    pm = presence_matrix(lu)
    paths = {
        "lineup_2026": INTERIM / "lineup_2026.parquet",
        "presence_2026": INTERIM / "presence_2026.parquet",
    }
    lu.to_parquet(paths["lineup_2026"], index=False)
    pm.to_parquet(paths["presence_2026"])
    return {"paths": paths, "lineup": lu, "presence": pm}
