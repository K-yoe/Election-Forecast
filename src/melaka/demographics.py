"""Load and validate ethnic composition of each seat (T5).

Grouping rule and validation thresholds come from config/demographics.yaml.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from melaka.config import load_yaml
from melaka.ingest import ROOT, load_stats, seat_code, seat_name

DEMOGRAPHICS = ROOT / "data" / "raw" / "demographics_manual.csv"
TARGET = "SE-16"

PCT_COLUMNS = ["pct_malay", "pct_chinese", "pct_indian", "pct_other"]
COLUMNS = ["dun_code", "dun_name", *PCT_COLUMNS, "source", "is_roll", "as_of", "notes"]

GROUPS: tuple[str, ...] = tuple(load_yaml("demographics.yaml")["groups"]["order"])

CENSUS_COLUMNS = {
    "ethnicity_proportion_bumi": "pct_malay",
    "ethnicity_proportion_chinese": "pct_chinese",
    "ethnicity_proportion_indian": "pct_indian",
    "ethnicity_proportion_other": "pct_other",
}


def _target_codes() -> list[str]:
    s = load_stats()
    return sorted(s.loc[s.election == TARGET, "dun_code"])


def load_demographics(path: Path = DEMOGRAPHICS, expected_codes: list[str] | None = None) -> pd.DataFrame:
    """Read the demographics CSV and validate it. One row per seat, in code order."""
    cfg = load_yaml("demographics.yaml")
    demo = pd.read_csv(path, dtype={"dun_code": str, "dun_name": str})
    missing_cols = [c for c in COLUMNS if c not in demo.columns]
    if missing_cols:
        raise ValueError(f"{Path(path).name} is missing columns {missing_cols}")

    expected = sorted(expected_codes if expected_codes is not None else _target_codes())
    dupes = sorted(demo.dun_code[demo.dun_code.duplicated()].unique())
    if dupes:
        raise ValueError(f"seats listed more than once: {dupes}")
    absent = sorted(set(expected) - set(demo.dun_code))
    extra = sorted(set(demo.dun_code) - set(expected))
    if absent or extra:
        raise ValueError(f"seat codes do not match: missing {absent}, unexpected {extra}")

    # A hand-typed percentage such as "69%" must name its seat, not raise a bare
    # pandas TypeError from the comparison below.
    pct = demo[PCT_COLUMNS].apply(pd.to_numeric, errors="coerce")
    demo[PCT_COLUMNS] = pct
    bad = demo.dun_code[pct.isna().any(axis=1) | (pct < 0).any(axis=1)].tolist()
    if bad:
        raise ValueError(f"missing or negative percentages in {bad}")
    off = demo.dun_code[(pct.sum(axis=1) - 100).abs() > cfg["row_sum_tolerance"]].tolist()
    if off:
        raise ValueError(f"percentages do not sum to 100 +/- {cfg['row_sum_tolerance']} in {off}")

    demo["is_roll"] = [_read_flag(value, seat)
                       for value, seat in zip(demo.is_roll, demo.dun_code)]
    blank_source = demo.dun_code[demo.source.isna() | (demo.source.astype(str).str.strip() == "")].tolist()
    if blank_source:
        raise ValueError(f"source is missing for seats {blank_source}; every row must say where "
                         f"its figures came from")
    if pd.to_numeric(demo.as_of, errors="coerce").isna().any():
        bad_as_of = demo.dun_code[pd.to_numeric(demo.as_of, errors="coerce").isna()].tolist()
        raise ValueError(f"as_of must be a year for seats {bad_as_of}")
    return demo.sort_values("dun_code").reset_index(drop=True)


FLAG_TRUE = frozenset({"true", "t", "yes", "y", "1"})
FLAG_FALSE = frozenset({"false", "f", "no", "n", "0"})


def _read_flag(value, seat) -> bool:
    """Read is_roll strictly: a blank or unrecognised cell is an error, not True.

    is_roll is the only machine-readable record of whether a seat's figures are a
    voter roll or a census proxy, and a blank cell silently claiming the better
    provenance would mislabel census data in any later write-up.
    """
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    text = str(value).strip().lower()
    if text in FLAG_TRUE:
        return True
    if text in FLAG_FALSE:
        return False
    raise ValueError(f"is_roll must be true or false; got {value!r} in seat {seat}")


def electorate_shares(demo: pd.DataFrame, groups_cfg: dict | None = None) -> pd.DataFrame:
    """W: seats x groups shares, rows summing to 1, columns in the configured group order."""
    cfg = groups_cfg or load_yaml("demographics.yaml")["groups"]
    mapping, order = cfg["from_columns"], list(cfg["order"])
    unknown = set(mapping.values()) - set(order)
    if unknown:
        raise ValueError(f"groups.from_columns uses groups not in groups.order: {sorted(unknown)}")
    unhandled = set(PCT_COLUMNS) - set(mapping) - set(cfg.get("dropped_columns", []))
    if unhandled:
        raise ValueError(f"percentage columns neither mapped nor dropped: {sorted(unhandled)}")
    unserved = [group for group in order if group not in set(mapping.values())]
    if unserved:
        raise ValueError(f"groups.order lists {unserved} with no column in groups.from_columns; "
                         f"add them there or drop them from order")
    pct = demo.set_index("dun_code")[list(mapping)].apply(pd.to_numeric, errors="coerce")
    if pct.isna().any().any():
        bad = pct.index[pct.isna().any(axis=1)].tolist()
        raise ValueError(f"non-numeric percentage in seats {bad}")
    W = pct.T.groupby(pd.Series(mapping)).sum().T.reindex(columns=order)
    totals = W.sum(axis=1)
    empty = totals.index[(totals <= 0) | totals.isna()].tolist()
    if empty:
        raise ValueError(f"seats {empty} have no positive group share; check the percentages "
                         f"in data/raw/demographics_manual.csv")
    W = W.div(totals, axis=0).sort_index()
    W.columns.name = None
    return W


def statewide_shares(W: pd.DataFrame, weights: pd.Series) -> pd.Series:
    """Statewide group shares: W averaged over seats, weighted by electorate."""
    w = weights.reindex(W.index)
    if w.isna().any():
        raise ValueError(f"no electorate weight for seats {w.index[w.isna()].tolist()}")
    return W.mul(w, axis=0).sum() / w.sum()


def check_statewide(W: pd.DataFrame, weights: pd.Series) -> pd.Series:
    """Raise if the statewide shares are far from the state figures in config."""
    cfg = load_yaml("demographics.yaml")["statewide_check"]
    shares = 100 * statewide_shares(W, weights)
    gap = (shares - pd.Series(cfg["reference"])).abs()
    if (gap > cfg["tolerance"]).any():
        off = {g: round(float(shares[g]), 1) for g in gap.index[gap > cfg["tolerance"]]}
        raise ValueError(f"statewide shares {off} are more than {cfg['tolerance']} points "
                         f"from the reference {cfg['reference']}")
    return shares


def draft_from_census(census: pd.DataFrame, state: str = "Melaka", source: str = "") -> pd.DataFrame:
    """Draft the demographics table from a DOSM census-by-DUN table (not roll data)."""
    c = census[census.state == state]
    draft = pd.DataFrame(
        {
            "dun_code": seat_code(c.dun),
            "dun_name": seat_name(c.dun),
            **{out: c[col].astype(float) for col, out in CENSUS_COLUMNS.items()},
            "source": source,
            "is_roll": False,
            "as_of": c.year.astype(int),
            "notes": "",
        }
    )
    return draft[COLUMNS].sort_values("dun_code").reset_index(drop=True)
