"""MECo loaders and seat codes (T2).

Seats are always identified by ``dun_code`` (e.g. "N.01"), never by name.
"""

import subprocess
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
MECO = ROOT / "data" / "raw" / "meco" / "data"
MECO_PIN = ROOT / "data" / "raw" / "meco_commit.txt"
INTERIM = ROOT / "data" / "interim"
PROCESSED = ROOT / "data" / "processed"

ELECTIONS = ["SE-13", "SE-14", "SE-15", "SE-16"]
# MECo `result` labels that mean the candidate won the seat.
WIN_RESULTS = ("won", "won_uncontested")

BALLOT_COUNTS = ["votes"]
STAT_COUNTS = [
    "voters_total",
    "ballots_issued",
    "ballots_not_returned",
    "votes_rejected",
    "votes_valid",
    "majority",
    "n_candidates",
]


def check_meco_pin(meco_dir: Path = MECO.parent, pin_file: Path = MECO_PIN) -> str:
    """Return the MECo clone's commit; raise if it differs from meco_commit.txt."""
    pinned = Path(pin_file).read_text().strip()
    head = subprocess.run(
        ["git", "-C", str(meco_dir), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    if head != pinned:
        raise ValueError(
            f"MECo clone is at {head} but {Path(pin_file).name} pins {pinned}; "
            f"run: git -C {meco_dir} checkout {pinned}"
        )
    return head


def seat_code(seat: pd.Series) -> pd.Series:
    """"N.01 Kuala Linggi" -> "N.01"."""
    return seat.str.split(" ", n=1).str[0]


def seat_name(seat: pd.Series) -> pd.Series:
    """"N.01 Kuala Linggi" -> "Kuala Linggi"."""
    return seat.str.split(" ", n=1).str[1]


def _filter(df: pd.DataFrame, state: str) -> pd.DataFrame:
    df = df[(df.state == state) & (df.election.isin(ELECTIONS))].copy()
    df["dun_code"] = seat_code(df.seat)
    df["dun_name"] = seat_name(df.seat)
    return df.reset_index(drop=True)


def load_ballots(state: str = "Melaka") -> pd.DataFrame:
    """One row per candidate for the target elections, with dun_code."""
    b = pd.read_csv(MECO / "consol_ballots.csv", low_memory=False)
    b = _filter(b, state)
    b[BALLOT_COUNTS] = b[BALLOT_COUNTS].astype("int64")
    return b


def load_stats(state: str = "Melaka") -> pd.DataFrame:
    """One row per seat and election (electorate, turnout, valid votes)."""
    s = pd.read_csv(MECO / "consol_stats.csv", low_memory=False)
    s = _filter(s, state)
    s[STAT_COUNTS] = s[STAT_COUNTS].astype("int64")
    return s


def write_interim(state: str = "Melaka") -> dict[str, Path]:
    """Write results_long.parquet and seat_stats.parquet to data/interim/."""
    check_meco_pin()
    INTERIM.mkdir(parents=True, exist_ok=True)
    paths = {
        "results_long": INTERIM / "results_long.parquet",
        "seat_stats": INTERIM / "seat_stats.parquet",
    }
    load_ballots(state).to_parquet(paths["results_long"], index=False)
    load_stats(state).to_parquet(paths["seat_stats"], index=False)
    return paths
