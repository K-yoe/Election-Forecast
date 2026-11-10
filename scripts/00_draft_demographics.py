"""Draft data/raw/demographics_manual.csv from the DOSM Census 2020 table by DUN.

The table (census_dun.csv) is DOSM's Kawasanku census profile, published in
https://github.com/Thevesh/analysis-election-msia under data/census_dun.csv.
Its ethnic proportions cover citizens of all ages, not the voter roll, so every
row is written with is_roll = False. Voter-roll figures can then be entered by
hand; this script will not overwrite the file unless --force is given.

Usage:
  python scripts/00_draft_demographics.py --census path/to/census_dun.csv
"""

import argparse
from pathlib import Path

import pandas as pd

from melaka import demographics

DEFAULT_SOURCE = (
    "DOSM Census 2020 by DUN (Kawasanku), citizens of all ages; "
    "github.com/Thevesh/analysis-election-msia data/census_dun.csv @ b20331b"
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--census", required=True, type=Path, help="path to census_dun.csv")
    parser.add_argument("--source", default=DEFAULT_SOURCE, help="text for the source column")
    parser.add_argument("--force", action="store_true", help="overwrite an existing file")
    args = parser.parse_args()

    out = demographics.DEMOGRAPHICS
    if out.exists() and not args.force:
        raise SystemExit(f"{out} already exists; pass --force to overwrite it")
    draft = demographics.draft_from_census(pd.read_csv(args.census), source=args.source)
    draft.to_csv(out, index=False)
    print(f"wrote {len(draft)} seats to {out}")


if __name__ == "__main__":
    main()
