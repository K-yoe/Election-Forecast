"""Build the Day 1 data foundation from the pinned MECo clone.

Writes:
  data/interim/results_long.parquet, data/interim/seat_stats.parquet  (T2)
  data/interim/lineup_2026.parquet, data/interim/presence_2026.parquet  (T3)
  data/processed/shares_{2021,2018}.parquet and *_adj.parquet (zero-free)  (T4)
"""

from melaka import ingest, lineup, remap


def _seats(lu, mask):
    rows = lu.loc[mask, ["dun_code", "dun_name"]].drop_duplicates().sort_values("dun_code")
    return ", ".join(f"{c} {n}" for c, n in rows.itertuples(index=False)) or "(none)"


def main() -> None:
    for name, path in ingest.write_interim().items():
        print(f"wrote {name}: {path.relative_to(ingest.ROOT)}")

    ballots = ingest.load_ballots()
    out = lineup.write_lineup(ballots)
    for name, path in out["paths"].items():
        print(f"wrote {name}: {path.relative_to(ingest.ROOT)}")
    lu, pm = out["lineup"], out["presence"]

    print("\n== T3 checks: 2026 line-up ==")
    counts = lu.camp.value_counts().reindex(lineup.CAMPS, fill_value=0)
    print("Camp counts:", ", ".join(f"{c} {n}" for c, n in counts.items()))
    print("Seats with no PH candidate:", _seats(lu, lu.dun_code.isin(pm.index[~pm.PH])))
    print("PH-BERSATU clash seats:", _seats(lu, lu.clash_flag))
    dups = lineup.camp_duplicates(lu)
    print("Seats with two candidates from one camp:", "(none)" if dups.empty else dups.to_dict("records"))
    inc = lu[lu.is_incumbent]
    print(f"2021 winners recontesting the same seat: {len(inc)}",
          "| by camp:", inc.camp.value_counts().to_dict())

    sh = remap.write_shares(ballots, ingest.load_stats())
    print()
    for name, path in sh["paths"].items():
        print(f"wrote {name}: {path.relative_to(ingest.ROOT)}")
    print("\n== T4 checks: bloc shares ==")
    for election, year in remap.SHARE_ELECTIONS.items():
        votes = remap.bloc_votes(ballots, election)
        statewide = (100 * votes.sum() / votes.to_numpy().sum()).round(1)
        raw = sh["tables"][f"shares_{year}"]
        print(f"{year} statewide %:", statewide.to_dict(),
              "| seats won by bloc:", raw.idxmax(axis=1).value_counts().to_dict(),
              "| seats with a bloc absent:", (raw == 0).sum().to_dict())


if __name__ == "__main__":
    main()
