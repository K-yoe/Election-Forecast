"""Build the Day 1 data foundation from the pinned MECo clone.

Writes:
  data/interim/results_long.parquet, data/interim/seat_stats.parquet  (T2)
"""

from melaka import ingest


def main() -> None:
    paths = ingest.write_interim()
    for name, path in paths.items():
        print(f"wrote {name}: {path.relative_to(ingest.ROOT)}")


if __name__ == "__main__":
    main()
