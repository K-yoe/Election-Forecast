"""Read the YAML files in config/. Assumptions live there, never in code."""

from functools import cache

import yaml

from melaka.ingest import ROOT

CONFIG = ROOT / "config"


@cache
def load_yaml(name: str) -> dict:
    """Parsed contents of config/<name>. Cached; treat the result as read-only."""
    with open(CONFIG / name, encoding="utf-8") as f:
        return yaml.safe_load(f)


def bloc_map() -> dict:
    return load_yaml("bloc_map.yaml")
