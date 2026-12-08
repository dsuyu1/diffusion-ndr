"""Build the (victim host, minute) feature grid and attach split labels.

Usage:
    python -m src.prepare --root . --config configs/pilot.yaml

Needs work/records.pkl and manifests/split_cuts.json from src.audit, so the
grid uses exactly the episodes and cut points the gate was checked on.
Writes work/grid.pkl and manifests/grid_info.json.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .aggregate import FEATURE_GROUPS, FEATURES, build_grid
from .common import load_config, read_json, setup_logging, write_json
from .splits import assign_split, find_episodes


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=".")
    ap.add_argument("--config", default="configs/pilot.yaml")
    args = ap.parse_args(argv)
    setup_logging()
    root = Path(args.root)
    cfg = load_config(root / args.config)
    dcfg = cfg["data"]
    rec = pd.read_pickle(root / "work" / "records.pkl")
    cuts_rec = read_json(root / "manifests" / "split_cuts.json")
    cuts = [pd.Timestamp(c) for c in cuts_rec["cuts_utc"]]

    ep_ids, _ = find_episodes(rec, cuts_rec["episode_gap_minutes"])
    grid = build_grid(rec, ep_ids, set(dcfg["attacker_ips"]), dcfg["min_active_minutes"],
                      dcfg["max_hosts"], dcfg["segment_gap_minutes"])
    grid["split"] = assign_split(grid["minute"], cuts, cuts_rec["names"])
    grid.to_pickle(root / "work" / "grid.pkl")

    per_split = grid.groupby("split").agg(rows=("label", "size"), attack_intervals=("label", "sum"))
    per_type = (grid[grid["label"] == 1].groupby(["attack_type", "split"]).size()
                .unstack(fill_value=0))
    write_json({
        "dataset": "ton_iot", "rows": len(grid), "hosts": sorted(grid["host"].unique().tolist()),
        "features": FEATURES, "feature_groups": FEATURE_GROUPS,
        "per_split": per_split.to_dict(orient="index"),
        "attack_intervals_by_type_and_split": per_type.to_dict(orient="index"),
    }, root / "manifests" / "grid_info.json")
    print(per_split.to_string())
    print("\nAttack intervals by type and split:\n", per_type.to_string())


if __name__ == "__main__":
    main()
