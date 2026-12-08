"""Week 1 data audit and episode gate.

Usage (from the project root):
    python -m src.audit --root . --config configs/pilot.yaml

Writes to manifests/:
    files.csv            file names, sizes, sha256
    raw_schema.csv       per column dtype guess and '-' / empty counts (first file sample)
    segments.csv         collection segments
    episodes.csv         one row per attack episode at the main gap
    episode_sensitivity.csv  episode counts per type at each sensitivity gap
    split_cuts.json      chronological cut points used by every later step
    gate_counts.csv      episodes per type per split, pass or fail
    audit_summary.json   everything above in one record, plus label checks
    episodes_timeline.png
and caches the compact record table to work/records.pkl for src.prepare.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .common import LOG, environment_record, load_config, setup_logging, sha256_file, write_json
from .io_ton import list_files, load_records
from .splits import assign_split, find_episodes, find_segments, gate_report, propose_cuts


def raw_schema(path: Path, nrows: int = 200_000) -> pd.DataFrame:
    df = pd.read_csv(path, nrows=nrows, dtype=str, low_memory=False)
    rows = []
    for c in df.columns:
        s = df[c]
        num = pd.to_numeric(s, errors="coerce")  # "-" and text become NaN
        rows.append({
            "column": c, "dash_tokens": int((s == "-").sum()), "empty_or_nan": int(s.isna().sum()),
            "numeric_share": float(num.notna().mean()), "n_unique": int(s.nunique()),
            "example": s.dropna().iloc[0] if s.notna().any() else "",
        })
    return pd.DataFrame(rows)


def label_checks(rec: pd.DataFrame, attackers: set[str]) -> dict:
    t = rec["type"].astype(str)
    src = rec["src_ip"].astype(str).isin(attackers)
    dst = rec["dst_ip"].astype(str).isin(attackers)
    att = rec["label"] == 1
    involves = src | dst
    return {
        "records": int(len(rec)),
        "attack_records": int(att.sum()),
        "label1_but_type_normal": int((att & (t == "normal")).sum()),
        "label0_but_type_attack": int((~att & (t != "normal")).sum()),
        "type_counts": t.value_counts().to_dict(),
        "attack_records_involving_attacker_ips": float(involves[att].mean()) if att.any() else None,
        "attacker_ip_records_labeled_attack": float(att[involves].mean()) if involves.any() else None,
        "note": "If both attacker IP shares are near 1.0, IP identity alone predicts the label. "
                "That is expected in this testbed and is why IPs are never model inputs.",
        "time_range_utc": [str(rec["start"].min()), str(rec["start"].max())],
        "attack_ip_profile": attack_ip_profile(rec),
    }


def attack_ip_profile(rec: pd.DataFrame, top: int = 5) -> dict:
    """Most common source and destination IPs in attack records, overall and per type.

    Use this to confirm which addresses are the attackers in the files you
    downloaded, then set data.attacker_ips in the config to match.
    """
    att = rec[rec["label"] == 1]
    ben = rec[rec["label"] == 0]
    src = att["src_ip"].astype(str)
    dst = att["dst_ip"].astype(str)
    ben_src = set(ben["src_ip"].astype(str).unique())
    top_src = src.value_counts().head(15)
    return {
        "top_attack_src": {ip: {"attack_records": int(n), "also_seen_as_benign_src": ip in ben_src}
                           for ip, n in top_src.items()},
        "top_attack_dst": dst.value_counts().head(15).astype(int).to_dict(),
        "per_type_src": {t: g["src_ip"].astype(str).value_counts().head(top).astype(int).to_dict()
                         for t, g in att.groupby(att["type"].astype(str))},
        "per_type_dst": {t: g["dst_ip"].astype(str).value_counts().head(top).astype(int).to_dict()
                         for t, g in att.groupby(att["type"].astype(str))},
    }


def plot_timeline(episodes: pd.DataFrame, cuts, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    types = sorted(episodes["type"].unique())
    fig, ax = plt.subplots(figsize=(11, 0.45 * len(types) + 1.5))
    for i, t in enumerate(types):
        e = episodes[episodes["type"] == t]
        ax.hlines([i] * len(e), e["start"], e["end"] + pd.Timedelta(minutes=1), lw=6)
    for c in cuts:
        ax.axvline(c, color="0.4", ls="--", lw=1)
    ax.set_yticks(range(len(types)), types)
    ax.set_title("Attack episodes over time (dashed lines = split cuts)")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=".")
    ap.add_argument("--config", default="configs/pilot.yaml")
    ap.add_argument("--no_hash", action="store_true", help="skip sha256 (faster first look)")
    args = ap.parse_args(argv)
    setup_logging()
    root = Path(args.root)
    cfg = load_config(root / args.config if not Path(args.config).is_absolute() else args.config)
    man, work = root / "manifests", root / "work"
    man.mkdir(exist_ok=True)
    work.mkdir(exist_ok=True)
    dcfg, acfg = cfg["data"], cfg["audit"]
    attackers = set(dcfg["attacker_ips"])

    files = list_files(root, dcfg["raw_glob"])
    frows = [{"file": f.name, "bytes": f.stat().st_size,
              "sha256": None if args.no_hash else sha256_file(f)} for f in files]
    pd.DataFrame(frows).to_csv(man / "files.csv", index=False)
    raw_schema(files[0]).to_csv(man / "raw_schema.csv", index=False)

    rec = load_records(root, dcfg["raw_glob"], dcfg.get("ts_unit", "auto"))
    rec.to_pickle(work / "records.pkl")
    checks = label_checks(rec, attackers)

    segments = find_segments(rec["end"], dcfg["segment_gap_minutes"])
    segments.to_csv(man / "segments.csv", index=False)

    sens = []
    for gap in acfg["sensitivity_gaps"]:
        _, tab = find_episodes(rec, gap)
        sens.append(tab.groupby("type").size().rename(f"gap_{gap}min"))
    pd.concat(sens, axis=1).fillna(0).astype(int).to_csv(man / "episode_sensitivity.csv")

    _, episodes = find_episodes(rec, acfg["episode_gap_minutes"])
    # Time base for cuts: every minute inside a collection segment.
    minutes = pd.concat([pd.Series(pd.date_range(s, e, freq="min"))
                         for s, e in zip(segments["start"], segments["end"])], ignore_index=True)
    names, fracs = cfg["split"]["names"], cfg["split"]["fractions"]
    cuts = propose_cuts(minutes, episodes, fracs)
    episodes["split"] = assign_split(episodes["start"], cuts, names)
    episodes.to_csv(man / "episodes.csv", index=False)
    write_json({"names": names, "fractions": fracs, "cuts_utc": [str(c) for c in cuts],
                "episode_gap_minutes": acfg["episode_gap_minutes"]}, man / "split_cuts.json")

    gate = gate_report(episodes, cuts, names, acfg["gate"])
    gate["counts"].to_csv(man / "gate_counts.csv", index=False)
    plot_timeline(episodes, cuts, man / "episodes_timeline.png")

    summary = {
        "environment": environment_record(), "files": frows, "label_checks": checks,
        "segments": len(segments), "episodes_total": len(episodes),
        "cuts_utc": [str(c) for c in cuts],
        "gate": {k: v for k, v in gate.items() if k != "counts"},
    }
    write_json(summary, man / "audit_summary.json")

    print("\n=== Episodes per type and split (gap = %s min) ===" % acfg["episode_gap_minutes"])
    print(gate["counts"].to_string(index=False))
    print("\nSensitivity (episodes per type at other gaps):")
    print(pd.read_csv(man / "episode_sensitivity.csv", index_col=0).to_string())
    print("\nAttacker IP shares (configured list):", checks["attack_records_involving_attacker_ips"],
          checks["attacker_ip_records_labeled_attack"])
    if not checks["attack_records_involving_attacker_ips"]:
        print("WARNING: configured attacker_ips never appear in attack records. "
              "Check manifests/audit_summary.json -> label_checks.attack_ip_profile and update the config.")
    prof = checks["attack_ip_profile"]
    print("Top attack source IPs:", {k: v["attack_records"] for k, v in list(prof["top_attack_src"].items())[:10]})
    print("Top attack destination IPs:", dict(list(prof["top_attack_dst"].items())[:10]))
    print("Gate overall pass:", gate["overall_pass"],
          "| passing families:", gate["passing_families"],
          "| test episodes in passing families:", gate["test_episodes_in_passing_families"])


if __name__ == "__main__":
    main()
