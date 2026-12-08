"""CTU-13: audit, per host feature grid, and leave scenario out splits.

Usage (from the project root):
    python -m src.ctu13 --root . --config configs/ctu13.yaml
    python -m src.ctu13 --root . --config configs/ctu13.yaml --no_hash   # faster first look

Then run the same experiment script as before:
    python -m src.run_pilot --root . --config configs/ctu13.yaml --quick

Expected data layout (one folder per capture ID, as named on the Stratosphere site):
    data_raw/ctu13/42/capture20110810.binetflow
    data_raw/ctu13/43/capture20110811.binetflow
    ...
    data_raw/ctu13/54/<file>.binetflow

Design (plan v2, Section 2, adapted to NetFlow):
- Unit: one monitored host per minute, inside one capture. Host keys carry the
  scenario number ("s01:147.32.84.165") because CTU-13 reuses IP addresses
  across captures; the raw IP is kept in host_ip for the identity diagnostic.
- Monitored hosts: the hosts the labels describe. A label "From-Botnet..." or
  "From-Normal..." names the flow's source; "To-..." names its destination.
  Background hosts are unlabeled and are never evaluated, but their flows with
  monitored hosts still feed features.
- Features are bidirectional: outbound (host is the flow source) and inbound
  (host is the destination). The two directions are the log groups for M1,
  standing in for two exporters (egress and ingress) that can fail separately.
- Interval label: 1 for an infected host's minutes between its first and last
  botnet flow, else 0. This is host compromise detection per minute.
- Episode: one per infected host (detection and delay per bot). The column
  "cluster" holds the scenario, and bootstrap intervals resample scenarios.
- Splits are by scenario, set in the config, so every scenario is entirely in
  one split and a family can appear in train and in test.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .common import LOG, environment_record, load_config, setup_logging, sha256_file, write_json

COLUMNS = ["StartTime", "Dur", "Proto", "SrcAddr", "Sport", "Dir", "DstAddr", "Dport", "State",
           "sTos", "dTos", "TotPkts", "TotBytes", "SrcBytes", "Label"]
USE = ["StartTime", "Dur", "Proto", "SrcAddr", "DstAddr", "Dport", "State", "TotPkts",
       "TotBytes", "SrcBytes", "Label"]
TIME_FMT = "%Y/%m/%d %H:%M:%S.%f"

CTU_FEATURE_GROUPS: dict[str, list[str]] = {
    "outbound": ["out_count", "out_bytes", "out_src_bytes", "out_pkts", "out_uniq_dst",
                 "out_uniq_dport", "out_nodata_frac", "out_mean_dur", "out_dns", "out_smtp",
                 "out_icmp"],
    "inbound": ["in_count", "in_bytes", "in_pkts", "in_uniq_src", "in_nodata_frac"],
}
CTU_FEATURES = [f for fs in CTU_FEATURE_GROUPS.values() for f in fs]


# ---------------------------------------------------------------- reading
def find_file(folder: Path, pattern: str) -> Path | None:
    files = sorted(folder.glob(pattern))
    return files[0] if files else None


def label_subjects(path: Path, chunksize: int) -> tuple[dict, dict, int]:
    """Pass 1: which hosts do the labels describe? Reads only three columns.

    Returns (botnet subjects -> flow count, normal subjects -> flow count, total flows).
    """
    bot, norm, total = {}, {}, 0
    for ch in pd.read_csv(path, usecols=["SrcAddr", "DstAddr", "Label"], dtype=str,
                          chunksize=chunksize):
        total += len(ch)
        lab = ch["Label"].fillna("")
        for kind, store in (("Botnet", bot), ("Normal", norm)):
            frm = lab.str.contains(f"From-{kind}", regex=False)
            to = lab.str.contains(f"To-{kind}", regex=False)
            for ip, n in pd.concat([ch.loc[frm, "SrcAddr"], ch.loc[to, "DstAddr"]]).value_counts().items():
                store[ip] = store.get(ip, 0) + int(n)
    return bot, norm, total


def read_flows(path: Path, hosts: set[str], chunksize: int) -> tuple[pd.DataFrame, pd.Timestamp, pd.Timestamp]:
    """Pass 2: flows that touch a monitored host, plus the capture's time span."""
    keep, t_min, t_max = [], None, None
    for ch in pd.read_csv(path, usecols=USE, dtype=str, chunksize=chunksize):
        start = pd.to_datetime(ch["StartTime"], format=TIME_FMT, errors="coerce")
        if start.isna().mean() > 0.5:  # some exports drop the fractional seconds
            start = pd.to_datetime(ch["StartTime"], errors="coerce")
        dur = pd.to_numeric(ch["Dur"], errors="coerce").fillna(0).clip(lower=0)
        end = start + pd.to_timedelta(dur, unit="s")
        lo, hi = start.min(), end.max()
        t_min = lo if t_min is None or lo < t_min else t_min
        t_max = hi if t_max is None or hi > t_max else t_max
        sel = ch["SrcAddr"].isin(hosts) | ch["DstAddr"].isin(hosts)
        if not sel.any():
            continue
        c = ch[sel]
        lab = c["Label"].fillna("")
        state = c["State"].fillna("").astype(str)
        proto = c["Proto"].fillna("").astype(str).str.lower()
        keep.append(pd.DataFrame({
            "start": start[sel].astype("datetime64[ns]"),
            "end": end[sel].astype("datetime64[ns]"),
            "src": c["SrcAddr"].astype(str), "dst": c["DstAddr"].astype(str),
            "proto": proto,
            "dport": pd.to_numeric(c["Dport"], errors="coerce"),  # hex ICMP codes become NaN
            "dur": dur[sel].astype("float32"),
            "pkts": pd.to_numeric(c["TotPkts"], errors="coerce").fillna(0).astype("float32"),
            "bytes": pd.to_numeric(c["TotBytes"], errors="coerce").fillna(0).astype("float32"),
            "src_bytes": pd.to_numeric(c["SrcBytes"], errors="coerce").fillna(0).astype("float32"),
            # TCP flow with no PUSH+ACK in its state string: no payload was exchanged.
            "nodata": ((proto == "tcp") & ~state.str.contains("PA", regex=False)).to_numpy(),
            "botnet_src": lab.str.contains("From-Botnet", regex=False).to_numpy(),
            "botnet_dst": lab.str.contains("To-Botnet", regex=False).to_numpy(),
        }))
    flows = pd.concat(keep, ignore_index=True) if keep else pd.DataFrame()
    return flows, t_min, t_max


# ---------------------------------------------------------------- features
def _direction(flows: pd.DataFrame, key: str, prefix: str) -> pd.DataFrame:
    other = "dst" if key == "src" else "src"
    g = flows.assign(host=flows[key], minute=flows["end"].dt.floor("min"))
    grp = g.groupby(["host", "minute"], sort=False)
    agg = grp.agg(n=("pkts", "size"), b=("bytes", "sum"), sb=("src_bytes", "sum"),
                  p=("pkts", "sum"), nd=("nodata", "sum"), d=("dur", "mean"))
    out = pd.DataFrame(index=agg.index)
    out[f"{prefix}_count"] = np.log1p(agg["n"])
    out[f"{prefix}_bytes"] = np.log1p(agg["b"])
    out[f"{prefix}_pkts"] = np.log1p(agg["p"])
    out[f"{prefix}_nodata_frac"] = agg["nd"] / agg["n"].clip(lower=1)
    if prefix == "out":
        out["out_src_bytes"] = np.log1p(agg["sb"])
        out["out_uniq_dst"] = np.log1p(grp[other].nunique())
        out["out_uniq_dport"] = np.log1p(grp["dport"].nunique())
        out["out_mean_dur"] = np.log1p(agg["d"].fillna(0))
        out["out_dns"] = np.log1p(g.assign(x=g["dport"] == 53).groupby(["host", "minute"], sort=False)["x"].sum())
        out["out_smtp"] = np.log1p(g.assign(x=g["dport"].isin([25, 465, 587]))
                                   .groupby(["host", "minute"], sort=False)["x"].sum())
        out["out_icmp"] = np.log1p(g.assign(x=g["proto"] == "icmp")
                                   .groupby(["host", "minute"], sort=False)["x"].sum())
    else:
        out["in_uniq_src"] = np.log1p(grp[other].nunique())
    return out


def scenario_grid(flows: pd.DataFrame, infected: set[str], normal: set[str], t_min, t_max,
                  meta: dict) -> pd.DataFrame:
    hosts = sorted(infected | normal)
    feats = _direction(flows[flows["src"].isin(hosts)], "src", "out").join(
        _direction(flows[flows["dst"].isin(hosts)], "dst", "in"), how="outer")
    mins = pd.date_range(t_min.floor("min"), t_max.floor("min"), freq="min")
    idx = pd.MultiIndex.from_product([hosts, mins], names=["host", "minute"])
    grid = pd.DataFrame(index=idx).join(feats, how="left")
    grid = grid.reindex(columns=CTU_FEATURES).fillna(0.0).astype("float32").reset_index()

    # Label: infected host, between its first and last botnet flow.
    b = flows[flows["botnet_src"] | flows["botnet_dst"]]
    subj = pd.concat([b.loc[b["botnet_src"], ["src", "end"]].rename(columns={"src": "host"}),
                      b.loc[b["botnet_dst"], ["dst", "end"]].rename(columns={"dst": "host"})])
    span = subj.groupby("host")["end"].agg(["min", "max"])
    lo = grid["host"].map(span["min"].dt.floor("min"))
    hi = grid["host"].map(span["max"].dt.floor("min"))
    lab = (grid["minute"] >= lo) & (grid["minute"] <= hi)
    sc = meta["scenario"]
    grid["label"] = lab.fillna(False).astype("int8")
    # Botnet flows that end in this host minute. Used for the activity label
    # (attack only in minutes with botnet traffic), see run_cv --label activity.
    act = (subj.assign(minute=subj["end"].dt.floor("min")).groupby(["host", "minute"]).size()
           .rename("bot_flows"))
    grid = grid.merge(act, left_on=["host", "minute"], right_index=True, how="left").reset_index(drop=True)
    grid["bot_flows"] = grid["bot_flows"].fillna(0).astype("int32")
    grid["attack_type"] = np.where(grid["label"] == 1, meta["family"], "normal")
    # One episode per infected host, so detection and delay are reported per bot.
    # cluster = scenario: the bootstrap resamples whole scenarios, because bots in
    # one capture are not independent of each other.
    grid["episode"] = np.where(grid["label"] == 1, f"s{sc:02d}:" + grid["host"], "")
    grid["cluster"] = f"s{sc:02d}"
    grid["role"] = np.where(grid["host"].isin(infected), "infected", "normal")
    grid["host_ip"] = grid["host"]
    grid["host"] = f"s{sc:02d}:" + grid["host"]
    grid["scenario"] = sc
    grid["segment"] = sc
    grid["split"] = meta["split"]
    return grid


# ---------------------------------------------------------------- gate
def gate_check(scen: pd.DataFrame, gate: dict) -> dict:
    usable = scen[scen["usable"] & (scen["split"] != "exclude")]
    train_fams = set(usable.loc[usable["split"] == "train", "family"])
    problems = []
    for sp in gate.get("require_family_in_train_for", ["val", "test"]):
        for fam in sorted(set(usable.loc[usable["split"] == sp, "family"])):
            if fam not in train_fams:
                problems.append(f"{sp} family '{fam}' has no usable train scenario")
    for sp in ("train", "cal", "val", "test"):
        if not (usable["split"] == sp).any():
            problems.append(f"no usable scenario in {sp}")
    counts = usable.groupby("split")["scenario"].apply(list).to_dict()
    return {"usable_scenarios_by_split": counts, "problems": problems, "overall_pass": not problems}


# ---------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=".")
    ap.add_argument("--config", default="configs/ctu13.yaml")
    ap.add_argument("--no_hash", action="store_true")
    args = ap.parse_args(argv)
    setup_logging()
    root = Path(args.root)
    cfg = load_config(root / args.config)
    dcfg = cfg["data"]
    man, work = root / "manifests", root / "work"
    man.mkdir(exist_ok=True)
    work.mkdir(exist_ok=True)
    need = cfg["windows"]["history"] + max(cfg["windows"]["delays"])
    min_minutes = max(cfg["audit"]["gate"].get("min_minutes_per_scenario", 60), need + 1)

    rows, grids = [], []
    for cap, meta in sorted(cfg["scenarios"].items(), key=lambda kv: int(kv[0])):
        folder = root / dcfg["root_dir"] / str(cap)
        f = find_file(folder, dcfg.get("file_glob", "*.binetflow"))
        base = {"capture": int(cap), **meta}
        if f is None:
            LOG.warning("capture %s: no file in %s, skipping", cap, folder)
            rows.append({**base, "file": None, "usable": False, "note": "missing"})
            continue
        LOG.info("capture %s (scenario %d, %s): %s", cap, meta["scenario"], meta["family"], f.name)
        bot, norm, total = label_subjects(f, dcfg["chunksize"])
        infected = set(bot)
        normal = set(norm) - infected
        flows, t0, t1 = read_flows(f, infected | normal, dcfg["chunksize"])
        minutes = int((t1.floor("min") - t0.floor("min")) / pd.Timedelta(minutes=1)) + 1
        usable = minutes >= min_minutes and bool(infected) and bool(normal)
        rows.append({**base, "file": f.name, "sha256": None if args.no_hash else sha256_file(f),
                     "flows_total": total, "flows_monitored": len(flows), "start": str(t0),
                     "end": str(t1), "minutes": minutes, "infected_hosts": len(infected),
                     "normal_hosts": len(normal), "botnet_flows": int(sum(bot.values())),
                     "normal_flows": int(sum(norm.values())), "usable": usable,
                     "infected_ips": sorted(infected), "normal_ips": sorted(normal),
                     "note": "" if usable else f"needs >= {min_minutes} min and both host roles"})
        if usable and meta["split"] != "exclude":
            grids.append(scenario_grid(flows, infected, normal, t0, t1, meta))

    scen = pd.DataFrame(rows)
    scen.drop(columns=["infected_ips", "normal_ips"], errors="ignore").to_csv(man / "ctu13_scenarios.csv", index=False)
    gate = gate_check(scen.assign(usable=scen["usable"].fillna(False)), cfg["audit"]["gate"])
    if not grids:
        raise SystemExit("No usable scenarios; check data_raw layout and the scenarios table in the config.")

    grid = pd.concat(grids, ignore_index=True).sort_values(["host", "minute"], kind="stable").reset_index(drop=True)
    grid.to_pickle(work / "grid.pkl")
    eps = (grid[grid["label"] == 1].groupby("episode")
           .agg(start=("minute", "min"), end=("minute", "max"), hosts=("host", "nunique"),
                attack_intervals=("label", "size"), split=("split", "first")).reset_index())
    eps.to_csv(man / "episodes.csv", index=False)
    per_split = grid.groupby("split").agg(rows=("label", "size"), attack_intervals=("label", "sum"),
                                          hosts=("host", "nunique"), scenarios=("scenario", "nunique"))
    write_json({"dataset": "ctu13", "rows": len(grid), "hosts": sorted(grid["host"].unique().tolist()),
                "features": CTU_FEATURES, "feature_groups": CTU_FEATURE_GROUPS,
                "per_split": per_split.to_dict(orient="index")}, man / "grid_info.json")
    write_json({"environment": environment_record(), "dataset": "ctu13",
                "scenarios": scen.to_dict(orient="records"), "gate": gate}, man / "audit_summary.json")

    pd.set_option("display.width", 200)
    show = ["capture", "scenario", "family", "split", "minutes", "infected_hosts", "normal_hosts",
            "botnet_flows", "normal_flows", "usable"]
    print("\n=== CTU-13 scenarios ===")
    print(scen[[c for c in show if c in scen]].to_string(index=False))
    print("\nGrid rows and attack intervals per split:\n", per_split.to_string())
    print("\nGate:", "PASS" if gate["overall_pass"] else "FAIL", gate["usable_scenarios_by_split"])
    for p in gate["problems"]:
        print("  -", p)


if __name__ == "__main__":
    main()
