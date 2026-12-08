"""Turn records into a per (victim host, minute) feature grid.

Key choices (plan v2, Section 2):
- Key is the destination host. Aggregating by source would make attacker
  machines produce only attack windows, so features would encode identity.
- Attacker IPs are excluded as hosts and never used as features.
- Records are binned by completion time (start + duration), because totals
  like bytes are only known once a connection ends.
- Minutes with no traffic for a host are observed zeros, not missing values.
  Missing values only appear later, when a mask hides observed cells.
- log1p is a fixed transform (no fitted statistics), so it cannot leak.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .common import LOG
from .splits import find_segments

# Each feature belongs to the Zeek log stream that would produce it in a real
# deployment. Log stream outages (condition M1) hide one group at a time.
FEATURE_GROUPS: dict[str, list[str]] = {
    "conn": ["conn_count", "conn_bytes_in", "conn_bytes_out", "conn_pkts_in", "conn_pkts_out",
             "conn_failed_frac", "conn_uniq_src", "conn_uniq_dport", "conn_mean_dur"],
    "dns": ["dns_count", "dns_err_frac", "dns_uniq_query"],
    "ssl": ["ssl_count", "ssl_fail_frac"],
    "http": ["http_count", "http_err_frac"],
}
FEATURES: list[str] = [f for fs in FEATURE_GROUPS.values() for f in fs]


def select_hosts(rec: pd.DataFrame, attacker_ips: set[str], min_minutes: int, max_hosts: int) -> list[str]:
    minute = rec["end"].dt.floor("min")
    dst = rec["dst_ip"].astype(str)
    active = (pd.DataFrame({"dst": dst, "minute": minute}).drop_duplicates()
              .groupby("dst").size().sort_values(ascending=False))
    active = active[~active.index.isin(attacker_ips)]
    active = active[active >= min_minutes]
    hosts = active.index[:max_hosts].tolist()
    LOG.info("selected %d hosts (of %d candidates with >= %d active minutes)",
             len(hosts), int((active >= min_minutes).sum()), min_minutes)
    return hosts


def _minute_features(rec: pd.DataFrame) -> pd.DataFrame:
    """Aggregate records of selected hosts into per (host, minute) features."""
    g = rec.assign(minute=rec["end"].dt.floor("min"), host=rec["dst_ip"].astype(str))
    keys = ["host", "minute"]
    grp = g.groupby(keys, sort=False, observed=True)
    agg = grp.agg(
        n=("label", "size"), bytes_in=("bytes_in", "sum"), bytes_out=("bytes_out", "sum"),
        pkts_in=("pkts_in", "sum"), pkts_out=("pkts_out", "sum"), failed=("failed", "sum"),
        dur=("duration", "mean"), n_dns=("is_dns", "sum"), dns_err=("dns_err", "sum"),
        n_ssl=("is_ssl", "sum"), ssl_fail=("ssl_fail", "sum"), n_http=("is_http", "sum"),
        http_err=("http_err", "sum"), label=("label", "max"),
    )
    agg["uniq_src"] = grp["src_ip"].nunique()
    agg["uniq_dport"] = grp["dst_port"].nunique()
    dns_rows = g[g["is_dns"]]
    agg["uniq_query"] = dns_rows.groupby(keys, observed=True)["dns_query"].nunique()
    agg["uniq_query"] = agg["uniq_query"].fillna(0)

    def frac(num, den):
        return np.where(agg[den] > 0, agg[num] / agg[den].clip(lower=1), 0.0)

    out = pd.DataFrame(index=agg.index)
    out["conn_count"] = np.log1p(agg["n"])
    out["conn_bytes_in"] = np.log1p(agg["bytes_in"])
    out["conn_bytes_out"] = np.log1p(agg["bytes_out"])
    out["conn_pkts_in"] = np.log1p(agg["pkts_in"])
    out["conn_pkts_out"] = np.log1p(agg["pkts_out"])
    out["conn_failed_frac"] = frac("failed", "n")
    out["conn_uniq_src"] = np.log1p(agg["uniq_src"])
    out["conn_uniq_dport"] = np.log1p(agg["uniq_dport"])
    out["conn_mean_dur"] = np.log1p(agg["dur"].fillna(0))
    out["dns_count"] = np.log1p(agg["n_dns"])
    out["dns_err_frac"] = frac("dns_err", "n_dns")
    out["dns_uniq_query"] = np.log1p(agg["uniq_query"])
    out["ssl_count"] = np.log1p(agg["n_ssl"])
    out["ssl_fail_frac"] = frac("ssl_fail", "n_ssl")
    out["http_count"] = np.log1p(agg["n_http"])
    out["http_err_frac"] = frac("http_err", "n_http")
    out["label"] = agg["label"].astype("int8")

    # Attack type and episode of the interval: most common among attack records.
    att = g[g["label"] == 1]
    if len(att):
        mode = (att.groupby(keys + ["type", "episode"], observed=True).size()
                .rename("k").reset_index().sort_values("k", ascending=False)
                .drop_duplicates(keys).set_index(keys))
        out["attack_type"] = mode["type"].astype(str)
        out["episode"] = mode["episode"].astype(str)
    else:
        out["attack_type"] = np.nan
        out["episode"] = np.nan
    return out


def build_grid(rec: pd.DataFrame, episode_ids: pd.Series, attacker_ips: set[str],
               min_minutes: int, max_hosts: int, segment_gap: float) -> pd.DataFrame:
    """Full grid: every selected host x every minute of every collection segment."""
    rec = rec.assign(episode=episode_ids.values)
    segments = find_segments(rec["end"], segment_gap)
    LOG.info("%d collection segments", len(segments))
    hosts = select_hosts(rec, attacker_ips, min_minutes, max_hosts)
    sub = rec[rec["dst_ip"].astype(str).isin(hosts)]
    feats = _minute_features(sub)

    pieces = []
    for _, s in segments.iterrows():
        mins = pd.date_range(s["start"], s["end"], freq="min")
        idx = pd.MultiIndex.from_product([hosts, mins], names=["host", "minute"])
        pieces.append(pd.DataFrame({"segment": int(s["segment"])}, index=idx))
    grid = pd.concat(pieces).join(feats, how="left")
    grid[FEATURES] = grid[FEATURES].fillna(0.0).astype("float32")  # no traffic = observed zero
    grid["label"] = grid["label"].fillna(0).astype("int8")
    grid["attack_type"] = grid["attack_type"].fillna("normal").astype(str)
    grid["episode"] = grid["episode"].fillna("").astype(str)
    grid = grid.reset_index().sort_values(["host", "minute"], kind="stable").reset_index(drop=True)
    LOG.info("grid: %d rows, %d hosts, %d attack intervals", len(grid), len(hosts),
             int(grid["label"].sum()))
    return grid
