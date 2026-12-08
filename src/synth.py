"""Synthetic TON_IoT-like network CSVs for testing the pipeline end to end.

This is NOT research data. It only exists so every step can be run and
checked before the real download is ready. It mimics the TON_IoT network
schema ('-' for absent protocol fields, attacker IPs 192.168.159.30-39,
label + type columns) and includes:
- 12 victim hosts with roles (dns, web, ssl, generic) and diurnal traffic
- a 3 hour collection gap, so there are two collection segments
- four attack families with spread out episodes: scanning, ddos, password
  (easy to see in volume summaries) and xss (subtle, low rate)

Usage:
    python -m src.synth --out data_raw --days 8
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

COLS = ["ts", "src_ip", "src_port", "dst_ip", "dst_port", "proto", "service", "duration",
        "src_bytes", "dst_bytes", "conn_state", "missed_bytes", "src_pkts", "src_ip_bytes",
        "dst_pkts", "dst_ip_bytes", "dns_query", "dns_qclass", "dns_qtype", "dns_rcode",
        "dns_AA", "dns_RD", "dns_RA", "dns_rejected", "ssl_version", "ssl_cipher",
        "ssl_resumed", "ssl_established", "ssl_subject", "ssl_issuer", "http_trans_depth",
        "http_method", "http_uri", "http_version", "http_request_body_len",
        "http_response_body_len", "http_status_code", "http_user_agent",
        "http_orig_mime_types", "http_resp_mime_types", "weird_name", "weird_addl",
        "weird_notice", "label", "type"]

HOSTS = {f"192.168.1.{10 + i}": role for i, role in enumerate(
    ["dns", "web", "web", "web", "ssl", "ssl", "gen", "gen", "gen", "gen", "gen", "gen"])}
ATTACKERS = [f"192.168.159.{i}" for i in range(30, 40)]
CLIENTS = [f"192.168.1.{i}" for i in range(100, 141)]
DOMAINS = [f"site{i}.example" for i in range(60)]


def _records(rng, t, dst, kind, role):
    """Build n records (t: float seconds array, dst: array of host IPs)."""
    n = len(t)
    d = {c: np.full(n, "-", dtype=object) for c in COLS}
    d["ts"] = t.astype(np.int64)
    d["dst_ip"] = dst
    d["src_port"] = rng.integers(1024, 65535, n)
    d["proto"] = np.full(n, "tcp", dtype=object)
    d["missed_bytes"] = np.zeros(n, dtype=int)
    d["label"] = np.zeros(n, dtype=int)
    d["type"] = np.full(n, "normal", dtype=object)
    d["duration"] = np.round(rng.exponential(0.6, n), 4)
    d["src_bytes"] = rng.lognormal(6, 1, n).astype(int)
    d["dst_bytes"] = rng.lognormal(7, 1.2, n).astype(int)
    d["src_pkts"] = rng.integers(2, 20, n)
    d["dst_pkts"] = rng.integers(2, 25, n)
    d["conn_state"] = rng.choice(["SF", "REJ", "S0"], n, p=[0.96, 0.02, 0.02]).astype(object)

    if kind == "benign":
        d["src_ip"] = rng.choice(CLIENTS, n).astype(object)
        port = np.select([role == "dns", role == "web", role == "ssl"], [53, 80, 443],
                         rng.choice([22, 445, 8080, 1883], n))
        d["dst_port"] = port
        dns, web, ssl = role == "dns", role == "web", role == "ssl"
        d["proto"] = np.where(dns, "udp", "tcp").astype(object)
        d["service"] = np.select([dns, web, ssl], ["dns", "http", "ssl"], "-").astype(object)
        d["dns_query"] = np.where(dns, rng.choice(DOMAINS, n), "-").astype(object)
        d["dns_qtype"] = np.where(dns, "1", "-").astype(object)
        d["dns_rcode"] = np.where(dns, rng.choice(["0", "3"], n, p=[0.97, 0.03]), "-").astype(object)
        d["ssl_version"] = np.where(ssl, "TLSv12", "-").astype(object)
        d["ssl_established"] = np.where(ssl, rng.choice(["T", "F"], n, p=[0.97, 0.03]), "-").astype(object)
        d["http_method"] = np.where(web, rng.choice(["GET", "POST"], n, p=[0.8, 0.2]), "-").astype(object)
        d["http_status_code"] = np.where(web, rng.choice(["200", "404"], n, p=[0.97, 0.03]), "-").astype(object)
        d["http_request_body_len"] = np.where(web, rng.integers(0, 300, n).astype(str), "-").astype(object)
        return d

    d["src_ip"] = rng.choice(ATTACKERS, n).astype(object)
    d["label"] = np.ones(n, dtype=int)
    d["type"] = np.full(n, kind, dtype=object)
    if kind == "scanning":
        d["dst_port"] = rng.integers(1, 10000, n)
        d["conn_state"] = rng.choice(["REJ", "S0", "SF"], n, p=[0.5, 0.35, 0.15]).astype(object)
        d["src_bytes"] = np.zeros(n, dtype=int)
        d["dst_bytes"] = np.zeros(n, dtype=int)
        d["duration"] = np.zeros(n)
    elif kind == "ddos":
        d["dst_port"] = np.full(n, 80)
        d["conn_state"] = rng.choice(["S0", "SF"], n, p=[0.5, 0.5]).astype(object)
        d["src_bytes"] = rng.integers(0, 120, n)
    elif kind == "password":
        d["dst_port"] = np.full(n, 22)
        d["conn_state"] = rng.choice(["SF", "RSTO"], n, p=[0.5, 0.5]).astype(object)
        d["duration"] = np.round(rng.exponential(0.2, n), 4)
    elif kind == "xss":
        d["dst_port"] = np.full(n, 80)
        d["service"] = np.full(n, "http", dtype=object)
        d["http_method"] = rng.choice(["GET", "POST"], n, p=[0.5, 0.5]).astype(object)
        d["http_status_code"] = rng.choice(["200", "400", "403"], n, p=[0.6, 0.25, 0.15]).astype(object)
        d["http_request_body_len"] = rng.integers(200, 2000, n).astype(str).astype(object)
    return d


FAMILIES = {  # episodes, (min, max) minutes, rate per minute, victim role
    "scanning": (12, (15, 40), 40, None),
    "ddos": (10, (10, 30), 150, None),
    "password": (10, (20, 40), 12, "gen"),
    "xss": (10, (20, 60), 4, "web"),
}


def generate(days: int = 8, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t0 = pd.Timestamp("2019-04-25", tz="UTC").timestamp()
    total_min = days * 1440
    gap = (int(total_min * 0.45), int(total_min * 0.45) + 180)  # collection gap (minutes)
    minutes = np.array([m for m in range(total_min) if not gap[0] <= m < gap[1]])
    hours = (minutes % 1440) / 60
    diurnal = 0.5 + 0.8 * np.exp(-((hours - 14) ** 2) / 18)

    frames = []
    hosts = np.array(list(HOSTS))
    roles = np.array([HOSTS[h] for h in hosts])
    lam = rng.uniform(3, 8, len(hosts))
    counts = rng.poisson(np.outer(diurnal, lam))  # (minutes, hosts)
    mi, hi = np.nonzero(counts)
    rep = counts[mi, hi]
    m_rep, h_rep = np.repeat(minutes[mi], rep), np.repeat(hi, rep)
    t = t0 + m_rep * 60 + rng.uniform(0, 60, len(m_rep))
    frames.append(pd.DataFrame(_records(rng, t, hosts[h_rep], "benign", roles[h_rep])))

    valid_starts = minutes
    for kind, (n_ep, (lo, hi_), rate, role) in FAMILIES.items():
        cand = hosts if role is None else hosts[roles == role]
        slots = np.array_split(valid_starts, n_ep)
        for sl in slots:
            dur = int(rng.integers(lo, hi_ + 1))
            ok = sl[(sl + dur < total_min) & ~((sl + dur >= gap[0]) & (sl < gap[1]))]
            if len(ok) == 0:
                continue
            s = int(rng.choice(ok[: max(1, len(ok) - dur)]))
            victims = rng.choice(cand, size=1 if kind != "ddos" else int(rng.integers(1, 4)), replace=False)
            n = rng.poisson(rate * dur)
            tt = t0 + s * 60 + rng.uniform(0, dur * 60, n)
            frames.append(pd.DataFrame(_records(rng, tt, rng.choice(victims, n), kind, None)))

    df = pd.concat(frames, ignore_index=True).sort_values("ts", kind="stable")
    return df[COLS].reset_index(drop=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data_raw")
    ap.add_argument("--days", type=int, default=8)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = generate(args.days, args.seed)
    for i, part in enumerate(np.array_split(np.arange(len(df)), 3), start=1):
        df.iloc[part].to_csv(out / f"Network_dataset_{i}.csv", index=False)
    print(f"wrote {len(df)} rows to {out} ({int(df['label'].sum())} attack)")


if __name__ == "__main__":
    main()
