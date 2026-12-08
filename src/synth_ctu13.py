"""Synthetic CTU-13-like binetflow files for testing the CTU-13 path end to end.

NOT research data. Mimics the binetflow header, the StartTime format, label
strings (flow=From-Botnet-V42-..., flow=From-Normal-..., flow=Background-...),
IP reuse across captures (147.32.84.165 is infected in many scenarios), and
two captures shorter than one window (7 and 11).

Usage:
    python -m src.synth_ctu13 --out data_raw/ctu13
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .ctu13 import COLUMNS

# capture: (minutes, family, bots)
CAPTURES = {42: (370, "neris", 1), 43: (250, "neris", 1), 44: (600, "rbot", 1), 45: (250, "rbot", 1),
            46: (400, "virut", 1), 47: (130, "menti", 1), 48: (23, "sogou", 1), 49: (500, "murlo", 1),
            50: (310, "neris", 10), 51: (285, "rbot", 10), 52: (16, "rbot", 3), 53: (72, "nsis", 3),
            54: (450, "virut", 1)}
NORMAL = ["147.32.84.170", "147.32.84.134", "147.32.84.164", "147.32.87.36", "147.32.87.11"]
BOTS = ["147.32.84.165"] + [f"147.32.84.{i}" for i in range(191, 210)]
DNS = "147.32.80.9"

# family -> list of (dport, proto, rate per minute, nodata share)
BEHAVIOR = {
    "neris": [(25, "tcp", 12, 0.3), (6667, "tcp", 0.5, 0.0), (80, "tcp", 3, 0.2), (53, "udp", 4, 0.0)],
    "rbot": [(6667, "tcp", 0.5, 0.0), (None, "udp", 25, 0.0), (None, "icmp", 6, 0.0)],
    "virut": [(80, "tcp", 4, 0.1), (25, "tcp", 8, 0.4), (53, "udp", 3, 0.0)],
    "menti": [(None, "tcp", 6, 0.9)],
    "sogou": [(80, "tcp", 3, 0.1)],
    "murlo": [(None, "tcp", 15, 0.95), (137, "udp", 3, 0.0)],
    "nsis": [(80, "tcp", 4, 0.2), (None, "udp", 2, 0.0)],
}


def _flows(rng, t0, minutes, src, dst, dport, proto, rate, nodata, label):
    n = rng.poisson(rate * minutes)
    if n == 0:
        return None
    t = t0 + pd.to_timedelta(rng.uniform(0, minutes * 60, n), unit="s")
    dp = rng.integers(1, 65535, n) if dport is None else np.full(n, dport)
    nd = rng.random(n) < nodata
    state = np.where(proto == "tcp", np.where(nd, rng.choice(["S_", "S_RA", "REQ"], n), "FSPA_FSPA"),
                     np.where(proto == "udp", "CON", "ECO"))
    pk = np.where(nd, rng.integers(1, 4, n), rng.integers(3, 40, n))
    by = (pk * rng.integers(60, 900, n)).astype(int)
    return pd.DataFrame({
        "StartTime": t.strftime("%Y/%m/%d %H:%M:%S.%f"),
        "Dur": np.round(np.where(nd, rng.exponential(0.5, n), rng.exponential(3, n)), 6),
        "Proto": proto, "SrcAddr": src if isinstance(src, str) else rng.choice(src, n),
        "Sport": rng.integers(1024, 65535, n), "Dir": "->",
        "DstAddr": dst if isinstance(dst, str) else rng.choice(dst, n),
        "Dport": dp, "State": state, "sTos": 0, "dTos": 0, "TotPkts": pk, "TotBytes": by,
        "SrcBytes": (by * rng.uniform(0.2, 0.8, n)).astype(int), "Label": label,
    })


def generate_capture(cap: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed + cap)
    minutes, fam, nbots = CAPTURES[cap]
    t0 = pd.Timestamp("2011-08-10 09:00:00") + pd.Timedelta(days=cap - 42)
    ext = [f"{a}.{b}.{c}.{d}" for a, b, c, d in rng.integers(1, 255, (400, 4))]
    internal_bg = [f"147.32.84.{i}" for i in range(2, 60)]
    parts = [_flows(rng, t0, minutes, ext, internal_bg, None, "tcp", 30, 0.5,
                    "flow=Background-Established-cmpgw-CVUT")]
    for h in NORMAL[: int(rng.integers(3, 6))]:
        parts += [_flows(rng, t0, minutes, h, ext, 443, "tcp", rng.uniform(2, 6), 0.05, f"flow=From-Normal-V{cap}-HTTPS"),
                  _flows(rng, t0, minutes, h, DNS, 53, "udp", rng.uniform(1, 3), 0.0, f"flow=From-Normal-V{cap}-UDP-DNS"),
                  _flows(rng, t0, minutes, ext, h, 22, "tcp", 0.3, 0.6, f"flow=To-Normal-V{cap}-TCP")]
    start_off = int(minutes * 0.1)
    for b in BOTS[:nbots]:
        tb = t0 + pd.Timedelta(minutes=start_off)
        for dport, proto, rate, nodata in BEHAVIOR[fam]:
            parts.append(_flows(rng, tb, minutes - start_off, b, ext, dport, proto, rate, nodata,
                                f"flow=From-Botnet-V{cap}-{proto.upper()}-{dport or 'ANY'}"))
        parts.append(_flows(rng, t0, minutes, b, DNS, 53, "udp", 0.5, 0.0, "flow=Background-UDP-Established"))
    df = pd.concat([p for p in parts if p is not None], ignore_index=True)
    return df.sort_values("StartTime", kind="stable")[COLUMNS]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data_raw/ctu13")
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args(argv)
    out = Path(args.out)
    total = 0
    for cap in CAPTURES:
        d = out / str(cap)
        d.mkdir(parents=True, exist_ok=True)
        df = generate_capture(cap, args.seed)
        df.to_csv(d / f"capture_synthetic_{cap}.binetflow", index=False)
        total += len(df)
    print(f"wrote {len(CAPTURES)} captures, {total} flows, to {out}")


if __name__ == "__main__":
    main()
