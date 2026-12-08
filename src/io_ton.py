"""Load TON_IoT network CSVs into a compact record table.

Each file is reduced to numeric and boolean columns right after reading, so the
full 20M+ row dataset fits in Colab memory. Raw files are never modified.

TON_IoT uses the token "-" for protocol fields that do not apply to a record
(for example dns_query on an HTTP connection). That is "not applicable", not a
telemetry gap, so it becomes False/0 in the derived columns below.
"""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd

from .common import LOG

WANTED = [
    "ts", "src_ip", "dst_ip", "dst_port", "duration", "src_bytes", "dst_bytes",
    "conn_state", "src_pkts", "dst_pkts", "dns_query", "dns_rcode", "ssl_version",
    "ssl_established", "http_method", "http_status_code", "label", "type",
]

# Zeek conn_state values that indicate a rejected or incomplete connection.
FAILED_STATES = {"S0", "REJ", "RSTO", "RSTR", "RSTOS0", "RSTRH", "SH", "SHR"}


def list_files(root: Path, pattern: str) -> list[Path]:
    files = sorted(Path(p) for p in glob.glob(str(root / pattern)))
    if not files:
        raise FileNotFoundError(f"No files match {root / pattern}")
    return files


def guess_ts_unit(ts: pd.Series) -> str:
    med = float(np.nanmedian(ts.to_numpy(dtype=float)))
    if 1e9 <= med < 1e10:
        return "s"
    if 1e12 <= med < 1e13:
        return "ms"
    raise ValueError(f"Cannot infer timestamp unit from median {med}; set data.ts_unit")


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")  # "-" and any text become NaN


def _present(s: pd.Series) -> pd.Series:
    """True where a protocol field holds a real value (not '-' or empty)."""
    s = s.fillna("-").astype(str).str.strip()
    return (s != "-") & (s != "")


def compact_file(path: Path, ts_unit: str) -> pd.DataFrame:
    header = pd.read_csv(path, nrows=0).columns
    usecols = [c for c in WANTED if c in header]
    missing = sorted(set(WANTED) - set(usecols))
    if missing:
        LOG.warning("%s lacks columns %s; derived features will be zero", path.name, missing)
    raw = pd.read_csv(path, usecols=usecols, dtype=str, low_memory=False)

    ts = _num(raw["ts"])
    unit = guess_ts_unit(ts) if ts_unit == "auto" else ts_unit
    if "duration" in raw:
        dur = _num(raw["duration"]).fillna(0.0).clip(lower=0)
    else:
        dur = pd.Series(0.0, index=raw.index)
    # Stored as naive UTC timestamps so every module compares like with like.
    start = pd.to_datetime(ts, unit=unit, utc=True).dt.tz_localize(None).astype("datetime64[ns]")
    # A connection's totals are only available when it completes.
    end = start + pd.to_timedelta(dur, unit="s")

    def col(name, fn, default):
        return fn(raw[name]) if name in raw else pd.Series(default, index=raw.index)

    out = pd.DataFrame({
        "start": start,
        "end": end,
        "src_ip": raw["src_ip"].astype("category"),
        "dst_ip": raw["dst_ip"].astype("category"),
        "dst_port": col("dst_port", _num, np.nan).astype("float32"),
        "duration": dur.astype("float32"),
        "bytes_in": col("src_bytes", _num, 0).fillna(0).astype("float32"),
        "bytes_out": col("dst_bytes", _num, 0).fillna(0).astype("float32"),
        "pkts_in": col("src_pkts", _num, 0).fillna(0).astype("float32"),
        "pkts_out": col("dst_pkts", _num, 0).fillna(0).astype("float32"),
        "failed": col("conn_state", lambda s: s.isin(FAILED_STATES), False).astype(bool),
        "is_dns": col("dns_query", _present, False).astype(bool),
        "dns_query": raw["dns_query"].astype("category") if "dns_query" in raw else "-",
        "dns_err": False,
        "is_ssl": col("ssl_version", _present, False).astype(bool),
        "ssl_fail": col("ssl_established", lambda s: s.fillna("-").astype(str).str.strip() == "F", False).astype(bool),
        "is_http": col("http_method", _present, False).astype(bool),
        "http_err": col("http_status_code", lambda s: _num(s) >= 400, False).astype(bool),
        "label": col("label", _num, 0).fillna(0).astype("int8"),
        "type": raw["type"].astype("category") if "type" in raw else "normal",
    })
    if "dns_rcode" in raw:
        rcode = _num(raw["dns_rcode"])
        out["dns_err"] = (out["is_dns"] & rcode.notna() & (rcode != 0)).astype(bool)
    out["ssl_fail"] &= out["is_ssl"]
    out["http_err"] &= out["is_http"]
    bad = out["start"].isna().sum()
    if bad:
        LOG.warning("%s: dropping %d rows with unparseable ts", path.name, bad)
        out = out[out["start"].notna()]
    return out


def load_records(root: Path, pattern: str, ts_unit: str = "auto") -> pd.DataFrame:
    frames = []
    for f in list_files(root, pattern):
        LOG.info("reading %s", f.name)
        frames.append(compact_file(f, ts_unit))
    df = pd.concat(frames, ignore_index=True)
    for c in ("src_ip", "dst_ip", "type", "dns_query"):
        if c in df:
            df[c] = df[c].astype("category")
    return df.sort_values("end", kind="stable").reset_index(drop=True)
