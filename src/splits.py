"""Episodes, collection segments, chronological splits, and window validity.

Definitions used everywhere:
- episode: a run of attack records of one type, separated from the next run of
  the same type by more than `gap` minutes.
- segment: a stretch of time with continuous collection. If no record exists
  anywhere for `segment_gap` minutes, that is treated as a collection gap and
  windows never cross it.
- block: a contiguous run of minutes for one host inside one segment and one
  split. A window is valid only if it lies entirely inside one block, which is
  what implements purging at split boundaries.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MIN = pd.Timedelta(minutes=1)


# ---------------------------------------------------------------- episodes
def find_episodes(records: pd.DataFrame, gap_minutes: float) -> tuple[pd.Series, pd.DataFrame]:
    """Return (episode id per record, episode table). Benign records get ''."""
    att = records.loc[records["label"] == 1, ["start", "type", "src_ip", "dst_ip"]].copy()
    att["type"] = att["type"].astype(str)
    att = att.sort_values(["type", "start"], kind="stable")
    step = att.groupby("type")["start"].diff()
    new = step.isna() | (step > pd.Timedelta(minutes=gap_minutes))
    num = new.groupby(att["type"]).cumsum().astype(int)
    att["episode"] = att["type"] + ":" + num.astype(str)

    table = att.groupby("episode").agg(
        type=("type", "first"), start=("start", "min"), end=("start", "max"),
        records=("start", "size"), victims=("dst_ip", "nunique"),
        attackers=("src_ip", "nunique"),
    ).sort_values("start")
    ep = pd.Series("", index=records.index, dtype=object)
    ep.loc[att.index] = att["episode"]
    return ep, table.reset_index()


# ---------------------------------------------------------------- segments
def find_segments(times: pd.Series, gap_minutes: float) -> pd.DataFrame:
    """Collection segments from record times (floored to minutes)."""
    m = pd.Series(times.dt.floor("min").unique()).sort_values().reset_index(drop=True)
    new = m.diff().isna() | (m.diff() > pd.Timedelta(minutes=gap_minutes))
    seg = new.cumsum() - 1
    return (pd.DataFrame({"minute": m, "segment": seg})
            .groupby("segment")["minute"].agg(start="min", end="max").reset_index())


# ---------------------------------------------------------------- splits
def propose_cuts(minutes: pd.Series, episodes: pd.DataFrame, fractions: list[float]) -> list[pd.Timestamp]:
    """Chronological cut points that never fall inside an attack episode.

    minutes: every grid minute (any order, duplicates allowed).
    Split k covers [cut[k-1], cut[k]); the first split starts at -inf.
    """
    m = np.sort(pd.Series(minutes).dt.floor("min").unique().astype("datetime64[ns]"))
    ep_start = episodes["start"].dt.floor("min").to_numpy(dtype="datetime64[ns]")
    ep_end = episodes["end"].dt.floor("min").to_numpy(dtype="datetime64[ns]")
    cuts, prev = [], None
    for c in np.cumsum(fractions)[:-1]:
        cut = m[min(int(round(c * len(m))), len(m) - 1)]
        moved = True
        while moved:  # push the cut past any episode that straddles it
            inside = (ep_start < cut) & (ep_end >= cut)
            moved = bool(inside.any())
            if moved:
                cut = ep_end[inside].max() + np.timedelta64(1, "m")
        if prev is not None and cut <= prev:
            raise ValueError("Cuts collapsed; episodes too long for these fractions")
        cuts.append(pd.Timestamp(cut))
        prev = cut
    return cuts


def assign_split(times: pd.Series, cuts: list[pd.Timestamp], names: list[str]) -> np.ndarray:
    cut_arr = np.array([pd.Timestamp(c).to_datetime64() for c in cuts], dtype="datetime64[ns]")
    idx = np.searchsorted(cut_arr, pd.to_datetime(times).to_numpy(dtype="datetime64[ns]"), side="right")
    return np.asarray(names, dtype=object)[idx]


def gate_report(episodes: pd.DataFrame, cuts, names, gate: dict) -> dict:
    ep = episodes.copy()
    ep["split"] = assign_split(ep["start"], cuts, names)
    counts = ep.pivot_table(index="type", columns="split", values="episode",
                            aggfunc="count", fill_value=0)
    for n in names:
        if n not in counts:
            counts[n] = 0
    counts = counts[names]
    counts["total"] = counts.sum(axis=1)
    need = [n for n in ("train", "val", "test") if n in names]
    fam_ok = (counts["total"] >= gate["min_episodes_per_family"]) & (counts[need] >= 1).all(axis=1)
    counts["passes"] = fam_ok
    test_eps = int(counts.loc[fam_ok, "test"].sum()) if "test" in counts else 0
    return {
        "counts": counts.reset_index(),
        "passing_families": counts.index[fam_ok].tolist(),
        "failing_families": counts.index[~fam_ok].tolist(),
        "test_episodes_in_passing_families": test_eps,
        "overall_pass": bool(fam_ok.any() and test_eps >= gate["min_test_episodes"]),
    }


# ---------------------------------------------------------------- windows
def block_positions(grid: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Block id, position in block, and block length for each grid row.

    grid must be sorted by host then minute, with columns host, segment, split.
    """
    key = grid["host"].astype(str) + "|" + grid["segment"].astype(str) + "|" + grid["split"].astype(str)
    # A new block also starts if minutes are not consecutive (defensive check).
    gap = grid.groupby(key, sort=False)["minute"].diff().ne(MIN)
    block = (key.ne(key.shift()) | gap).cumsum().to_numpy() - 1
    pos = pd.Series(np.arange(len(grid))).groupby(block).cumcount().to_numpy()
    length = pd.Series(block).map(pd.Series(block).value_counts()).to_numpy()
    return block, pos, length


def valid_decisions(grid: pd.DataFrame, history: int, delay: int) -> np.ndarray:
    """Boolean per row: can a decision at this row's minute use a full window?

    The window spans t-history+1 .. t+delay and must sit inside one block.
    """
    _, pos, length = block_positions(grid)
    return (pos >= history - 1) & (pos + delay <= length - 1)
