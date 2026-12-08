"""Thresholds, detection metrics, episode metrics, and episode bootstrap.

Counting rules (plan v1 Section 6, unchanged in v2):
- recall: alerted attack intervals / all attack intervals. Deferred intervals
  never count as detected.
- false benign fraction: attack intervals automatically labeled benign / all
  attack intervals. Deferred attacks are reported separately.
- false alert rate: benign intervals alerted / all benign intervals.
- episode detection: an episode is detected if any of its intervals alerts;
  delay = first alert time - episode start + delay L (the decision is only
  available L minutes after t). No point adjustment.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def threshold_at_fpr(benign_scores: np.ndarray, target_fpr: float) -> float:
    """Smallest threshold whose false positive rate on these benign scores is <= target.

    Alert rule is score > threshold, so taking the (1 - target) quantile with
    method='higher' guarantees at most target_fpr of benign scores exceed it.
    """
    if len(benign_scores) == 0:
        raise ValueError("no benign scores to calibrate on")
    return float(np.quantile(benign_scores, 1 - target_fpr, method="higher"))


def evaluate(meta: pd.DataFrame, scores: np.ndarray, thr: float, delay: int,
             defer: np.ndarray | None = None) -> dict:
    """meta columns: host, minute, label, attack_type, episode."""
    y = meta["label"].to_numpy()
    defer = np.zeros(len(y), dtype=bool) if defer is None else defer
    alert = (scores > thr) & ~defer
    benign_dec = ~alert & ~defer
    att, ben = y == 1, y == 0
    n_att, n_ben = int(att.sum()), int(ben.sum())
    host_hours = meta.loc[ben, ["host", "minute"]].assign(h=lambda d: d["minute"].dt.floor("h"))
    host_hours = len(host_hours[["host", "h"]].drop_duplicates())
    out = {
        "n_attack": n_att, "n_benign": n_ben,
        "recall": alert[att].mean() if n_att else np.nan,
        "false_benign_frac": benign_dec[att].mean() if n_att else np.nan,
        "deferred_attack_frac": defer[att].mean() if n_att else np.nan,
        "fpr": alert[ben].mean() if n_ben else np.nan,
        "alerts_per_benign_host_hour": alert[ben].sum() / host_hours if host_hours else np.nan,
        "review_workload": defer.mean(),
        "total_escalation": (alert | defer).mean(),
    }
    ep = episode_table(meta, alert, delay)
    out["n_episodes"] = len(ep)
    out["episode_detect_rate"] = ep["detected"].mean() if len(ep) else np.nan
    out["episode_median_delay_min"] = ep.loc[ep["detected"], "delay_min"].median() if len(ep) else np.nan
    return out


def per_type_recall(meta: pd.DataFrame, scores: np.ndarray, thr: float) -> pd.DataFrame:
    att = meta["label"].to_numpy() == 1
    d = meta.loc[att, ["attack_type", "episode"]].assign(alert=scores[att] > thr)
    return d.groupby("attack_type").agg(recall=("alert", "mean"), intervals=("alert", "size"),
                                        episodes=("episode", "nunique")).reset_index()


def episode_table(meta: pd.DataFrame, alert: np.ndarray, delay: int) -> pd.DataFrame:
    att = meta["label"].to_numpy() == 1
    d = meta.loc[att, ["episode", "minute"]].assign(alert=alert[att])
    if d.empty:
        return pd.DataFrame(columns=["episode", "detected", "delay_min"])
    start = d.groupby("episode")["minute"].min()
    first = d[d["alert"]].groupby("episode")["minute"].min()
    t = pd.DataFrame({"start": start, "first_alert": first})
    t["detected"] = t["first_alert"].notna()
    t["delay_min"] = (t["first_alert"] - t["start"]).dt.total_seconds() / 60 + delay
    return t.reset_index()


def bootstrap_ci(meta: pd.DataFrame, scores: np.ndarray, thr: float, n_boot: int,
                 rng: np.random.Generator) -> dict:
    """95% intervals for recall and FPR.

    Recall resamples attack episodes, or whole clusters when meta has a
    "cluster" column (CTU-13: scenarios). FPR resamples benign host-days, or
    clusters when present. Windows are never resampled individually, because
    overlapping windows are not independent."""
    y = meta["label"].to_numpy()
    alert = scores > thr
    out = {}
    unit = "cluster" if "cluster" in meta else "episode"
    att = meta.loc[y == 1, [unit]].assign(a=alert[y == 1])
    if len(att):
        g = att.groupby(unit)["a"].agg(["sum", "size"])
        s, c = g["sum"].to_numpy(), g["size"].to_numpy()
        k = len(g)
        draws = rng.integers(0, k, size=(n_boot, k))
        rec = s[draws].sum(1) / c[draws].sum(1)
        out["recall_ci"] = (float(np.quantile(rec, 0.025)), float(np.quantile(rec, 0.975)))
    ben = meta.loc[y == 0, ["host", "minute"]].assign(a=alert[y == 0])
    if len(ben):
        if "cluster" in meta:
            ben["day"] = meta.loc[y == 0, "cluster"].astype(str).to_numpy()
        else:
            ben["day"] = ben["host"].astype(str) + "|" + ben["minute"].dt.floor("D").astype(str)
        g = ben.groupby("day")["a"].agg(["sum", "size"])
        s, c = g["sum"].to_numpy(), g["size"].to_numpy()
        k = len(g)
        draws = rng.integers(0, k, size=(n_boot, k))
        fpr = s[draws].sum(1) / c[draws].sum(1)
        out["fpr_ci"] = (float(np.quantile(fpr, 0.025)), float(np.quantile(fpr, 0.975)))
    return out
