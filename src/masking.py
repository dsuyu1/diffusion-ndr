"""Missingness masks over the feature grid.

A mask is a boolean array the same shape as the grid's feature matrix:
True = observed, False = hidden. Masks are generated over the whole grid, so a
given outage hides the same cells for every window that overlaps it, and every
method sees identical corrupted evidence for a (condition, realization) pair.

Outages are whole minutes by construction (the grid is per minute), which is
the "snap to bin boundaries" simplification from plan v2, Section 3.

Only make_mask() is used for training and normal evaluation; it never sees
labels. stress_attack_correlated() takes labels and must only be called from
the offline evaluator (condition M3).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .aggregate import FEATURE_GROUPS, FEATURES
from .common import rng_for


def _flat(groups: dict | None) -> tuple[dict, list]:
    groups = FEATURE_GROUPS if groups is None else groups
    return groups, [f for fs in groups.values() for f in fs]


def _timelines(grid: pd.DataFrame, per_host: bool):
    """Yield (row indices, segment ids) for each timeline.

    per_host=False: one global timeline of unique minutes (rows of all hosts at
    that minute share the outage). per_host=True: one timeline per host.
    """
    if per_host:
        for _, idx in grid.groupby("host", sort=False).indices.items():
            yield [np.asarray([i]) for i in idx], grid["segment"].to_numpy()[idx]
    else:
        # Keyed by (segment, minute) so separate captures that overlap in clock
        # time (possible in CTU-13) never share an outage.
        by_min = grid.groupby(["segment", "minute"], sort=True).indices
        keys = sorted(by_min)
        yield [by_min[k] for k in keys], np.array([k[0] for k in keys])


def _valid_starts(seg: np.ndarray, d: int) -> np.ndarray:
    """Positions where an outage of length d stays inside one collection segment."""
    n = len(seg)
    seg_end = pd.Series(np.arange(n)).groupby(seg).transform("max").to_numpy()
    return np.flatnonzero(np.arange(n) + d - 1 <= seg_end)


def _outage_cover(seg: np.ndarray, duration_choices, frac: float, rng,
                  weights: np.ndarray | None = None) -> np.ndarray:
    """Greedily add outages until at least `frac` of timeline positions are covered.

    Starts are drawn from positions where the outage fits inside one collection
    segment, uniformly unless `weights` (one per position) are given. Returns a
    boolean 'hidden' vector over the timeline.
    """
    n = len(seg)
    hidden = np.zeros(n, dtype=bool)
    if frac <= 0 or n == 0:
        return hidden
    durations = [int(d) for d in np.atleast_1d(duration_choices)]
    starts = {d: _valid_starts(seg, d) for d in durations}
    probs = {}
    for d, ok in starts.items():
        if weights is not None and len(ok):
            probs[d] = weights[ok] / weights[ok].sum()
        else:
            probs[d] = None
    target = int(np.ceil(frac * n))
    covered = 0
    for _ in range(100 * n):
        if covered >= target:
            break
        d = durations[int(rng.integers(len(durations)))]
        if len(starts[d]) == 0:
            continue
        s0 = int(rng.choice(starts[d], p=probs[d]))
        covered += int((~hidden[s0:s0 + d]).sum())
        hidden[s0:s0 + d] = True
    return hidden


def make_mask(grid: pd.DataFrame, spec: dict, rng: np.random.Generator,
              groups: dict | None = None) -> np.ndarray:
    """Label independent mask. spec['kind'] in none, random, group_outage, sensor_outage.

    groups: feature groups of the dataset (defaults to the TON_IoT Zeek groups).
    """
    groups, feats = _flat(groups)
    n, f = len(grid), len(feats)
    obs = np.ones((n, f), dtype=bool)
    kind = spec.get("kind", "none")
    if kind == "none":
        return obs
    if kind == "random":
        return rng.random((n, f)) >= spec["frac"]
    col = {c: i for i, c in enumerate(feats)}
    if kind == "group_outage":
        per_host = spec.get("scope", "global") == "host"
        for group, cols in groups.items():
            cidx = [col[c] for c in cols]
            for rows, seg in _timelines(grid, per_host):
                hid = _outage_cover(seg, spec["duration"], spec["frac"], rng)
                for pos in np.flatnonzero(hid):
                    obs[np.ix_(rows[pos], cidx)] = False
        return obs
    if kind == "sensor_outage":
        for rows, seg in _timelines(grid, per_host=True):
            hid = _outage_cover(seg, spec["duration"], spec["frac"], rng)
            r = np.concatenate([rows[p] for p in np.flatnonzero(hid)]) if hid.any() else []
            obs[r, :] = False
        return obs
    raise ValueError(f"unknown mask kind {kind}")


def make_mixture_mask(grid: pd.DataFrame, specs: list[dict], seed, tag: str,
                      groups: dict | None = None) -> np.ndarray:
    """Intersection of several label independent masks (used for training corruption)."""
    groups, feats = _flat(groups)
    obs = np.ones((len(grid), len(feats)), dtype=bool)
    for i, spec in enumerate(specs):
        obs &= make_mask(grid, spec, rng_for(seed, tag, i, spec.get("kind")), groups)
    return obs


def stress_attack_correlated(grid: pd.DataFrame, labels: np.ndarray, spec: dict,
                             rng: np.random.Generator, groups: dict | None = None) -> np.ndarray:
    """EVALUATOR ONLY (condition M3). Uses labels to make loss attack correlated.

    Two knobs, both needed because datasets differ:
    - frac_attack / frac_benign: target hidden fraction for each host's attack
      minutes and benign minutes. A host's coverage target is
      frac_attack * (attack minutes) + frac_benign * (benign minutes). On CTU-13
      an infected host is labeled attack for most of the capture, so this is what
      makes compromised hosts lose telemetry more often (an attacker blinding the
      sensor or exporter on the hosts it controls).
    - bias: within a host, outage starts are drawn with this weight on attack
      minutes (weight 1 on benign minutes), which matters for hosts that mix both.
    If frac_attack / frac_benign are absent, spec['frac'] is used for both.
    Whole rows are hidden (sensor outage). Never call this in training or inference.
    """
    obs = np.ones((len(grid), len(_flat(groups)[1])), dtype=bool)
    bias = float(spec.get("bias", 1.0))
    fa = float(spec.get("frac_attack", spec.get("frac", 0.3)))
    fb = float(spec.get("frac_benign", spec.get("frac", 0.3)))
    seg_all = grid["segment"].to_numpy()
    for _, idx in grid.groupby("host", sort=False).indices.items():
        lab = labels[idx] == 1
        n = len(idx)
        target = (fa * lab.sum() + fb * (~lab).sum()) / max(n, 1)
        w = np.where(lab, bias, 1.0)
        hidden = _outage_cover(seg_all[idx], spec["duration"], target, rng, weights=w)
        obs[idx[hidden], :] = False
    return obs


def apply_mask(values: np.ndarray, obs: np.ndarray) -> np.ndarray:
    """Copy of values with hidden cells set to NaN. Observed cells are untouched."""
    out = values.astype("float32", copy=True)
    out[~obs] = np.nan
    return out


def save_mask(path: str | Path, obs: np.ndarray, spec: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, packed=np.packbits(obs, axis=None), shape=np.array(obs.shape),
                        spec=np.array(repr(spec)))


def load_mask(path: str | Path) -> np.ndarray:
    z = np.load(path, allow_pickle=False)
    shape = tuple(z["shape"])
    return np.unpackbits(z["packed"])[: shape[0] * shape[1]].reshape(shape).astype(bool)


def realized_fraction(obs: np.ndarray, labels: np.ndarray | None = None) -> dict:
    out = {"hidden_frac": float(1 - obs.mean())}
    if labels is not None:
        for v, name in ((0, "benign"), (1, "attack")):
            sel = labels == v
            if sel.any():
                out[f"hidden_frac_{name}"] = float(1 - obs[sel].mean())
    return out
