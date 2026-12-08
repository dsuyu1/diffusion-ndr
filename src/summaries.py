"""Window summaries for tree models, simple fills, and tensor windows for neural models.

A decision at grid row t (host h, minute t) may use rows t-history+1 .. t+delay
of the same block. Every function here assumes it is only read at rows where
splits.valid_decisions() is True. Under that condition, rolling over the whole
array gives the same result as rolling within each block, because the window
never reaches outside its block. That keeps everything vectorized.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .aggregate import FEATURE_GROUPS, FEATURES
from .splits import block_positions


def _history_stats(values: np.ndarray, W: int, groups: dict) -> pd.DataFrame:
    """Row r summarizes the W rows ending at r (r-W+1 .. r)."""
    feats = [f for fs in groups.values() for f in fs]
    df = pd.DataFrame(values, columns=feats)
    n = len(df)
    miss = df.isna()
    pos = np.arange(n, dtype=float)

    obs_pos = pd.DataFrame(np.where(miss.to_numpy(), np.nan, pos[:, None]), columns=feats).ffill()
    age = pos[:, None] - obs_pos.to_numpy()
    age = np.where(np.isnan(age) | (age >= W), W, age)
    last = df.ffill().to_numpy()
    last = np.where(age >= W, np.nan, last)

    roll = df.rolling(W, min_periods=1)
    parts = {
        "cur": df.to_numpy(),
        "last": last,
        "age": age,
        "mean": roll.mean().to_numpy(),
        "max": roll.max().to_numpy(),
    }
    cols, mats = [], []
    for k, m in parts.items():
        cols += [f"{f}__{k}" for f in feats]
        mats.append(m)
    for g, fs in groups.items():
        gm = miss[fs].mean(axis=1)
        cols += [f"miss_{g}__cur", f"miss_{g}__win"]
        mats.append(np.column_stack([gm.to_numpy(), gm.rolling(W, min_periods=1).mean().to_numpy()]))
    return pd.DataFrame(np.hstack(mats).astype("float32"), columns=cols)


def _post_stats(values: np.ndarray, L: int, groups: dict) -> pd.DataFrame:
    """Row r summarizes the L rows ending at r. Shifted by -L, row t then
    describes t+1 .. t+L: the evidence that arrives while the decision waits."""
    feats = [f for fs in groups.values() for f in fs]
    df = pd.DataFrame(values, columns=feats)
    miss = df.isna()
    roll = df.rolling(L, min_periods=1)
    cols, mats = [], []
    for k, m in (("post_mean", roll.mean().to_numpy()), ("post_max", roll.max().to_numpy()),
                 ("post_end", df.to_numpy())):
        cols += [f"{f}__{k}" for f in feats]
        mats.append(m)
    for g, fs in groups.items():
        cols.append(f"miss_{g}__post")
        mats.append(miss[fs].mean(axis=1).rolling(L, min_periods=1).mean().to_numpy()[:, None])
    return pd.DataFrame(np.hstack(mats).astype("float32"), columns=cols)


def window_summaries(values: np.ndarray, history: int, delay: int,
                     groups: dict | None = None, mode: str = "split") -> pd.DataFrame:
    """Summary features per decision row t.

    values: (n, F) array with NaN for hidden cells, rows sorted host, minute.

    mode "split" (default): history features describe t-history+1 .. t (value
    at t, last observed value, its age, window mean and max, hidden fraction
    per log group), exactly as at L=0. When delay > 0, separate "post" features
    describe t+1 .. t+delay (mean, max, value at t+delay, hidden fraction).
    Waiting can only add information; it never stretches the history window.

    mode "joint" (run 1 to 3 behavior): one window t-history+1 .. t+delay.
    The two modes are identical at delay 0.
    """
    groups = FEATURE_GROUPS if groups is None else groups
    if delay == 0:
        return _history_stats(values, history, groups)
    if mode == "joint":
        return _history_stats(values, history + delay, groups).shift(-delay)
    if mode != "split":
        raise ValueError(f"unknown summary mode {mode}")
    hist = _history_stats(values, history, groups)
    post = _post_stats(values, delay, groups).shift(-delay)
    return pd.concat([hist, post], axis=1)


def carry_features(values: np.ndarray, block: np.ndarray, cap: int,
                   groups: dict | None = None) -> pd.DataFrame:
    """Last observed value and its age with a longer reach than the history window.

    The history summaries cap `last` and `age` at the window length (30
    minutes), so after 30 minutes of outage a model that reads NaN natively sees
    no values at all, while forward fill keeps carrying the last value. These
    columns carry it up to `cap` minutes, within one block only (never across
    hosts, segments or splits). Row t uses rows up to t only, so they are causal
    at any delay. On fully observed data they equal the current value with age 0.
    """
    groups = FEATURE_GROUPS if groups is None else groups
    feats = [f for fs in groups.values() for f in fs]
    n = len(values)
    pos = np.arange(n, dtype="float64")
    obs_pos = np.where(np.isnan(values), np.nan, pos[:, None])
    ff_pos = pd.DataFrame(obs_pos).groupby(block).ffill().to_numpy()
    ff_val = pd.DataFrame(values).groupby(block).ffill().to_numpy(dtype="float32")
    age = pos[:, None] - ff_pos
    age = np.where(np.isnan(age) | (age >= cap), cap, age)
    last = np.where(age >= cap, np.nan, ff_val)
    cols = [f"{f}__last_long" for f in feats] + [f"{f}__age_long" for f in feats]
    return pd.DataFrame(np.hstack([last, age]).astype("float32"), columns=cols)


def missingness_only(summ: pd.DataFrame) -> pd.DataFrame:
    """Diagnostic input: only the missingness pattern, no measured values."""
    keep = [c for c in summ.columns if c.startswith("miss_") or c.endswith("__age")]
    return summ[keep]


def train_medians(values: np.ndarray, train_rows: np.ndarray) -> np.ndarray:
    return np.nanmedian(values[train_rows], axis=0)


def fill_median(values: np.ndarray, medians: np.ndarray) -> np.ndarray:
    out = values.copy()
    r, c = np.where(np.isnan(out))
    out[r, c] = medians[c]
    return out


def fill_ffill(values: np.ndarray, grid: pd.DataFrame, medians: np.ndarray) -> np.ndarray:
    """Carry the last observed value forward within a block only (never across
    hosts, segments or splits), then fall back to the training median."""
    block, _, _ = block_positions(grid)
    out = pd.DataFrame(values).groupby(block).ffill().to_numpy(dtype="float32")
    return fill_median(out, medians)


def _interp_block(X: np.ndarray, a_val: np.ndarray, a_pos: np.ndarray,
                  medians: np.ndarray) -> np.ndarray:
    """Linear interpolation along axis 1 of X (n, W, F), NaN = hidden.

    a_val, a_pos (n, F): optional anchor before the window (last observed value
    at or before the window start, and its position relative to column 0, so
    a_pos <= -1). NaN a_val means no anchor. Gaps between two observed points
    are interpolated, trailing gaps are carried forward, leading gaps with no
    anchor are back filled, and cells with nothing observed get the median.
    """
    n, W, F = X.shape
    Xa = np.concatenate([a_val[:, None, :], X], axis=1)             # (n, W+1, F)
    P = np.concatenate([a_pos[:, None, :],
                        np.broadcast_to(np.arange(W, dtype="float32")[None, :, None], (n, W, F))], axis=1)
    M = ~np.isnan(Xa)
    k = np.arange(W + 1)[None, :, None]
    prev = np.maximum.accumulate(np.where(M, k, -1), axis=1)
    nxt = np.minimum.accumulate(np.where(M, k, W + 1)[:, ::-1], axis=1)[:, ::-1]
    has_p, has_n = prev >= 0, nxt <= W
    pi, ni = np.clip(prev, 0, W), np.clip(nxt, 0, W)
    vp, vn = np.take_along_axis(Xa, pi, 1), np.take_along_axis(Xa, ni, 1)
    pp, pn = np.take_along_axis(P, pi, 1), np.take_along_axis(P, ni, 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        w = np.where(pn > pp, (P - pp) / (pn - pp), 0.0)
    out = np.where(has_p & has_n, vp + w * (vn - vp),
                   np.where(has_p, vp, np.where(has_n, vn, medians[None, None, :])))
    return out[:, 1:, :].astype("float32")


def filled_window_summaries(Xf: np.ndarray, history: int, delay: int,
                            groups: dict | None = None) -> pd.DataFrame:
    """Split mode summary columns from fully filled windows Xf (n, history+delay, F).

    Column t-history+1 .. t are the history, the last `delay` columns are the
    post window. Columns match window_summaries(..., mode="split") on a fully
    observed array (last = cur, age = 0, missingness = 0), so the fixed detector
    scores any fill method (interpolation, SAITS, CSDI) without retraining.
    """
    groups = FEATURE_GROUPS if groups is None else groups
    feats = [f for fs in groups.values() for f in fs]
    T, L = history, delay
    n = len(Xf)
    H = Xf[:, :T, :]
    cur = H[:, -1, :]
    mats = {"cur": cur, "last": cur, "age": np.zeros_like(cur),
            "mean": H.mean(axis=1), "max": H.max(axis=1)}
    cols, blocks = [], []
    for k_, m in mats.items():
        cols += [f"{f}__{k_}" for f in feats]
        blocks.append(m)
    for g in groups:
        cols += [f"miss_{g}__cur", f"miss_{g}__win"]
        blocks.append(np.zeros((n, 2), dtype="float32"))
    if L > 0:
        Q = Xf[:, T:T + L, :]
        for k_, m in (("post_mean", Q.mean(axis=1)), ("post_max", Q.max(axis=1)),
                      ("post_end", Q[:, -1, :])):
            cols += [f"{f}__{k_}" for f in feats]
            blocks.append(m)
        for g in groups:
            cols.append(f"miss_{g}__post")
            blocks.append(np.zeros((n, 1), dtype="float32"))
    return pd.DataFrame(np.hstack(blocks).astype("float32"), columns=cols)


def interp_window_summaries(values: np.ndarray, rows: np.ndarray, history: int, delay: int,
                            grid: pd.DataFrame, medians: np.ndarray, groups: dict | None = None,
                            chunk: int = 50_000, block: np.ndarray | None = None) -> pd.DataFrame:
    """Linear interpolation baseline (fixed_interp), summarized like split mode.

    For decision row t, the window t-history+1 .. t+delay is filled by linear
    interpolation between observed cells. The only extra evidence is an anchor:
    the last observed value at or before t-history in the same block. Nothing
    after t+delay is read, so the method is causal at that delay. At delay 0 the
    value at t is a carried forward value whenever t is hidden; the gain over
    forward fill comes from gaps that closed inside the history. At delay > 0
    the far side of a gap can be visible, which is what CSDI also exploits.

    Columns match window_summaries(..., mode="split") on a fully observed array,
    so the fixed detector scores them directly: cur, last (= cur), age (= 0),
    mean, max over the history; missingness columns are 0; post_mean,
    post_max, post_end over t+1 .. t+delay.
    """
    groups = FEATURE_GROUPS if groups is None else groups
    parts = [filled_window_summaries(Xf, history, delay, groups)
             for Xf in interp_windows(values, rows, history, delay, grid, medians, chunk, block)]
    return pd.concat(parts, ignore_index=True)


def interp_windows(values: np.ndarray, rows: np.ndarray, history: int, delay: int,
                   grid: pd.DataFrame, medians: np.ndarray, chunk: int = 50_000,
                   block: np.ndarray | None = None):
    """Yield interpolated windows (n_chunk, history+delay, F), chunk by chunk,
    in row order. Used by interp_window_summaries and the imputation error check."""
    if block is None:
        block, _, _ = block_positions(grid)
    F = values.shape[1]
    pos_all = np.where(np.isnan(values), np.nan, np.arange(len(values), dtype="float64")[:, None])
    ff_val = pd.DataFrame(values).groupby(block).ffill().to_numpy(dtype="float32")
    ff_pos = pd.DataFrame(pos_all).groupby(block).ffill().to_numpy()
    T, L = history, delay
    offs = np.arange(-T + 1, L + 1)
    for s in range(0, len(rows), chunk):
        r = rows[s:s + chunk]
        X = values[r[:, None] + offs[None, :]]
        a_row = r - T
        ok = (a_row >= 0)
        ok[ok] &= block[a_row[ok]] == block[r[ok]]
        a_val = np.full((len(r), F), np.nan, dtype="float32")
        a_pos = np.full((len(r), F), np.nan, dtype="float32")
        a_val[ok] = ff_val[a_row[ok]]
        a_pos[ok] = ff_pos[a_row[ok]] - (r[ok] - T + 1)[:, None]
        yield _interp_block(X, a_val, a_pos, medians)


def extract_windows(values: np.ndarray, rows: np.ndarray, history: int, delay: int):
    """Tensor windows for neural models (GRU-D, SAITS, CSDI in the next step).

    Returns X (n, W, F) with NaN for hidden cells, observed mask M, and
    minutes since last observation per cell within the window.
    """
    offs = np.arange(-history + 1, delay + 1)
    idx = rows[:, None] + offs[None, :]
    X = values[idx]
    M = ~np.isnan(X)
    age = np.zeros_like(X, dtype="float32")
    for k in range(1, X.shape[1]):
        age[:, k] = np.where(M[:, k - 1], 1.0, age[:, k - 1] + 1.0)
    return X, M, age
