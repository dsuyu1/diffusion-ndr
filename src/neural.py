"""Neural imputers (SAITS, CSDI via PyPOTS) for the fixed detector.

How a neural method is scored (same path as fixed_interp):
1. For each decision row t, build a window of `context` minutes ending at t
   plus `max_delay` minutes after it (n_steps = context + max_delay). Cells
   outside the host's block are NaN. At delay L, the cells after t+L are set
   to NaN too, so the imputer never reads evidence the decision could not have.
2. The imputer fills the NaN cells. Observed cells are kept exactly.
3. The last `history` minutes up to t and the L minutes after t go through
   summaries.filled_window_summaries, and the fixed detector scores them with
   its own threshold. Only the fill changes; detector and threshold do not.

Training (once per fold, never on the evaluated scenario): windows sampled from
the training scenarios, with label independent training corruption
(neural.train_masks_from, default the practical_long masks). Half the windows
also hide their post part, which is what the imputer sees at L=0.

The imputer never sees labels, so imputations do not depend on the label mode.
They are cached under work/imputed/ and reused by the activity label run.

PyPOTS API used (checked against the PyPOTS main branch, October 2026):
SAITS(n_steps, n_features, n_layers, d_model, n_heads, d_k, d_v, d_ffn, ...),
CSDI(n_steps, n_features, n_layers, n_heads, n_channels, d_time_embedding,
d_feature_embedding, d_diffusion_embedding, n_diffusion_steps, ...),
fit({"X": X}), predict({"X": X}[, n_sampling_times]) -> {"imputation": ...}.
Unknown keyword arguments are dropped with a warning so minor version drift
does not break a run; the installed version is written to run_record.json.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import time
import warnings
from pathlib import Path

import numpy as np

from .common import LOG, rng_for

NEURAL_METHODS = ("saits", "csdi", "test_mean")


# ------------------------------------------------------------------ windows
def make_windows(values: np.ndarray, rows: np.ndarray, block: np.ndarray, context: int,
                 delay: int, max_delay: int) -> np.ndarray:
    """X (n, context + max_delay, F): window t-context+1 .. t+max_delay per row.

    NaN where the step is outside the row's block, and for steps after t+delay.
    """
    offs = np.arange(-context + 1, max_delay + 1)
    idx = rows[:, None] + offs[None, :]
    n = len(values)
    inside = (idx >= 0) & (idx < n)
    idc = np.clip(idx, 0, n - 1)
    inside &= block[idc] == block[rows][:, None]
    inside &= offs[None, :] <= delay
    X = values[idc].astype("float32")
    X[~inside] = np.nan
    return X


class Scaler:
    """Per feature standardization fit on training scenario rows (clean values)."""

    def __init__(self, values: np.ndarray):
        self.mu = np.nanmean(values, axis=0).astype("float32")
        self.sd = np.nanstd(values, axis=0).astype("float32")
        self.sd[~np.isfinite(self.sd) | (self.sd < 1e-6)] = 1.0
        self.lo = np.nanmin(values, axis=0).astype("float32")
        self.hi = np.nanmax(values, axis=0).astype("float32")

    def fwd(self, X):
        return (X - self.mu) / self.sd

    def inv(self, Z):
        return np.clip(Z * self.sd + self.mu, self.lo, self.hi)


def training_windows(values_corrupt: np.ndarray, train_rows: np.ndarray, block: np.ndarray,
                     context: int, max_delay: int, n_windows: int, post_drop_frac: float,
                     min_observed: float, seed) -> np.ndarray:
    rng = rng_for(seed, "neural_train_windows", len(train_rows))
    pick = train_rows if len(train_rows) <= n_windows else np.sort(rng.choice(train_rows, n_windows, replace=False))
    X = make_windows(values_corrupt, pick, block, context, max_delay, max_delay)
    drop = rng.random(len(X)) < post_drop_frac
    X[drop, context:, :] = np.nan
    keep = (~np.isnan(X)).mean(axis=(1, 2)) >= min_observed
    return X[keep]


# ------------------------------------------------------------------ imputers
class _TestMean:
    """CPU stand in used by the tests: fills each window with its observed mean
    per feature (training median if a feature is never observed). Not a method
    for the paper; it exercises the same code path without torch."""

    def __init__(self, n_steps, n_features, **_):
        self.fill = np.zeros(n_features, dtype="float32")

    def fit(self, train_set):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            self.fill = np.nan_to_num(np.nanmedian(train_set["X"].reshape(-1, train_set["X"].shape[-1]), axis=0))

    def predict(self, test_set, **_):
        X = test_set["X"]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # all NaN columns
            m = np.nanmean(X, axis=1, keepdims=True)
        m = np.where(np.isnan(m), self.fill[None, None, :], m)
        return {"imputation": np.where(np.isnan(X), m, X)}


def pypots_version() -> str | None:
    try:
        import pypots
        return getattr(pypots, "__version__", "unknown")
    except ImportError:
        return None


def _device(pref: str | None):
    if pref and pref != "auto":
        return pref
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def build_imputer(method: str, n_steps: int, n_features: int, mcfg: dict):
    if method == "test_mean":
        return _TestMean(n_steps, n_features)
    try:
        from pypots.imputation import CSDI, SAITS
    except ImportError as e:
        raise SystemExit("PyPOTS is not installed. In Colab run: pip install pypots") from e
    cls = {"saits": SAITS, "csdi": CSDI}[method]
    kw = {k: v for k, v in mcfg.items() if k not in ("n_samples", "device")}
    kw.update(n_steps=n_steps, n_features=n_features, device=_device(mcfg.get("device")))
    params = inspect.signature(cls.__init__).parameters
    dropped = sorted(k for k in kw if k not in params)
    if dropped:
        LOG.warning("%s: this PyPOTS version has no %s; dropping them", method, dropped)
    kw = {k: v for k, v in kw.items() if k in params}
    missing = [p for p, v in params.items()
               if p != "self" and v.default is inspect.Parameter.empty and p not in kw]
    if missing:
        raise SystemExit(f"{method}: required PyPOTS arguments missing from config: {missing}")
    LOG.info("%s on %s: %s", method, kw.get("device"), {k: v for k, v in kw.items() if k != "device"})
    return cls(**kw)


def predict(model, method: str, X: np.ndarray, n_samples: int = 1) -> np.ndarray:
    ds = {"X": X}
    if method == "csdi":
        try:
            out = model.predict(ds, n_sampling_times=n_samples)
        except TypeError:
            out = model.predict(ds)
    elif hasattr(model, "predict"):
        out = model.predict(ds)
    else:  # very old PyPOTS
        out = model.impute(ds)
    imp = np.asarray(out["imputation"] if isinstance(out, dict) else out, dtype="float32")
    if imp.ndim == 4:  # (n, samples, steps, features): average the samples
        imp = imp.mean(axis=1)
    if imp.shape != X.shape:
        raise ValueError(f"{method}: imputation shape {imp.shape} != input {X.shape}")
    return np.where(np.isnan(X), imp, X)


def impute_windows(model, method: str, X: np.ndarray, scaler: Scaler, n_samples: int,
                   chunk: int) -> np.ndarray:
    out = np.empty_like(X)
    for s in range(0, len(X), chunk):
        Z = scaler.fwd(X[s:s + chunk])
        out[s:s + chunk] = scaler.inv(predict(model, method, Z, n_samples))
    obs = ~np.isnan(X)
    out[obs] = X[obs]  # observed cells are never changed
    return out


# ------------------------------------------------------------------ persistence
def save_imputer(model, scaler: "Scaler", path: Path) -> None:
    """Trained imputer plus its scaler. PyPOTS models use model.save (.pypots)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(str(path) + ".scaler.npz", mu=scaler.mu, sd=scaler.sd, lo=scaler.lo, hi=scaler.hi)
    if isinstance(model, _TestMean):
        np.save(str(path) + ".testmean.npy", model.fill)
    else:
        model.save(str(path) + ".pypots", overwrite=True)


def load_imputer(method: str, n_steps: int, n_features: int, mcfg: dict, path: Path):
    """Returns (model, scaler) or None if nothing is saved at path."""
    sc = Path(str(path) + ".scaler.npz")
    if not sc.exists():
        return None
    z = np.load(sc)
    scaler = Scaler.__new__(Scaler)
    scaler.mu, scaler.sd, scaler.lo, scaler.hi = z["mu"], z["sd"], z["lo"], z["hi"]
    model = build_imputer(method, n_steps, n_features, mcfg)
    if method == "test_mean":
        model.fill = np.load(str(path) + ".testmean.npy")
    else:
        model.load(str(path) + ".pypots")
    return model, scaler


# ------------------------------------------------------------------ errors
ROW_ERR_KEYS = ("abs", "sq", "signed", "n", "abs_t", "n_t")


def row_errors(Xf: np.ndarray, X_obs: np.ndarray, truth: np.ndarray, sd: np.ndarray,
               t_col: int) -> dict:
    """Per decision row sums of imputation error over the cells the method had
    to fill (hidden in X_obs, known in truth). Errors are in training standard
    deviations per feature, so features count equally. Label free, so cached
    rows serve any label mode; summarize_errors() applies the label.
    Keys: abs, sq, signed (sums over the window), n (hidden cells), abs_t and
    n_t (decision minute only)."""
    hid = np.isnan(X_obs) & ~np.isnan(truth)
    e = np.where(hid, (Xf - truth) / sd[None, None, :], 0.0)
    return {"abs": np.abs(e).sum(axis=(1, 2)), "sq": (e ** 2).sum(axis=(1, 2)),
            "signed": e.sum(axis=(1, 2)), "n": hid.sum(axis=(1, 2)).astype("float64"),
            "abs_t": np.abs(e[:, t_col, :]).sum(axis=1), "n_t": hid[:, t_col, :].sum(axis=1).astype("float64")}


def summarize_errors(rows: dict, y: np.ndarray) -> dict:
    """mae, rmse, mae_t (decision minute), mae_attack, mae_benign and
    bias_attack (mean signed error on attack rows: negative means the fill makes
    attack windows look quieter than they were)."""
    def ratio(num, den):
        return float(num.sum() / den.sum()) if den.sum() > 0 else float("nan")
    att, ben = y == 1, y == 0
    return {"n_hidden": int(rows["n"].sum()),
            "mae": ratio(rows["abs"], rows["n"]),
            "rmse": float(np.sqrt(ratio(rows["sq"], rows["n"]))),
            "mae_t": ratio(rows["abs_t"], rows["n_t"]),
            "mae_attack": ratio(rows["abs"][att], rows["n"][att]),
            "mae_benign": ratio(rows["abs"][ben], rows["n"][ben]),
            "bias_attack": ratio(rows["signed"][att], rows["n"][att])}


# ------------------------------------------------------------------ cache
def cache_key(**parts) -> str:
    blob = json.dumps(parts, sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:16]


class ImputationCache:
    """Summary matrices of imputed eval windows, keyed by everything that
    determines them (method config, fold, condition, realization, delay, rows)."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def path(self, method: str, key: str) -> Path:
        return self.root / method / f"{key}.npz"

    def get(self, method: str, key: str):
        p = self.path(method, key)
        if not p.exists():
            return None
        z = np.load(p, allow_pickle=False)
        err = {k: z[f"err_{k}"] for k in ROW_ERR_KEYS} if "err_abs" in z else None
        return z["S"], [str(c) for c in z["cols"]], err

    def put(self, method: str, key: str, S: np.ndarray, cols: list[str], err: dict | None = None) -> None:
        p = self.path(method, key)
        p.parent.mkdir(parents=True, exist_ok=True)
        extra = {f"err_{k}": v for k, v in err.items()} if err else {}
        np.savez_compressed(p, S=S.astype("float32"), cols=np.array(cols), **extra)


class Timer:
    def __init__(self):
        self.t = time.time()

    def lap(self) -> float:
        now = time.time()
        d, self.t = now - self.t, now
        return d
