"""Neural imputers inside the rotating fold evaluation (used by run_cv --neural).

Three jobs, all for one fold at a time:
1. eval_summaries: impute the evaluated scenario's windows and summarize them
   for the fixed detector (fixed_<method>). Also records imputation error on
   the hidden cells against the true values.
2. grid_summaries: impute the training scenarios' corrupted windows (train or
   calibration copy) for impute then train (retrained_<method>): a detector
   trained on clean plus imputed windows, cross fitted threshold, like the
   practical models.
3. baseline_errors: the same imputation error for median fill, forward fill
   and interpolation, so error and detection can be compared across methods.

Trained imputers are saved in work/models/<method>/ and reused; imputations
(with per row errors) are cached in work/imputed/<method>/. Both are keyed by
everything that determines them, so a rerun, a different label mode or a
disconnect never repeats work that is already on disk.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import neural as NN
from .common import LOG
from .summaries import fill_ffill, fill_median, filled_window_summaries, interp_windows

CACHE_VERSION = "v2"  # v2: per row imputation errors stored with the summaries
_NOT_MODEL_ARGS = ("folds", "n_samples", "realizations")


class NeuralRunner:
    def __init__(self, root: Path, cfg: dict, grid: pd.DataFrame, V: np.ndarray, block: np.ndarray,
                 groups: dict, variants: dict, V_tr: dict, V_cal: dict, T: int, max_delay: int,
                 seed, methods: list[str]):
        self.ncfg = cfg.get("neural", {})
        self.grid, self.V, self.block, self.groups = grid, V, block, groups
        self.T, self.max_delay, self.seed, self.methods = T, max_delay, seed, methods
        self.context = int(self.ncfg.get("context", 120))
        self.n_feat = V.shape[1]
        src = self.ncfg.get("train_masks_from", "practical_long")
        if src not in variants:
            raise SystemExit(f"neural.train_masks_from '{src}' is not a practical variant")
        self.train_masks = variants[src]["corruption"]
        tag = variants[src]["mask_tag"]
        self.V_tr_src, self.V_cal_src = V_tr[tag], V_cal[tag]
        self.cache = NN.ImputationCache(root / "work" / "imputed")
        self.model_dir = root / "work" / "models"
        self.models: dict = {}
        self.seconds: dict = {}
        self.retrain = [m for m in self.ncfg.get("retrain_on", []) if m in methods]
        self.reals_nn = int(self.ncfg.get("realizations_nn", 1))
        self.chunk = int(self.ncfg.get("predict_chunk", 4096))

    # ----------------------------------------------------------- bookkeeping
    def mcfg(self, m: str) -> dict:
        return {k: v for k, v in self.ncfg.get(m, {}).items() if k not in _NOT_MODEL_ARGS}

    def reals_for(self, m: str) -> int:
        """Mask realizations this imputer runs on (method setting, else realizations_nn)."""
        return int(self.ncfg.get(m, {}).get("realizations", self.reals_nn))

    def active(self, m: str, fold: dict) -> bool:
        if fold["type"] not in self.ncfg.get("fold_types", ["dev"]):
            return False
        only = self.ncfg.get(m, {}).get("folds")
        return not only or fold["name"] in only

    def _model_key(self, m: str, fold: dict) -> dict:
        return dict(v=CACHE_VERSION, method=m, mcfg=self.mcfg(m), context=self.context,
                    max_delay=self.max_delay, train=fold["train"], seed=self.seed,
                    train_masks=self.train_masks,
                    common={k: self.ncfg.get(k) for k in ("train_windows", "post_drop_frac", "min_observed")})

    def _add_time(self, m: str, dt: float) -> float:
        self.seconds[m] = self.seconds.get(m, 0.0) + dt
        return self.seconds[m]

    # ----------------------------------------------------------- models
    def model(self, m: str, fold: dict, tr: np.ndarray):
        mk = NN.cache_key(**self._model_key(m, fold))
        k = (m, mk)  # folds with the same training set share one model
        if k in self.models:
            return self.models[k]
        path = self.model_dir / m / f"train_{mk}"
        n_steps = self.context + self.max_delay
        loaded = NN.load_imputer(m, n_steps, self.n_feat, self.mcfg(m), path)
        if loaded is None:  # models saved by run 8 used the fold name in the path
            loaded = NN.load_imputer(m, n_steps, self.n_feat, self.mcfg(m),
                                     self.model_dir / m / f"{fold['name']}_{mk}")
        if loaded is not None:
            LOG.info("  %s for %s loaded from %s", m, fold["name"], path.parent)
            self.models[k] = loaded
            return loaded
        tm = NN.Timer()
        scaler = NN.Scaler(self.V[tr])
        Xtr = NN.training_windows(self.V_tr_src, tr, self.block, self.context, self.max_delay,
                                  int(self.ncfg.get("train_windows", 20000)),
                                  float(self.ncfg.get("post_drop_frac", 0.5)),
                                  float(self.ncfg.get("min_observed", 0.05)), (self.seed, fold["name"], m))
        model = NN.build_imputer(m, n_steps, self.n_feat, self.mcfg(m))
        model.fit({"X": scaler.fwd(Xtr)})
        NN.save_imputer(model, scaler, path)
        dt = tm.lap()
        LOG.info("  %s trained for %s on %d windows in %.0fs (saved)", m, fold["name"], len(Xtr), dt)
        self._add_time(m, dt)
        self.models[k] = (model, scaler)
        return self.models[k]

    # ----------------------------------------------------------- imputation
    def _impute_rows(self, m, fold, tr, values, rows, L, with_errors: bool):
        """Chunked: windows -> imputer -> split summaries (+ per row errors)."""
        model, scaler = self.model(m, fold, tr)
        c, T = self.context, self.T
        n_samples = int(self.ncfg.get(m, {}).get("n_samples", 1))
        parts, errs = [], []
        for s in range(0, len(rows), self.chunk):
            r = rows[s:s + self.chunk]
            X = NN.make_windows(values, r, self.block, c, L, self.max_delay)
            Xf = NN.impute_windows(model, m, X, scaler, n_samples, self.chunk)
            sl = slice(c - T, c + L)
            parts.append(filled_window_summaries(Xf[:, sl, :], T, L, self.groups))
            if with_errors:
                truth = NN.make_windows(self.V, r, self.block, c, L, self.max_delay)[:, sl, :]
                errs.append(NN.row_errors(Xf[:, sl, :], X[:, sl, :], truth, scaler.sd, T - 1))
        S = pd.concat(parts, ignore_index=True)
        err = {k: np.concatenate([e[k] for e in errs]) for k in NN.ROW_ERR_KEYS} if with_errors else None
        return S, err

    def eval_summaries(self, m, fold, tr, L, ev, V_c, cond_spec, r):
        """(summaries for the eval rows, per row errors) for fixed_<m> and retrained_<m>."""
        key = NN.cache_key(**self._model_key(m, fold), role="eval", eval=fold["eval"], L=L,
                           cond=cond_spec, r=r, rows=NN.cache_key(ev=ev.tolist()))
        hit = self.cache.get(m, key)
        if hit is not None and hit[2] is not None:
            return pd.DataFrame(hit[0], columns=hit[1]), hit[2]
        self.model(m, fold, tr)  # train or load first, so the timer below measures imputation only
        tm = NN.Timer()
        S, err = self._impute_rows(m, fold, tr, V_c, ev, L, with_errors=True)
        self.cache.put(m, key, S.to_numpy(), list(S.columns), err)
        dt = tm.lap()
        LOG.info("  %s imputed %d windows for %s r%d L=%d in %.0fs (total %.0fs)",
                 m, len(ev), cond_spec["name"], r, L, dt, self._add_time(m, dt))
        return S, err

    def grid_summaries(self, m, fold, tr, L, role: str) -> pd.DataFrame:
        """Imputed summaries of the training scenarios' corrupted copy (role
        'train' or 'cal'), as a full grid sized frame (NaN outside tr), so the
        practical model code and cross fitting use it unchanged."""
        values = self.V_tr_src if role == "train" else self.V_cal_src
        key = NN.cache_key(**self._model_key(m, fold), role=role, L=L, rows=NN.cache_key(tr=tr.tolist()))
        hit = self.cache.get(m, key)
        if hit is not None:
            S, cols = hit[0], hit[1]
        else:
            self.model(m, fold, tr)
            tm = NN.Timer()
            Sd, _ = self._impute_rows(m, fold, tr, values, tr, L, with_errors=False)
            S, cols = Sd.to_numpy(), list(Sd.columns)
            self.cache.put(m, key, S, cols)
            dt = tm.lap()
            LOG.info("  %s imputed %d %s windows (impute then train) L=%d in %.0fs (total %.0fs)",
                     m, len(tr), role, L, dt, self._add_time(m, dt))
        full = np.full((len(self.grid), S.shape[1]), np.nan, dtype="float32")
        full[tr] = S
        return pd.DataFrame(full, columns=cols)

    # ----------------------------------------------------------- baselines
    def baseline_errors(self, V_c, ev, L, medians, sd) -> dict:
        """Per row imputation errors of median fill, forward fill, interpolation
        over the same scored window (t-T+1 .. t+L) as the neural methods."""
        T = self.T
        X = NN.make_windows(V_c, ev, self.block, T, L, L)
        truth = NN.make_windows(self.V, ev, self.block, T, L, L)
        out = {}
        for name, filled in (("fixed_median", fill_median(V_c, medians)),
                             ("fixed_ffill", fill_ffill(V_c, self.grid, medians))):
            out[name] = NN.row_errors(NN.make_windows(filled, ev, self.block, T, L, L), X, truth, sd, T - 1)
        Xi = np.concatenate(list(interp_windows(V_c, ev, T, L, self.grid, medians, block=self.block)))
        out["fixed_interp"] = NN.row_errors(Xi, X, truth, sd, T - 1)
        return out
