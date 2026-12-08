"""Pilot experiment: tree baselines under complete data and structured telemetry loss.

Usage:
    python -m src.run_pilot --root . --config configs/pilot.yaml
    python -m src.run_pilot --root . --config configs/pilot.yaml --quick   # 1 realization, L=0

Reports on the validation block. The test block stays sealed unless you pass
--unseal_test, which you should only do once the pilot design is frozen.

Methods (plan v2, Section 4):
  ref_complete    detector trained and evaluated on complete data (reference)
  fixed_median    complete data detector, gaps filled with training medians
  fixed_ffill     complete data detector, gaps forward filled within host block
  fixed_native    complete data detector fed NaN directly
  practical_gbdt  detector trained on clean + label independent corrupted data,
                  sees NaN, missingness fractions and observation age
Diagnostics:
  mask_only_auc   classifier on missingness features only (should be ~0.5)
  identity_auc    classifier on host and time of day only (high = leakage risk)

Outputs in results/<run_id>/: metrics.csv, summary.csv, per_type_recall.csv,
diagnostics.csv, mask_stats.csv, predictions_*.npz, masks/*.npz, run_record.json.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .aggregate import FEATURE_GROUPS
from .common import (LOG, environment_record, git_commit, load_config, read_json, rng_for,
                     setup_logging, write_json)
from .masking import apply_mask, load_mask, make_mask, make_mixture_mask, realized_fraction, save_mask
from .metrics import bootstrap_ci, evaluate, per_type_recall, threshold_at_fpr
from .models import make_gbdt, score
from .splits import valid_decisions
from .summaries import fill_ffill, fill_median, missingness_only, train_medians, window_summaries

META = ["host", "minute", "label", "attack_type", "episode"]


def _auc(y, s):
    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else np.nan


def run(root: Path, cfg: dict, eval_split: str, delays, realizations: int, run_id: str):
    out = root / "results" / run_id
    (out / "masks").mkdir(parents=True, exist_ok=True)
    seed = cfg["seed"]
    grid = pd.read_pickle(root / "work" / "grid.pkl")
    info_path = root / "manifests" / "grid_info.json"
    info = read_json(info_path) if info_path.exists() else {}
    want, have = cfg.get("dataset", "ton_iot"), info.get("dataset", "ton_iot")
    if want != have:
        raise SystemExit(f"Config is for '{want}' but work/grid.pkl was built for '{have}'. "
                         f"Rebuild the grid first (src.prepare for ton_iot, src.ctu13 for ctu13).")
    groups = info.get("feature_groups", FEATURE_GROUPS)
    features = [f for fs in groups.values() for f in fs]
    LOG.info("dataset feature groups: %s", {g: len(fs) for g, fs in groups.items()})
    V = grid[features].to_numpy(dtype="float32")
    y_all = grid["label"].to_numpy()
    split = grid["split"].to_numpy()
    T = cfg["windows"]["history"]
    smode = cfg["windows"].get("summary_mode", "split")
    target_fpr = cfg["eval"]["target_fpr"]
    mcfg = cfg["model"]

    # ---- masks: label independent corruption for training / calibration
    tr_mask = make_mixture_mask(grid, cfg["masks"]["train_corruption"], seed, "train_corruption", groups)
    cal_mask = make_mixture_mask(grid, cfg["masks"]["train_corruption"], seed, "cal_corruption", groups)
    V_tr, V_cal = apply_mask(V, tr_mask), apply_mask(V, cal_mask)
    assert np.array_equal(V_tr[tr_mask], V[tr_mask]), "masking changed observed values"

    # ---- masks: test time conditions, shared by every method and every delay
    cond_masks, mask_rows = {}, []
    for c in cfg["masks"]["conditions"]:
        for r in range(realizations if c["kind"] != "none" else 1):
            path = out / "masks" / f"{c['name']}_r{r}.npz"
            m = make_mask(grid, c, rng_for(seed, c["name"], r), groups)
            save_mask(path, m, {**c, "realization": r, "seed": seed})
            assert np.array_equal(load_mask(path), m)
            ev = split == eval_split
            st = realized_fraction(m[ev], y_all[ev])
            mask_rows.append({"condition": c["name"], "realization": r, **st})
            cond_masks[(c["name"], r)] = m
    pd.DataFrame(mask_rows).to_csv(out / "mask_stats.csv", index=False)

    medians = train_medians(V, split == "train")
    metrics_rows, type_rows, diag_rows = [], [], []

    for L in delays:
        LOG.info("=== delay L=%d ===", L)
        valid = valid_decisions(grid, T, L)
        rows = {s: np.flatnonzero(valid & (split == s)) for s in ("train", "cal", eval_split)}
        for s, r in rows.items():
            LOG.info("  %s: %d decision rows, %d attack", s, len(r), int(y_all[r].sum()))
        tr, ca, ev = rows["train"], rows["cal"], rows[eval_split]
        meta_cols = META + (["cluster"] if "cluster" in grid else [])
        meta_ev = grid.loc[ev, meta_cols].reset_index(drop=True)
        y_tr, y_ev = y_all[tr], y_all[ev]

        S_clean = window_summaries(V, T, L, groups, smode)
        S_tr = window_summaries(V_tr, T, L, groups, smode)
        S_cal = window_summaries(V_cal, T, L, groups, smode)

        det = make_gbdt(mcfg, seed).fit(S_clean.iloc[tr], y_tr)
        prac = make_gbdt(mcfg, seed).fit(pd.concat([S_clean.iloc[tr], S_tr.iloc[tr]]),
                                         np.concatenate([y_tr, y_tr]))

        def benign(rws):
            return rws[y_all[rws] == 0]

        thr = {
            "ref_complete": threshold_at_fpr(score(det, S_clean.iloc[benign(ca)]), target_fpr),
            "practical_gbdt": threshold_at_fpr(score(prac, S_cal.iloc[benign(ca)]), target_fpr),
        }
        if cfg["eval"].get("fixed_calibration", "clean") == "clean":
            # Controlled comparison: detector AND threshold stay fixed; only the
            # gap filling changes. Achieved FPR under loss shows the cost.
            for k in ("fixed_median", "fixed_ffill", "fixed_native"):
                thr[k] = thr["ref_complete"]
        else:
            # Alternative: recalibrate each fill method on corrupted cal data.
            bc = benign(ca)
            thr["fixed_median"] = threshold_at_fpr(score(det, window_summaries(
                fill_median(V_cal, medians), T, L, groups, smode).iloc[bc]), target_fpr)
            thr["fixed_ffill"] = threshold_at_fpr(score(det, window_summaries(
                fill_ffill(V_cal, grid, medians), T, L, groups, smode).iloc[bc]), target_fpr)
            thr["fixed_native"] = threshold_at_fpr(score(det, S_cal.iloc[bc]), target_fpr)

        # Identity diagnostic: host and time of day only.
        # Uses the raw IP when available (CTU-13 reuses IPs across captures), so
        # this also shows whether an address alone predicts the label.
        id_col = "host_ip" if "host_ip" in grid else "host"
        host_codes = {h: i for i, h in enumerate(sorted(grid[id_col].unique()))}

        def ident(rws):
            g = grid.loc[rws]
            return pd.DataFrame({"host": g[id_col].map(host_codes).to_numpy(),
                                 "tod": (g["minute"].dt.hour * 60 + g["minute"].dt.minute).to_numpy()})
        Xi_tr, Xi_ev = ident(tr), ident(ev)
        idm = make_gbdt(mcfg, seed).fit(Xi_tr, y_tr)
        diag_rows.append({"L": L, "condition": "complete", "realization": 0,
                          "identity_auc": _auc(y_ev, score(idm, Xi_ev))})

        preds = {}
        for (cname, r), m in cond_masks.items():
            V_c = apply_mask(V, m)
            if cname == "complete":
                # Fill methods are no-ops on complete data, so only two rows here.
                scores = {"ref_complete": score(det, S_clean.iloc[ev]),
                          "practical_gbdt": score(prac, S_clean.iloc[ev])}
            else:
                S_c = window_summaries(V_c, T, L, groups, smode)
                scores = {
                    "fixed_median": score(det, window_summaries(fill_median(V_c, medians), T, L, groups, smode).iloc[ev]),
                    "fixed_ffill": score(det, window_summaries(fill_ffill(V_c, grid, medians), T, L, groups, smode).iloc[ev]),
                    "fixed_native": score(det, S_c.iloc[ev]),
                    "practical_gbdt": score(prac, S_c.iloc[ev]),
                }
                # Mask only diagnostic under this exact condition.
                mo = make_gbdt(mcfg, seed).fit(missingness_only(S_c.iloc[tr]), y_tr)
                diag_rows.append({"L": L, "condition": cname, "realization": r,
                                  "mask_only_auc": _auc(y_ev, score(mo, missingness_only(S_c.iloc[ev])))})
            for meth, s in scores.items():
                res = evaluate(meta_ev, s, thr[meth], L)
                ci = bootstrap_ci(meta_ev, s, thr[meth], cfg["eval"]["bootstrap"],
                                  rng_for(seed, "boot", meth, cname, r, L))
                metrics_rows.append({"L": L, "condition": cname, "realization": r, "method": meth,
                                     "threshold": thr[meth], "auc": _auc(y_ev, s), **res,
                                     "recall_ci_lo": ci.get("recall_ci", (np.nan,))[0],
                                     "recall_ci_hi": ci.get("recall_ci", (np.nan, np.nan))[1],
                                     "fpr_ci_lo": ci.get("fpr_ci", (np.nan,))[0],
                                     "fpr_ci_hi": ci.get("fpr_ci", (np.nan, np.nan))[1]})
                if r == 0 and meth in ("ref_complete", "practical_gbdt"):
                    pt = per_type_recall(meta_ev, s, thr[meth]).assign(L=L, condition=cname, method=meth)
                    type_rows.append(pt)
            preds[f"{cname}_r{r}"] = scores
        np.savez_compressed(out / f"predictions_L{L}.npz",
                            rows=ev, label=y_ev,
                            **{f"{k}__{m}": v for k, d in preds.items() for m, v in d.items()})
        meta_ev.to_csv(out / f"predictions_L{L}_meta.csv.gz", index=False)

    metrics = pd.DataFrame(metrics_rows)
    metrics.to_csv(out / "metrics.csv", index=False)
    if type_rows:
        pd.concat(type_rows).to_csv(out / "per_type_recall.csv", index=False)
    pd.DataFrame(diag_rows).to_csv(out / "diagnostics.csv", index=False)
    summary = (metrics.groupby(["L", "condition", "method"])
               [["recall", "fpr", "false_benign_frac", "episode_detect_rate", "auc"]]
               .agg(["mean", "std"]).round(4))
    summary.to_csv(out / "summary.csv")
    write_json({
        "run_id": run_id, "eval_split": eval_split, "delays": list(delays),
        "realizations": realizations, "config": cfg, "thresholds_note": "per L, see metrics.csv",
        "code_commit": git_commit(root), "environment": environment_record(),
        "audit": read_json(root / "manifests" / "audit_summary.json")
        if (root / "manifests" / "audit_summary.json").exists() else None,
        "split_cuts": read_json(root / "manifests" / "split_cuts.json")
        if (root / "manifests" / "split_cuts.json").exists() else None,
        "feature_groups": groups,
    }, out / "run_record.json")
    return metrics, summary, pd.DataFrame(diag_rows), out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=".")
    ap.add_argument("--config", default="configs/pilot.yaml")
    ap.add_argument("--quick", action="store_true", help="L=0 only, 1 realization")
    ap.add_argument("--unseal_test", action="store_true", help="evaluate on test instead of val")
    ap.add_argument("--run_id", default=None)
    args = ap.parse_args(argv)
    setup_logging()
    root = Path(args.root)
    cfg = load_config(root / args.config)
    delays = [0] if args.quick else cfg["windows"]["delays"]
    reals = 1 if args.quick else cfg["masks"]["realizations"]
    split = "test" if args.unseal_test else "val"
    run_id = args.run_id or datetime.now(timezone.utc).strftime("pilot-%Y%m%d-%H%M%S")
    metrics, summary, diag, out = run(root, cfg, split, delays, reals, run_id)
    pd.set_option("display.width", 200)
    print(f"\nResults in {out}\n")
    print(summary.to_string())
    print("\nDiagnostics:\n", diag.to_string(index=False))


if __name__ == "__main__":
    main()
