"""Rotating folds over CTU-13 scenarios with cross fitted thresholds.

Usage:
    python -m src.run_cv --root . --config configs/ctu13.yaml --quick     # L=0, 1 realization, dev folds
    python -m src.run_cv --root . --config configs/ctu13.yaml             # dev and novel family folds
    python -m src.run_cv --root . --config configs/ctu13.yaml --final --unseal_test

Why this exists (pilot log, run 2): one calibration scenario gave thresholds
that landed anywhere from 0.4% to 5.6% FPR, and two validation scenarios are
too few to compare methods. This script fixes both:

Folds (config section `cv`):
- dev folds: hold out one scenario whose family has other usable scenarios
  (Neris 1 and 9, Rbot 3 and 10). Train on every other non sealed scenario.
- novel family folds: hold out a scenario whose family never appears in
  training (6, 8, 12, 13). Reported separately: this is detection of an unseen
  botnet, a different question.
- final: train on all non sealed scenarios, evaluate the sealed scenarios
  (2 and 4). Run once, at the end, with --final --unseal_test.

Thresholds (cross fitting): inside each fold, training scenarios are split into
`cal_inner_groups` groups. For each group, models are refit without it and score
its benign windows. The pooled out of group benign scores set the threshold at
the target FPR. The held out scenario never influences its own threshold, and
no single scenario decides it.

Rows: with eval.matched_rows (default) every delay is scored on the decisions
valid at the largest configured delay, so delays are compared on the same minutes.

Label: eval.label or --label. period = infected host from first to last botnet
flow (runs 1 to 5); activity = only minutes with botnet flows.

Also reported: recall_oracle, the recall at a threshold set on the evaluated
scenario's own benign scores. It is NOT deployable; it separates ranking quality
from calibration error.

Outputs in results/<run_id>/: fold_metrics.csv (one row per fold, L, condition,
realization, method), cv_summary.csv (means across folds), diagnostics.csv,
masks/*.npz, run_record.json.
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .common import (LOG, environment_record, git_commit, load_config, read_json, rng_for,
                     setup_logging, write_json)
from .masking import (apply_mask, make_mask, make_mixture_mask, realized_fraction, save_mask,
                      stress_attack_correlated)
from .metrics import evaluate, threshold_at_fpr
from .models import make_gbdt, resolve_backend, score
from .splits import block_positions, valid_decisions
from .summaries import (carry_features, fill_ffill, fill_median, filled_window_summaries,
                        interp_window_summaries, missingness_only, train_medians, window_summaries)
from . import neural as NN
from .neural_cv import CACHE_VERSION, NeuralRunner

argv_used: list = []
META = ["host", "minute", "label", "attack_type", "episode", "cluster"]


def _auc(y, s):
    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else np.nan


def split_recall(s: np.ndarray, y: np.ndarray, hid_t: np.ndarray | None, thr: float, thr_or: float) -> dict:
    """Recall on attack decisions whose own minute t was hidden (any feature)
    versus observed, at the deployed and at the oracle threshold. NaN for
    complete data or when a subset has no attack rows."""
    out = {}
    att = y == 1
    for name, sel in (("hid", None if hid_t is None else att & hid_t),
                      ("obs", None if hid_t is None else att & ~hid_t)):
        ok = sel is not None and sel.any()
        out[f"n_attack_{name}_t"] = int(sel.sum()) if sel is not None else np.nan
        out[f"recall_{name}_t"] = float((s[sel] > thr).mean()) if ok else np.nan
        out[f"recall_oracle_{name}_t"] = float((s[sel] > thr_or).mean()) if ok else np.nan
    return out


def build_folds(cfg: dict, scenarios: list[int], final: bool) -> list[dict]:
    cv = cfg["cv"]
    sealed = set(cv["sealed_test"])
    dev_pool = [s for s in scenarios if s not in sealed]
    if final:
        # One fold per sealed scenario, all trained on the same dev pool, so results
        # come out per scenario. Models with the same training set are shared.
        return [{"name": f"final_s{s:02d}", "type": "final", "train": dev_pool, "eval": [s]}
                for s in sorted(sealed & set(scenarios))]
    folds = []
    for kind, key in (("dev", "dev_folds"), ("novel_family", "novel_family_folds")):
        for s in cv.get(key, []):
            if s not in scenarios:
                LOG.warning("fold scenario %s not in grid (unusable or excluded); skipping", s)
                continue
            folds.append({"name": f"{kind}_s{s:02d}", "type": kind, "eval": [s],
                          "train": [x for x in dev_pool if x != s]})
    return folds


def inner_groups(train_scen: list[int], k: int, seed) -> list[list[int]]:
    rng = rng_for(seed, "inner", tuple(train_scen))
    order = list(rng.permutation(train_scen))
    k = max(2, min(k, len(order)))
    return [sorted(int(x) for x in order[i::k]) for i in range(k)]


def crossfit_thresholds(S_clean, prac_inputs, rows_by_scen, y_all, groups, mcfg, seed, target):
    """Pooled out of group benign scores -> thresholds.

    prac_inputs: {variant: (clean inputs, corrupted calibration inputs)}.
    Returns (detector threshold, {practical variant: threshold}). The detector is
    trained and scored on clean summaries. Each practical variant is trained on
    clean plus its own corrupted calibration copy and scored on that copy, so
    its threshold reflects the loss it was built for."""
    det_scores = []
    var_scores = {v: [] for v in prac_inputs}
    for g in groups:
        tr = np.concatenate([rows_by_scen[s] for grp in groups if grp is not g for s in grp])
        ho = np.concatenate([rows_by_scen[s] for s in g])
        ho_b = ho[y_all[ho] == 0]
        if len(ho_b) == 0 or len(np.unique(y_all[tr])) < 2:
            continue
        det = make_gbdt(mcfg, seed).fit(S_clean.iloc[tr], y_all[tr])
        det_scores.append(score(det, S_clean.iloc[ho_b]))
        for v, (X_clean, X_cal) in prac_inputs.items():
            prac = make_gbdt(mcfg, seed).fit(pd.concat([X_clean.iloc[tr], X_cal.iloc[tr]]),
                                             np.concatenate([y_all[tr], y_all[tr]]))
            var_scores[v].append(score(prac, X_cal.iloc[ho_b]))
    return (threshold_at_fpr(np.concatenate(det_scores), target),
            {v: threshold_at_fpr(np.concatenate(sc), target) for v, sc in var_scores.items()})


def practical_variants(cfg: dict) -> dict:
    """{name: {"corruption": [mask specs], "carry": bool, "mask_tag": str}}.

    practical_gbdt uses masks.train_corruption (short outages, runs 1 to 4).
    masks.extra_practical adds more. An entry is either a list of mask specs or
    a dict with keys corruption, carry (add carry_features), and masks_from
    (reuse another variant's masks, so two variants differ only in features)."""
    out = {"practical_gbdt": {"corruption": cfg["masks"]["train_corruption"], "carry": False,
                              "mask_tag": "practical_gbdt"}}
    for name, v in (cfg["masks"].get("extra_practical") or {}).items():
        if isinstance(v, list):
            v = {"corruption": v}
        out[name] = {"corruption": v["corruption"], "carry": bool(v.get("carry", False)),
                     "mask_tag": v.get("masks_from", name)}
    return out


def _tags(mask_tag: str) -> tuple[str, str]:
    # practical_gbdt keeps the run 1 to 4 tags so its masks are unchanged.
    if mask_tag == "practical_gbdt":
        return "train_corruption", "cal_corruption"
    return f"train_corruption:{mask_tag}", f"cal_corruption:{mask_tag}"


def apply_label_mode(grid: pd.DataFrame, mode: str, quiet: str) -> np.ndarray:
    """Label used for training and evaluation.

    period (default, runs 1 to 5): an infected host is attack from its first to
    its last botnet flow. activity: attack only in minutes with botnet flows.
    Quiet minutes of an infected host inside its period are benign (quiet:
    benign) or left out of training and evaluation (quiet: exclude, label -1).
    """
    y = grid["label"].to_numpy().astype("int8")
    if mode == "period":
        return y
    if mode != "activity":
        raise SystemExit(f"unknown label mode {mode}")
    if "bot_flows" not in grid:
        raise SystemExit("grid.pkl has no bot_flows column; rebuild it with src.ctu13 (new loader).")
    active = (grid["bot_flows"].to_numpy() > 0) & (y == 1)
    out = active.astype("int8")
    if quiet == "exclude":
        out[(y == 1) & ~active] = -1
    elif quiet != "benign":
        raise SystemExit(f"unknown activity_quiet {quiet}")
    return out


def run(root: Path, cfg: dict, args) -> Path:
    label_mode = args.label or cfg["eval"].get("label", "period")
    quiet = cfg["eval"].get("activity_quiet", "benign")
    run_id = args.run_id or f"cv-{args.conditions}-{label_mode}-" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    out = root / "results" / run_id
    (out / "masks").mkdir(parents=True, exist_ok=True)
    info = read_json(root / "manifests" / "grid_info.json")
    if info.get("dataset") != "ctu13" or cfg.get("dataset") != "ctu13":
        raise SystemExit("run_cv needs the CTU-13 grid and configs/ctu13.yaml (run src.ctu13 first).")
    groups = info["feature_groups"]
    feats = [f for fs in groups.values() for f in fs]
    seed, T, target = cfg["seed"], cfg["windows"]["history"], cfg["eval"]["target_fpr"]
    smode = cfg["windows"].get("summary_mode", "split")
    mcfg = cfg["model"]
    delays = [0] if args.quick else cfg["windows"]["delays"]
    reals = 1 if args.quick else cfg["masks"]["realizations"]
    ncfg = cfg.get("neural", {})
    nmethods = [m.strip() for m in (args.neural or "").split(",") if m.strip()]
    for m in nmethods:
        if m not in NN.NEURAL_METHODS:
            raise SystemExit(f"unknown neural method {m}; choose from {NN.NEURAL_METHODS}")
    if nmethods:
        if smode != "split":
            raise SystemExit("neural methods need windows.summary_mode: split")
        if not args.quick:
            reals = int(ncfg.get("realizations", 1))
        LOG.info("neural methods %s (PyPOTS %s), %d realization(s)", nmethods, NN.pypots_version(), reals)
    stride = int(args.eval_stride or cfg["eval"].get("stride", 1))

    grid = pd.read_pickle(root / "work" / "grid.pkl")
    V = grid[feats].to_numpy("float32")
    y_period = grid["label"].to_numpy()
    y_all = apply_label_mode(grid, label_mode, quiet)
    if label_mode != "period":
        # meta (and so evaluate()) must see the same label as training.
        grid = grid.assign(label=y_all)
        LOG.info("label mode %s (quiet minutes: %s): %d attack, %d excluded rows",
                 label_mode, quiet, int((y_all == 1).sum()), int((y_all == -1).sum()))
    # Matched rows: every delay is scored on the decisions valid at the largest
    # configured delay, so L=0 and L=15 numbers describe the same minutes.
    matched = cfg["eval"].get("matched_rows", True)
    L_rows = max(cfg["windows"]["delays"]) if matched else None
    scen = grid["scenario"].to_numpy()
    fam = grid.groupby("scenario")["attack_type"].agg(lambda s: next((x for x in s if x != "normal"), "none"))
    folds = build_folds(cfg, sorted(np.unique(scen).tolist()), args.final)
    if args.quick and not args.final:
        folds = [f for f in folds if f["type"] == "dev"]
    if args.final and not args.unseal_test:
        raise SystemExit("--final evaluates the sealed scenarios; add --unseal_test to confirm.")
    LOG.info("folds: %s", [(f["name"], f["eval"]) for f in folds])
    LOG.info("model backend: %s", resolve_backend(mcfg))

    block = block_positions(grid)[0]
    variants = practical_variants(cfg)
    cap = int(cfg["windows"].get("carry_max", 240))
    LOG.info("practical variants: %s", {v: ([(m["kind"], m["duration"], m["frac"]) for m in sp["corruption"]],
                                             "carry" if sp["carry"] else "", sp["mask_tag"])
                                         for v, sp in variants.items()})
    # Masks are keyed by mask_tag, so variants that share masks share them exactly.
    V_tr, V_cal = {}, {}
    for v, sp in variants.items():
        tag = sp["mask_tag"]
        if tag in V_tr:
            continue
        t_tag, c_tag = _tags(tag)
        V_tr[tag] = apply_mask(V, make_mixture_mask(grid, sp["corruption"], seed, t_tag, groups))
        V_cal[tag] = apply_mask(V, make_mixture_mask(grid, sp["corruption"], seed, c_tag, groups))
    any_carry = any(sp["carry"] for sp in variants.values())
    max_delay = max(cfg["windows"]["delays"])
    if args.conditions == "default":
        cond_list = cfg["masks"]["conditions"]
    else:
        cond_list = cfg["masks"]["condition_sets"][args.conditions]
    if not any(c["kind"] == "none" for c in cond_list):
        cond_list = [{"name": "complete", "kind": "none"}] + list(cond_list)
    specs = {c["name"]: c for c in cond_list}
    LOG.info("condition set '%s': %s", args.conditions, list(specs))
    conds = {}
    for c in cond_list:
        for r in range(reals if c["kind"] != "none" else 1):
            if c["kind"] == "attack_correlated":
                # EVALUATOR ONLY: outage timing biased toward attack minutes (M3).
                # Always keyed on the infection period (the attacker blinds hosts it controls).
                m = stress_attack_correlated(grid, y_period, c, rng_for(seed, c["name"], r), groups)
            else:
                m = make_mask(grid, c, rng_for(seed, c["name"], r), groups)
            save_mask(out / "masks" / f"{c['name']}_r{r}.npz", m, {**c, "realization": r, "seed": seed})
            conds[(c["name"], r)] = m

    # Carry features do not depend on the delay: compute once.
    if any_carry:
        C_clean = carry_features(V, block, cap, groups)
        C_tr = {t: carry_features(x, block, cap, groups) for t, x in V_tr.items()}
        C_cal = {t: carry_features(x, block, cap, groups) for t, x in V_cal.items()}
        C_cond = {k: carry_features(apply_mask(V, m), block, cap, groups)
                  for k, m in conds.items() if k[0] != "complete"}

    def px(v, S, C):
        """Practical model input: summaries, plus carry features if the variant uses them."""
        return pd.concat([S, C], axis=1) if variants[v]["carry"] else S

    runner = (NeuralRunner(root, cfg, grid, V, block, groups, variants, V_tr, V_cal, T, max_delay, seed, nmethods)
              if nmethods else None)
    imp_rows = []

    rows_out, diag, mask_rows = [], [], []
    for L in delays:
        valid = valid_decisions(grid, T, L if L_rows is None else max(L, L_rows)) & (y_all >= 0)
        rows_by_scen = {int(s): np.flatnonzero(valid & (scen == s)) for s in np.unique(scen)}
        S_clean = window_summaries(V, T, L, groups, smode)
        S_tr = {t: window_summaries(x, T, L, groups, smode) for t, x in V_tr.items()}
        S_cal = {t: window_summaries(x, T, L, groups, smode) for t, x in V_cal.items()}
        S_cond = {k: window_summaries(apply_mask(V, m), T, L, groups, smode)
                  for k, m in conds.items() if k[0] != "complete"}
        tg = {v: variants[v]["mask_tag"] for v in variants}
        X_clean = {v: px(v, S_clean, C_clean if any_carry else None) for v in variants}
        X_tr = {v: px(v, S_tr[tg[v]], C_tr[tg[v]] if any_carry else None) for v in variants}
        X_cal = {v: px(v, S_cal[tg[v]], C_cal[tg[v]] if any_carry else None) for v in variants}

        for f in folds:
            LOG.info("L=%d fold %s (eval %s)", L, f["name"], f["eval"])
            tr = np.concatenate([rows_by_scen[s] for s in f["train"]])
            ev = np.concatenate([rows_by_scen[s][::stride] for s in f["eval"]])
            y_tr, y_ev = y_all[tr], y_all[ev]
            meta = grid.loc[ev, META].reset_index(drop=True)
            det = make_gbdt(mcfg, seed).fit(S_clean.iloc[tr], y_tr)
            prac = {v: make_gbdt(mcfg, seed).fit(pd.concat([X_clean[v].iloc[tr], X_tr[v].iloc[tr]]),
                                                 np.concatenate([y_tr, y_tr])) for v in variants}
            nn_on = [m_ for m_ in nmethods if runner.active(m_, f)] if runner else []
            prac_inputs = {v: (X_clean[v], X_cal[v]) for v in variants}
            # Impute then train: detector trained on clean plus imputed training
            # windows, threshold cross fitted on imputed calibration windows.
            for m_ in [x for x in runner.retrain if x in nn_on] if runner else []:
                S_itr = runner.grid_summaries(m_, f, tr, L, "train")[list(S_clean.columns)]
                prac[f"retrained_{m_}"] = make_gbdt(mcfg, seed).fit(
                    pd.concat([S_clean.iloc[tr], S_itr.iloc[tr]]), np.concatenate([y_tr, y_tr]))
                prac_inputs[f"retrained_{m_}"] = (S_clean, runner.grid_summaries(m_, f, tr, L, "cal")[list(S_clean.columns)])
            grp = inner_groups(f["train"], cfg["cv"].get("cal_inner_groups", 3), seed)
            thr_det, thr_prac = crossfit_thresholds(S_clean, prac_inputs, rows_by_scen, y_all, grp,
                                                    mcfg, seed, target)
            medians = train_medians(V, tr)
            thr = {"ref_complete": thr_det, "fixed_median": thr_det, "fixed_ffill": thr_det,
                   "fixed_interp": thr_det, "fixed_native": thr_det, **thr_prac,
                   **{f"fixed_{m_}": thr_det for m_ in nn_on}}

            for (cname, r), m in conds.items():
                if cname == "complete":
                    scores = {"ref_complete": score(det, S_clean.iloc[ev]),
                              **{v: score(prac[v], X_clean[v].iloc[ev]) for v in variants},
                              # nothing to impute on complete data: imputed input = clean summaries
                              **{k: score(mdl, S_clean.iloc[ev]) for k, mdl in prac.items()
                                 if k.startswith("retrained_")}}
                else:
                    V_c = apply_mask(V, m)
                    S_c = S_cond[(cname, r)]
                    scores = {
                        "fixed_median": score(det, window_summaries(fill_median(V_c, medians), T, L, groups, smode).iloc[ev]),
                        "fixed_ffill": score(det, window_summaries(fill_ffill(V_c, grid, medians), T, L, groups, smode).iloc[ev]),
                        "fixed_interp": score(det, interp_window_summaries(V_c, ev, T, L, grid, medians, groups, block=block)),
                        "fixed_native": score(det, S_c.iloc[ev]),
                        **{v: score(prac[v], px(v, S_c, C_cond[(cname, r)] if any_carry else None).iloc[ev])
                           for v in variants},
                    }
                    nn_r = [m_ for m_ in nn_on if r < runner.reals_for(m_)]
                    if nn_r:
                        errs = runner.baseline_errors(V_c, ev, L, medians, NN.Scaler(V[tr]).sd)
                        for m_ in nn_r:
                            S_m, errs[f"fixed_{m_}"] = runner.eval_summaries(m_, f, tr, L, ev, V_c, specs[cname], r)
                            S_m = S_m[list(S_clean.columns)]
                            scores[f"fixed_{m_}"] = score(det, S_m)
                            if f"retrained_{m_}" in prac:
                                scores[f"retrained_{m_}"] = score(prac[f"retrained_{m_}"], S_m)
                        for meth_, e_ in errs.items():
                            imp_rows.append({"L": L, "fold": f["name"], "condition": cname, "realization": r,
                                             "method": meth_, "label_mode": label_mode,
                                             **NN.summarize_errors(e_, y_ev)})
                    if r == 0 and L == delays[0]:  # diagnostic: once per fold and condition
                        mo = make_gbdt(mcfg, seed).fit(missingness_only(S_c.iloc[tr]), y_tr)
                        diag.append({"L": L, "fold": f["name"], "condition": cname,
                                     "mask_only_auc": _auc(y_ev, score(mo, missingness_only(S_c.iloc[ev])))})
                    if L == delays[0]:
                        mask_rows.append({"fold": f["name"], "condition": cname, "realization": r,
                                          **realized_fraction(m[ev], y_ev)})
                ben = y_ev == 0
                hid_t = None if cname == "complete" else ~m[ev].all(axis=1)
                for meth, s in scores.items():
                    res = evaluate(meta, s, thr[meth], L)
                    thr_or = threshold_at_fpr(s[ben], target) if ben.any() else np.nan
                    res.update(split_recall(s, y_ev, hid_t, thr[meth], thr_or))
                    rows_out.append({
                        "L": L, "fold": f["name"], "fold_type": f["type"],
                        "eval_scenarios": ",".join(map(str, f["eval"])),
                        "family": ",".join(sorted({fam[s] for s in f["eval"]})),
                        "condition": cname, "kind": specs[cname]["kind"],
                        "duration": str(specs[cname].get("duration", "")),
                        "frac": specs[cname].get("frac", specs[cname].get("frac_attack", 0.0)),
                        "frac_benign": specs[cname].get("frac_benign", specs[cname].get("frac", 0.0)),
                        "bias": specs[cname].get("bias", 0.0),
                        "realization": r, "method": meth, "label_mode": label_mode,
                        "threshold": thr[meth], "auc": _auc(y_ev, s),
                        "recall_oracle": float((s[~ben] > thr_or).mean()) if (~ben).any() else np.nan,
                        **res,
                    })

            if L != delays[0]:
                continue
            # Identity diagnostic (once per fold): raw IP and time of day only.
            ip_codes = {h: i for i, h in enumerate(sorted(grid["host_ip"].unique()))}

            def ident(rws):
                g = grid.loc[rws]
                return pd.DataFrame({"ip": g["host_ip"].map(ip_codes).to_numpy(),
                                     "tod": (g["minute"].dt.hour * 60 + g["minute"].dt.minute).to_numpy()})
            idm = make_gbdt(mcfg, seed).fit(ident(tr), y_tr)
            diag.append({"L": L, "fold": f["name"], "condition": "complete",
                         "identity_auc": _auc(y_ev, score(idm, ident(ev)))})

    fm = pd.DataFrame(rows_out)
    fm.to_csv(out / "fold_metrics.csv", index=False)
    pd.DataFrame(diag).to_csv(out / "diagnostics.csv", index=False)
    pd.DataFrame(mask_rows).to_csv(out / "mask_stats.csv", index=False)
    if imp_rows:
        pd.DataFrame(imp_rows).to_csv(out / "imputation_errors.csv", index=False)
    # Average realizations within a fold first, then summarize across folds, so
    # every fold (scenario) counts once.
    per_fold = (fm.groupby(["fold_type", "L", "condition", "method", "fold"])
                [["auc", "recall", "fpr", "recall_oracle", "episode_detect_rate",
                  "recall_oracle_hid_t", "recall_oracle_obs_t"]].mean().reset_index())
    summ = (per_fold.groupby(["fold_type", "L", "condition", "method"])
            .agg(n_folds=("fold", "nunique"), auc=("auc", "mean"), auc_min=("auc", "min"),
                 recall=("recall", "mean"), fpr=("fpr", "mean"), fpr_max=("fpr", "max"),
                 recall_oracle=("recall_oracle", "mean"),
                 host_detect_rate=("episode_detect_rate", "mean"),
                 recall_oracle_hid_t=("recall_oracle_hid_t", "mean"),
                 recall_oracle_obs_t=("recall_oracle_obs_t", "mean")).round(4))
    summ.to_csv(out / "cv_summary.csv")
    if args.conditions != "default":
        stress_curves(fm, out)
    ver_file = Path(__file__).with_name("VERSION")
    import hashlib
    cfg_sha = hashlib.sha256((root / args.config).read_bytes()).hexdigest()
    write_json({"run_id": run_id, "code_version": ver_file.read_text().strip() if ver_file.exists() else "unknown",
                "command": " ".join(["python -m src.run_cv"] + list(argv_used)),
                "config_file": args.config, "config_sha256": cfg_sha,
                "condition_set": args.conditions, "summary_mode": smode,
                "practical_variants": variants, "label_mode": label_mode, "activity_quiet": quiet,
                "matched_rows_delay": L_rows, "carry_max": cap, "eval_stride": stride,
                "neural_methods": nmethods, "pypots_version": NN.pypots_version(),
                "neural_seconds": runner.seconds if runner else {}, "neural_cache_version": CACHE_VERSION,
                "neural_realizations": runner.reals_nn if runner else None,
                "backend": resolve_backend(mcfg), "folds": folds, "delays": delays, "realizations": reals,
                "config": cfg, "code_commit": git_commit(root), "environment": environment_record(),
                "feature_groups": groups}, out / "run_record.json")
    pd.set_option("display.width", 220)
    print(f"\nResults in {out}\n")
    print(summ.to_string())
    d = pd.DataFrame(diag)
    print("\nDiagnostics (mean across folds):")
    print(d.groupby(["L", "condition"])[[c for c in ("identity_auc", "mask_only_auc") if c in d]].mean().round(3).to_string())
    return out


def stress_curves(fm: pd.DataFrame, out: Path) -> None:
    """Means across folds for each loss setting, plus a plot of recall at matched
    FPR (oracle) against loss fraction, one panel per outage duration and delay."""
    keys = ["fold_type", "L", "method", "kind", "duration", "frac", "frac_benign", "bias", "condition"]
    per_fold = fm.groupby(keys + ["fold"])[["auc", "recall_oracle", "recall", "fpr"]].mean().reset_index()
    curve = (per_fold.groupby(keys).agg(n_folds=("fold", "nunique"), auc=("auc", "mean"),
                                         recall_oracle=("recall_oracle", "mean"),
                                         recall=("recall", "mean"), fpr=("fpr", "mean"))
             .reset_index().round(4))
    curve.to_csv(out / "stress_curves.csv", index=False)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    dev = curve[curve["fold_type"] == "dev"]
    sens = dev[dev["kind"] == "sensor_outage"]  # M1 and M3 rows stay in the CSV only
    if sens.empty:
        return
    Ls = sorted(dev["L"].unique())
    durs = sorted(sens["duration"].unique(), key=lambda d: float(str(d).strip("[]").split(",")[0] or 0))
    fig, axes = plt.subplots(len(Ls), len(durs), figsize=(4 * len(durs), 3.2 * len(Ls)),
                             squeeze=False, sharey=True)
    for i, L in enumerate(Ls):
        ref = dev[(dev["L"] == L) & (dev["kind"] == "none") & (dev["method"] == "ref_complete")]
        for j, d in enumerate(durs):
            ax = axes[i][j]
            sub = sens[(sens["L"] == L) & (sens["duration"] == d)]
            for meth, g in sub.groupby("method"):
                g = g.groupby("frac")["recall_oracle"].mean()
                ax.plot(g.index, g.values, marker="o", label=meth)
            if len(ref):
                ax.axhline(ref["recall_oracle"].iloc[0], color="0.5", ls="--", lw=1, label="complete data")
            ax.set_title(f"L={L}, outage {d} min")
            ax.set_xlabel("target fraction hidden")
            if j == 0:
                ax.set_ylabel("recall at matched FPR (dev folds)")
    axes[0][0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "stress_curves.png", dpi=130)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=".")
    ap.add_argument("--config", default="configs/ctu13.yaml")
    ap.add_argument("--quick", action="store_true", help="L=0, one realization, dev folds only")
    ap.add_argument("--final", action="store_true", help="train on all non sealed scenarios, evaluate sealed")
    ap.add_argument("--unseal_test", action="store_true")
    ap.add_argument("--conditions", default="default",
                    help="'default' uses masks.conditions; any other name picks masks.condition_sets.<name>")
    ap.add_argument("--label", default=None, choices=["period", "activity"],
                    help="override eval.label: period (runs 1 to 5) or activity (minutes with botnet flows)")
    ap.add_argument("--neural", default="",
                    help="comma list of imputers to add as fixed_<name>: saits, csdi (test_mean = CPU test stand in)")
    ap.add_argument("--eval_stride", type=int, default=None,
                    help="score every k-th decision minute (all methods); default eval.stride or 1")
    ap.add_argument("--run_id", default=None)
    args = ap.parse_args(argv)
    global argv_used
    argv_used = sys.argv[1:] if argv is None else argv
    setup_logging()
    root = Path(args.root)
    run(root, load_config(root / args.config), args)


if __name__ == "__main__":
    main()
