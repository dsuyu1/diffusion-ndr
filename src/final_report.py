"""Apply the pre-registered decision rules to the sealed test results.

    python -m src.final_report --root . --period final_nn --activity final_nn_act

The rules, margin and comparators are fixed in claude/final_protocol.md (project)
and copied here as constants. They were written before the sealed scenarios were
scored. Each rule is evaluated per sealed scenario (folds final_s02, final_s04)
on the mean over mask realizations, and holds only if it holds on both
scenarios. Output: final_report.md in the period run's results folder, also
printed. Anything not covered by a rule is exploratory and must be labeled so.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

DELTA = 0.05          # practical margin: about the realization noise seen on dev folds
MIN_CONDITIONS = 3    # of the 4 neural conditions
FPR_FAIL = 0.015      # deployed FPR above 1.5x the 1% target counts as a calibration failure
CARRY, FFILL, INTERP = "practical_long_carry", "fixed_ffill", "fixed_interp"
SAITS, RSAITS, CSDI = "fixed_saits", "retrained_saits", "fixed_csdi"


def scenario_means(fm: pd.DataFrame, col: str = "recall_oracle") -> pd.DataFrame:
    """(fold, L, condition) x method, mean over realizations; complete excluded."""
    fm = fm[(fm.fold_type == "final") & (fm.condition != "complete")]
    return fm.groupby(["fold", "L", "condition", "method"])[col].mean().unstack("method")


def _count_rule(tab: pd.DataFrame, a: str, b: str, L: int, thr: float, sign: int = 1) -> dict:
    """Per scenario: number of conditions with sign*(a - b) >= thr (thr 0 means strictly > 0)."""
    out = {}
    for fold, g in tab.xs(L, level="L").groupby(level="fold"):
        if a not in g or b not in g:
            out[fold] = None
            continue
        d = sign * (g[a] - g[b])
        hits = (d > 0).sum() if thr == 0 else (d >= thr).sum()
        out[fold] = {"hits": int(hits), "n": int(d.notna().sum()),
                     "diffs": {c: round(float(v), 3) for (_, c), v in (g[a] - g[b]).items()}}
    return out


def _holds(per: dict) -> bool | None:
    if not per or any(v is None for v in per.values()):
        return None
    return all(v["hits"] >= MIN_CONDITIONS for v in per.values())


def evaluate_rules(fm_p: pd.DataFrame, fm_a: pd.DataFrame | None, ie_p: pd.DataFrame | None) -> list[dict]:
    tp = scenario_means(fm_p)
    ta = scenario_means(fm_a) if fm_a is not None else None
    rules = []

    def three_way(rid, name, a, b, tab, label):
        sup = _count_rule(tab, a, b, 0, DELTA, +1)
        ref = _count_rule(tab, a, b, 0, DELTA, -1)
        verdict = ("supported" if _holds(sup) else "refuted (other direction)" if _holds(ref)
                   else "not supported" if _holds(sup) is False else "missing data")
        rules.append({"id": rid, "rule": name, "label": label, "verdict": verdict, "detail": sup})

    three_way("R1", f"H1: {CSDI} - {CARRY} >= {DELTA} at L=0", CSDI, CARRY, tp, "period")
    three_way("R2", f"H1: {CSDI} - {FFILL} >= {DELTA} at L=0", CSDI, FFILL, tp, "period")
    if ta is not None:
        three_way("R1a", f"H1 (activity): {CSDI} - {CARRY} >= {DELTA} at L=0", CSDI, CARRY, ta, "activity")

    r3 = _count_rule(tp, CARRY, FFILL, 0, 0)
    rules.append({"id": "R3", "rule": f"{CARRY} > {FFILL} at L=0", "label": "period",
                  "verdict": {True: "holds", False: "does not hold", None: "missing data"}[_holds(r3)], "detail": r3})

    ok, det4 = True, {}
    for lab, tab in (("period", tp), ("activity", ta)):
        if tab is None:
            ok = None
            continue
        per = _count_rule(tab, RSAITS, SAITS, 0, DELTA)
        det4[lab] = per
        h = _holds(per)
        ok = None if h is None or ok is None else (ok and h)
    rules.append({"id": "R4", "rule": f"{RSAITS} - {SAITS} >= {DELTA} at L=0, both labels", "label": "both",
                  "verdict": {True: "holds", False: "does not hold", None: "missing data"}[ok], "detail": det4})

    if ta is not None:
        rec = _count_rule(ta, CARRY, FFILL, 0, 0)
        fpr = scenario_means(fm_a, "fpr")
        fpr_fail = {}
        for fold, g in fpr.xs(0, level="L").groupby(level="fold"):
            fpr_fail[fold] = {"hits": int((g[FFILL] > FPR_FAIL).sum()), "n": int(g[FFILL].notna().sum()),
                              "diffs": {c: round(float(v), 4) for (_, c), v in g[FFILL].items()}}
        h = _holds(rec) and _holds(fpr_fail)
        rules.append({"id": "R5", "rule": f"activity label: {CARRY} > {FFILL} at L=0 and {FFILL} deployed FPR > {FPR_FAIL}",
                      "label": "activity", "verdict": "holds" if h else "does not hold",
                      "detail": {"recall": rec, "ffill_fpr": fpr_fail}})

    if ie_p is not None and len(ie_p):
        e = ie_p[(ie_p.L == 0) & ie_p.fold.str.startswith("final")]
        m = e.groupby(["fold", "method"])["mae_attack"].mean().unstack("method")
        per, all_ok = {}, True
        for fold, row in m.iterrows():
            need = [INTERP, FFILL, CSDI, SAITS]
            if any(k not in row or pd.isna(row[k]) for k in need):
                all_ok = None
                continue
            ok6 = row[INTERP] < row[CSDI] and row[FFILL] < row[CSDI] and row[CSDI] < row[SAITS]
            per[fold] = {k: round(float(row[k]), 3) for k in need} | {"order_holds": bool(ok6)}
            all_ok = all_ok and ok6 if all_ok is not None else None
        rules.append({"id": "R6", "rule": "attack row imputation error: interp, ffill < CSDI < SAITS (L=0)",
                      "label": "period", "verdict": {True: "holds", False: "does not hold", None: "missing data"}[all_ok],
                      "detail": per})

    best = tp.drop(columns=[c for c in tp.columns if c == "ref_complete"], errors="ignore").max(axis=1)
    per7 = {}
    for fold, g in best.groupby(level="fold"):
        b0, b15 = g.xs(0, level="L"), g.xs(15, level="L") if 15 in g.index.get_level_values("L") else None
        if b15 is None:
            per7[fold] = None
            continue
        d = (b15.droplevel("fold") - b0.droplevel("fold"))
        per7[fold] = {"hits": int((d >= DELTA).sum()), "n": int(d.notna().sum()),
                      "diffs": {c: round(float(v), 3) for c, v in d.items()}}
    rules.append({"id": "R7", "rule": f"H2: best method at L=15 - best at L=0 >= {DELTA}", "label": "period",
                  "verdict": "supported" if _holds(per7) else ("missing data" if _holds(per7) is None else "not supported"),
                  "detail": per7})
    return rules


def descriptive(fm: pd.DataFrame) -> pd.DataFrame:
    keep = ["ref_complete", "fixed_median", FFILL, INTERP, CARRY, SAITS, RSAITS, CSDI]
    fm = fm[(fm.fold_type == "final") & fm.method.isin(keep)]
    g = fm.groupby(["fold", "L", "condition", "method"])["recall_oracle"].agg(["mean", "std"])
    t = g["mean"].round(3).astype(str) + " ± " + g["std"].fillna(0).round(3).astype(str)
    return t.unstack("method")[[m for m in keep if m in fm.method.unique()]]


def render(rules: list[dict], desc_p: pd.DataFrame, desc_a: pd.DataFrame | None, meta: dict) -> str:
    lines = ["# Sealed test: pre-registered rules", "",
             f"- Runs: {meta}", f"- Margin {DELTA}; a rule needs {MIN_CONDITIONS} of 4 conditions on both sealed scenarios.", "",
             "| Rule | Label | Verdict |", "| --- | --- | --- |"]
    lines += [f"| {r['id']}: {r['rule']} | {r['label']} | **{r['verdict']}** |" for r in rules]
    lines += ["", "## Details", ""]
    for r in rules:
        lines += [f"### {r['id']}", "", "```text", repr(r["detail"]), "```", ""]
    lines += ["## Recall at matched FPR, mean ± sd over realizations (period label)", "", "```text",
              desc_p.to_string(), "```", ""]
    if desc_a is not None:
        lines += ["## Same, activity label", "", "```text", desc_a.to_string(), "```", ""]
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=".")
    ap.add_argument("--period", default="final_nn")
    ap.add_argument("--activity", default="final_nn_act")
    a = ap.parse_args(argv)
    res = Path(a.root) / "results"
    fm_p = pd.read_csv(res / a.period / "fold_metrics.csv")
    pa = res / a.activity / "fold_metrics.csv"
    fm_a = pd.read_csv(pa) if pa.exists() else None
    pe = res / a.period / "imputation_errors.csv"
    ie_p = pd.read_csv(pe) if pe.exists() else None
    rules = evaluate_rules(fm_p, fm_a, ie_p)
    text = render(rules, descriptive(fm_p), descriptive(fm_a) if fm_a is not None else None,
                  {"period": a.period, "activity": a.activity if fm_a is not None else "missing"})
    (res / a.period / "final_report.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
