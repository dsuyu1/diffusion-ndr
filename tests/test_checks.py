"""Minimum correctness checks from the plan (Section 6), runnable without pytest.

    python -m tests.test_checks          # from the project root

Each test builds a tiny grid in memory, so this runs in seconds and needs no data.
(If pytest is installed, `pytest tests/` also works.)
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.aggregate import FEATURE_GROUPS, FEATURES
from src.common import rng_for
from src.masking import apply_mask, load_mask, make_mask, realized_fraction, save_mask
from src.metrics import evaluate, threshold_at_fpr
from src.splits import assign_split, block_positions, propose_cuts, valid_decisions
from src.summaries import fill_ffill, interp_window_summaries, window_summaries

F = len(FEATURES)


def tiny_grid(hosts=3, minutes=400, gap_at=200, seed=0) -> pd.DataFrame:
    """hosts x minutes grid with two collection segments split at gap_at."""
    rng = np.random.default_rng(seed)
    t0 = pd.Timestamp("2020-01-01")
    rows = []
    for h in range(hosts):
        for m in range(minutes):
            seg = 0 if m < gap_at else 1
            minute = t0 + pd.Timedelta(minutes=m + (0 if seg == 0 else 120))
            rows.append({"host": f"h{h}", "minute": minute, "segment": seg})
    g = pd.DataFrame(rows)
    for f in FEATURES:
        g[f] = rng.random(len(g)).astype("float32")
    g["label"] = (rng.random(len(g)) < 0.05).astype("int8")
    g["split"] = "train"
    return g.sort_values(["host", "minute"]).reset_index(drop=True)


def test_masks_preserve_observed_and_hit_target():
    g = tiny_grid()
    V = g[FEATURES].to_numpy("float32")
    specs = [
        {"kind": "random", "frac": 0.3},
        {"kind": "group_outage", "duration": 5, "frac": 0.3, "scope": "global"},
        {"kind": "group_outage", "duration": [1, 5], "frac": 0.2, "scope": "host"},
        {"kind": "sensor_outage", "duration": 15, "frac": 0.3},
    ]
    for spec in specs:
        m = make_mask(g, spec, rng_for(0, spec["kind"]))
        Vm = apply_mask(V, m)
        assert np.array_equal(Vm[m], V[m]), f"{spec}: observed values changed"
        assert np.isnan(Vm[~m]).all(), f"{spec}: hidden cells not NaN"
        hid = realized_fraction(m)["hidden_frac"]
        assert hid >= spec["frac"] * 0.9, f"{spec}: realized {hid:.3f} below target"
        m2 = make_mask(g, spec, rng_for(0, spec["kind"]))
        assert np.array_equal(m, m2), f"{spec}: not reproducible from its seed"


def test_group_outage_hides_whole_groups():
    g = tiny_grid()
    m = make_mask(g, {"kind": "group_outage", "duration": 5, "frac": 0.3, "scope": "global"},
                  rng_for(1))
    for grp, cols in FEATURE_GROUPS.items():
        idx = [FEATURES.index(c) for c in cols]
        sub = m[:, idx]
        assert (sub.all(1) | (~sub).all(1)).all(), f"{grp}: partial group hidden"


def test_sensor_outage_hides_full_rows():
    g = tiny_grid()
    m = make_mask(g, {"kind": "sensor_outage", "duration": 5, "frac": 0.3}, rng_for(2))
    assert (m.all(1) | (~m).all(1)).all()


def test_attack_correlated_mask_targets_attack_minutes():
    from src.masking import stress_attack_correlated
    g = tiny_grid(hosts=4, minutes=400, gap_at=400)
    lab = np.zeros(len(g), dtype=int)
    lab[(g["host"] == "h0").to_numpy()] = 1          # one host attacked for its whole timeline
    spec = {"duration": 15, "frac_attack": 0.6, "frac_benign": 0.1, "bias": 5}
    m = stress_attack_correlated(g, lab, spec, rng_for(4))
    st = realized_fraction(m, lab)
    assert st["hidden_frac_attack"] >= 0.55 and st["hidden_frac_benign"] <= 0.2, st
    assert (m.all(1) | (~m).all(1)).all(), "M3 hides whole rows"


def test_mask_roundtrip():
    g = tiny_grid()
    m = make_mask(g, {"kind": "random", "frac": 0.4}, rng_for(3))
    with tempfile.TemporaryDirectory() as d:
        save_mask(Path(d) / "m.npz", m, {"kind": "random"})
        assert np.array_equal(load_mask(Path(d) / "m.npz"), m)


def test_cuts_never_inside_episode():
    minutes = pd.Series(pd.date_range("2020-01-01", periods=1000, freq="min"))
    eps = pd.DataFrame({"episode": ["a:1", "b:1"],
                        "start": [minutes[590], minutes[795]],
                        "end": [minutes[640], minutes[830]]})
    cuts = propose_cuts(minutes, eps, [0.6, 0.2, 0.2])
    for c in cuts:
        assert not ((eps["start"] < c) & (eps["end"] >= c)).any(), f"cut {c} splits an episode"
    sp = assign_split(eps["start"], cuts, ["train", "val", "test"])
    sp_end = assign_split(eps["end"], cuts, ["train", "val", "test"])
    assert (sp == sp_end).all()


def test_windows_stay_inside_blocks():
    g = tiny_grid()
    g.loc[g["minute"] >= g["minute"].quantile(0.7), "split"] = "val"
    T, L = 30, 15
    valid = valid_decisions(g, T, L)
    block, _, _ = block_positions(g)
    for t in np.flatnonzero(valid)[::37]:
        assert len(set(block[t - T + 1: t + L + 1])) == 1


def test_summaries_are_causal():
    g = tiny_grid(hosts=1, minutes=300, gap_at=300)
    V = g[FEATURES].to_numpy("float32")
    T, L, t = 30, 5, 150
    for mode in ("split", "joint"):
        base = window_summaries(V, T, L, mode=mode).iloc[t]
        V2 = V.copy()
        V2[t + L + 1:] += 100.0  # change the future beyond the window
        assert np.allclose(window_summaries(V2, T, L, mode=mode).iloc[t].to_numpy(),
                           base.to_numpy(), equal_nan=True), mode
        V3 = V.copy()
        V3[t + L] += 100.0  # change inside the window: must matter
        assert not np.allclose(window_summaries(V3, T, L, mode=mode).iloc[t].to_numpy(),
                               base.to_numpy(), equal_nan=True), mode
        V4 = V.copy()
        V4[t - T] += 100.0  # just before the history window: must not matter
        assert np.allclose(window_summaries(V4, T, L, mode=mode).iloc[t].to_numpy(),
                           base.to_numpy(), equal_nan=True), mode


def test_split_mode_keeps_history_window():
    """With delay, split mode history features equal the L=0 features exactly."""
    g = tiny_grid(hosts=1, minutes=300, gap_at=300)
    V = g[FEATURES].to_numpy("float32")
    V[np.random.default_rng(0).random(V.shape) < 0.2] = np.nan
    s0 = window_summaries(V, 30, 0)
    s15 = window_summaries(V, 30, 15, mode="split")
    assert list(s15.columns[:s0.shape[1]]) == list(s0.columns)
    assert any(c.endswith("__post_mean") for c in s15.columns)
    assert np.allclose(s15.iloc[40:200, :s0.shape[1]].to_numpy(), s0.iloc[40:200].to_numpy(), equal_nan=True)


def test_ffill_never_crosses_hosts():
    g = tiny_grid(hosts=2, minutes=50, gap_at=50)
    V = g[FEATURES].to_numpy("float32")
    first_b = int(np.flatnonzero(g["host"] == "h1")[0])
    V[first_b - 1, :] = 999.0       # last row of host h0
    V[first_b, :] = np.nan          # first row of host h1 is missing
    med = np.full(F, -1.0, dtype="float32")
    out = fill_ffill(V, g, med)
    assert (out[first_b] == -1.0).all(), "forward fill leaked across hosts"


def test_threshold_respects_target_fpr():
    rng = np.random.default_rng(0)
    s = rng.random(10_000)
    thr = threshold_at_fpr(s, 0.01)
    assert (s > thr).mean() <= 0.01


def test_metrics_toy_example():
    t0 = pd.Timestamp("2020-01-01")
    meta = pd.DataFrame({
        "host": ["a"] * 10,
        "minute": [t0 + pd.Timedelta(minutes=i) for i in range(10)],
        "label": [0, 1, 1, 0, 0, 1, 1, 0, 0, 0],
        "attack_type": ["normal", "x", "x", "normal", "normal", "y", "y", "normal", "normal", "normal"],
        "episode": ["", "x:1", "x:1", "", "", "y:1", "y:1", "", "", ""],
    })
    scores = np.array([0.1, 0.2, 0.9, 0.95, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1])
    defer = np.zeros(10, bool)
    defer[5] = True  # one attack interval deferred
    r = evaluate(meta, scores, thr=0.5, delay=0, defer=defer)
    assert r["recall"] == 0.25                  # 1 of 4 attack intervals alerted
    assert r["false_benign_frac"] == 0.5        # minutes 1 and 6 auto-labeled benign
    assert r["deferred_attack_frac"] == 0.25    # minute 5
    assert abs(r["fpr"] - 1 / 6) < 1e-9          # minute 3 is a false alert
    assert r["episode_detect_rate"] == 0.5      # x detected, y not
    assert r["episode_median_delay_min"] == 1.0  # x starts at 1, first alert at 2
    r15 = evaluate(meta, scores, thr=0.5, delay=15, defer=defer)
    assert r15["episode_median_delay_min"] == 16.0


def test_ctu13_grid_labels_and_hosts():
    from src.ctu13 import CTU_FEATURES, label_subjects, read_flows, scenario_grid
    from src.synth_ctu13 import generate_capture
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "c.binetflow"
        generate_capture(53, seed=1).to_csv(f, index=False)
        bot, norm, total = label_subjects(f, 50_000)
        infected, normal = set(bot), set(norm) - set(bot)
        assert infected and normal and not (infected & normal)
        flows, t0, t1 = read_flows(f, infected | normal, 50_000)
        g = scenario_grid(flows, infected, normal, t0, t1,
                          {"scenario": 12, "family": "nsis", "split": "train"})
    assert list(g.columns[:2]) == ["host", "minute"] and all(c in g for c in CTU_FEATURES)
    assert g["host"].str.startswith("s12:").all(), "host keys must carry the scenario"
    assert (g.loc[g["label"] == 1, "role"] == "infected").all(), "only infected hosts can be attack"
    assert g.loc[g["role"] == "infected", "label"].sum() > 0
    assert not np.isnan(g[CTU_FEATURES].to_numpy()).any()
    assert "bot_flows" in g and g["bot_flows"].sum() > 0
    assert (g.loc[g["bot_flows"] > 0, "label"] == 1).all(), "botnet minutes must lie inside the period label"


def test_cv_folds_never_leak():
    from src.run_cv import build_folds, inner_groups
    cfg = {"cv": {"sealed_test": [2, 4], "dev_folds": [1, 9, 3, 10], "novel_family_folds": [6, 8, 12, 13]}}
    scen = [1, 2, 3, 4, 6, 8, 9, 10, 12, 13]
    folds = build_folds(cfg, scen, final=False)
    assert len(folds) == 8
    for f in folds:
        assert not set(f["eval"]) & set(f["train"]), f"{f['name']}: eval scenario in train"
        assert not {2, 4} & set(f["train"]), f"{f['name']}: sealed scenario used"
        grp = inner_groups(f["train"], 3, seed=0)
        assert sorted(x for g in grp for x in g) == sorted(f["train"]), "inner groups must cover train exactly"
        assert not set(f["eval"]) & {x for g in grp for x in g}, "held out scenario leaked into calibration"
    final = build_folds(cfg, scen, final=True)
    assert [f["eval"] for f in final] == [[2], [4]], "one final fold per sealed scenario"
    assert all(f["train"] == final[0]["train"] for f in final), "final folds share one training set"
    assert not {2, 4} & set(final[0]["train"])


def test_interp_matches_summaries_when_complete():
    """On fully observed data, fixed_interp features equal split mode features,
    so the fixed detector can score them without retraining."""
    g = tiny_grid(hosts=2, minutes=200, gap_at=200)
    V = g[FEATURES].to_numpy("float32")
    med = np.zeros(F, dtype="float32")
    for L in (0, 15):
        rows = np.flatnonzero(valid_decisions(g, 30, L))
        ref = window_summaries(V, 30, L, mode="split").iloc[rows].reset_index(drop=True)
        got = interp_window_summaries(V, rows, 30, L, g, med, chunk=97)
        assert list(got.columns) == list(ref.columns), f"L={L}: column mismatch"
        assert np.allclose(got.to_numpy(), ref.to_numpy(), atol=1e-5), f"L={L}: values differ"


def test_interp_is_linear_causal_and_block_safe():
    g = tiny_grid(hosts=2, minutes=200, gap_at=200)
    V = g[FEATURES].to_numpy("float32")
    med = np.full(F, -7.0, dtype="float32")
    T = 30
    # Gap inside the history window: 0 at row 99, 11 at row 110 -> 1..10 between.
    V[99, 0], V[110, 0] = 0.0, 11.0
    V[100:110, 0] = np.nan
    # Gap across the window start (window 91..120 for t=120): anchor at row 84.
    V[84, 0], V[95, 0] = 2.0, 13.0
    V[85:95, 0] = np.nan
    exp = V[:, 0].astype("float64").copy()
    exp[100:110] = np.arange(1, 11)
    exp[85:95] = 2.0 + (np.arange(85, 95) - 84) * (11.0 / 11)
    out = interp_window_summaries(V, np.array([120]), T, 0, g, med)
    assert np.isclose(out[f"{FEATURES[0]}__mean"].iloc[0], exp[91:121].mean(), atol=1e-4)
    assert np.isclose(out[f"{FEATURES[0]}__max"].iloc[0], exp[91:121].max(), atol=1e-4)
    # Causal: nothing after t+L matters, at L=0 and L=10.
    for L in (0, 10):
        base = interp_window_summaries(V, np.array([120]), T, L, g, med).to_numpy()
        V2 = V.copy()
        V2[120 + L + 1:200] += 100.0
        assert np.allclose(interp_window_summaries(V2, np.array([120]), T, L, g, med).to_numpy(), base)
    # A hidden value at t with L=0 is carried forward, never filled from the future.
    V3 = V.copy()
    V3[118:125, 1] = np.nan
    cur = interp_window_summaries(V3, np.array([120]), T, 0, g, med)[f"{FEATURES[1]}__cur"].iloc[0]
    assert np.isclose(cur, V3[117, 1])
    # Anchor never crosses hosts: first window of host h1 with a leading gap.
    b0 = int(np.flatnonzero(g["host"] == "h1")[0])
    V4 = V.copy()
    V4[b0 - 1, 2] = 999.0
    V4[b0:b0 + T, 2] = np.nan
    V4[b0 + T - 1, 2] = 5.0
    o = interp_window_summaries(V4, np.array([b0 + T - 1]), T, 0, g, med)
    assert np.isclose(o[f"{FEATURES[2]}__max"].iloc[0], 5.0), "interpolation leaked across hosts"


def test_practical_variants_use_own_masks():
    from src.masking import make_mixture_mask
    from src.run_cv import _tags, practical_variants
    long_c = [{"kind": "sensor_outage", "duration": [30, 60], "frac": 0.30}]
    cfg = {"masks": {"train_corruption": [{"kind": "sensor_outage", "duration": [1, 5], "frac": 0.15}],
                     "extra_practical": {"practical_long": long_c,
                                         "practical_long_carry": {"corruption": long_c, "carry": True,
                                                                  "masks_from": "practical_long"}}}}
    var = practical_variants(cfg)
    assert list(var) == ["practical_gbdt", "practical_long", "practical_long_carry"]
    assert _tags(var["practical_gbdt"]["mask_tag"]) == ("train_corruption", "cal_corruption"), \
        "run 1-4 masks must not change"
    assert var["practical_long_carry"]["carry"] and not var["practical_long"]["carry"]
    assert var["practical_long_carry"]["mask_tag"] == var["practical_long"]["mask_tag"], \
        "carry variant must reuse the long masks so only the features differ"
    assert len({t for tag in ("practical_gbdt", "practical_long") for t in _tags(tag)}) == 4
    g = tiny_grid(hosts=3, minutes=400)
    m_s = make_mixture_mask(g, var["practical_gbdt"]["corruption"], 0, _tags("practical_gbdt")[0], FEATURE_GROUPS)
    m_l = make_mixture_mask(g, var["practical_long"]["corruption"], 0, _tags("practical_long")[0], FEATURE_GROUPS)
    assert (1 - m_l.mean()) > (1 - m_s.mean()) + 0.08
    only = practical_variants({"masks": {"train_corruption": [], "extra_practical": {}}})
    assert list(only) == ["practical_gbdt"]


def test_carry_features_reach_causal_and_block_safe():
    from src.summaries import carry_features
    g = tiny_grid(hosts=2, minutes=300, gap_at=300)
    V = g[FEATURES].to_numpy("float32")
    block, _, _ = block_positions(g)
    c0 = carry_features(V, block, 240)
    assert np.allclose(c0[[f"{f}__last_long" for f in FEATURES]].to_numpy(), V), "complete data: last_long = cur"
    assert (c0[[f"{f}__age_long" for f in FEATURES]].to_numpy() == 0).all()
    V2 = V.copy()
    V2[100:200, :] = np.nan            # 100 minute outage on host h0
    c = carry_features(V2, block, 240)
    lf, af = f"{FEATURES[0]}__last_long", f"{FEATURES[0]}__age_long"
    assert np.isclose(c[lf].iloc[180], V2[99, 0]) and c[af].iloc[180] == 81, "must reach past 30 minutes"
    s = window_summaries(V2, 30, 0)
    assert np.isnan(s[f"{FEATURES[0]}__last"].iloc[180]), "history summary stays capped at 30"
    c_short = carry_features(V2, block, 60)
    assert np.isnan(c_short[lf].iloc[180]) and c_short[af].iloc[180] == 60, "cap must apply"
    V3 = V2.copy()
    V3[181:, :] += 100.0               # the future must not matter
    assert np.allclose(carry_features(V3, block, 240).iloc[180].to_numpy(), c.iloc[180].to_numpy(), equal_nan=True)
    b0 = int(np.flatnonzero(g["host"] == "h1")[0])
    V4 = V.copy()
    V4[b0:b0 + 10, :] = np.nan         # start of host h1 hidden: nothing to carry
    c4 = carry_features(V4, block, 240)
    assert np.isnan(c4[lf].iloc[b0 + 5]), "carry leaked across hosts"


def test_activity_label_modes():
    from src.run_cv import apply_label_mode
    g = pd.DataFrame({"label": [0, 1, 1, 1, 0], "bot_flows": [0, 3, 0, 1, 2]})
    assert apply_label_mode(g, "period", "benign").tolist() == [0, 1, 1, 1, 0]
    assert apply_label_mode(g, "activity", "benign").tolist() == [0, 1, 0, 1, 0], \
        "bot flows outside the infection period must not create positives"
    assert apply_label_mode(g, "activity", "exclude").tolist() == [0, 1, -1, 1, 0]


def test_neural_windows_causal_and_block_safe():
    from src.neural import make_windows
    g = tiny_grid(hosts=2, minutes=200, gap_at=200)
    V = g[FEATURES].to_numpy("float32")
    block, _, _ = block_positions(g)
    b0 = int(np.flatnonzero(g["host"] == "h1")[0])
    t = b0 + 40                                   # 40 minutes into host h1
    X = make_windows(V, np.array([t]), block, context=120, delay=0, max_delay=15)
    assert X.shape == (1, 135, F)
    assert np.allclose(X[0, 119], V[t]), "column context-1 must be the decision minute"
    assert np.isnan(X[0, :79]).all(), "steps before the host's first minute must be NaN (no leak from h0)"
    assert np.isnan(X[0, 120:]).all(), "at L=0 nothing after t may be visible"
    X5 = make_windows(V, np.array([t]), block, context=120, delay=5, max_delay=15)
    assert np.allclose(X5[0, 120:125], V[t + 1:t + 6]) and np.isnan(X5[0, 125:]).all()


def test_neural_path_reproduces_summaries_on_complete_data():
    """Window -> imputer -> filled summaries equals the detector's own features
    when nothing is hidden, so neural methods are scored on the same footing."""
    from src.neural import Scaler, build_imputer, impute_windows, make_windows
    from src.summaries import filled_window_summaries
    g = tiny_grid(hosts=2, minutes=250, gap_at=250)
    V = g[FEATURES].to_numpy("float32")
    block, _, _ = block_positions(g)
    for L in (0, 15):
        rows = np.flatnonzero(valid_decisions(g, 30, 15))
        X = make_windows(V, rows, block, 120, L, 15)
        model = build_imputer("test_mean", 135, F, {})
        model.fit({"X": X})
        Xf = impute_windows(model, "test_mean", X, Scaler(V), 1, chunk=50)
        assert np.allclose(Xf[~np.isnan(X)], X[~np.isnan(X)]), "observed cells must not change"
        got = filled_window_summaries(Xf[:, 120 - 30:120 + L, :], 30, L)
        ref = window_summaries(V, 30, L).iloc[rows].reset_index(drop=True)
        assert list(got.columns) == list(ref.columns)
        assert np.allclose(got.to_numpy(), ref.to_numpy(), atol=1e-4), f"L={L}"


def test_split_recall_hidden_observed():
    from src.run_cv import split_recall
    s = np.array([0.9, 0.2, 0.8, 0.1, 0.95, 0.3])
    y = np.array([1, 1, 1, 1, 0, 0])
    hid = np.array([True, True, False, False, True, False])
    out = split_recall(s, y, hid, thr=0.5, thr_or=0.15)
    assert out["n_attack_hid_t"] == 2 and out["n_attack_obs_t"] == 2
    assert out["recall_hid_t"] == 0.5 and out["recall_obs_t"] == 0.5
    assert out["recall_oracle_hid_t"] == 1.0 and out["recall_oracle_obs_t"] == 0.5
    assert np.isnan(split_recall(s, y, None, 0.5, 0.15)["recall_hid_t"])


def test_imputation_error_metric():
    from src.neural import row_errors, summarize_errors
    truth = np.zeros((2, 3, 2), dtype="float32")
    X = truth.copy()
    X[0, 2, 0] = np.nan          # attack row: one hidden cell at the decision minute
    X[1, 0, :] = np.nan          # benign row: two hidden cells before t
    Xf = truth.copy()
    Xf[0, 2, 0] = -2.0           # filled 2 sd too low
    Xf[1, 0, :] = 1.0            # filled 1 sd too high
    Xf[1, 1, 1] = 50.0           # observed cell: must not count even if changed
    sd = np.ones(2, dtype="float32")
    e = row_errors(Xf, X, truth, sd, t_col=2)
    out = summarize_errors(e, np.array([1, 0]))
    assert out["n_hidden"] == 3
    assert np.isclose(out["mae"], 4 / 3) and np.isclose(out["mae_t"], 2.0)
    assert np.isclose(out["mae_attack"], 2.0) and np.isclose(out["mae_benign"], 1.0)
    assert np.isclose(out["bias_attack"], -2.0), "negative bias = attack windows filled too quiet"


def test_imputer_save_load_roundtrip():
    from src.neural import Scaler, build_imputer, load_imputer, save_imputer
    rng = np.random.default_rng(0)
    V = rng.random((500, F)).astype("float32")
    X = V[:400].reshape(20, 20, F).copy()
    X[rng.random(X.shape) < 0.3] = np.nan
    m = build_imputer("test_mean", 20, F, {})
    m.fit({"X": X})
    sc = Scaler(V)
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "test_mean" / "fold"
        assert load_imputer("test_mean", 20, F, {}, path) is None
        save_imputer(m, sc, path)
        m2, sc2 = load_imputer("test_mean", 20, F, {}, path)
    assert np.allclose(m2.fill, m.fill) and np.allclose(sc2.sd, sc.sd) and np.allclose(sc2.mu, sc.mu)


def test_final_rules_apply_as_written():
    """The pre-registered rules: a margin met on both scenarios in 3 of 4
    conditions supports, the reverse refutes, anything else does not support."""
    from src.final_report import evaluate_rules
    rows = []
    conds = ["c1", "c2", "c3", "c4"]
    for fold in ("final_s02", "final_s04"):
        for L in (0, 15):
            for i, c in enumerate(conds):
                for r in range(3):
                    base = 0.40
                    vals = {"practical_long_carry": base + 0.02, "fixed_ffill": base,
                            "fixed_interp": base, "fixed_saits": base - 0.20,
                            "retrained_saits": base, "fixed_csdi": base + (0.10 if i < 3 else 0.0)}
                    for m, v in vals.items():
                        rows.append({"fold": fold, "fold_type": "final", "L": L, "condition": c, "realization": r,
                                     "method": m, "recall_oracle": v, "fpr": 0.03 if m == "fixed_ffill" else 0.005})
    fm = pd.DataFrame(rows)
    ie = pd.DataFrame([{"fold": f, "L": 0, "method": m, "mae_attack": v}
                       for f in ("final_s02", "final_s04")
                       for m, v in (("fixed_interp", 0.4), ("fixed_ffill", 0.5), ("fixed_csdi", 0.7), ("fixed_saits", 1.1))])
    v = {r["id"]: r["verdict"] for r in evaluate_rules(fm, fm, ie)}
    assert v["R1"] == "supported" and v["R2"] == "supported", v   # +0.08 and +0.10 in 3 of 4
    assert v["R3"] == "holds" and v["R4"] == "holds" and v["R5"] == "holds" and v["R6"] == "holds", v
    assert v["R7"] == "not supported", v                          # L=15 equals L=0
    fm2 = fm.copy()
    fm2.loc[(fm2.method == "fixed_csdi"), "recall_oracle"] = 0.30  # CSDI 0.12 below carry everywhere
    v2 = {r["id"]: r["verdict"] for r in evaluate_rules(fm2, None, ie)}
    assert v2["R1"].startswith("refuted"), v2
    fm3 = fm.copy()
    fm3.loc[(fm3.method == "fixed_csdi") & (fm3.fold == "final_s04"), "recall_oracle"] = 0.42
    assert {r["id"]: r["verdict"] for r in evaluate_rules(fm3, None, ie)}["R1"] == "not supported", \
        "a rule must hold on both sealed scenarios"


def main():
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL {name}: {e!r}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
