"""Tests for BONZO feature-ablation experiment runner.

Uses small synthetic data only. Does not touch the real XAUUSD dataset.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bonzo.training.ablation import (
    FAMILY_LABELS,
    GROUP_TO_FAMILY,
    build_comparisons,
    build_experiment_definition_payload,
    build_family_map,
    config_hash,
    default_experiment_defs,
    extract_primary_metrics,
    mcnemar_test,
    paired_bootstrap_delta,
    resolve_experiment_features,
    validate_feature_accounting,
    verify_baseline_reproducibility,
)
from bonzo.training.config import FeatureConfig, LabelConfig, SplitConfig, TrainingConfig
from bonzo.training.features import BUY, SELL, build_features, feature_schema
from bonzo.training.labels import build_labels
from bonzo.training.splits import assign_chronological_splits


def make_timestamps(n: int, step_minutes: int = 5) -> pd.Series:
    start = pd.Timestamp("2024-01-01T00:00:00Z")
    return pd.Series(pd.date_range(start, periods=n, freq=f"{step_minutes}min", tz="UTC"))


def make_synthetic_frame(n: int = 800, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ts = make_timestamps(n)
    close = 2000 + np.cumsum(rng.normal(0, 0.5, size=n))
    open_ = close + rng.normal(0, 0.1, size=n)
    high = np.maximum(open_, close) + np.abs(rng.normal(0.2, 0.05, size=n))
    low = np.minimum(open_, close) - np.abs(rng.normal(0.2, 0.05, size=n))
    volume = rng.integers(100, 1000, size=n).astype(float)
    atr = np.full(n, 1.5)
    # minimal structure columns required by build_features
    df = pd.DataFrame({
        "timestamp": ts,
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "volume": volume,
        "atr_14": atr,
        # pivot structure columns
        "struct_published": False,
        "struct_pivot_type": "",
        "struct_classification": "",
        "struct_swing_price": np.nan,
        "struct_trend": "UNDETERMINED",
        "struct_trend_transition": False,
        "struct_confirmed_count": 0,
        "struct_raw_pivot_count": 0,
        "struct_dual_pivot": False,
        "struct_gap_before": False,
        # atr structure
        "atr_trend": "UNDETERMINED",
        "atr_swing_type": "",
        "atr_swing_price": np.nan,
        "atr_confirmed_swing_count": 0,
        "atr_swing_extreme_index": -1,
    })
    # add a few pivot events so structure features are non-trivial
    for i in [100, 200, 300, 400, 500]:
        if i < n:
            df.loc[i, "struct_published"] = True
            df.loc[i, "struct_pivot_type"] = "HIGH" if (i // 100) % 2 == 1 else "LOW"
            df.loc[i, "struct_classification"] = "HH" if (i // 100) % 2 == 1 else "HL"
            df.loc[i, "struct_swing_price"] = float(close[i])
            df.loc[i, "struct_trend"] = "BULLISH"
            df.loc[i, "struct_confirmed_count"] = i // 100
            df.loc[i, "atr_swing_type"] = "HIGH" if (i // 100) % 2 == 1 else "LOW"
            df.loc[i, "atr_swing_price"] = float(close[i])
            df.loc[i, "atr_trend"] = "BULLISH"
            df.loc[i, "atr_confirmed_swing_count"] = i // 100
    return df


def test_family_map_covers_all_features():
    cfg = FeatureConfig()
    fmap = build_family_map(cfg)
    schema = feature_schema(cfg)
    assert len(fmap) == len(schema) == 74
    assert set(fmap.keys()) == {item.name for item in schema}
    # every feature mapped to known family
    for name, meta in fmap.items():
        assert meta["family"] in FAMILY_LABELS
        assert meta["group"] in GROUP_TO_FAMILY


def test_all_74_features_accounted_for_exactly_once():
    cfg = FeatureConfig()
    fmap = build_family_map(cfg)
    schema = feature_schema(cfg)
    names = [i.name for i in schema]
    assert len(names) == 74
    assert len(set(names)) == 74
    assert sorted(names) == sorted(fmap.keys())
    # family counts sum to total
    total = sum(1 for _ in names)
    by_family = {}
    for n in names:
        by_family.setdefault(fmap[n]["family"], 0)
        by_family[fmap[n]["family"]] += 1
    assert sum(by_family.values()) == 74
    assert by_family["price_action"] == 28
    assert by_family["atr_volatility"] == 11
    assert by_family["pivot_structure"] == 16
    assert by_family["atr_structure"] == 7
    assert by_family["session_time"] == 11
    assert by_family["data_quality"] == 1


def test_experiment_definitions_resolve_correctly():
    cfg = FeatureConfig()
    fmap = build_family_map(cfg)
    ordered = [i.name for i in feature_schema(cfg)]
    defs = default_experiment_defs()
    ids = [d.experiment_id for d in defs]
    assert ids == ["A", "B", "C", "D", "E", "F", "G"]
    # D is full
    d_feats = resolve_experiment_features(defs[3], fmap, ordered_features=ordered)
    assert len(d_feats) == 74
    assert d_feats == ordered
    # A is price only
    a_feats = resolve_experiment_features(defs[0], fmap, ordered_features=ordered)
    assert len(a_feats) == 28
    assert all(fmap[n]["family"] == "price_action" for n in a_feats)
    # B
    b_feats = resolve_experiment_features(defs[1], fmap, ordered_features=ordered)
    assert len(b_feats) == 39
    assert set(b_feats) == set(resolve_experiment_features(defs[0], fmap, ordered_features=ordered) + [n for n in ordered if fmap[n]["family"] == "atr_volatility"])
    # C
    c_feats = resolve_experiment_features(defs[2], fmap, ordered_features=ordered)
    assert len(c_feats) == 51  # 28 + 16 + 7
    # E,F,G
    e_feats = resolve_experiment_features(defs[4], fmap, ordered_features=ordered)
    assert len(e_feats) == 44
    f_feats = resolve_experiment_features(defs[5], fmap, ordered_features=ordered)
    assert len(f_feats) == 35
    g_feats = resolve_experiment_features(defs[6], fmap, ordered_features=ordered)
    assert len(g_feats) == 62  # no session(11) no quality(1)
    # no overlaps outside intended and all subsets of D
    for d in defs:
        feats = resolve_experiment_features(d, fmap, ordered_features=ordered)
        assert len(feats) == len(set(feats))
        assert set(feats).issubset(set(ordered))


def test_validate_feature_accounting():
    cfg = FeatureConfig()
    fmap = build_family_map(cfg)
    ordered = [i.name for i in feature_schema(cfg)]
    defs = default_experiment_defs()
    report = validate_feature_accounting(defs, fmap, ordered, expected_total=74)
    assert report["total_features"] == 74
    assert set(report["families"].keys()) == set(FAMILY_LABELS.keys())


def test_no_future_leakage_feature_build_is_causal():
    # Changing a future row must not change past feature values.
    df = make_synthetic_frame(400, seed=1)
    cfg = FeatureConfig()
    f1 = build_features(df, cfg)
    df2 = df.copy()
    # mutate future rows heavily
    df2.loc[300:, "close"] = df2.loc[300:, "close"] * 10
    df2.loc[300:, "high"] = df2.loc[300:, "high"] * 10
    df2.loc[300:, "low"] = df2.loc[300:, "low"] * 10
    df2.loc[300:, "atr_14"] = 999.0
    f2 = build_features(df2, cfg)
    # rows before 300 must be identical
    pd.testing.assert_frame_equal(f1.iloc[:300].reset_index(drop=True), f2.iloc[:300].reset_index(drop=True))


def test_paired_stats_mcnemar():
    y = np.array(["BUY","BUY","SELL","SELL","BUY","SELL"])
    a = np.array(["BUY","SELL","SELL","BUY","BUY","SELL"])  # 4 correct
    b = np.array(["BUY","BUY","SELL","SELL","BUY","SELL"])   # 6 correct
    res = mcnemar_test(y, a, b)
    assert res["n"] == 6
    assert res["a_correct_b_wrong"] == 0
    assert res["a_wrong_b_correct"] == 2
    assert res["discordant"] == 2
    assert "p_value_exact" in res
    assert 0.0 <= res["p_value_exact"] <= 1.0


def test_mcnemar_zero_discordant():
    y = np.array(["BUY","SELL","BUY","SELL"])
    a = np.array(["BUY","SELL","SELL","BUY"])
    b = np.array(["BUY","SELL","SELL","BUY"])
    res = mcnemar_test(y, a, b)
    assert res["discordant"] == 0
    assert res["p_value_exact"] == 1.0


def test_mcnemar_large_discordant_no_overflow():
    # This reproduces the original failure mode: comb(n, k) becomes astronomically large.
    n = 200000
    a_only = 100500
    b_only = 99500
    y = np.array(["BUY"] * n)
    # construct preds with exact discordant counts: a correct/b wrong for first a_only, etc.
    pred_a = np.array(["BUY"] * n)
    pred_b = np.array(["BUY"] * n)
    pred_a[:a_only] = "BUY"; pred_b[:a_only] = "SELL"  # a correct, b wrong
    pred_a[a_only:a_only+b_only] = "SELL"; pred_b[a_only:a_only+b_only] = "BUY"  # a wrong, b correct
    # rest both correct
    res = mcnemar_test(y, pred_a, pred_b)
    assert res["discordant"] == n
    assert res["a_correct_b_wrong"] == a_only
    assert res["a_wrong_b_correct"] == b_only
    assert np.isfinite(res["p_value_exact"])
    assert 0.0 <= res["p_value_exact"] <= 1.0
    # should be non-significant (very close split)
    assert res["p_value_exact"] > 0.01


def test_mcnemar_imbalanced_large():
    n = 50000
    a_only = 40000
    b_only = 10000
    y = np.array(["BUY"] * n)
    pred_a = np.array(["BUY"] * n)
    pred_b = np.array(["BUY"] * n)
    pred_b[:a_only] = "SELL"  # a correct, b wrong
    pred_a[a_only:a_only+b_only] = "SELL"; pred_b[a_only:a_only+b_only] = "BUY"
    res = mcnemar_test(y, pred_a, pred_b)
    assert res["p_value_exact"] < 1e-10


def test_paired_bootstrap_delta():
    rng = np.random.default_rng(0)
    y = np.where(rng.random(200) > 0.5, "BUY", "SELL")
    prob_a = rng.random(200)
    prob_b = np.clip(prob_a - 0.05, 0, 1)
    res = paired_bootstrap_delta(y, prob_a, prob_b, metric="accuracy", iterations=200, seed=42)
    assert res["n"] == 200
    assert res["iterations"] == 200
    assert res["ci_low"] is not None
    assert res["ci_high"] is not None


def test_comparison_rows_structure():
    defs = default_experiment_defs()[:2]  # A,B
    rng = np.random.default_rng(1)
    y = np.where(rng.random(100) > 0.5, "BUY", "SELL")
    stored = {
        "A": {"val_prob": rng.random(100), "val_pred": y, "test_prob": rng.random(100), "test_pred": y},
        "B": {"val_prob": rng.random(100), "val_pred": y, "test_prob": rng.random(100), "test_pred": y},
    }
    rows = build_comparisons(stored_preds=stored, y_val=y, y_test=y, defs=defs, bootstrap_iterations=100, threshold=0.5)
    assert isinstance(rows, list)
    # A vs B? targets are D and A; for A vs D none (D missing), for B vs A yes
    assert any(r["a"] == "B" and r["b"] == "A" for r in rows)


def test_config_hash_stable():
    a = {"x": 1, "y": [2, 3]}
    b = {"y": [2, 3], "x": 1}
    assert config_hash(a) == config_hash(b)


def test_identical_split_verification_logic():
    # Build a small real pipeline result and ensure verification passes against itself.
    df = make_synthetic_frame(600, seed=2)
    cfg = TrainingConfig()
    # use smaller windows to avoid all-NaN; but defaults are fine
    features = build_features(df, cfg.features)
    labels = build_labels(df, cfg.labels)
    work = pd.concat([features, labels.labels], axis=1)
    split = assign_chronological_splits(work, cfg.split, label_horizon=cfg.labels.horizon)
    work["split"] = split.split

    # craft fake baseline artifacts-like object with minimal fields
    class B:
        pass
    b = B()
    b.ordered_features = list(features.columns)
    b.dataset_statistics = {"rows": len(df), "first_timestamp": str(df["timestamp"].iloc[0]), "last_timestamp": str(df["timestamp"].iloc[-1])}
    b.label_statistics = labels.statistics
    b.split_stats = split.statistics

    verification = verify_baseline_reproducibility(
        b, frame=df, label_result=labels, split_result=split, feature_names=list(features.columns)
    )
    assert verification["ok"], verification["errors"]


def run_manual():
    # minimal runner when pytest is unavailable
    tests = [
        test_family_map_covers_all_features,
        test_all_74_features_accounted_for_exactly_once,
        test_experiment_definitions_resolve_correctly,
        test_validate_feature_accounting,
        test_no_future_leakage_feature_build_is_causal,
        test_paired_stats_mcnemar,
        test_paired_bootstrap_delta,
        test_comparison_rows_structure,
        test_config_hash_stable,
        test_identical_split_verification_logic,
    ]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS {t.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL {t.__name__}: {e}")
    print(f"\n{len(tests)-failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(run_manual())
