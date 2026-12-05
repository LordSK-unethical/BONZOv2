"""Tests for the BONZO Phase 2 temporal / feature / calibration audit.

Every test uses small synthetic data.  No test touches the real XAUUSD dataset,
the trained model, or an existing experiment directory.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bonzo.training.audit import (
    CONTAMINATED_FEATURES,
    AuditInputs,
    _block_bootstrap_metrics,
    _encode_values,
    _ffill,
    _metric_record,
    calibration_adjustment,
    confidence_analysis,
    create_audit_output_dir,
    family_importance,
    feature_drift,
    holm_bonferroni,
    leakage_audit,
    multiple_comparison_correction,
    rolling_window_analysis,
    temporal_analysis,
    threshold_analysis,
)
from bonzo.training.features import HIGH_CLASS_MAP, LOW_CLASS_MAP, TREND_MAP


class FakeInputs:
    """Minimal duck-typed stand-in for :class:`AuditInputs`.

    Only the attributes used by the tested functions are populated.
    """

    def __init__(self, features: pd.DataFrame, split: pd.Series, predictions: pd.DataFrame, close=None, atr=None):
        self.features = features
        self.split = split
        self.predictions = predictions
        self.close = close if close is not None else np.full(len(features), 100.0)
        self.atr = atr if atr is not None else np.full(len(features), 1.0)
        self.feature_names = list(features.columns)
        self.family_map = {
            name: {"family": "pivot_structure" if name.startswith("struct_") else "price_action", "family_label": "x"}
            for name in features.columns
        }
        self.positions = lambda name: np.flatnonzero(self.split.to_numpy() == name)


# --------------------------------------------------------------------------- #
# pure helpers
# --------------------------------------------------------------------------- #
def test_holm_bonferroni_known_values():
    p = np.array([0.01, 0.04, 0.03, 0.20])
    adjusted, reject = holm_bonferroni(p)
    # order: 0.01 (x4), 0.03 (x3), 0.04 (x2), 0.20 (x1) with monotone max
    expected = np.array([0.04, 0.09, 0.09, 0.20])
    assert np.allclose(adjusted, expected)
    assert reject.tolist() == [True, False, False, False]


def test_holm_bonferroni_bounds_and_empty():
    adjusted, reject = holm_bonferroni([])
    assert adjusted.size == 0 and reject.size == 0
    p = np.array([1e-12, 0.5, 0.9])
    adjusted, _ = holm_bonferroni(p)
    assert np.all(adjusted >= 0.0) and np.all(adjusted <= 1.0)
    assert np.all(np.diff(adjusted[np.argsort(p)]) >= -1e-12)


def test_encode_and_ffill():
    values = np.array(["BULLISH", "UNDETERMINED", "BEARISH"], dtype=object)
    encoded = _encode_values(values, TREND_MAP)
    assert np.isclose(encoded[0], 1.0)
    assert np.isnan(encoded[1])
    assert np.isclose(encoded[2], -1.0)
    filled = _ffill(np.array([np.nan, 2.0, np.nan, 3.0]))
    assert np.allclose(filled, np.array([np.nan, 2.0, 2.0, 3.0]), equal_nan=True)
    assert np.isclose(_encode_values(np.array(["HH"]), HIGH_CLASS_MAP)[0], 2.0)
    assert np.isclose(_encode_values(np.array(["LL"]), LOW_CLASS_MAP)[0], -2.0)


def test_block_bootstrap_deterministic_and_bounded():
    rng = np.random.default_rng(1)
    y = (rng.random(500) < 0.5).astype(np.int64)
    p = rng.random(500)
    first = _block_bootstrap_metrics(y, p, threshold=0.5, iterations=20, block_len=10, seed=7)
    second = _block_bootstrap_metrics(y, p, threshold=0.5, iterations=20, block_len=10, seed=7)
    for metric in first:
        assert np.allclose(first[metric], second[metric], equal_nan=True)
        valid = first[metric][np.isfinite(first[metric])]
        assert valid.size > 0
    assert np.all((first["accuracy"] >= 0) & (first["accuracy"] <= 1))
    assert np.all((first["roc_auc"] >= 0) & (first["roc_auc"] <= 1))


def test_create_audit_output_dir_unique(tmp_path: Path | None = None):
    root = Path(tempfile.mkdtemp(dir=tmp_path))
    first = create_audit_output_dir(root)
    second = create_audit_output_dir(root)
    assert first.is_dir() and second.is_dir()
    assert first != second
    assert first.name.startswith("bonzo_temporal_feature_audit_")


# --------------------------------------------------------------------------- #
# metrics / calibration
# --------------------------------------------------------------------------- #
def _synthetic_predictions(rows_per_split: int = 12) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    frames = []
    for split, offset in (("validation", 0), ("test", 1)):
        for i in range(rows_per_split):
            label = "BUY" if i % 2 == 0 else "SELL"
            prob = 0.65 if label == "BUY" else 0.35
            prob = float(np.clip(prob + rng.normal(0, 0.03), 0.01, 0.99))
            frames.append(
                {
                    "timestamp": pd.Timestamp("2025-01-01", tz="UTC")
                    + pd.Timedelta(hours=offset * 24 + i),
                    "split": split,
                    "label": label,
                    "buy_probability": prob,
                    "session": "london",
                    "volatility_regime": "medium_volatility",
                }
            )
    return pd.DataFrame(frames)


def test_metric_record_handles_empty_group():
    record = _metric_record(np.array([]), np.array([]), threshold=0.5)
    assert record["rows"] == 0
    assert record["accuracy"] is None


def test_confidence_analysis_structure():
    predictions = _synthetic_predictions()
    fake = FakeInputs(
        features=pd.DataFrame({"x": np.arange(len(predictions), dtype=np.float32)}),
        split=pd.Series(["train"] * 0 + list(predictions["split"])),
        predictions=predictions,
    )
    result = confidence_analysis(fake, bins=5)
    for split in ("validation", "test"):
        section = result["splits"][split]
        assert 0.5 <= section["confidence_mean"] <= 1.0
        buckets = section["confidence_buckets"]
        assert len(buckets) == 10
        assert int(buckets["count"].sum()) == len(predictions.loc[predictions["split"] == split])
        ece = section["calibration"]["expected_calibration_error"]
        assert 0.0 <= ece <= 1.0
    assert set(result["bins"]["split"]) == {"validation", "test"}


def test_calibration_adjustment_fits_on_validation_only():
    rng = np.random.default_rng(3)
    rows = []
    for i in range(80):
        label = "BUY" if i % 2 == 0 else "SELL"
        prob = 0.5 + (0.15 if label == "BUY" else -0.15) + rng.normal(0, 0.05)
        rows.append({"split": "validation", "label": label, "buy_probability": float(np.clip(prob, 0.01, 0.99))})
    for i in range(60):
        label = "BUY" if i % 2 == 0 else "SELL"
        prob = 0.5 + (0.15 if label == "BUY" else -0.15) + rng.normal(0, 0.05)
        rows.append({"split": "test", "label": label, "buy_probability": float(np.clip(prob, 0.01, 0.99))})
    predictions = pd.DataFrame(rows)
    fake = FakeInputs(
        features=pd.DataFrame({"x": np.arange(len(predictions), dtype=np.float32)}),
        split=pd.Series(list(predictions["split"])),
        predictions=predictions,
    )
    result = calibration_adjustment(fake)
    assert result["fitted_on"] == "validation"
    assert result["evaluated_on"] == "test"
    for key in ("raw", "platt", "isotonic"):
        assert 0.0 <= result[key]["brier_score"] <= 1.0
        assert 0.0 <= result[key]["ece"] <= 1.0


def test_threshold_analysis_uses_validation_only():
    predictions = _synthetic_predictions(20)
    fake = FakeInputs(
        features=pd.DataFrame({"x": np.arange(len(predictions), dtype=np.float32)}),
        split=pd.Series(list(predictions["split"])),
        predictions=predictions,
    )
    table = threshold_analysis(fake, thresholds=[0.5, 0.6])
    assert list(table["threshold"]) == [0.5, 0.6]
    assert (table["rows"] == 20).all()


# --------------------------------------------------------------------------- #
# temporal / drift
# --------------------------------------------------------------------------- #
def test_temporal_and_rolling_analysis():
    predictions = _synthetic_predictions(30)
    fake = FakeInputs(
        features=pd.DataFrame({"x": np.arange(len(predictions), dtype=np.float32)}),
        split=pd.Series(list(predictions["split"])),
        predictions=predictions,
    )
    temporal = temporal_analysis(fake, min_rows=1)
    assert set(temporal) == {"yearly", "session", "regime"}
    assert not temporal["yearly"].empty
    rolling = rolling_window_analysis(fake, window_days=7, min_rows=1)
    assert set(rolling["split"]) == {"validation", "test"}
    assert (rolling["window_days"] == 7).all()


def test_feature_drift_deterministic():
    rng = np.random.default_rng(5)
    n = 90
    features = pd.DataFrame(
        {
            "a": rng.normal(0, 1, n).astype(np.float32),
            "b": rng.normal(0, 2, n).astype(np.float32),
        }
    )
    split = pd.Series(["train"] * 30 + ["validation"] * 30 + ["test"] * 30)
    fake = FakeInputs(features=features, split=split, predictions=_synthetic_predictions(12))
    first = feature_drift(fake, sample_size=0, seed=11)
    second = feature_drift(fake, sample_size=0, seed=11)
    pd.testing.assert_frame_equal(first, second)
    assert set(first["feature"]) == {"a", "b"}
    assert np.all(first["psi_train_test"] >= 0)


# --------------------------------------------------------------------------- #
# importance / leakage
# --------------------------------------------------------------------------- #
def test_family_importance_aggregation():
    native = pd.DataFrame(
        {
            "feature": ["a", "b", "c"],
            "importance": [0.5, 0.3, 0.2],
            "family": ["f1", "f1", "f2"],
            "family_label": ["F1", "F1", "F2"],
            "contaminated": [False, False, True],
        }
    )
    permutation = pd.DataFrame(
        {
            "feature": ["a", "b", "c"],
            "importance_mean": [0.01, 0.005, -0.002],
            "family": ["f1", "f1", "f2"],
            "family_label": ["F1", "F1", "F2"],
            "contaminated": [False, False, True],
        }
    )
    family = family_importance(native, permutation)
    assert set(family["family"]) == {"f1", "f2"}
    f1 = family.loc[family["family"] == "f1"].iloc[0]
    assert np.isclose(f1["native_importance_sum"], 0.8)
    assert np.isclose(f1["native_importance_share"], 0.8)


def test_leakage_audit_detects_publication_before_resolution():
    # Three raw pivots: HIGH@10, LOW@15, HIGH@20.  The first two are published
    # only when the next opposite pivot confirms, so their true resolution is
    # later than their confirmation bar.
    rows = [
        dict(raw_id=1, pivot_type="HIGH", pivot_price=105.0, classification="HH", trend="BULLISH",
             structural_sequence=1, trend_transition=False, confirm_index=10, accepted=True, dual_pivot=False),
        dict(raw_id=2, pivot_type="LOW", pivot_price=95.0, classification="LL", trend="BEARISH",
             structural_sequence=2, trend_transition=True, confirm_index=15, accepted=True, dual_pivot=False),
        dict(raw_id=3, pivot_type="HIGH", pivot_price=110.0, classification="HH", trend="BULLISH",
             structural_sequence=3, trend_transition=True, confirm_index=20, accepted=True, dual_pivot=False),
    ]
    n = 30
    features = pd.DataFrame(
        {
            name: np.zeros(n, dtype=np.float32)
            for name in CONTAMINATED_FEATURES
        }
    )
    split = pd.Series(["train"] * n)
    predictions = pd.DataFrame({"split": [], "label": [], "buy_probability": []})
    fake = FakeInputs(features=features, split=split, predictions=predictions)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "raw_pivots.parquet"
        pd.DataFrame(rows).to_parquet(path, index=False)
        result = leakage_audit(fake, raw_pivots_path=path)
    delay = result["delay_statistics"]
    assert delay["accepted_points"] == 3
    assert delay["published_before_resolution"] == 2
    assert delay["delay_bars_median"] == 5.0
    assert delay["delay_bars_max"] == 5
    assert set(result["impact"]["feature"]) == set(CONTAMINATED_FEATURES)
    assert result["rows_any_contaminated_feature_differs"] is not None


# --------------------------------------------------------------------------- #
# multiple comparisons
# --------------------------------------------------------------------------- #
def test_multiple_comparison_correction(tmp_path: Path | None = None):
    root = Path(tempfile.mkdtemp(dir=tmp_path))
    comparisons = [
        {"split": "validation", "a": "A", "b": "D", "n": 100, "mcnemar": {"discordant": 10, "p_value_exact": 0.01}},
        {"split": "test", "a": "A", "b": "D", "n": 100, "mcnemar": {"discordant": 10, "p_value_exact": 0.04}},
    ]
    (root / "statistical_comparisons.json").write_text(json.dumps(comparisons), encoding="utf-8")
    result = multiple_comparison_correction(root)
    assert result["available"]
    assert result["family_size"] == 2
    table = result["table"]
    assert np.allclose(table["holm_adjusted_p"].to_numpy(), [0.02, 0.04])


def test_multiple_comparison_correction_missing_file(tmp_path: Path | None = None):
    root = Path(tempfile.mkdtemp(dir=tmp_path))
    result = multiple_comparison_correction(root)
    assert not result["available"]
    assert "statistical_comparisons.json" in result["reason"]


def run_manual() -> int:
    tests = [
        test_holm_bonferroni_known_values,
        test_holm_bonferroni_bounds_and_empty,
        test_encode_and_ffill,
        test_block_bootstrap_deterministic_and_bounded,
        test_create_audit_output_dir_unique,
        test_metric_record_handles_empty_group,
        test_confidence_analysis_structure,
        test_calibration_adjustment_fits_on_validation_only,
        test_threshold_analysis_uses_validation_only,
        test_temporal_and_rolling_analysis,
        test_feature_drift_deterministic,
        test_family_importance_aggregation,
        test_leakage_audit_detects_publication_before_resolution,
        test_multiple_comparison_correction,
        test_multiple_comparison_correction_missing_file,
    ]
    failed = 0
    for test in tests:
        try:
            test()
            print(f"PASS {test.__name__}")
        except Exception as exc:  # noqa: BLE001 - manual runner
            failed += 1
            print(f"FAIL {test.__name__}: {exc}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(run_manual())
