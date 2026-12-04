"""Correctness tests for the independent Fractal / Pivot (2L/2R) pipeline.

Run from the repository root:

    .\\.venv\\Scripts\\python.exe -m pytest BONZO/tests/test_pivot_structure.py -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bonzo.pivot_structure import (  # noqa: E402
    CLASS_EQH,
    CLASS_EQL,
    CLASS_HH,
    CLASS_HL,
    CLASS_LH,
    CLASS_LL,
    DROP_DUAL,
    DROP_EQUAL_EXTREME,
    DROP_LESS_EXTREME,
    PivotConfig,
    PivotIncrementalProcessor,
    PivotStreamDetector,
    TREND_BEARISH,
    TREND_BULLISH,
    TREND_UNDETERMINED,
    build_structure,
    classify_high,
    classify_low,
    detect_raw_pivots,
    frames_equal,
    process_candles,
)


def make_bars(highs, lows, *, start="2024-01-01", freq="5min"):
    highs = np.asarray(highs, dtype=np.float64)
    lows = np.asarray(lows, dtype=np.float64)
    mids = (highs + lows) / 2.0
    timestamps = pd.date_range(start, periods=highs.size, freq=freq, tz="UTC")
    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "open": mids,
            "high": highs,
            "low": lows,
            "close": mids,
            "volume": np.ones(highs.size, dtype=np.float64),
        }
    )


def accepted_rows(raw):
    return raw.loc[raw["accepted"]].sort_values(
        "structural_sequence", kind="stable"
    )


# --------------------------------------------------------------------------- #
# detection basics
# --------------------------------------------------------------------------- #
def test_detects_simple_high_pivot():
    frame = make_bars([10, 11, 12, 11, 10], [9, 9.5, 10.5, 9.5, 9])
    raw = detect_raw_pivots(frame)
    highs = raw.loc[raw["pivot_type"] == "HIGH"]
    assert len(highs) == 1
    row = highs.iloc[0]
    assert int(row["pivot_index"]) == 2
    assert float(row["pivot_price"]) == 12.0
    assert int(row["confirm_index"]) == 4
    assert row["dual_pivot"] == False  # noqa: E712


def test_detects_simple_low_pivot():
    frame = make_bars([10, 9.5, 9, 9.5, 10], [9, 8.5, 8, 8.5, 9])
    raw = detect_raw_pivots(frame)
    lows = raw.loc[raw["pivot_type"] == "LOW"]
    assert len(lows) == 1
    row = lows.iloc[0]
    assert int(row["pivot_index"]) == 2
    assert float(row["pivot_price"]) == 8.0
    assert int(row["confirm_index"]) == 4


def test_strict_high_equality_is_not_a_pivot():
    frame = make_bars([10, 11, 12, 12, 10], [9, 9.5, 10, 9.5, 9])
    raw = detect_raw_pivots(frame)
    assert raw.loc[raw["pivot_type"] == "HIGH"].empty


def test_strict_low_equality_is_not_a_pivot():
    frame = make_bars([10, 9.5, 9, 9, 10], [9, 8.5, 8, 8, 9])
    raw = detect_raw_pivots(frame)
    assert raw.loc[raw["pivot_type"] == "LOW"].empty


def test_configurable_left_right_widths():
    highs = [10, 11, 12, 11, 13, 10, 9]
    lows = [9, 10, 11, 10, 12, 9, 8]
    frame = make_bars(highs, lows)
    narrow = detect_raw_pivots(frame, PivotConfig(left=1, right=1))
    wide = detect_raw_pivots(frame, PivotConfig(left=2, right=2))
    narrow_highs = narrow.loc[narrow["pivot_type"] == "HIGH", "pivot_index"].tolist()
    wide_highs = wide.loc[wide["pivot_type"] == "HIGH", "pivot_index"].tolist()
    assert 2 in narrow_highs
    assert 4 in wide_highs
    assert 2 not in wide_highs


def test_dataset_boundaries_never_produce_pivots():
    highs = [99, 10, 11, 10, 9, 12, 99]
    lows = [1, 9, 9.5, 9, 8, 10, 1]
    frame = make_bars(highs, lows)
    raw = detect_raw_pivots(frame)
    assert raw.empty or not raw["pivot_index"].isin([0, len(frame) - 1]).any()


def test_too_short_frame_returns_empty_raw():
    frame = make_bars([10, 11, 12], [9, 9.5, 10])
    raw = detect_raw_pivots(frame)
    assert raw.empty
    assert list(raw.columns)[:3] == ["raw_id", "pivot_type", "pivot_index"]


# --------------------------------------------------------------------------- #
# confirmation / causality
# --------------------------------------------------------------------------- #
def test_confirmation_requires_exactly_right_completed_candles():
    frame = make_bars([10, 11, 12, 11, 10], [9, 9.5, 10.5, 9.5, 9])
    stream = PivotStreamDetector()
    emitted = []
    for position, row in enumerate(frame.itertuples(index=False)):
        result = stream.add_bar(
            row.timestamp, row.open, row.high, row.low, row.close, row.volume
        )
        if position < 4:
            assert result == []
        emitted.extend(result)
    assert len(emitted) == 1
    assert int(emitted[0]["confirm_index"]) == 4
    assert int(emitted[0]["confirmation_delay_bars"]) == 2


def test_no_structural_value_before_confirmation_bar():
    frame = make_bars([10, 11, 12, 11, 10], [9, 9.5, 10.5, 9.5, 9])
    result = process_candles(frame)
    published = result.series.index[result.series["structural_published"]]
    assert published.tolist() == [4]
    # The extreme candle at index 2 must not carry a published pivot or a raw
    # confirmation marker, even though the pattern is knowable retrospectively.
    assert not bool(result.series.loc[2, "structural_published"])
    assert not bool(result.series.loc[2, "raw_pivot_high"])
    assert not bool(result.series.loc[3, "raw_pivot_high"])
    assert pd.isna(result.series.loc[2, "swing_price"])
    assert bool(result.series.loc[4, "raw_pivot_high"])


def test_confirmation_time_can_exceed_nominal_across_a_gap():
    frame = make_bars(
        [10, 11, 12, 11, 10, 9, 10],
        [9, 9.5, 10.5, 9.5, 9, 8.5, 9],
    )
    frame.loc[4:, "timestamp"] = frame.loc[4:, "timestamp"] + pd.Timedelta(hours=2)
    raw = detect_raw_pivots(frame)
    assert (raw["confirmation_delay_bars"] == 2).all()
    assert (raw["confirmation_delay_minutes"] >= 120).any()


# --------------------------------------------------------------------------- #
# structure / classification
# --------------------------------------------------------------------------- #
def test_structural_sequence_alternates_high_low():
    highs = [10, 11, 12, 11, 10, 9, 10, 13, 12, 11, 10, 9, 10, 11, 12]
    lows = [9, 10, 11, 10, 9, 8, 9, 12, 11, 10, 9, 8.5, 9, 9, 9.5]
    result = process_candles(make_bars(highs, lows))
    structural = result.structural
    assert structural["pivot_type"].tolist() == ["HIGH", "LOW", "HIGH", "LOW"]
    assert structural["structural_sequence"].tolist() == [1, 2, 3, 4]


def test_same_type_high_run_retains_most_extreme():
    highs = [10, 11, 12, 11, 10, 11, 13, 11, 10]
    lows = [8.8, 8.9, 9.0, 9.1, 9.2, 9.3, 9.4, 9.5, 9.6]
    result = process_candles(make_bars(highs, lows))
    accepted = result.structural
    assert len(accepted) == 1
    assert int(accepted.iloc[0]["pivot_index"]) == 6
    dropped = result.raw.loc[result.raw["drop_reason"] == DROP_LESS_EXTREME]
    assert dropped["pivot_index"].tolist() == [2]


def test_same_type_low_run_retains_most_extreme():
    highs = [13, 12.5, 12, 11.5, 11, 10.5, 10, 9.5, 9]
    lows = [9, 8.5, 8, 8.5, 9, 8.4, 7, 8.5, 9]
    result = process_candles(make_bars(highs, lows))
    accepted = result.structural
    assert len(accepted) == 1
    assert int(accepted.iloc[0]["pivot_index"]) == 6
    dropped = result.raw.loc[result.raw["drop_reason"] == DROP_LESS_EXTREME]
    assert dropped["pivot_index"].tolist() == [2]


def test_equal_extreme_tie_keeps_earlier_pivot():
    highs = [10, 11, 12, 11, 10, 11, 12, 11, 10, 9]
    lows = [7.0, 7.1, 7.2, 7.3, 7.4, 7.5, 7.6, 7.7, 7.8, 7.9]
    result = process_candles(make_bars(highs, lows))
    assert len(result.structural) == 1
    assert int(result.structural.iloc[0]["pivot_index"]) == 2
    equal = result.raw.loc[result.raw["drop_reason"] == DROP_EQUAL_EXTREME]
    assert equal["pivot_index"].tolist() == [6]


def test_hh_and_hl_labels_and_bullish_trend():
    highs = [10, 11, 12, 11, 10, 9, 10, 13, 12, 11, 10, 9, 10, 10]
    lows = [8.5, 8.6, 8.7, 8.4, 8.0, 7.5, 8.1, 9.0, 8.8, 8.4, 8.2, 8.0, 8.3, 8.5]
    result = process_candles(make_bars(highs, lows))
    classes = result.structural["classification"].tolist()
    assert classes == ["", "", CLASS_HH, CLASS_HL]
    assert result.structural.iloc[-1]["trend"] == TREND_BULLISH


def test_lh_and_ll_labels_and_bearish_trend():
    highs = [10, 11, 12, 11, 10, 9, 10, 11, 10.5, 10, 9, 9.5, 10, 10.2]
    lows = [8.5, 8.6, 8.7, 8.4, 8.0, 7.5, 8.1, 9.0, 8.8, 8.4, 8.2, 7.0, 8.3, 8.5]
    result = process_candles(make_bars(highs, lows))
    classes = result.structural["classification"].tolist()
    assert classes == ["", "", CLASS_LH, CLASS_LL]
    assert result.structural.iloc[-1]["trend"] == TREND_BEARISH


def test_equality_tolerance_controls_eq_labels():
    assert classify_high(100.05, 100.0, tolerance=0.1) == CLASS_EQH
    assert classify_high(100.05, 100.0, tolerance=0.0) == CLASS_HH
    assert classify_low(99.95, 100.0, tolerance=0.1) == CLASS_EQL
    assert classify_low(99.95, 100.0, tolerance=0.0) == CLASS_LL


def test_eq_labels_reach_structural_output_with_tolerance():
    highs = [10, 11, 12, 11, 10, 9, 10, 12.05, 11, 10, 9, 8.9, 10, 10.2]
    lows = [8.5, 8.6, 8.7, 8.4, 8.0, 7.5, 8.1, 9.0, 8.8, 8.4, 8.2, 8.0, 8.3, 8.5]
    config = PivotConfig(equality_tolerance=0.1)
    result = process_candles(make_bars(highs, lows), config)
    classes = result.structural["classification"].tolist()
    assert CLASS_EQH in classes


# --------------------------------------------------------------------------- #
# dual pivots, outside bars, invalid data, gaps
# --------------------------------------------------------------------------- #
def test_dual_pivot_is_kept_raw_but_excluded_from_structure():
    frame = make_bars([10, 11, 12, 11, 10], [9, 10, 8, 10, 9])
    result = process_candles(frame)
    dual = result.raw.loc[result.raw["dual_pivot"]]
    assert len(dual) == 2
    assert set(dual["pivot_type"]) == {"HIGH", "LOW"}
    assert not result.raw["accepted"].any()
    assert set(result.raw["drop_reason"]) == {DROP_DUAL}
    assert result.structural.empty


def test_outside_bar_is_flagged_as_dual():
    frame = make_bars([10, 11, 12, 11, 10], [9, 10, 8, 10, 9])
    raw = detect_raw_pivots(frame)
    rows = raw.loc[raw["pivot_index"] == 2]
    assert len(rows) == 2
    assert rows["dual_pivot"].all()


def test_invalid_ohlc_window_suppresses_pivot():
    frame = make_bars([10, 11, 12, 11, 10], [9, 9.5, 10.5, 9.5, 9])
    frame.loc[2, "open"] = 13.0  # open above high: structurally invalid
    result = process_candles(frame)
    assert result.raw.empty
    assert int(result.series["invalid_ohlc"].sum()) == 1


def test_nan_window_suppresses_pivot():
    frame = make_bars([10, 11, 12, 11, 10], [9, 9.5, 10.5, 9.5, 9])
    frame.loc[4, "high"] = np.nan
    frame.loc[4, "close"] = np.nan
    result = process_candles(frame)
    assert result.raw.empty


def test_timestamp_gaps_are_annotated_without_resampling():
    frame = make_bars([10, 11, 12, 11, 10, 11, 12, 11, 10], [9, 9.5, 10, 9.5, 9, 9.5, 10, 9.5, 9])
    gaps = pd.DataFrame(
        {
            "from": [frame.loc[4, "timestamp"]],
            "to": [frame.loc[5, "timestamp"]],
            "gap_minutes": [55.0],
        }
    )
    result = process_candles(frame, gaps=gaps)
    assert len(result.series) == len(frame)
    assert result.series.loc[4, "timestamp_gap_after"]
    assert result.series.loc[5, "timestamp_gap_before"]
    assert float(result.series.loc[4, "gap_after_minutes"]) == 55.0


# --------------------------------------------------------------------------- #
# streaming, parity, determinism, preservation
# --------------------------------------------------------------------------- #
def test_incremental_and_batch_raw_parity():
    rng = np.random.default_rng(7)
    count = 400
    close = 100 + np.cumsum(rng.normal(0, 0.4, count))
    high = close + rng.uniform(0.2, 1.2, count)
    low = close - rng.uniform(0.2, 1.2, count)
    frame = make_bars(high, low)
    batch = detect_raw_pivots(frame)
    stream = PivotStreamDetector()
    parts = []
    for start, stop in ((0, 50), (50, 180), (180, 400)):
        parts.append(stream.add_frame(frame.iloc[start:stop]))
    incremental = pd.concat([part for part in parts if len(part)], ignore_index=True)
    assert frames_equal(batch, incremental)


def test_incremental_structural_parity_and_no_duplicate_emission():
    rng = np.random.default_rng(11)
    count = 500
    close = 100 + np.cumsum(rng.normal(0, 0.5, count))
    high = close + rng.uniform(0.2, 1.0, count)
    low = close - rng.uniform(0.2, 1.0, count)
    frame = make_bars(high, low)
    batch = process_candles(frame)
    stream = PivotIncrementalProcessor()
    emitted = []
    for row in frame.itertuples(index=False):
        result = stream.add_bar(
            row.timestamp, row.open, row.high, row.low, row.close, row.volume
        )
        emitted.extend(result["raw"])
    stream.finish()
    assert frames_equal(batch.raw, pd.DataFrame(emitted))
    points = stream.structural_points
    assert len(points) == len(batch.structural)
    for point, row in zip(points, batch.structural.itertuples(index=False)):
        assert point.raw_id == int(row.raw_id)
        assert point.structural_sequence == int(row.structural_sequence)
        assert point.classification == str(row.classification)
        assert point.pivot_index == int(row.pivot_index)


def test_stream_ignores_identical_duplicate_and_rejects_conflicts():
    frame = make_bars([10, 11, 12, 11, 10], [9, 9.5, 10.5, 9.5, 9])
    stream = PivotStreamDetector()
    first = frame.iloc[0]
    stream.add_bar(
        first.timestamp, first.open, first.high, first.low, first.close, first.volume
    )
    assert (
        stream.add_bar(
            first.timestamp,
            first.open,
            first.high,
            first.low,
            first.close,
            first.volume,
        )
        == []
    )
    with pytest.raises(ValueError, match="conflicting duplicate"):
        stream.add_bar(
            first.timestamp,
            first.open,
            first.high + 1.0,
            first.low,
            first.close,
            first.volume,
        )
    with pytest.raises(ValueError, match="out-of-order"):
        stream.add_bar(
            first.timestamp - pd.Timedelta(minutes=5),
            first.open,
            first.high,
            first.low,
            first.close,
            first.volume,
        )


def test_reconnect_can_resend_the_last_completed_bar_without_duplicates():
    rng = np.random.default_rng(23)
    count = 300
    close = 100 + np.cumsum(rng.normal(0, 0.4, count))
    frame = make_bars(close + 0.8, close - 0.8)
    batch = detect_raw_pivots(frame)

    stream = PivotStreamDetector()
    first_chunk = stream.add_frame(frame.iloc[:150])
    # A reconnect replays the last completed candle before continuing.
    overlap = stream.add_frame(frame.iloc[149:])
    incremental = pd.concat(
        [part for part in (first_chunk, overlap) if len(part)], ignore_index=True
    )

    assert frames_equal(batch, incremental)
    assert not incremental["raw_id"].duplicated().any()
    assert not incremental["pivot_index"].duplicated().any()


def test_deterministic_repeated_processing():
    rng = np.random.default_rng(3)
    count = 300
    close = 50 + np.cumsum(rng.normal(0, 0.3, count))
    frame = make_bars(close + 0.7, close - 0.7)
    first = process_candles(frame)
    second = process_candles(frame)
    pd.testing.assert_frame_equal(first.raw, second.raw)
    pd.testing.assert_frame_equal(first.structural, second.structural)
    pd.testing.assert_frame_equal(first.series, second.series)


def test_source_ohlcv_is_preserved_exactly():
    rng = np.random.default_rng(5)
    count = 200
    close = 100 + np.cumsum(rng.normal(0, 0.2, count))
    frame = make_bars(close + 0.5, close - 0.5)
    result = process_candles(frame)
    pd.testing.assert_frame_equal(
        result.series[["timestamp", "open", "high", "low", "close", "volume"]],
        frame,
    )


def test_every_raw_pivot_has_a_disposition():
    rng = np.random.default_rng(13)
    count = 600
    close = 100 + np.cumsum(rng.normal(0, 0.4, count))
    frame = make_bars(close + 0.8, close - 0.8)
    result = process_candles(frame)
    accepted = int(result.raw["accepted"].sum())
    dropped = int((result.raw["drop_reason"].astype(str) != "").sum())
    assert accepted + dropped == len(result.raw)
    assert accepted == len(result.structural)
    assert set(result.raw.loc[~result.raw["accepted"], "drop_reason"]).issubset(
        {DROP_DUAL, DROP_LESS_EXTREME, DROP_EQUAL_EXTREME}
    )


def test_publication_only_on_confirmation_bars():
    rng = np.random.default_rng(17)
    count = 500
    close = 100 + np.cumsum(rng.normal(0, 0.3, count))
    frame = make_bars(close + 0.6, close - 0.6)
    result = process_candles(frame)
    accepted = result.structural
    published = result.series.loc[result.series["structural_published"]]
    assert len(published) == len(accepted)
    assert published["confirm_index"].tolist() == accepted["confirm_index"].tolist()
    for row in accepted.itertuples(index=False):
        confirm = int(row.confirm_index)
        assert confirm == int(row.pivot_index) + 2
        # The point is published exactly on its confirmation bar ...
        assert bool(result.series.loc[confirm, "structural_published"])
        assert int(result.series.loc[confirm, "swing_extreme_index"]) == int(
            row.pivot_index
        )
        # ... and never on any earlier bar.
        earlier = result.series.loc[: confirm - 1, "swing_extreme_index"]
        assert int(row.pivot_index) not in set(int(value) for value in earlier)


def test_default_trend_starts_undetermined_and_first_points_are_unclassified():
    highs = [10, 11, 12, 11, 10, 9, 10, 13, 12, 11, 10, 9, 10]
    lows = [9, 10, 11, 10, 9, 8, 9, 12, 11, 10, 9, 8.5, 9]
    result = process_candles(make_bars(highs, lows))
    assert result.structural.iloc[0]["classification"] == ""
    assert result.structural.iloc[1]["classification"] == ""
    assert result.structural.iloc[0]["trend"] == TREND_UNDETERMINED
