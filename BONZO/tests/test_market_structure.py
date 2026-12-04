"""Correctness tests for the BONZO ATR market-structure pipeline.

Run from the repository root:

    .\\.venv\\Scripts\\python.exe -m pytest BONZO/tests -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bonzo.market_structure import (  # noqa: E402
    CLASS_EQH,
    CLASS_EQL,
    CLASS_HH,
    CLASS_HL,
    CLASS_LH,
    CLASS_LL,
    CLASS_NONE,
    LEG_DOWN,
    LEG_UP,
    SWING_HIGH,
    SWING_LOW,
    TREND_BEARISH,
    TREND_BULLISH,
    TREND_TRANSITIONAL,
    TREND_UNDETERMINED,
    atr_stream,
    atr_wilder,
    atr_wilder_numba,
    atr_wilder_pandas,
    compare_results,
    detect_swings_numba,
    detect_swings_numba_precomputed,
    detect_swings_numpy,
    detect_swings_pandas,
    prepare_arrays,
    run_chunked,
    trend_from_classes,
)
from bonzo.market_structure.swing_detection import _kernel_numpy  # noqa: E402

DATASET = (
    Path(__file__).resolve().parents[2]
    / "xauusd_dataset"
    / "processed"
    / "xauusd_m5.parquet"
)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def make_frame(closes, start_ms=1_600_000_000_000, step_ms=300_000, spread=0.5):
    closes = np.asarray(closes, dtype=np.float64)
    opens = np.r_[closes[0], closes[:-1]]
    ts = start_ms + np.arange(closes.size, dtype=np.int64) * step_ms
    return pd.DataFrame(
        {
            "timestamp": pd.to_datetime(ts, unit="ms", utc=True),
            "open": opens,
            "high": closes + spread,
            "low": closes - spread,
            "close": closes,
        }
    )


def linear(a, b, step):
    """Inclusive linear path from a to b with the given step size."""
    if step == 0 or a == b:
        return np.array([a], dtype=np.float64)
    n = int(round(abs(b - a) / abs(step)))
    return np.linspace(a, b, n + 1)


def run_with_constant_atr(closes, atr_value=1.0, multiplier=1.5):
    """Exercise only the swing state machine (ATR injected as a constant)."""
    frame = make_frame(closes)
    h, l, c, ts = prepare_arrays(frame)
    atr = np.full(h.size, atr_value, dtype=np.float64)
    return _kernel_numpy(h, l, c, ts, atr, multiplier, _fresh_state())


def _fresh_state():
    from bonzo.market_structure import SwingState

    return SwingState()


def swings_of(result):
    idx = np.flatnonzero(result.swing_type != 0)
    return [
        (
            int(i),
            int(result.swing_type[i]),
            float(result.swing_price[i]),
            int(result.swing_class[i]),
        )
        for i in idx
    ]


# --------------------------------------------------------------------------- #
# ATR
# --------------------------------------------------------------------------- #
def test_atr_hand_computed_period_3():
    close = np.array([10.0, 11.0, 12.0, 11.0, 13.0, 12.0])
    high = close + 1.0
    low = close - 1.0
    tr = np.array([2.0, 2.0, 2.0, 2.0, 3.0, 2.0])
    # tr[0]=2, tr[1]=max(2,|11-1-10|,|9-10|)=2, ...
    expected = np.full(close.size, np.nan)
    expected[2] = tr[:3].mean()
    expected[3] = (expected[2] * 2 + tr[3]) / 3
    expected[4] = (expected[3] * 2 + tr[4]) / 3
    expected[5] = (expected[4] * 2 + tr[5]) / 3
    got = atr_wilder(high, low, close, 3)
    assert np.allclose(got, expected, equal_nan=True)


def test_atr_warmup_is_nan_and_not_forward_filled():
    close = np.arange(40, dtype=np.float64) + 100
    high, low = close + 1, close - 1
    atr = atr_wilder(high, low, close, 14)
    assert np.all(np.isnan(atr[:13]))
    assert np.isfinite(atr[13])
    assert np.all(np.isfinite(atr[13:]))


def test_atr_engines_are_identical():
    rng = np.random.default_rng(11)
    close = 100 + np.cumsum(rng.normal(0, 0.4, 400))
    high = close + rng.random(400) * 0.6
    low = close - rng.random(400) * 0.6
    a = atr_wilder(high, low, close)
    b = atr_wilder_pandas(high, low, close)
    c = atr_wilder_numba(high, low, close)
    assert np.array_equal(a, c, equal_nan=True)
    assert np.allclose(a, b, equal_nan=True, atol=1e-12)


@pytest.mark.parametrize("chunk", [1, 2, 5, 7, 14, 15, 31])
def test_atr_stream_is_bit_identical_to_batch(chunk):
    rng = np.random.default_rng(3)
    close = 100 + np.cumsum(rng.normal(0, 0.3, 200))
    high = close + rng.random(200) * 0.5
    low = close - rng.random(200) * 0.5
    expected = atr_wilder(high, low, close, 14)
    got = np.empty_like(expected)
    state = None
    for start in range(0, 200, chunk):
        stop = min(start + chunk, 200)
        got[start:stop], state = atr_stream(
            high[start:stop], low[start:stop], close[start:stop], 14, state
        )
    assert np.array_equal(expected, got, equal_nan=True)


# --------------------------------------------------------------------------- #
# swing state machine
# --------------------------------------------------------------------------- #
def test_swing_high_and_low_exact():
    path = np.r_[
        np.full(3, 100.0),
        linear(100.0, 102.0, 0.5),
        [101.0, 100.0, 100.8, 101.2],
    ]
    result = run_with_constant_atr(path)
    sw = swings_of(result)
    assert len(sw) == 2
    (i_high, kind_high, price_high, class_high) = sw[0]
    (i_low, kind_low, price_low, class_low) = sw[1]
    assert kind_high == SWING_HIGH
    assert price_high == pytest.approx(102.5)
    assert kind_low == SWING_LOW
    assert price_low == pytest.approx(99.5)
    assert class_high == CLASS_NONE
    assert class_low == CLASS_NONE
    assert i_high < i_low
    # structural point time must not be after its confirmation time
    assert result.swing_extreme_ts[i_high] <= result.swing_confirm_ts[i_high]
    assert result.swing_extreme_index[i_high] < i_high


def test_unconfirmed_candidate_is_not_emitted():
    path = np.r_[np.full(5, 100.0), linear(100.0, 104.0, 0.5)]
    result = run_with_constant_atr(path)
    assert not np.any(result.swing_type)
    assert np.all(np.isnan(result.swing_price))
    assert np.isfinite(result.next_trigger[-1])
    assert result.leg_dir[-1] == LEG_UP
    assert result.confirmed_count[-1] == 0


def test_confirmation_requires_full_threshold():
    # A 1.4 move must not confirm with multiplier 1.5 and ATR 1.
    path = np.r_[np.full(3, 100.0), [100.5, 101.0, 101.4, 101.5]]
    result = run_with_constant_atr(path)
    # only the extreme tracking happened; no reversal at all
    assert result.confirmed_count[-1] == 0
    assert result.leg_dir[-1] == LEG_UP


def test_swing_extremes_and_timestamps_are_consistent():
    rng = np.random.default_rng(21)
    close = 100 + np.cumsum(rng.normal(0, 0.7, 3000))
    frame = make_frame(close)
    h, l, c, ts = prepare_arrays(frame)
    result = detect_swings_numpy(h, l, c, ts)
    idx = np.flatnonzero(result.swing_type != 0)
    assert idx.size > 50
    assert np.all(result.swing_confirm_ts[idx] >= result.swing_extreme_ts[idx])
    assert np.all(result.swing_extreme_index[idx] <= idx)
    assert np.array_equal(
        result.swing_extreme_ts[idx],
        ts[result.swing_extreme_index[idx]],
    )
    assert np.array_equal(result.swing_confirm_ts[idx], ts[idx])


def test_equal_highs_are_eqh_and_equal_lows_are_eql():
    highs = np.r_[
        np.full(2, 100.0),
        linear(100.0, 110.0, 0.5),
        linear(110.0, 100.0, -0.5),
        linear(100.0, 110.0, 0.5),
        linear(110.0, 101.0, -0.5),
        linear(101.0, 102.5, 0.5),
    ]
    result = run_with_constant_atr(highs)
    sw = swings_of(result)
    labels = [s[3] for s in sw]
    # first high/low unlabelled, second high is exactly equal -> EQH
    assert labels[0] == CLASS_NONE
    assert CLASS_EQH in labels
    # the second low (100.5) is above the first low (99.5) -> HL
    assert CLASS_HL in labels


def test_equality_matrix_for_classifier():
    from bonzo.market_structure import classify_high, classify_low

    assert classify_high(10, np.nan) == CLASS_NONE
    assert classify_high(11, 10) == CLASS_HH
    assert classify_high(9, 10) == CLASS_LH
    assert classify_high(10, 10) == CLASS_EQH
    assert classify_low(10, np.nan) == CLASS_NONE
    assert classify_low(11, 10) == CLASS_HL
    assert classify_low(9, 10) == CLASS_LL
    assert classify_low(10, 10) == CLASS_EQL


@pytest.mark.parametrize(
    "hc,lc,expected",
    [
        (CLASS_HH, CLASS_HL, TREND_BULLISH),
        (CLASS_LH, CLASS_LL, TREND_BEARISH),
        (CLASS_HH, CLASS_LL, TREND_TRANSITIONAL),
        (CLASS_LH, CLASS_HL, TREND_TRANSITIONAL),
        (CLASS_EQH, CLASS_HL, TREND_TRANSITIONAL),
        (CLASS_HH, CLASS_EQL, TREND_TRANSITIONAL),
        (CLASS_NONE, CLASS_HL, TREND_UNDETERMINED),
        (CLASS_HH, CLASS_NONE, TREND_UNDETERMINED),
    ],
)
def test_trend_matrix(hc, lc, expected):
    assert trend_from_classes(hc, lc) == expected


def test_trend_progression_bullish_then_bearish():
    path = np.r_[
        np.full(2, 100.0),
        linear(100.0, 110.0, 0.5),
        linear(110.0, 100.0, -0.5),
        linear(100.0, 120.0, 0.5),
        linear(120.0, 105.0, -0.5),
        linear(105.0, 110.0, 0.5),
        linear(110.0, 95.0, -0.5),
        linear(95.0, 100.0, 0.5),
    ]
    result = run_with_constant_atr(path)
    sw = swings_of(result)
    classes = [s[3] for s in sw]
    assert CLASS_HH in classes
    assert CLASS_HL in classes
    assert CLASS_LH in classes
    assert CLASS_LL in classes
    # find the first bar where each trend is published
    def first_trend(code):
        idx = np.flatnonzero(result.trend == code)
        return int(idx[0]) if idx.size else None

    bull = first_trend(TREND_BULLISH)
    bear = first_trend(TREND_BEARISH)
    assert bull is not None and bear is not None and bull < bear
    # the flip itself is recorded, establishment from UNDETERMINED is not
    assert result.transition.sum() >= 1
    trans_idx = np.flatnonzero(result.transition)
    assert np.all(result.trend[trans_idx] != TREND_UNDETERMINED)


def test_no_lookahead_trend_changes_only_on_confirmation_bars():
    rng = np.random.default_rng(5)
    close = 100 + np.cumsum(rng.normal(0, 0.6, 2000))
    frame = make_frame(close)
    h, l, c, ts = prepare_arrays(frame)
    result = detect_swings_numpy(h, l, c, ts)
    changes = np.flatnonzero(np.diff(result.trend.astype(np.int16)) != 0) + 1
    confirm = np.flatnonzero(result.swing_type != 0)
    assert np.all(np.isin(changes, confirm))


def test_short_and_empty_inputs():
    s = _fresh_state()
    empty = _kernel_numpy(
        np.array([]), np.array([]), np.array([]), np.array([], np.int64),
        np.array([]), 1.5, s,
    )
    assert empty.n == 0
    frame = make_frame([100.0, 100.1, 100.2])
    h, l, c, ts = prepare_arrays(frame)
    result = detect_swings_numpy(h, l, c, ts, period=14)
    assert result.n == 3
    assert np.all(np.isnan(result.atr))
    assert not np.any(result.swing_type)
    assert result.confirmed_count[-1] == 0


def test_invalid_multiplier_rejected():
    h = np.ones(20)
    with pytest.raises(ValueError):
        detect_swings_numpy(h, h, h, np.arange(20), multiplier=0)


# --------------------------------------------------------------------------- #
# gaps, determinism, chunking
# --------------------------------------------------------------------------- #
def test_gaps_are_preserved_and_state_continues():
    rng = np.random.default_rng(8)
    close = 100 + np.cumsum(rng.normal(0, 0.5, 500))
    frame = make_frame(close)
    # insert a weekend-sized gap: remove 200 bars of time-equivalent spacing
    ts = prepare_arrays(frame)[3].copy()
    ts[250:] += 3 * 24 * 60 * 60 * 1000
    frame["timestamp"] = pd.to_datetime(ts, unit="ms", utc=True)
    h, l, c, ts2 = prepare_arrays(frame)
    result = detect_swings_numpy(h, l, c, ts2)
    assert result.n == 500
    assert ts2[250] - ts2[249] >= 3 * 24 * 60 * 60 * 1000
    # swing logic is time-independent: same OHLC -> same structural indices
    contiguous = detect_swings_numpy(h, l, c, ts)
    assert np.array_equal(result.swing_type, contiguous.swing_type)
    assert np.array_equal(result.swing_price, contiguous.swing_price, equal_nan=True)
    assert result.swing_confirm_ts[result.swing_type != 0][0] == ts2[
        np.flatnonzero(result.swing_type != 0)[0]
    ]


def test_prepare_arrays_does_not_mutate_the_frame():
    frame = make_frame([100.0, 100.5, 101.0])
    before = np.array(frame["timestamp"].array.asi8, copy=True)
    ts1 = prepare_arrays(frame)[3]
    ts2 = prepare_arrays(frame)[3]
    after = np.array(frame["timestamp"].array.asi8, copy=True)
    assert np.array_equal(before, after)
    assert np.array_equal(ts1, ts2)
    assert ts1[0] == 1_600_000_000_000


def test_deterministic_repeat():
    rng = np.random.default_rng(13)
    close = 100 + np.cumsum(rng.normal(0, 0.4, 1500))
    frame = make_frame(close)
    h, l, c, ts = prepare_arrays(frame)
    a = detect_swings_numpy(h, l, c, ts)
    b = detect_swings_numpy(h, l, c, ts)
    assert compare_results(a, b)["structural_mismatches"] == {}
    assert np.array_equal(a.atr, b.atr, equal_nan=True)


@pytest.mark.parametrize("chunk", [1, 2, 3, 7, 13, 14, 15, 50, 128, 999, 10_000])
def test_chunked_numpy_matches_batch(chunk):
    rng = np.random.default_rng(17)
    close = 100 + np.cumsum(rng.normal(0, 0.5, 2000))
    frame = make_frame(close)
    h, l, c, ts = prepare_arrays(frame)
    expected = detect_swings_numpy(h, l, c, ts)
    got = run_chunked(h, l, c, ts, chunk, engine="numpy")
    diff = compare_results(expected, got)
    assert diff["structural_mismatches"] == {}
    assert diff["atr_max_abs_diff"] == 0.0


@pytest.mark.parametrize("chunk", [1, 7, 14, 50, 999, 10_000])
def test_chunked_numba_matches_batch(chunk):
    rng = np.random.default_rng(19)
    close = 100 + np.cumsum(rng.normal(0, 0.5, 2000))
    frame = make_frame(close)
    h, l, c, ts = prepare_arrays(frame)
    expected = detect_swings_numba(h, l, c, ts)
    got = run_chunked(h, l, c, ts, chunk, engine="numba")
    diff = compare_results(expected, got)
    assert diff["structural_mismatches"] == {}
    assert diff["atr_max_abs_diff"] == 0.0


# --------------------------------------------------------------------------- #
# engine parity
# --------------------------------------------------------------------------- #
def test_three_engines_identical_on_synthetic_data():
    rng = np.random.default_rng(23)
    close = 100 + np.cumsum(rng.normal(0, 0.7, 4000))
    frame = make_frame(close)
    h, l, c, ts = prepare_arrays(frame)
    np_res = detect_swings_numpy(h, l, c, ts)
    nb_res = detect_swings_numba(h, l, c, ts)
    pd_res = detect_swings_pandas(frame)
    for other in (nb_res, pd_res):
        diff = compare_results(np_res, other)
        assert diff["structural_mismatches"] == {}
        assert diff["atr_max_abs_diff"] <= 1e-12


def test_precomputed_atr_matches_combined_kernel():
    rng = np.random.default_rng(29)
    close = 100 + np.cumsum(rng.normal(0, 0.5, 1000))
    frame = make_frame(close)
    h, l, c, ts = prepare_arrays(frame)
    atr = atr_wilder(h, l, c)
    combined = detect_swings_numba(h, l, c, ts)
    split = detect_swings_numba_precomputed(h, l, c, ts, atr)
    assert compare_results(combined, split)["structural_mismatches"] == {}


def test_inputs_are_not_mutated():
    rng = np.random.default_rng(31)
    close = 100 + np.cumsum(rng.normal(0, 0.5, 500))
    frame = make_frame(close)
    h, l, c, ts = prepare_arrays(frame)
    copies = [x.copy() for x in (h, l, c, ts)]
    detect_swings_numba(h, l, c, ts)
    for original, saved in zip((h, l, c, ts), copies):
        assert np.array_equal(original, saved)


# --------------------------------------------------------------------------- #
# integration: the real 100k sample used by the benchmark
# --------------------------------------------------------------------------- #
@pytest.mark.integration
def test_real_dataset_100k_engine_parity_and_regression():
    if not DATASET.is_file():
        pytest.skip(f"dataset not found: {DATASET}")
    frame = pd.read_parquet(DATASET)
    frame = frame.iloc[-100_000:].reset_index(drop=True)
    h, l, c, ts = prepare_arrays(frame)

    np_res = detect_swings_numpy(h, l, c, ts, 14, 1.5)
    nb_res = detect_swings_numba(h, l, c, ts, 14, 1.5)
    pd_res = detect_swings_pandas(frame, 14, 1.5)

    assert compare_results(np_res, nb_res)["structural_mismatches"] == {}
    assert compare_results(np_res, pd_res)["structural_mismatches"] == {}
    assert compare_results(np_res, nb_res)["atr_max_abs_diff"] == 0.0
    assert compare_results(np_res, pd_res)["atr_max_abs_diff"] == 0.0

    # frozen regression values for this exact dataset slice/config
    assert int(np.count_nonzero(np_res.swing_type)) == 11_969
    assert int(np_res.transition.sum()) == 6_026
    assert int(np_res.confirmed_count[-1]) == 11_969
    assert int(np_res.trend[-1]) == TREND_BULLISH


@pytest.mark.integration
def test_real_dataset_100k_chunking_and_gaps():
    if not DATASET.is_file():
        pytest.skip(f"dataset not found: {DATASET}")
    frame = pd.read_parquet(DATASET).iloc[-100_000:].reset_index(drop=True)
    h, l, c, ts = prepare_arrays(frame)
    expected = detect_swings_numba(h, l, c, ts)
    got = run_chunked(h, l, c, ts, 10_000, engine="numba")
    assert compare_results(expected, got)["structural_mismatches"] == {}
    # the sample contains real weekend/session gaps, none of which were filled
    gaps = np.flatnonzero(np.diff(ts) > 5 * 60 * 1000)
    assert gaps.size > 0
    assert np.array_equal(ts, np.sort(ts))
    assert np.unique(ts).size == ts.size
