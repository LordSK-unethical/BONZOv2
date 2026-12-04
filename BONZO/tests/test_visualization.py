"""Tests for the read-only market-structure visualizer.

These tests use the real enriched Parquet output.  They verify that chart data is
an exact projection of the source candles and that every plotted swing marker is
the actual high/low of the extreme candle stored by the processing pipeline.

Run from the repository root:

    .\\.venv\\Scripts\\python.exe -m pytest BONZO/tests/test_visualization.py -q
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bonzo.visualization.data import (  # noqa: E402
    CLASS_ORDER,
    CANDLE_COLUMNS,
    TREND_ORDER,
    MarketStructureStore,
    StorePaths,
    compute_trend_runs,
    filter_classes,
    parse_timestamp,
)
from bonzo.visualization.figures import (  # noqa: E402
    CLASS_COLORS,
    TREND_COLORS,
    TREND_Y,
    FigureOptions,
    build_figure,
    build_table_records,
)

BONZO_ROOT = Path(__file__).resolve().parents[1]
SOURCE_COLUMNS = list(CANDLE_COLUMNS)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _naive_utc(value: object) -> pd.Timestamp:
    """Plotly serialises timezone-aware x values as naive UTC; normalise for checks."""

    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        return timestamp
    return timestamp.tz_convert("UTC").tz_localize(None)


@pytest.fixture(scope="module")
def store() -> MarketStructureStore:
    return MarketStructureStore()


@pytest.fixture(scope="module")
def window(store: MarketStructureStore):
    return store.query_last_n(500)


@pytest.fixture(scope="module")
def source(store: MarketStructureStore) -> pd.DataFrame:
    frame = pd.read_parquet(store.paths.enriched, columns=SOURCE_COLUMNS)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    return frame


@pytest.fixture(scope="module")
def source_by_time(source: pd.DataFrame) -> pd.DataFrame:
    return source.set_index("timestamp")


# --------------------------------------------------------------------------- #
# window extraction
# --------------------------------------------------------------------------- #
def test_dataset_range_matches_metadata(store: MarketStructureStore):
    metadata = json.loads(store.paths.metadata.read_text(encoding="utf-8"))
    assert store.total_rows == metadata["source"]["rows"]
    assert store.available_start.isoformat() == metadata["source"]["first_timestamp"]
    assert store.available_end.isoformat() == metadata["source"]["last_timestamp"]


def test_window_contains_exact_source_candles(
    window, source: pd.DataFrame
) -> None:
    expected = source.loc[
        (source["timestamp"] >= window.start) & (source["timestamp"] <= window.end),
        CANDLE_COLUMNS,
    ].reset_index(drop=True)
    actual = window.candles[list(CANDLE_COLUMNS)].reset_index(drop=True)
    assert len(actual) == 500
    assert len(expected) == 500
    pd.testing.assert_frame_equal(actual, expected, check_dtype=False)


def test_window_is_chronological_without_duplicates_or_fills(window) -> None:
    ts = window.candles["timestamp"]
    assert ts.is_monotonic_increasing
    assert not ts.duplicated().any()
    # The window is a contiguous slice of the source index, not a resampled grid.
    expected = window.candles["timestamp"].diff().dropna()
    assert (expected >= pd.Timedelta(minutes=5)).all()


def test_no_synthetic_or_dropped_candles(window, source: pd.DataFrame) -> None:
    expected_count = int(
        (
            (source["timestamp"] >= window.start)
            & (source["timestamp"] <= window.end)
        ).sum()
    )
    assert window.bar_count == expected_count


def test_last_n_and_explicit_range_are_identical(store) -> None:
    first = store.query_last_n(120)
    second = store.query_window(first.start, first.end)
    pd.testing.assert_frame_equal(first.candles, second.candles)
    pd.testing.assert_frame_equal(first.events, second.events)
    assert first.summary() == second.summary()


def test_invalid_ranges_are_rejected(store) -> None:
    with pytest.raises(ValueError):
        store.query_window("2024-01-02 10:00", "2024-01-02 09:00")
    with pytest.raises(ValueError):
        store.query_window("1990-01-01", "1990-01-02")
    with pytest.raises(ValueError):
        store.query_last_n(0)
    with pytest.raises(ValueError):
        store.query_last_n(1_000_000)


def test_naive_timestamps_are_utc() -> None:
    parsed = parse_timestamp("2024-01-02 03:04")
    assert parsed.tzinfo is not None
    assert parsed.utcoffset() == pd.Timedelta(0)
    assert parsed.isoformat() == "2024-01-02T03:04:00+00:00"


# --------------------------------------------------------------------------- #
# swing / marker correctness
# --------------------------------------------------------------------------- #
def test_every_plotted_swing_is_a_real_extreme_candle(
    window, source_by_time: pd.DataFrame
) -> None:
    assert not window.swings.empty
    for row in window.swings.itertuples(index=False):
        candle = source_by_time.loc[row.extreme_time]
        if row.swing == "HIGH":
            assert float(row.price) == float(candle["high"])
        elif row.swing == "LOW":
            assert float(row.price) == float(candle["low"])
        else:  # pragma: no cover - structural data is high/low only
            pytest.fail(f"unexpected swing type {row.swing!r}")
        assert row.extreme_time == candle.name


def test_confirmation_never_precedes_extreme(
    window, source_by_time: pd.DataFrame
) -> None:
    for row in window.events.itertuples(index=False):
        assert row.confirm_time >= row.extreme_time
        assert float(row.delay_minutes) >= 0.0
        assert int(row.bars_extreme_to_confirm) == int(
            row.confirm_index - row.extreme_index
        )
        confirm_candle = source_by_time.loc[row.confirm_time]
        assert float(row.confirm_close) == float(confirm_candle["close"])


def test_classifications_match_the_enriched_dataset(
    window, source_by_time: pd.DataFrame
) -> None:
    for row in window.events.itertuples(index=False):
        confirm_candle = source_by_time.loc[row.confirm_time]
        stored_type = confirm_candle["swing_type"]
        stored_class = confirm_candle["swing_class"]
        stored_class = (
            "UNCLASSIFIED"
            if pd.isna(stored_class) or str(stored_class).strip() == ""
            else str(stored_class)
        )
        assert str(row.swing) == str(stored_type)
        assert str(row.classification) == stored_class
        assert float(row.price) == float(confirm_candle["swing_price"])


def test_no_swing_confirmed_after_window_is_drawn(window) -> None:
    assert (window.events["confirm_time"] >= window.start).all()
    assert (window.events["confirm_time"] <= window.end).all()
    if not window.context.empty:
        assert (window.context["confirm_time"] < window.start).all()
    assert len(window.swings) == len(window.events) + len(window.context)
    assert (window.swings["confirm_time"] <= window.end).all()


def test_swings_are_in_chronological_extreme_order(window) -> None:
    assert window.swings["extreme_index"].is_monotonic_increasing
    assert window.swings["confirm_index"].is_monotonic_increasing
    assert (window.swings["swing"].iloc[1:].to_numpy() != window.swings["swing"].iloc[:-1].to_numpy()).all()


def test_zigzag_trace_follows_swing_order(window) -> None:
    figure = build_figure(window)
    trace = next(item for item in figure.data if item.name == "Swing path")
    assert [_naive_utc(value) for value in trace.x] == [
        _naive_utc(value) for value in window.swings["extreme_time"]
    ]
    assert list(trace.y) == [float(value) for value in window.swings["price"]]
    assert len(trace.x) == len(window.swings)


def test_swing_markers_use_correct_high_and_low_prices(window) -> None:
    figure = build_figure(window, FigureOptions(classes=CLASS_ORDER))
    marker_traces = [item for item in figure.data if item.name.endswith((" high", " low"))]
    assert marker_traces
    plotted: list[tuple[str, str, str, float]] = []
    for trace in marker_traces:
        classification = trace.name.split(" ")[0]
        swing = "HIGH" if trace.name.endswith("high") else "LOW"
        for x, y in zip(trace.x, trace.y):
            plotted.append(
                (_naive_utc(x).isoformat(), swing, classification, float(y))
            )
    expected = [
        (
            _naive_utc(row.extreme_time).isoformat(),
            str(row.swing),
            str(row.classification),
            float(row.price),
        )
        for row in window.swings.itertuples(index=False)
    ]
    assert sorted(plotted) == sorted(expected)


def test_confirmation_markers_use_confirmation_times_and_closes(window) -> None:
    figure = build_figure(window)
    trace = next(item for item in figure.data if item.name == "Confirmation bar")
    assert [_naive_utc(value) for value in trace.x] == [
        _naive_utc(value) for value in window.events["confirm_time"]
    ]
    assert list(trace.y) == [float(value) for value in window.events["confirm_close"]]


def test_classification_filter_affects_markers_and_table(window) -> None:
    selected = ("HH", "HL")
    filtered = filter_classes(window.swings, selected)
    assert set(filtered["classification"]).issubset(set(selected))
    assert len(filtered) > 0

    records = build_table_records(window, selected)
    assert records
    assert {record["classification"] for record in records}.issubset(set(selected))
    assert all(record["swing"] in {"HIGH", "LOW"} for record in records)
    assert build_table_records(window, ()) == []

    figure = build_figure(window, FigureOptions(classes=selected))
    marker_traces = [item for item in figure.data if item.name.endswith((" high", " low"))]
    assert marker_traces
    for trace in marker_traces:
        assert trace.name.split(" ")[0] in selected


def test_table_records_match_confirmed_events(window) -> None:
    records = build_table_records(window, CLASS_ORDER)
    assert len(records) == len(window.events)
    extreme_times = [record["extreme_time"] for record in records]
    assert extreme_times == sorted(extreme_times)
    for record in records:
        assert record["classification"] in CLASS_ORDER
        assert record["swing"] in {"HIGH", "LOW"}
        assert pd.Timestamp(record["extreme_time"]) <= pd.Timestamp(record["confirm_time"])
        assert int(record["delay_bars"]) >= 0


def test_unclassified_swing_is_rendered_without_a_category_label(store) -> None:
    first = store.query_last_n(500, end=store.available_start + pd.Timedelta(hours=12))
    assert first.event_count >= 2
    classes = set(first.events["classification"])
    assert "UNCLASSIFIED" in classes
    records = build_table_records(first)
    assert any(record["classification"] == "UNCLASSIFIED" for record in records)


# --------------------------------------------------------------------------- #
# trend, hover and overlays
# --------------------------------------------------------------------------- #
def test_trend_strip_uses_the_published_trend_per_candle(window) -> None:
    figure = build_figure(window)
    trace = next(item for item in figure.data if item.name == "Trend (per candle)")
    trend = (
        window.candles["trend"]
        .astype(object)
        .fillna("UNDETERMINED")
        .astype(str)
        .str.upper()
    )
    expected_y = [TREND_Y[value] for value in trend]
    expected_colors = [TREND_COLORS[value] for value in trend]
    assert [_naive_utc(value) for value in trace.x] == [
        _naive_utc(value) for value in window.candles["timestamp"]
    ]
    assert list(trace.y) == expected_y
    assert list(trace.marker.color) == expected_colors


def test_trend_runs_cover_the_window_without_lookahead(window) -> None:
    runs = compute_trend_runs(window.candles)
    assert len(runs) == len(window.trend_runs)
    assert int(runs["bars"].sum()) == window.bar_count
    for row in runs.itertuples(index=False):
        part = window.candles.loc[
            (window.candles["timestamp"] >= row.start)
            & (window.candles["timestamp"] <= row.end),
            "trend",
        ]
        assert len(part) == int(row.bars)
        assert set(part.astype(str).str.upper()) == {row.trend}


def test_hover_text_contains_all_required_fields(window) -> None:
    figure = build_figure(window)
    candle_trace = next(item for item in figure.data if item.name == "M5 OHLC")
    sample = next(
        text
        for text, row in zip(candle_trace.hovertext, window.candles.itertuples(index=False))
        if not pd.isna(row.swing_type)
    )
    for token in ("ATR(14)", "Swing", "extreme", "confirmed", "delay", "Trend", "Quality"):
        assert token in sample

    swing_trace = next(item for item in figure.data if item.name.endswith(" high"))
    swing_sample = swing_trace.hovertext[0]
    for token in ("Extreme", "Confirmation", "Delay", "Trend", "Session", "ATR"):
        assert token in swing_sample


def test_gap_window_highlights_gaps(store) -> None:
    gaps = store.gaps.copy()
    gaps["from"] = pd.to_datetime(gaps["from"], utc=True)
    gaps["to"] = pd.to_datetime(gaps["to"], utc=True)
    biggest = gaps.sort_values("gap_minutes", ascending=False).iloc[0]
    window = store.query_window(
        biggest["from"] - pd.Timedelta(days=2),
        biggest["to"] + pd.Timedelta(days=2),
    )
    assert len(window.gaps) >= 1
    assert window.candles["gap_after"].sum() >= 1
    figure = build_figure(window)
    assert len(figure.layout.shapes) >= 1
    assert any(item.name == "First bar after gap" for item in figure.data)


def test_flagged_and_abnormal_candles_are_marked(store) -> None:
    flagged = pd.read_parquet(store.paths.flagged)
    first_flag = pd.to_datetime(flagged["timestamp"], utc=True).iloc[0]
    flag_window = store.query_last_n(500, end=first_flag)
    assert bool(flag_window.candles["flagged"].iloc[-1])
    flag_figure = build_figure(flag_window)
    assert any(item.name == "Flagged candle" for item in flag_figure.data)

    abnormal = pd.read_csv(store.paths.abnormal)
    first_abnormal = pd.to_datetime(abnormal["timestamp"], utc=True).iloc[0]
    abnormal_window = store.query_last_n(500, end=first_abnormal)
    assert bool(abnormal_window.candles["abnormal"].iloc[-1])
    abnormal_figure = build_figure(abnormal_window)
    assert any(item.name == "Abnormal range" for item in abnormal_figure.data)


def test_all_overlay_switches_can_be_disabled(window) -> None:
    figure = build_figure(
        window,
        FigureOptions(
            show_candles=False,
            show_swings=False,
            show_confirmations=False,
            show_zigzag=False,
            show_trend=False,
            show_atr=False,
            show_trigger=False,
            show_gaps=False,
            show_flags=False,
        ),
    )
    assert len(figure.data) == 0


def test_trigger_overlay_can_be_enabled(window) -> None:
    figure = build_figure(window, FigureOptions(show_trigger=True))
    trace = next(item for item in figure.data if item.name == "Next reversal trigger")
    assert list(trace.y) == [
        None if pd.isna(value) else float(value)
        for value in window.candles["next_reversal_trigger"]
    ]


# --------------------------------------------------------------------------- #
# read-only guarantee and app smoke test
# --------------------------------------------------------------------------- #
def test_queries_do_not_modify_the_datasets(store) -> None:
    enriched_before = _sha256(store.paths.enriched)
    swings_before = _sha256(store.paths.swings)

    window = store.query_last_n(500)
    build_figure(window)
    build_table_records(window)
    filter_classes(window.swings, ("HH", "LL"))
    _ = store.source_candle(window.events.iloc[0]["extreme_time"])

    assert _sha256(store.paths.enriched) == enriched_before
    assert _sha256(store.paths.swings) == swings_before


def test_app_layout_and_callback_are_created(store) -> None:
    pytest.importorskip("dash")
    from bonzo.visualization.app import create_app

    app = create_app(store, initial_last=100)
    assert app.layout is not None
    assert len(app.callback_map) == 1
    rendered = str(app.layout)
    assert "chart" in rendered
    assert "swing-table" in rendered


CALLBACK_OUTPUTS = [
    {"id": "chart", "property": "figure"},
    {"id": "start-input", "property": "value"},
    {"id": "end-input", "property": "value"},
    {"id": "swing-table", "property": "data"},
    {"id": "status", "property": "children"},
    {"id": "mode", "property": "value"},
    {"id": "count-input", "property": "value"},
    {"id": "overlay-toggles", "property": "value"},
    {"id": "class-filter", "property": "value"},
]


def _callback_response(app, *, triggered: str, inputs: dict, state: dict):
    payload = {
        "output": ".." + "...".join(
            f"{item['id']}.{item['property']}" for item in CALLBACK_OUTPUTS
        ) + "..",
        "outputs": CALLBACK_OUTPUTS,
        "inputs": [
            {"id": "apply", "property": "n_clicks", "value": inputs.get("apply", 0)},
            {"id": "reset", "property": "n_clicks", "value": inputs.get("reset", 0)},
        ],
        "changedPropIds": [f"{triggered}.n_clicks"],
        "state": [
            {"id": key, "property": "value", "value": value}
            for key, value in state.items()
        ],
    }
    response = app.server.test_client().post("/_dash-update-component", json=payload)
    assert response.status_code == 200
    return response.get_json()["response"]


def test_reset_restores_the_default_view_and_all_controls(store) -> None:
    pytest.importorskip("dash")
    from bonzo.visualization.app import CLASS_ORDER as APP_CLASSES
    from bonzo.visualization.app import DEFAULT_OVERLAYS, create_app

    app = create_app(store, initial_last=100)
    result = _callback_response(
        app,
        triggered="reset",
        inputs={"reset": 1},
        state={
            "mode": "range",
            "start-input": "2024-01-01 00:00",
            "end-input": "2024-01-02 00:00",
            "count-input": 100,
            "overlay-toggles": [],
            "class-filter": [],
        },
    )

    assert result["mode"]["value"] == "last"
    assert result["count-input"]["value"] == 500
    assert result["overlay-toggles"]["value"] == list(DEFAULT_OVERLAYS)
    assert result["class-filter"]["value"] == list(APP_CLASSES)
    assert result["chart"]["figure"]["layout"]["title"]["text"].endswith("500 candles")
    assert result["end-input"]["value"] == store.available_end.strftime("%Y-%m-%d %H:%M")
    assert pd.Timestamp(result["start-input"]["value"], tz="UTC") < pd.Timestamp(
        result["end-input"]["value"], tz="UTC"
    )
    assert len(result["swing-table"]["data"]) > 0
    assert any(
        trace.get("name") == "Next reversal trigger"
        for trace in result["chart"]["figure"]["data"]
    )


def test_range_apply_uses_the_requested_window_and_class_filter(store) -> None:
    pytest.importorskip("dash")
    from bonzo.visualization.app import DEFAULT_OVERLAYS, create_app

    app = create_app(store, initial_last=100)
    start = "2024-10-08 08:00"
    end = "2024-10-10 20:00"
    result = _callback_response(
        app,
        triggered="apply",
        inputs={"apply": 1},
        state={
            "mode": "range",
            "start-input": start,
            "end-input": end,
            "count-input": 500,
            "overlay-toggles": list(DEFAULT_OVERLAYS),
            "class-filter": ["HH", "HL"],
        },
    )

    assert result["start-input"]["value"] == start
    assert result["end-input"]["value"] == end
    title = result["chart"]["figure"]["layout"]["title"]["text"]
    assert start in title and end in title
    records = result["swing-table"]["data"]
    assert records
    assert {record["classification"] for record in records}.issubset({"HH", "HL"})
    marker_names = {
        trace.get("name")
        for trace in result["chart"]["figure"]["data"]
        if str(trace.get("name", "")).endswith((" high", " low"))
    }
    assert marker_names
    assert marker_names.issubset({"HH high", "HL low"})
