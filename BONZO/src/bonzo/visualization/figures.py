"""Plotly figure builders for manual market-structure inspection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .data import CLASS_ORDER, ChartWindow, TREND_ORDER, filter_classes

CLASS_COLORS: dict[str, str] = {
    "HH": "#0b8043",
    "HL": "#1a73e8",
    "LH": "#e8710a",
    "LL": "#c5221f",
    "EQH": "#607d8b",
    "EQL": "#90a4ae",
    "UNCLASSIFIED": "#111111",
}

TREND_COLORS: dict[str, str] = {
    "BULLISH": "#26a69a",
    "BEARISH": "#ef5350",
    "TRANSITIONAL": "#ffb74d",
    "UNDETERMINED": "#90a4ae",
}

TREND_Y: dict[str, float] = {
    "UNDETERMINED": 0.0,
    "BEARISH": 1.0,
    "TRANSITIONAL": 2.0,
    "BULLISH": 3.0,
}

PLOTLY_CONFIG: dict[str, object] = {
    "scrollZoom": True,
    "displaylogo": False,
    "responsive": True,
    "modeBarButtonsToRemove": ["lasso2d", "select2d"],
    "toImageButtonOptions": {
        "format": "png",
        "filename": "bonzo_market_structure",
        "scale": 2,
    },
}

TABLE_COLUMNS: tuple[dict[str, str], ...] = (
    {"name": "Swing", "id": "swing"},
    {"name": "Class", "id": "classification"},
    {"name": "Price", "id": "price"},
    {"name": "Extreme (UTC)", "id": "extreme_time"},
    {"name": "Confirmed (UTC)", "id": "confirm_time"},
    {"name": "Delay bars", "id": "delay_bars"},
    {"name": "Delay min", "id": "delay_minutes"},
    {"name": "Trend", "id": "trend"},
    {"name": "Session", "id": "session"},
    {"name": "ATR @ confirm", "id": "atr"},
    {"name": "Flags", "id": "flags"},
)


@dataclass(frozen=True)
class FigureOptions:
    show_candles: bool = True
    show_swings: bool = True
    show_confirmations: bool = True
    show_zigzag: bool = True
    show_trend: bool = True
    show_atr: bool = True
    show_trigger: bool = False
    show_gaps: bool = True
    show_flags: bool = True
    classes: tuple[str, ...] = CLASS_ORDER


def _fmt_ts(value: object) -> str:
    if value is None or pd.isna(value):
        return "—"
    return pd.Timestamp(value).isoformat()


def _fmt_float(value: object, digits: int = 3) -> str:
    if value is None or pd.isna(value):
        return "—"
    return f"{float(value):.{digits}f}"


def _fmt_delay(bars: object, minutes: object) -> str:
    if bars is None or pd.isna(bars):
        return "—"
    bars_text = f"{int(bars)} bars"
    if minutes is None or pd.isna(minutes):
        return bars_text
    return f"{bars_text} / {float(minutes):.1f} min"


def _class_of(value: object) -> str:
    if value is None or pd.isna(value):
        return "UNCLASSIFIED"
    text = str(value).strip().upper()
    return text if text else "UNCLASSIFIED"


def _flag_text(parts: Iterable[str]) -> str:
    values = [part for part in parts if part]
    return "; ".join(values) if values else "—"


def _candle_hover_text(window: ChartWindow) -> list[str]:
    output: list[str] = []
    for row in window.candles.itertuples(index=False):
        atr = _fmt_float(row.atr_14, 4)
        trend = str(row.trend)
        swing = "—"
        if not pd.isna(row.swing_type):
            swing = f"{row.swing_type} {_class_of(row.swing_class)}"
            swing += (
                f"<br>  extreme {_fmt_ts(row.swing_extreme_time)}"
                f"<br>  confirmed {_fmt_ts(row.swing_confirm_time)}"
                f"<br>  delay {_fmt_delay(row.swing_delay_bars, row.swing_delay_minutes)}"
            )
        gap_bits: list[str] = []
        if bool(row.gap_before):
            gap_bits.append("gap starts after this bar")
        if bool(row.gap_after):
            gap_bits.append(
                f"first bar after {float(row.gap_after_minutes):.0f}-minute gap"
            )
        quality = _flag_text(
            [
                str(row.flags) if not pd.isna(row.flags) else "",
                "abnormal range" if bool(row.abnormal) else "",
                *gap_bits,
            ]
        )
        output.append(
            f"<b>{_fmt_ts(row.timestamp)}</b>"
            f"<br>O {float(row.open):.3f}  H {float(row.high):.3f}"
            f"<br>L {float(row.low):.3f}  C {float(row.close):.3f}"
            f"<br>Volume {float(row.volume):.3f}"
            f"<br>ATR(14) {atr}"
            f"<br>Trend {trend}"
            f"<br>Swing {swing}"
            f"<br>Quality {quality}"
            "<extra></extra>"
        )
    return output


def _swing_hover_text(frame: pd.DataFrame) -> list[str]:
    output: list[str] = []
    for row in frame.itertuples(index=False):
        extra = " — context (confirmed before window)" if bool(row.is_context) else ""
        flags = _flag_text(
            [
                str(row.extreme_flags) if not pd.isna(row.extreme_flags) else "",
                str(row.confirm_flags) if not pd.isna(row.confirm_flags) else "",
                "abnormal at extreme" if bool(row.extreme_abnormal) else "",
                "abnormal at confirmation" if bool(row.confirm_abnormal) else "",
                "gap at extreme" if bool(row.extreme_gap_before or row.extreme_gap_after) else "",
                "gap at confirmation"
                if bool(row.confirm_gap_before or row.confirm_gap_after)
                else "",
            ]
        )
        output.append(
            f"<b>{row.classification} {row.swing}</b>{extra}"
            f"<br>Price {float(row.price):.3f}"
            f"<br>Extreme {_fmt_ts(row.extreme_time)}"
            f"<br>Confirmation {_fmt_ts(row.confirm_time)}"
            f"<br>Delay {_fmt_delay(row.bars_extreme_to_confirm, row.delay_minutes)}"
            f"<br>Trend at confirmation {row.trend}"
            f"<br>Session {row.confirm_session}"
            f"<br>ATR at confirmation {_fmt_float(row.atr_at_confirmation, 4)}"
            f"<br>Flags {flags}"
            "<extra></extra>"
        )
    return output


def _confirmation_hover_text(frame: pd.DataFrame) -> list[str]:
    output: list[str] = []
    for row in frame.itertuples(index=False):
        output.append(
            f"<b>Confirmation of {row.classification} {row.swing}</b>"
            f"<br>Extreme {_fmt_ts(row.extreme_time)}"
            f"<br>Confirmed {_fmt_ts(row.confirm_time)}"
            f"<br>Delay {_fmt_delay(row.bars_extreme_to_confirm, row.delay_minutes)}"
            f"<br>Confirm close {_fmt_float(row.confirm_close, 3)}"
            "<extra></extra>"
        )
    return output


def _marker_customdata(frame: pd.DataFrame) -> list[tuple[object, ...]]:
    return [
        (
            row.swing,
            row.classification,
            float(row.price),
            _fmt_ts(row.extreme_time),
            _fmt_ts(row.confirm_time),
            int(row.bars_extreme_to_confirm),
            float(row.delay_minutes),
            str(row.trend),
            str(row.confirm_session),
            float(row.atr_at_confirmation)
            if not pd.isna(row.atr_at_confirmation)
            else None,
            str(row.is_context),
        )
        for row in frame.itertuples(index=False)
    ]


def _gap_marker_hover(window: ChartWindow) -> tuple[pd.DataFrame, list[str]]:
    frame = window.candles.loc[window.candles["gap_after"]].copy()
    if frame.empty:
        return frame, []
    text: list[str] = []
    for row in frame.itertuples(index=False):
        text.append(
            f"<b>First bar after a gap</b>"
            f"<br>{_fmt_ts(row.timestamp)}"
            f"<br>Gap length {float(row.gap_after_minutes):.0f} minutes"
            "<extra></extra>"
        )
    return frame, text


def _flag_marker_hover(frame: pd.DataFrame, kind: str) -> list[str]:
    text: list[str] = []
    for row in frame.itertuples(index=False):
        detail = str(row.flags) if kind == "flagged" and not pd.isna(row.flags) else kind
        text.append(
            f"<b>{_fmt_ts(row.timestamp)}</b>"
            f"<br>{detail}"
            f"<br>O {float(row.open):.3f} H {float(row.high):.3f}"
            f"<br>L {float(row.low):.3f} C {float(row.close):.3f}"
            "<extra></extra>"
        )
    return text


def _empty_figure(message: str, height: int = 520) -> go.Figure:
    figure = go.Figure()
    figure.add_annotation(
        text=message,
        x=0.5,
        y=0.5,
        xref="paper",
        yref="paper",
        showarrow=False,
        font=dict(size=15, color="#546e7a"),
    )
    figure.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=40, r=30, t=50, b=40),
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
    )
    return figure


def build_figure(
    window: ChartWindow,
    options: FigureOptions = FigureOptions(),
    title: str | None = None,
) -> go.Figure:
    """Build an interactive candlestick/structure figure for one window.

    The x axis is fixed to the requested window.  Swings are the events whose
    confirmation timestamp lies inside the window; one already-confirmed swing
    from before the window is included as a zigzag anchor.  No event confirmed
    after the window end is drawn, so the chart never leaks future structure.
    """

    if window.candles.empty:
        return _empty_figure("No candles in the selected window")

    if title is None:
        title = (
            f"XAUUSD M5 · {window.start:%Y-%m-%d %H:%M} → "
            f"{window.end:%Y-%m-%d %H:%M} UTC · {window.bar_count:,} candles"
        )

    row_specs: list[tuple[str, float]] = [("price", 0.62)]
    if options.show_trend:
        row_specs.append(("trend", 0.10))
    if options.show_atr:
        row_specs.append(("atr", 0.28))
    total_weight = sum(weight for _, weight in row_specs)
    row_heights = [weight / total_weight for _, weight in row_specs]
    row_for = {name: index + 1 for index, (name, _) in enumerate(row_specs)}
    price_row = row_for["price"]

    subplot_titles = [""]
    if options.show_trend:
        subplot_titles.append("Trend published at each candle")
    if options.show_atr:
        subplot_titles.append("ATR(14) and 1.5× reversal distance (USD)")

    figure = make_subplots(
        rows=len(row_specs),
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.035 if len(row_specs) > 1 else 0.0,
        row_heights=row_heights,
        subplot_titles=subplot_titles,
    )

    candles = window.candles
    selected_swings = window.filtered_swings(options.classes)
    selected_events = window.filtered_events(options.classes)

    if options.show_candles:
        figure.add_trace(
            go.Candlestick(
                x=candles["timestamp"],
                open=candles["open"],
                high=candles["high"],
                low=candles["low"],
                close=candles["close"],
                name="M5 OHLC",
                increasing_line_color="#26a69a",
                increasing_fillcolor="#26a69a",
                decreasing_line_color="#ef5350",
                decreasing_fillcolor="#ef5350",
                hovertext=_candle_hover_text(window),
                hoverinfo="text",
            ),
            row=price_row,
            col=1,
        )

    if options.show_zigzag and len(window.swings) >= 2:
        figure.add_trace(
            go.Scatter(
                x=window.swings["extreme_time"],
                y=window.swings["price"],
                mode="lines",
                line=dict(color="#546e7a", width=1.4),
                name="Swing path",
                hoverinfo="skip",
            ),
            row=price_row,
            col=1,
        )

    if options.show_swings and not selected_swings.empty:
        for swing_type in ("HIGH", "LOW"):
            for classification in CLASS_ORDER:
                part = selected_swings.loc[
                    (selected_swings["swing"] == swing_type)
                    & (selected_swings["classification"] == classification)
                ]
                if part.empty:
                    continue
                is_high = swing_type == "HIGH"
                figure.add_trace(
                    go.Scatter(
                        x=part["extreme_time"],
                        y=part["price"],
                        mode="markers+text",
                        name=f"{classification} {'high' if is_high else 'low'}",
                        text=part["classification"],
                        textposition="top center" if is_high else "bottom center",
                        textfont=dict(
                            size=10,
                            color=CLASS_COLORS[classification],
                            family="Segoe UI, sans-serif",
                        ),
                        marker=dict(
                            symbol="triangle-up" if is_high else "triangle-down",
                            size=11,
                            color=CLASS_COLORS[classification],
                            line=dict(color="white", width=1),
                        ),
                        hovertext=_swing_hover_text(part),
                        hoverinfo="text",
                        customdata=_marker_customdata(part),
                        legendgroup=classification,
                    ),
                    row=price_row,
                    col=1,
                )

    if options.show_confirmations and not selected_events.empty:
        connector_x: list[object] = []
        connector_y: list[object] = []
        for row in selected_events.itertuples(index=False):
            connector_x.extend([row.extreme_time, row.confirm_time, None])
            connector_y.extend([float(row.price), float(row.confirm_close), None])
        figure.add_trace(
            go.Scatter(
                x=connector_x,
                y=connector_y,
                mode="lines",
                line=dict(color="rgba(96,125,139,0.55)", width=1, dash="dot"),
                name="Extreme → confirmation",
                hoverinfo="skip",
                showlegend=True,
            ),
            row=price_row,
            col=1,
        )
        figure.add_trace(
            go.Scatter(
                x=selected_events["confirm_time"],
                y=selected_events["confirm_close"],
                mode="markers",
                name="Confirmation bar",
                marker=dict(
                    symbol="diamond",
                    size=7,
                    color=[CLASS_COLORS[_class_of(value)] for value in selected_events["classification"]],
                    line=dict(color="white", width=1),
                ),
                hovertext=_confirmation_hover_text(selected_events),
                hoverinfo="text",
                customdata=_marker_customdata(selected_events),
            ),
            row=price_row,
            col=1,
        )

    if options.show_trigger:
        figure.add_trace(
            go.Scatter(
                x=candles["timestamp"],
                y=candles["next_reversal_trigger"],
                mode="lines",
                line=dict(color="#f57c00", width=1, dash="dot"),
                name="Next reversal trigger",
                hovertemplate="%{x|%Y-%m-%d %H:%M} UTC<br>Trigger %{y:.3f}<extra></extra>",
            ),
            row=price_row,
            col=1,
        )

    if options.show_trend:
        trend = candles["trend"].astype(object).fillna("UNDETERMINED").astype(str).str.upper()
        trend_y = trend.map(TREND_Y).fillna(TREND_Y["UNDETERMINED"])
        trend_hover = [
            f"<b>{_fmt_ts(timestamp)}</b><br>Trend {value}"
            f"<br>Transition bar {bool(is_transition)}<extra></extra>"
            for timestamp, value, is_transition in zip(
                candles["timestamp"], trend, candles["trend_transition"]
            )
        ]
        figure.add_trace(
            go.Scatter(
                x=candles["timestamp"],
                y=trend_y,
                mode="markers",
                name="Trend (per candle)",
                marker=dict(
                    symbol="square",
                    size=7,
                    color=[TREND_COLORS.get(value, TREND_COLORS["UNDETERMINED"]) for value in trend],
                    line=dict(width=0),
                ),
                hovertext=trend_hover,
                hoverinfo="text",
            ),
            row=row_for["trend"],
            col=1,
        )
        figure.update_yaxes(
            tickmode="array",
            tickvals=[TREND_Y[name] for name in TREND_ORDER],
            ticktext=list(TREND_ORDER),
            range=[-0.5, 3.5],
            showgrid=False,
            row=row_for["trend"],
            col=1,
        )

    if options.show_atr:
        figure.add_trace(
            go.Scatter(
                x=candles["timestamp"],
                y=candles["atr_14"],
                mode="lines",
                name="ATR(14)",
                line=dict(color="#7b1fa2", width=1.4),
                hovertemplate="%{x|%Y-%m-%d %H:%M} UTC<br>ATR %{y:.4f}<extra></extra>",
            ),
            row=row_for["atr"],
            col=1,
        )
        figure.add_trace(
            go.Scatter(
                x=candles["timestamp"],
                y=1.5 * candles["atr_14"],
                mode="lines",
                name="1.5× ATR",
                line=dict(color="#ab47bc", width=1, dash="dash"),
                hovertemplate="%{x|%Y-%m-%d %H:%M} UTC<br>1.5×ATR %{y:.4f}<extra></extra>",
            ),
            row=row_for["atr"],
            col=1,
        )
        figure.update_yaxes(
            title_text="USD",
            tickformat=".2f",
            showgrid=True,
            gridcolor="#eceff1",
            row=row_for["atr"],
            col=1,
        )

    if options.show_gaps:
        for _, gap in window.gaps.iterrows():
            gap_end = gap["to"]
            if gap_end <= gap["from"]:
                gap_end = gap["from"] + pd.Timedelta(minutes=5)
            figure.add_vrect(
                x0=gap["from"],
                x1=gap_end,
                fillcolor="rgba(229,57,53,0.10)",
                line_width=0,
                layer="below",
                row=price_row,
                col=1,
            )
        gap_frame, gap_hover = _gap_marker_hover(window)
        if not gap_frame.empty:
            offset = (gap_frame["high"] - gap_frame["low"]).fillna(0.0) + gap_frame[
                "atr_14"
            ].fillna(0.0) * 0.15
            figure.add_trace(
                go.Scatter(
                    x=gap_frame["timestamp"],
                    y=gap_frame["high"] + offset,
                    mode="markers",
                    name="First bar after gap",
                    marker=dict(symbol="line-ns-open", size=10, color="#e53935"),
                    hovertext=gap_hover,
                    hoverinfo="text",
                ),
                row=price_row,
                col=1,
            )

    if options.show_flags:
        flagged = candles.loc[candles["flagged"]].copy()
        if not flagged.empty:
            offset = (flagged["high"] - flagged["low"]).fillna(0.0) + flagged[
                "atr_14"
            ].fillna(0.0) * 0.2
            figure.add_trace(
                go.Scatter(
                    x=flagged["timestamp"],
                    y=flagged["high"] + offset,
                    mode="markers",
                    name="Flagged candle",
                    marker=dict(symbol="x", size=8, color="#f57c00"),
                    hovertext=_flag_marker_hover(flagged, "flagged"),
                    hoverinfo="text",
                ),
                row=price_row,
                col=1,
            )
        abnormal = candles.loc[candles["abnormal"]].copy()
        if not abnormal.empty:
            offset = (abnormal["high"] - abnormal["low"]).fillna(0.0) + abnormal[
                "atr_14"
            ].fillna(0.0) * 0.2
            figure.add_trace(
                go.Scatter(
                    x=abnormal["timestamp"],
                    y=abnormal["low"] - offset,
                    mode="markers",
                    name="Abnormal range",
                    marker=dict(symbol="square", size=8, color="#8e24aa"),
                    hovertext=_flag_marker_hover(abnormal, "abnormal range"),
                    hoverinfo="text",
                ),
                row=price_row,
                col=1,
            )

    figure.update_layout(
        template="plotly_white",
        title=dict(
            text=title,
            x=0.01,
            xanchor="left",
            font=dict(size=18, color="#263238"),
        ),
        height=640 + (120 if options.show_trend else 0) + (190 if options.show_atr else 0),
        margin=dict(l=62, r=28, t=92, b=55),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.015,
            x=0,
            font=dict(size=10),
            bgcolor="rgba(255,255,255,0.7)",
        ),
        hovermode="closest",
        xaxis_rangeslider_visible=False,
        paper_bgcolor="white",
        plot_bgcolor="white",
    )
    figure.update_xaxes(
        showgrid=False,
        showspikes=True,
        spikemode="across",
        spikethickness=1,
        spikecolor="#78909c",
        spikedash="dot",
        tickformat="%Y-%m-%d %H:%M",
        range=[window.start, window.end],
    )
    figure.update_yaxes(
        title_text="Price (USD)" if price_row == 1 else None,
        tickformat=".2f",
        showgrid=True,
        gridcolor="#eceff1",
        row=price_row,
        col=1,
    )
    return figure


def build_table_records(
    window: ChartWindow,
    classes: Iterable[str] = CLASS_ORDER,
) -> list[dict[str, object]]:
    """Return table rows for confirmed swings inside the window."""

    frame = filter_classes(window.events, classes)
    if frame.empty:
        return []
    frame = frame.sort_values(
        ["extreme_index", "confirm_index"], kind="stable"
    ).reset_index(drop=True)
    records: list[dict[str, object]] = []
    for row in frame.itertuples(index=False):
        flags = _flag_text(
            [
                str(row.extreme_flags) if not pd.isna(row.extreme_flags) else "",
                str(row.confirm_flags) if not pd.isna(row.confirm_flags) else "",
                "abnormal" if bool(row.extreme_abnormal or row.confirm_abnormal) else "",
                "gap" if bool(
                    row.extreme_gap_before
                    or row.extreme_gap_after
                    or row.confirm_gap_before
                    or row.confirm_gap_after
                ) else "",
            ]
        )
        records.append(
            {
                "swing": str(row.swing),
                "classification": str(row.classification),
                "price": f"{float(row.price):.3f}",
                "extreme_time": _fmt_ts(row.extreme_time),
                "confirm_time": _fmt_ts(row.confirm_time),
                "delay_bars": int(row.bars_extreme_to_confirm),
                "delay_minutes": f"{float(row.delay_minutes):.1f}",
                "trend": str(row.trend),
                "session": str(row.confirm_session),
                "atr": _fmt_float(row.atr_at_confirmation, 4),
                "flags": flags,
            }
        )
    return records
