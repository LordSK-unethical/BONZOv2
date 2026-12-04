"""Plotly figure builders for the independent 2L/2R pivot visualizer."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .data import BAR, PivotChartWindow, trend_colors

PLOTLY_CONFIG = {
    "displaylogo": False,
    "scrollZoom": True,
    "modeBarButtonsToRemove": ["lasso2d", "select2d"],
}

HIGH_COLOR = "#c62828"
LOW_COLOR = "#2e7d32"
CONFIRM_COLOR = "#1565c0"
ZIGZAG_COLOR = "#455a64"
QUALITY_COLOR = "#6a1b9a"
DROP_COLOR = "#9e9e9e"


@dataclass(frozen=True)
class FigureOptions:
    show_highs: bool = True
    show_lows: bool = True
    show_labels: bool = True
    show_zigzag: bool = True
    show_trend: bool = True
    show_confirmations: bool = True
    show_quality: bool = True


def _pivot_customdata(frame: pd.DataFrame) -> list[list[object]]:
    rows: list[list[object]] = []
    for row in frame.itertuples(index=False):
        classification = str(getattr(row, "classification", "") or "")
        sequence = getattr(row, "structural_sequence", None)
        sequence_text = "—" if pd.isna(sequence) else str(int(sequence))
        drop = str(getattr(row, "drop_reason", "") or "")
        trend_text = str(getattr(row, "trend", "") or "") or "—"
        flags = []
        if bool(getattr(row, "dual_pivot", False)):
            flags.append("dual_pivot")
        if not bool(getattr(row, "accepted", False)):
            flags.append(drop or "not_in_structure")
        if not bool(getattr(row, "strict_conditions_satisfied", True)):
            flags.append("strict_conditions_failed")
        if not bool(getattr(row, "window_all_valid", True)):
            flags.append("invalid_window")
        rows.append(
            [
                str(row.pivot_type),
                classification or "UNCLASSIFIED",
                float(row.pivot_price),
                pd.Timestamp(row.pivot_time).isoformat(),
                pd.Timestamp(row.confirm_time).isoformat(),
                int(row.confirmation_delay_bars),
                float(row.confirmation_delay_minutes),
                sequence_text,
                trend_text,
                "; ".join(flags) if flags else "clean",
                int(row.raw_id),
            ]
        )
    return rows


HOVER_TEMPLATE = (
    "<b>%{customdata[0]} pivot</b><br>"
    "Class: <b>%{customdata[1]}</b><br>"
    "Price: %{customdata[2]:.5f}<br>"
    "Extreme time: %{customdata[3]}<br>"
    "Confirmed at: %{customdata[4]}<br>"
    "Right-side confirmation bars: %{customdata[5]} "
    "(%{customdata[6]:.1f} min)<br>"
    "Structural sequence: %{customdata[7]}<br>"
    "Trend: %{customdata[8]}<br>"
    "Quality: %{customdata[9]}<br>"
    "raw_id: %{customdata[10]}"
    "<extra></extra>"
)


def _add_trend_background(
    figure: go.Figure, window: PivotChartWindow, options: FigureOptions
) -> None:
    if not options.show_trend or window.trend_runs.empty:
        return
    colors = trend_colors()
    for run in window.trend_runs.itertuples(index=False):
        if run.trend == "UNDETERMINED":
            continue
        figure.add_vrect(
            x0=run.start,
            x1=run.end_exclusive,
            fillcolor=colors.get(run.trend, "rgba(0,0,0,0.03)"),
            line_width=0,
            layer="below",
            row=1,
            col=1,
        )


def _add_gaps(
    figure: go.Figure, window: PivotChartWindow, options: FigureOptions
) -> None:
    if not options.show_quality or window.gaps.empty:
        return
    for _, gap in window.gaps.iterrows():
        if gap["from"] < window.start or gap["from"] > window.end:
            continue
        figure.add_vline(
            x=gap["from"],
            line_width=1,
            line_dash="dot",
            line_color="#fb8c00",
            row=1,
            col=1,
        )
    if len(window.gaps):
        first = window.gaps.iloc[0]
        figure.add_annotation(
            x=first["from"],
            y=1.0,
            xref="x",
            yref="paper",
            text=f"gap {first['gap_minutes']:.0f}m",
            showarrow=False,
            yshift=8,
            font=dict(size=9, color="#ef6c00"),
        )


def _add_quality_markers(
    figure: go.Figure, window: PivotChartWindow, options: FigureOptions
) -> None:
    if not options.show_quality:
        return
    pivots = window.pivots
    if not pivots.empty:
        dropped = pivots.loc[(~pivots["accepted"]) & (~pivots["dual_pivot"])]
        if not dropped.empty:
            figure.add_trace(
                go.Scattergl(
                    x=dropped["pivot_time"],
                    y=dropped["pivot_price"],
                    mode="markers",
                    name="Dropped same-type candidate",
                    marker=dict(
                        symbol="circle-open",
                        size=6,
                        color=DROP_COLOR,
                        line=dict(width=1),
                    ),
                    customdata=_pivot_customdata(dropped),
                    hovertemplate=HOVER_TEMPLATE,
                ),
                row=1,
                col=1,
            )
        dual = pivots.loc[pivots["dual_pivot"]]
        if not dual.empty:
            figure.add_trace(
                go.Scattergl(
                    x=dual["pivot_time"],
                    y=dual["pivot_price"],
                    mode="markers",
                    name="Dual pivot (ambiguous, excluded)",
                    marker=dict(symbol="x", size=8, color=QUALITY_COLOR),
                    customdata=_pivot_customdata(dual),
                    hovertemplate=HOVER_TEMPLATE,
                ),
                row=1,
                col=1,
            )
    invalid = window.candles.loc[window.candles["invalid_ohlc"].astype(bool)]
    if not invalid.empty:
        figure.add_trace(
            go.Scattergl(
                x=invalid["timestamp"],
                y=invalid["high"],
                mode="markers",
                name="Invalid OHLC candle",
                marker=dict(symbol="square", size=8, color=QUALITY_COLOR),
                hovertemplate=(
                    "<b>Invalid OHLC</b><br>%{x}<br>"
                    "O %{customdata[0]:.5f} H %{customdata[1]:.5f} "
                    "L %{customdata[2]:.5f} C %{customdata[3]:.5f}"
                    "<extra></extra>"
                ),
                customdata=invalid[["open", "high", "low", "close"]].to_numpy(),
            ),
            row=1,
            col=1,
        )


def _add_candles(figure: go.Figure, window: PivotChartWindow) -> None:
    figure.add_trace(
        go.Candlestick(
            x=window.candles["timestamp"],
            open=window.candles["open"],
            high=window.candles["high"],
            low=window.candles["low"],
            close=window.candles["close"],
            name="M5 candles",
            increasing_line_color="#26a69a",
            decreasing_line_color="#ef5350",
            increasing_fillcolor="#26a69a",
            decreasing_fillcolor="#ef5350",
            whiskerwidth=0.4,
        ),
        row=1,
        col=1,
    )


def _add_pivots(
    figure: go.Figure, window: PivotChartWindow, options: FigureOptions
) -> None:
    pivots = window.pivots
    if pivots.empty:
        return
    accepted = pivots.loc[pivots["accepted"]]
    raw = pivots.loc[~pivots["accepted"]]

    for label, frame, pivot_type, colour, symbol, visible in (
        ("Accepted high pivots", accepted, "HIGH", HIGH_COLOR, "triangle-down", options.show_highs),
        ("Accepted low pivots", accepted, "LOW", LOW_COLOR, "triangle-up", options.show_lows),
        ("Raw high pivots", raw, "HIGH", HIGH_COLOR, "triangle-down-open", options.show_highs),
        ("Raw low pivots", raw, "LOW", LOW_COLOR, "triangle-up-open", options.show_lows),
    ):
        if not visible:
            continue
        subset = frame.loc[frame["pivot_type"] == pivot_type]
        if subset.empty:
            continue
        is_accepted = label.startswith("Accepted")
        figure.add_trace(
            go.Scattergl(
                x=subset["pivot_time"],
                y=subset["pivot_price"],
                mode="markers",
                name=label,
                marker=dict(
                    symbol=symbol,
                    size=11 if is_accepted else 7,
                    color=colour,
                    line=dict(width=1, color="white"),
                ),
                customdata=_pivot_customdata(subset),
                hovertemplate=HOVER_TEMPLATE,
            ),
            row=1,
            col=1,
        )

    if options.show_labels and not accepted.empty:
        for row in accepted.itertuples(index=False):
            classification = str(row.classification or "").strip()
            if not classification:
                continue
            high = str(row.pivot_type) == "HIGH"
            figure.add_annotation(
                x=pd.Timestamp(row.pivot_time),
                y=float(row.pivot_price),
                text=classification,
                showarrow=False,
                yshift=15 if high else -15,
                font=dict(
                    size=10,
                    color=HIGH_COLOR if high else LOW_COLOR,
                    family="Segoe UI, Arial",
                ),
                bgcolor="rgba(255,255,255,0.65)",
                borderpad=1,
                row=1,
                col=1,
            )


def _add_confirmations(
    figure: go.Figure, window: PivotChartWindow, options: FigureOptions
) -> None:
    if not options.show_confirmations:
        return
    pivots = window.pivots
    if pivots.empty:
        return
    accepted = pivots.loc[pivots["accepted"]]
    if not accepted.empty:
        figure.add_trace(
            go.Scattergl(
                x=accepted["confirm_time"],
                y=accepted["confirm_close"],
                mode="markers",
                name="Confirmation candle (accepted)",
                marker=dict(
                    symbol="diamond-open",
                    size=8,
                    color=CONFIRM_COLOR,
                    line=dict(width=1.5),
                ),
                customdata=_pivot_customdata(accepted),
                hovertemplate=(
                    "<b>Pivot confirmed</b><br>"
                    "Extreme: %{customdata[3]}<br>"
                    "Confirmation time: %{customdata[4]}<br>"
                    "Confirmation close: %{y:.5f}<br>"
                    "Right-side bars: %{customdata[5]}<br>"
                    "Class: %{customdata[1]}<br>"
                    "Sequence: %{customdata[7]}"
                    "<extra></extra>"
                ),
            ),
            row=1,
            col=1,
        )


def _add_zigzag(
    figure: go.Figure, window: PivotChartWindow, options: FigureOptions
) -> None:
    if not options.show_zigzag:
        return
    structural = window.structural
    if structural.empty or len(structural) < 2:
        return
    figure.add_trace(
        go.Scatter(
            x=structural["pivot_time"],
            y=structural["pivot_price"],
            mode="lines",
            name="Structural zigzag",
            line=dict(color=ZIGZAG_COLOR, width=1.6),
            hoverinfo="skip",
            opacity=0.85,
        ),
        row=1,
        col=1,
    )


def _add_selection(
    figure: go.Figure, window: PivotChartWindow, selected_id: int | None
) -> None:
    if selected_id is None or window.pivots.empty:
        return
    selected = window.pivots.loc[window.pivots["raw_id"] == int(selected_id)]
    if selected.empty:
        return
    row = selected.iloc[0]
    figure.add_vrect(
        x0=pd.Timestamp(row["pivot_time"]) - 2 * BAR,
        x1=pd.Timestamp(row["confirm_time"]) + 2 * BAR,
        fillcolor="rgba(21,101,192,0.08)",
        line_width=1,
        line_color=CONFIRM_COLOR,
        layer="below",
        row=1,
        col=1,
    )


def build_figure(
    window: PivotChartWindow,
    options: FigureOptions | None = None,
    *,
    title: str | None = None,
    selected_id: int | None = None,
) -> go.Figure:
    opts = options or FigureOptions()
    figure = make_subplots(
        rows=1,
        cols=1,
        shared_xaxes=False,
        vertical_spacing=0.02,
    )
    _add_trend_background(figure, window, opts)
    _add_candles(figure, window)
    _add_zigzag(figure, window, opts)
    _add_pivots(figure, window, opts)
    _add_confirmations(figure, window, opts)
    _add_quality_markers(figure, window, opts)
    _add_gaps(figure, window, opts)
    _add_selection(figure, window, selected_id)

    title_text = title or (
        f"BONZO XAUUSD M5 · Fractal 2L/2R pivots · "
        f"{window.start:%Y-%m-%d %H:%M} → {window.end:%Y-%m-%d %H:%M} UTC"
    )
    figure.update_layout(
        template="plotly_white",
        title=dict(
            text=title_text,
            x=0.01,
            xanchor="left",
            font=dict(size=18, color="#263238"),
        ),
        height=760,
        margin=dict(l=62, r=28, t=82, b=48),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.012,
            x=0,
            font=dict(size=9),
            bgcolor="rgba(255,255,255,0.72)",
        ),
        hovermode="closest",
        xaxis_rangeslider_visible=False,
        paper_bgcolor="white",
        plot_bgcolor="white",
        dragmode="pan",
    )
    figure.update_xaxes(
        range=[window.start, window.end],
        showgrid=True,
        gridcolor="rgba(0,0,0,0.05)",
        title_text="Time (UTC)",
        row=1,
        col=1,
    )
    figure.update_yaxes(
        showgrid=True,
        gridcolor="rgba(0,0,0,0.06)",
        title_text="XAUUSD price",
        row=1,
        col=1,
    )
    return figure


def figure_summary(figure: go.Figure) -> dict[str, int]:
    """Small helper used by tests and diagnostics."""

    counts: dict[str, int] = {}
    for trace in figure.data:
        name = getattr(trace, "name", None) or "unnamed"
        x = getattr(trace, "x", None)
        counts[name] = 0 if x is None else len(x)
    return counts
