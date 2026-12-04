"""Dash application for interactive market-structure inspection."""

from __future__ import annotations

from typing import Iterable

import dash
from dash import Input, Output, State, dash_table, dcc, html, no_update
import plotly.graph_objects as go

from .data import CLASS_ORDER, ChartWindow, MarketStructureStore, parse_timestamp
from .figures import (
    CLASS_COLORS,
    PLOTLY_CONFIG,
    TABLE_COLUMNS,
    FigureOptions,
    build_figure,
    build_table_records,
)

OVERLAY_OPTIONS: tuple[tuple[str, str], ...] = (
    ("candles", "Candlesticks"),
    ("swings", "Swing markers & labels"),
    ("confirmations", "Confirmation markers"),
    ("zigzag", "Swing path"),
    ("trend", "Trend strip"),
    ("atr", "ATR panel"),
    ("trigger", "Reversal trigger"),
    ("gaps", "Timestamp gaps"),
    ("flags", "Flagged / abnormal candles"),
)
DEFAULT_OVERLAYS: tuple[str, ...] = tuple(key for key, _ in OVERLAY_OPTIONS)

CLASS_CHOICES: tuple[tuple[str, str], ...] = tuple((value, value) for value in CLASS_ORDER)

_BASE_STYLE = {
    "fontFamily": "Segoe UI, Inter, system-ui, sans-serif",
    "color": "#263238",
    "background": "#f5f7f8",
    "minHeight": "100vh",
}
_CARD_STYLE = {
    "background": "white",
    "border": "1px solid #dde3e7",
    "borderRadius": "10px",
    "boxShadow": "0 1px 3px rgba(38,50,56,0.06)",
    "padding": "14px 16px",
    "marginBottom": "14px",
}
_LABEL_STYLE = {
    "fontSize": "12px",
    "fontWeight": "600",
    "color": "#546e7a",
    "textTransform": "uppercase",
    "letterSpacing": "0.04em",
    "marginBottom": "4px",
}
_INPUT_STYLE = {
    "fontSize": "13px",
    "padding": "6px 8px",
    "border": "1px solid #cfd8dc",
    "borderRadius": "6px",
    "background": "white",
}
_BUTTON_STYLE = {
    "fontSize": "13px",
    "fontWeight": "600",
    "padding": "7px 14px",
    "borderRadius": "6px",
    "border": "1px solid #1565c0",
    "background": "#1565c0",
    "color": "white",
    "cursor": "pointer",
}
_SECONDARY_BUTTON_STYLE = {
    **_BUTTON_STYLE,
    "border": "1px solid #b0bec5",
    "background": "white",
    "color": "#37474f",
}


def _window_status(window: ChartWindow, selected_classes: Iterable[str]) -> html.Div:
    outside = int((~window.events["in_extreme_window"]).sum()) if window.event_count else 0
    class_text = ", ".join(selected_classes) if selected_classes else "none"
    return html.Div(
        [
            html.Div(
                f"{window.bar_count:,} candles · {window.event_count:,} confirmed swings "
                f"in window · {window.start:%Y-%m-%d %H:%M} → "
                f"{window.end:%Y-%m-%d %H:%M} UTC",
                style={"fontWeight": "600", "fontSize": "13px"},
            ),
            html.Div(
                f"Dataset coverage {window.available_start:%Y-%m-%d %H:%M} → "
                f"{window.available_end:%Y-%m-%d %H:%M} UTC · classes: {class_text}"
                + (
                    f" · {outside} extreme marker(s) fall before the window start "
                    "and are clipped; their confirmation bars are shown."
                    if outside
                    else ""
                ),
                style={"fontSize": "12px", "color": "#607d8b", "marginTop": "3px"},
            ),
        ]
    )


def _error_status(message: str) -> html.Div:
    return html.Div(
        f"Could not build the window: {message}",
        style={"fontSize": "13px", "color": "#b71c1c", "fontWeight": "600"},
    )


def _empty_table() -> list[dict[str, object]]:
    return []


def _build_layout(
    window: ChartWindow,
    figure: go.Figure,
    records: list[dict[str, object]],
) -> html.Div:
    return html.Div(
        [
            html.Div(
                [
                    html.H1(
                        "BONZO · market-structure inspector",
                        style={"fontSize": "24px", "margin": "0 0 4px 0"},
                    ),
                    html.Div(
                        "Read-only visual verification of confirmed XAUUSD M5 swings. "
                        "Charts query the existing enriched Parquet and never recompute "
                        "or modify the structure.",
                        style={"fontSize": "13px", "color": "#607d8b"},
                    ),
                ],
                style={"padding": "20px 0 12px 0"},
            ),
            html.Div(
                [
                    html.Div(
                        [
                            html.Div("Window mode", style=_LABEL_STYLE),
                            dcc.RadioItems(
                                id="mode",
                                options=[
                                    {"label": "Last N candles", "value": "last"},
                                    {"label": "Explicit UTC range", "value": "range"},
                                ],
                                value="last",
                                inline=True,
                                inputStyle={"marginRight": "5px"},
                                labelStyle={"marginRight": "16px", "fontSize": "13px"},
                            ),
                        ],
                        style={"minWidth": "220px"},
                    ),
                    html.Div(
                        [
                            html.Div("Candle count", style=_LABEL_STYLE),
                            dcc.Dropdown(
                                id="count-input",
                                options=[
                                    {"label": f"{value:,}", "value": value}
                                    for value in (250, 500, 1_000, 2_000, 5_000)
                                ],
                                value=500,
                                clearable=False,
                                style={"minWidth": "120px"},
                            ),
                        ],
                        style={"minWidth": "140px"},
                    ),
                    html.Div(
                        [
                            html.Div("Start (UTC)", style=_LABEL_STYLE),
                            dcc.Input(
                                id="start-input",
                                type="text",
                                value=f"{window.start:%Y-%m-%d %H:%M}",
                                debounce=True,
                                style={**_INPUT_STYLE, "width": "172px"},
                            ),
                        ]
                    ),
                    html.Div(
                        [
                            html.Div("End (UTC)", style=_LABEL_STYLE),
                            dcc.Input(
                                id="end-input",
                                type="text",
                                value=f"{window.end:%Y-%m-%d %H:%M}",
                                debounce=True,
                                style={**_INPUT_STYLE, "width": "172px"},
                            ),
                        ]
                    ),
                    html.Div(
                        [
                            html.Div(" ", style=_LABEL_STYLE),
                            html.Div(
                                [
                                    html.Button(
                                        "Apply",
                                        id="apply",
                                        n_clicks=0,
                                        style=_BUTTON_STYLE,
                                    ),
                                    html.Button(
                                        "Reset to 500",
                                        id="reset",
                                        n_clicks=0,
                                        style={**_SECONDARY_BUTTON_STYLE, "marginLeft": "8px"},
                                    ),
                                ]
                            ),
                        ]
                    ),
                ],
                style={
                    **_CARD_STYLE,
                    "display": "flex",
                    "gap": "18px",
                    "flexWrap": "wrap",
                    "alignItems": "flex-end",
                },
            ),
            html.Div(
                [
                    html.Div(
                        [
                            html.Div("Overlays", style=_LABEL_STYLE),
                            dcc.Checklist(
                                id="overlay-toggles",
                                options=[
                                    {"label": label, "value": key}
                                    for key, label in OVERLAY_OPTIONS
                                ],
                                value=list(DEFAULT_OVERLAYS),
                                inline=True,
                                inputStyle={"marginRight": "4px"},
                                labelStyle={
                                    "marginRight": "14px",
                                    "fontSize": "12px",
                                    "whiteSpace": "nowrap",
                                },
                            ),
                        ],
                        style={"flex": "2 1 620px"},
                    ),
                    html.Div(
                        [
                            html.Div("Swing classes", style=_LABEL_STYLE),
                            dcc.Checklist(
                                id="class-filter",
                                options=[
                                    {"label": label, "value": value}
                                    for value, label in CLASS_CHOICES
                                ],
                                value=list(CLASS_ORDER),
                                inline=True,
                                inputStyle={"marginRight": "4px"},
                                labelStyle={
                                    "marginRight": "12px",
                                    "fontSize": "12px",
                                    "whiteSpace": "nowrap",
                                },
                            ),
                        ],
                        style={"flex": "2 1 440px"},
                    ),
                ],
                style={
                    **_CARD_STYLE,
                    "display": "flex",
                    "gap": "24px",
                    "flexWrap": "wrap",
                },
            ),
            html.Div(
                [
                    dcc.Loading(
                        id="loading-chart",
                        type="circle",
                        children=dcc.Graph(
                            id="chart",
                            figure=figure,
                            config=PLOTLY_CONFIG,
                            style={"width": "100%"},
                        ),
                    )
                ],
                style=_CARD_STYLE,
            ),
            html.Div(id="status", children=_window_status(window, CLASS_ORDER), style=_CARD_STYLE),
            html.Div(
                [
                    html.Div(
                        "Confirmed swing events in the visible window",
                        style={"fontSize": "14px", "fontWeight": "700", "marginBottom": "8px"},
                    ),
                    dash_table.DataTable(
                        id="swing-table",
                        columns=list(TABLE_COLUMNS),
                        data=records,
                        sort_action="native",
                        filter_action="native",
                        page_size=12,
                        style_table={"overflowX": "auto"},
                        style_cell={
                            "fontFamily": "Consolas, ui-monospace, monospace",
                            "fontSize": "12px",
                            "textAlign": "left",
                            "padding": "5px 8px",
                            "whiteSpace": "normal",
                        },
                        style_header={
                            "fontWeight": "700",
                            "backgroundColor": "#eceff1",
                            "border": "1px solid #dde3e7",
                        },
                        style_data={"border": "1px solid #eef2f4"},
                        style_data_conditional=[
                            {
                                "if": {"filter_query": '{classification} = "HH"'},
                                "color": CLASS_COLORS["HH"],
                                "fontWeight": "600",
                            },
                            {
                                "if": {"filter_query": '{classification} = "HL"'},
                                "color": CLASS_COLORS["HL"],
                                "fontWeight": "600",
                            },
                            {
                                "if": {"filter_query": '{classification} = "LH"'},
                                "color": CLASS_COLORS["LH"],
                                "fontWeight": "600",
                            },
                            {
                                "if": {"filter_query": '{classification} = "LL"'},
                                "color": CLASS_COLORS["LL"],
                                "fontWeight": "600",
                            },
                        ],
                    ),
                ],
                style=_CARD_STYLE,
            ),
            html.Div(
                "Tip: drag to zoom, scroll to zoom, double-click to reset. "
                "Swing markers sit on the extreme candle; diamonds sit on the "
                "confirmation candle; dotted lines show the confirmation delay.",
                style={"fontSize": "12px", "color": "#78909c", "padding": "0 4px 24px 4px"},
            ),
        ],
        style={"maxWidth": "1680px", "margin": "0 auto", "padding": "0 20px"},
    )


def create_app(
    store: MarketStructureStore | None = None,
    initial_last: int = 500,
    initial_window: ChartWindow | None = None,
) -> dash.Dash:
    """Create the Dash app.  The store is read-only and can be injected in tests."""

    store = store or MarketStructureStore()
    window = initial_window or store.query_last_n(initial_last)
    # Keep the server-rendered chart consistent with the default control state.
    initial_options = FigureOptions(
        show_trigger="trigger" in DEFAULT_OVERLAYS,
        classes=CLASS_ORDER,
    )
    figure = build_figure(window, initial_options)
    records = build_table_records(window, CLASS_ORDER)
    total_rows = store.total_rows

    app = dash.Dash(__name__, title="BONZO market-structure inspector")
    app.layout = html.Div(
        [
            dcc.Store(id="dataset-meta", data={"rows": total_rows}),
            _build_layout(window, figure, records),
        ],
        style=_BASE_STYLE,
    )

    @app.callback(
        Output("chart", "figure"),
        Output("start-input", "value"),
        Output("end-input", "value"),
        Output("swing-table", "data"),
        Output("status", "children"),
        Output("mode", "value"),
        Output("count-input", "value"),
        Output("overlay-toggles", "value"),
        Output("class-filter", "value"),
        Input("apply", "n_clicks"),
        Input("reset", "n_clicks"),
        State("mode", "value"),
        State("start-input", "value"),
        State("end-input", "value"),
        State("count-input", "value"),
        State("overlay-toggles", "value"),
        State("class-filter", "value"),
        prevent_initial_call=True,
    )
    def _update(
        _apply_clicks: int,
        _reset_clicks: int,
        mode: str,
        start_text: str | None,
        end_text: str | None,
        count: int | None,
        overlays: list[str] | None,
        classes: list[str] | None,
    ):
        triggered = dash.ctx.triggered_id
        if triggered == "reset":
            mode = "last"
            count = 500
            start_text = None
            end_text = None
            overlays = list(DEFAULT_OVERLAYS)
            classes = list(CLASS_ORDER)

        selected_overlays = set(overlays or [])
        selected_classes = [
            value for value in (classes or []) if value in CLASS_ORDER
        ]

        try:
            if mode == "range":
                start = parse_timestamp(start_text)
                end = parse_timestamp(end_text)
                window = store.query_window(start, end)
            else:
                window = store.query_last_n(int(count or 500))
        except (ValueError, TypeError, KeyError) as exc:
            return (
                no_update,
                no_update,
                no_update,
                no_update,
                _error_status(str(exc)),
                no_update,
                no_update,
                no_update,
                no_update,
            )

        options = FigureOptions(
            show_candles="candles" in selected_overlays,
            show_swings="swings" in selected_overlays,
            show_confirmations="confirmations" in selected_overlays,
            show_zigzag="zigzag" in selected_overlays,
            show_trend="trend" in selected_overlays,
            show_atr="atr" in selected_overlays,
            show_trigger="trigger" in selected_overlays,
            show_gaps="gaps" in selected_overlays,
            show_flags="flags" in selected_overlays,
            classes=tuple(selected_classes),
        )
        figure = build_figure(window, options)
        records = build_table_records(window, selected_classes)
        if triggered == "reset":
            control_values = (
                "last",
                500,
                list(DEFAULT_OVERLAYS),
                list(CLASS_ORDER),
            )
        else:
            control_values = (no_update, no_update, no_update, no_update)

        return (
            figure,
            f"{window.start:%Y-%m-%d %H:%M}",
            f"{window.end:%Y-%m-%d %H:%M}",
            records,
            _window_status(window, selected_classes),
            *control_values,
        )

    return app
