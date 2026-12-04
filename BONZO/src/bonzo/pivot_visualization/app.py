"""Dash dashboard for the independent 2L/2R pivot dataset."""

from __future__ import annotations

from datetime import datetime

import dash
from dash import Input, Output, State, dash_table, dcc, html
import pandas as pd

from bonzo.pivot_structure.config import PivotConfig

from .data import PivotChartWindow, PivotStructureStore, parse_timestamp
from .figures import PLOTLY_CONFIG, FigureOptions, build_figure

TOGGLE_OPTIONS = [
    {"label": "High pivots", "value": "highs"},
    {"label": "Low pivots", "value": "lows"},
    {"label": "HH / HL / LH / LL labels", "value": "labels"},
    {"label": "Structural zigzag", "value": "zigzag"},
    {"label": "Trend background", "value": "trend"},
    {"label": "Confirmation markers", "value": "confirmations"},
    {"label": "Quality / gap markers", "value": "quality"},
]
TOGGLE_VALUES = [item["value"] for item in TOGGLE_OPTIONS]


def _format_ts(value) -> str:
    if value is None or pd.isna(value):
        return "—"
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    return ts.tz_convert("UTC").strftime("%Y-%m-%d %H:%M")


def _format_ts_full(value) -> str:
    if value is None or pd.isna(value):
        return "—"
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    return ts.tz_convert("UTC").strftime("%Y-%m-%d %H:%M:%S")


def _options_from_window(window: PivotChartWindow) -> list[dict[str, object]]:
    options: list[dict[str, object]] = []
    if window.pivots.empty:
        return options
    ordered = window.pivots.sort_values(
        ["pivot_time", "raw_id"], kind="stable"
    )
    for row in ordered.itertuples(index=False):
        classification = str(getattr(row, "classification", "") or "").strip()
        status = "accepted" if bool(row.accepted) else (
            str(getattr(row, "drop_reason", "") or "raw")
        )
        label = (
            f"#{int(row.raw_id)} · {_format_ts(row.pivot_time)} · "
            f"{row.pivot_type} {float(row.pivot_price):.3f} · "
            f"{classification or 'UNCLASSIFIED'} · {status}"
        )
        options.append({"label": label, "value": int(row.raw_id)})
    return options


def _table_payload(window: PivotChartWindow):
    frame = window.pivots.copy()
    if frame.empty:
        return [], []
    rows = []
    for row in frame.sort_values(
        ["pivot_time", "raw_id"], kind="stable"
    ).itertuples(index=False):
        sequence = getattr(row, "structural_sequence", None)
        rows.append(
            {
                "raw_id": int(row.raw_id),
                "type": str(row.pivot_type),
                "class": str(getattr(row, "classification", "") or "")
                or "UNCLASSIFIED",
                "price": round(float(row.pivot_price), 3),
                "extreme_utc": _format_ts(row.pivot_time),
                "confirmed_utc": _format_ts(row.confirm_time),
                "right_bars": int(row.confirmation_delay_bars),
                "delay_min": round(float(row.confirmation_delay_minutes), 1),
                "sequence": "" if pd.isna(sequence) else int(sequence),
                "trend": str(getattr(row, "trend", "") or ""),
                "accepted": "yes" if bool(row.accepted) else "no",
                "drop_reason": str(getattr(row, "drop_reason", "") or ""),
                "dual": "yes" if bool(row.dual_pivot) else "",
            }
        )
    columns = [
        {"name": "raw_id", "id": "raw_id"},
        {"name": "Type", "id": "type"},
        {"name": "Class", "id": "class"},
        {"name": "Price", "id": "price"},
        {"name": "Extreme (UTC)", "id": "extreme_utc"},
        {"name": "Confirmed (UTC)", "id": "confirmed_utc"},
        {"name": "Right bars", "id": "right_bars"},
        {"name": "Delay min", "id": "delay_min"},
        {"name": "Seq", "id": "sequence"},
        {"name": "Trend", "id": "trend"},
        {"name": "Accepted", "id": "accepted"},
        {"name": "Drop reason", "id": "drop_reason"},
        {"name": "Dual", "id": "dual"},
    ]
    return rows, columns


def _summary_children(window: PivotChartWindow) -> list:
    return [
        html.Span(
            f"{window.bar_count:,} candles · {window.pivot_count:,} raw pivots · "
            f"{window.accepted_count:,} accepted in window · "
            f"{len(window.gaps):,} gaps",
            className="pill",
        ),
        html.Span(
            f"{window.start.isoformat()} → {window.end.isoformat()}",
            className="pill muted",
        ),
    ]


def _metric_table(title: str, values: list[tuple[str, str]]) -> html.Div:
    return html.Div(
        [
            html.H4(title),
            html.Table(
                [
                    html.Tr(
                        [html.Th(label), html.Td(value)]
                    )
                    for label, value in values
                ],
                className="kv",
            ),
        ],
        className="card",
    )


def _evidence_panel(evidence: dict[str, object]) -> list:
    high_checks = pd.DataFrame(evidence["high_checks"])
    low_checks = pd.DataFrame(evidence["low_checks"])
    candles = pd.DataFrame(evidence["candles"])
    if not candles.empty:
        candles = candles.copy()
        candles["time_utc"] = candles["timestamp"].map(_format_ts)
        candles["role"] = candles["offset"].map(
            lambda value: {
                -2: "left 2",
                -1: "left 1",
                0: "extreme",
                1: "right 1",
                2: "right 2 / confirmation",
            }.get(int(value), "context")
        )
        candles["valid"] = candles["valid_ohlc"].map(
            lambda value: "yes" if bool(value) else "NO"
        )
        candle_table = candles[
            ["time_utc", "role", "open", "high", "low", "close", "volume", "valid"]
        ].rename(
            columns={
                "time_utc": "Time (UTC)",
                "role": "Role",
                "open": "Open",
                "high": "High",
                "low": "Low",
                "close": "Close",
                "volume": "Volume",
                "valid": "Valid",
            }
        )
    else:  # pragma: no cover - defensive
        candle_table = pd.DataFrame()

    for frame in (high_checks, low_checks):
        if not frame.empty:
            frame["result"] = frame["passed"].map(
                lambda value: "PASS" if bool(value) else "FAIL"
            )
            frame["extreme"] = frame["extreme"].map(lambda value: f"{value:.5f}")
            frame["neighbour"] = frame["neighbour"].map(lambda value: f"{value:.5f}")

    status = "ACCEPTED" if evidence["accepted"] else "NOT ACCEPTED"
    sequence = evidence["structural_sequence"]
    quality = []
    if evidence["dual_pivot"]:
        quality.append("dual-pivot candle")
    if evidence["drop_reason"]:
        quality.append(evidence["drop_reason"])
    if not evidence["source_price_matches"]:
        quality.append("pivot price mismatch")
    if not evidence["window_all_valid"]:
        quality.append("invalid OHLC in window")

    metric_values = [
        ("raw_id", str(evidence["raw_id"])),
        ("Status", status),
        ("Type", str(evidence["pivot_type"])),
        ("Class", evidence["classification"] or "UNCLASSIFIED"),
        ("Structural sequence", "—" if sequence is None else str(sequence)),
        ("Trend", evidence["trend"] or "—"),
        ("Pivot price", f"{evidence['pivot_price']:.5f}"),
        ("Extreme time (UTC)", _format_ts_full(evidence["pivot_time"])),
        ("Extreme index", str(evidence["pivot_index"])),
        ("Confirmation time (UTC)", _format_ts_full(evidence["confirm_time"])),
        ("Confirmation index", str(evidence["confirm_index"])),
        ("Confirmation close", f"{evidence['confirm_close']:.5f}"),
        ("Right-side bars", str(evidence["confirmation_delay_bars"])),
        ("Wall-clock delay", f"{evidence['confirmation_delay_minutes']:.1f} min"),
        ("Available at", evidence["available_at"]),
        ("Available earlier?", "NO — confirmation candle must close first"),
        ("Source price matches high/low", "yes" if evidence["source_price_matches"] else "NO"),
        ("Window OHLC valid", "yes" if evidence["window_all_valid"] else "NO"),
        ("Quality", "; ".join(quality) if quality else "clean"),
    ]

    check_columns = [
        ("side", "Side"),
        ("k", "k"),
        ("relation", "Strict test"),
        ("extreme", "Extreme"),
        ("neighbour", "Neighbour"),
        ("result", "Result"),
    ]

    def check_table(title: str, frame: pd.DataFrame) -> html.Div:
        if frame.empty:
            return html.Div([html.H4(title), html.P("No comparisons.")])
        return html.Div(
            [
                html.H4(title),
                dash_table.DataTable(
                    data=frame[list(dict(check_columns))].to_dict("records"),
                    columns=[
                        {"name": label, "id": key} for key, label in check_columns
                    ],
                    style_cell={"fontSize": 12, "padding": "3px 6px"},
                    style_header={"fontWeight": "600"},
                    style_data_conditional=[
                        {
                            "if": {"filter_query": "{result} = FAIL"},
                            "backgroundColor": "#ffebee",
                            "color": "#b71c1c",
                        }
                    ],
                ),
            ],
            className="card",
        )

    candle_columns = [
        {"name": column, "id": column} for column in candle_table.columns
    ]
    return [
        html.Div(
            [
                html.H3(
                    f"Pivot #{evidence['raw_id']} validation",
                    className="panel-title",
                ),
                html.P(
                    "Strict 2-left / 2-right audit. The confirmation candle is "
                    "also the second right-side candle; nothing is visible before "
                    "that candle closes.",
                    className="muted",
                ),
            ]
        ),
        _metric_table("Detection and timing", metric_values),
        check_table("Pivot-high strict conditions", high_checks),
        check_table("Pivot-low strict conditions", low_checks),
        html.Div(
            [
                html.H4("Source candles in the validation window"),
                dash_table.DataTable(
                    data=candle_table.to_dict("records"),
                    columns=candle_columns,
                    style_cell={"fontSize": 12, "padding": "3px 6px"},
                    style_header={"fontWeight": "600"},
                    style_data_conditional=[
                        {
                            "if": {"filter_query": "{Role} = extreme"},
                            "backgroundColor": "#e3f2fd",
                            "fontWeight": "600",
                        },
                        {
                            "if": {
                                "filter_query": '{Role} contains "confirmation"'
                            },
                            "backgroundColor": "#fff3e0",
                            "fontWeight": "600",
                        },
                    ],
                ),
            ],
            className="card",
        ),
    ]


def _empty_figure(message: str):
    import plotly.graph_objects as go

    figure = go.Figure()
    figure.add_annotation(
        text=message,
        x=0.5,
        y=0.5,
        xref="paper",
        yref="paper",
        showarrow=False,
        font=dict(size=15, color="#b71c1c"),
    )
    figure.update_layout(template="plotly_white", height=420)
    figure.update_xaxes(visible=False)
    figure.update_yaxes(visible=False)
    return figure


def create_app(
    store: PivotStructureStore,
    initial_window: PivotChartWindow | None = None,
) -> dash.Dash:
    window = initial_window or store.query_last_n(500)
    app = dash.Dash(__name__, suppress_callback_exceptions=True)
    app.title = "BONZO Pivot 2L/2R Visualizer"

    initial_options = _options_from_window(window)
    initial_value = initial_options[0]["value"] if initial_options else None

    app.layout = html.Div(
        [
            html.Div(
                [
                    html.H1("BONZO XAUUSD M5 · Fractal 2L/2R pivot structure"),
                    html.P(
                        "Independent pivot baseline. Candles are read at full M5 "
                        "resolution for the selected window only; pivots become "
                        "visible on their confirmation candle.",
                        className="muted",
                    ),
                ],
                className="header",
            ),
            html.Div(
                [
                    html.Div(
                        [
                            html.Label("Start (UTC)"),
                            dcc.Input(
                                id="start-input",
                                value=_format_ts(window.start),
                                type="text",
                                debounce=True,
                                className="text-input",
                            ),
                        ],
                        className="control",
                    ),
                    html.Div(
                        [
                            html.Label("End (UTC)"),
                            dcc.Input(
                                id="end-input",
                                value=_format_ts(window.end),
                                type="text",
                                debounce=True,
                                className="text-input",
                            ),
                        ],
                        className="control",
                    ),
                    html.Div(
                        [
                            html.Label("Range"),
                            html.Button(
                                "Load range", id="load-button", className="button"
                            ),
                        ],
                        className="control",
                    ),
                    html.Div(
                        [
                            html.Label("Last N candles"),
                            dcc.Dropdown(
                                id="preset",
                                options=[
                                    {"label": f"{value:,}", "value": value}
                                    for value in (200, 500, 1000, 2000)
                                ],
                                value=500,
                                clearable=False,
                                className="dropdown",
                            ),
                        ],
                        className="control",
                    ),
                    html.Div(
                        [
                            html.Label("\u00a0"),
                            html.Button(
                                "Load last N",
                                id="preset-button",
                                className="button secondary",
                            ),
                        ],
                        className="control",
                    ),
                ],
                className="controls",
            ),
            html.Div(
                [
                    dcc.Checklist(
                        id="toggles",
                        options=TOGGLE_OPTIONS,
                        value=TOGGLE_VALUES,
                        inline=True,
                        className="toggles",
                    )
                ],
                className="toggle-row",
            ),
            html.Div(id="window-summary", className="summary"),
            dcc.Graph(
                id="chart",
                figure=build_figure(
                    window,
                    FigureOptions(),
                    selected_id=initial_value,
                ),
                config=PLOTLY_CONFIG,
                className="chart",
            ),
            html.Div(
                [
                    html.H2("Pivot validation"),
                    html.P(
                        "Choose any raw pivot in the loaded window. The panel "
                        "shows the two left candles, the extreme candle, the two "
                        "right candles, every strict comparison, the confirmation "
                        "candle and the exact availability time.",
                        className="muted",
                    ),
                    dcc.Dropdown(
                        id="pivot-select",
                        options=initial_options,
                        value=initial_value,
                        clearable=False,
                        className="pivot-select",
                    ),
                ],
                className="section",
            ),
            html.Div(id="evidence-panel", className="evidence"),
            html.Div(
                [
                    html.H2("Visible structural points"),
                    html.P(
                        "Only pivots already confirmed inside the loaded window "
                        "are listed. raw_id links this table to the validation "
                        "panel and to raw_pivots.parquet.",
                        className="muted",
                    ),
                    dash_table.DataTable(
                        id="pivot-table",
                        data=_table_payload(window)[0],
                        columns=_table_payload(window)[1],
                        page_size=12,
                        sort_action="native",
                        filter_action="native",
                        style_table={"overflowX": "auto"},
                        style_cell={
                            "fontSize": 12,
                            "padding": "4px 7px",
                            "textAlign": "left",
                        },
                        style_header={"fontWeight": "600"},
                    ),
                ],
                className="section",
            ),
            html.Footer(
                "Research tool only. Pivot correctness does not establish "
                "profitability. Source OHLCV is read-only.",
                className="footer",
            ),
        ],
        className="page",
    )

    config = PivotConfig()

    @app.callback(
        Output("chart", "figure"),
        Output("window-summary", "children"),
        Output("pivot-table", "data"),
        Output("pivot-table", "columns"),
        Output("pivot-select", "options"),
        Output("pivot-select", "value"),
        Input("load-button", "n_clicks"),
        Input("preset-button", "n_clicks"),
        Input("toggles", "value"),
        State("start-input", "value"),
        State("end-input", "value"),
        State("preset", "value"),
    )
    def update_window(load_clicks, preset_clicks, toggles, start_value, end_value, preset):
        del load_clicks, preset_clicks
        toggles = toggles or TOGGLE_VALUES
        triggered = dash.ctx.triggered_id
        try:
            if triggered == "preset-button":
                window = store.query_last_n(int(preset))
            elif start_value and end_value:
                window = store.query_window(
                    parse_timestamp(start_value), parse_timestamp(end_value)
                )
            else:
                window = store.query_last_n(int(preset or 500))
        except Exception as exc:
            message = f"Could not load window: {exc}"
            empty = _empty_figure(message)
            return empty, [html.Span(message, className="pill error")], [], [], [], None

        options = _options_from_window(window)
        value = options[0]["value"] if options else None
        figure = build_figure(
            window,
            FigureOptions(
                show_highs="highs" in toggles,
                show_lows="lows" in toggles,
                show_labels="labels" in toggles,
                show_zigzag="zigzag" in toggles,
                show_trend="trend" in toggles,
                show_confirmations="confirmations" in toggles,
                show_quality="quality" in toggles,
            ),
            selected_id=value,
        )
        rows, columns = _table_payload(window)
        return figure, _summary_children(window), rows, columns, options, value

    @app.callback(
        Output("evidence-panel", "children"),
        Input("pivot-select", "value"),
    )
    def update_evidence(raw_id):
        if raw_id is None:
            return [html.P("Select a pivot to inspect its source candles.")]
        try:
            evidence = store.pivot_evidence(int(raw_id))
        except Exception as exc:
            return [html.P(f"Could not inspect pivot #{raw_id}: {exc}", className="error")]
        return _evidence_panel(evidence)

    return app
