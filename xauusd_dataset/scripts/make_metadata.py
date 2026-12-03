"""Build metadata/dataset_metadata.json (the dataset card payload)."""

from __future__ import annotations

import json
from collections import Counter

import common as C

BUILD = C.PROCESSED_DIR / "build_summary.json"
VALID = C.VALIDATION_DIR / "summary.json"
ACQ = C.RAW_DIR / "acquisition_run.json"


def main() -> int:
    build = json.loads(BUILD.read_text(encoding="utf-8"))
    valid = json.loads(VALID.read_text(encoding="utf-8"))
    acq = json.loads(ACQ.read_text(encoding="utf-8")) if ACQ.exists() else {}

    manifest = C.read_manifest()
    pages = {r["file"]: r for r in manifest if r.get("rows", 0)}
    per_year = Counter()
    for r in pages.values():
        if r.get("first_ms"):
            per_year[C.from_ms(r["first_ms"]).year] += 1
    raw_bytes = sum(r["bytes"] for r in pages.values())

    mt5_path = C.VALIDATION_DIR / "mt5_crosscheck.json"
    cross = json.loads(mt5_path.read_text(encoding="utf-8")) if mt5_path.exists() else None

    meta = {
        "dataset_id": "xauusd_m5_dukascopy_bid_v1",
        "title": "XAUUSD (spot gold vs USD) 5-minute OHLCV - Dukascopy BID",
        "created_at": C.utcnow().isoformat(),
        "instrument": {
            "symbol": "XAUUSD",
            "dukascopy_code": C.INSTRUMENT,
            "market": "Spot Gold / USD",
            "price_side": "BID",
        },
        "timeframe": "M5",
        "rows": build["rows_final"],
        "coverage": {
            "first_timestamp_utc": build["first_timestamp"],
            "last_timestamp_utc": build["last_timestamp"],
            "calendar_span_days": valid["span_days"],
        },
        "schema": [
            {"name": "timestamp", "type": "timestamp[ms, UTC]", "description": "candle opening time"},
            {"name": "open", "type": "float64", "description": "BID open"},
            {"name": "high", "type": "float64", "description": "BID high"},
            {"name": "low", "type": "float64", "description": "BID low"},
            {"name": "close", "type": "float64", "description": "BID close"},
            {"name": "volume", "type": "float64", "description": "Dukascopy native volume"},
        ],
        "time_convention": "UTC, candle open timestamp, 5-minute grid (300,000 ms)",
        "price_precision": "as published by Dukascopy (typically 3 decimals), stored float64, no rounding",
        "volume": {
            "type": "provider_native_volume",
            "definition": (
                "Dukascopy's own aggregated volume for the candle, returned in "
                "Dukascopy volume units (the platform reports volume in millions). "
                "It is not exchange real volume and must not be compared across "
                "providers without normalisation."
            ),
            "units": "Dukascopy volume units (millions)",
        },
        "source": {
            "provider": "Dukascopy Bank SA",
            "endpoint": C.BASE_URL,
            "public_api": "chart/json3 (freeserv.dukascopy.com/2.0)",
            "instrument": C.INSTRUMENT,
            "offer_side": "BID",
            "interval": "5MIN",
            "acquisition": "paged, page size 6000, cursor = last_update (ms UTC)",
            "retrieved_range": acq.get("range"),
            "license_note": (
                "Dukascopy free chart data; personal/research use. Redistribution "
                "and commercial use are subject to Dukascopy terms. This dataset "
                "is for research only."
            ),
        },
        "provenance": {
            "raw_pages": len(pages),
            "raw_compressed_bytes": raw_bytes,
            "pages_per_year": {str(k): v for k, v in sorted(per_year.items())},
            "manifest": str(C.MANIFEST_PATH.relative_to(C.ROOT)),
            "manifest_sha256": C.sha256_file(C.MANIFEST_PATH),
            "duplicate_rows_removed": build["duplicate_rows_removed"],
            "duplicate_conflicts": build["duplicate_conflicts"],
            "partial_candles_dropped": build["rows_dropped_partial"],
        },
        "files": {
            "parquet": {
                **build["outputs"]["parquet"],
                "rows": build["rows_final"],
                "compression": "snappy",
            },
            "csv_gz": build["outputs"]["csv_gz"],
            "sqlite": build["outputs"]["sqlite"],
        },
        "quality": {
            "checks": valid["checks"],
            "rows_with_ohlc_violation": valid["rows_with_ohlc_violation"],
            "gaps": valid["gap_count"],
            "gaps_by_class": valid["gaps_by_class"],
            "flagged_jumps": valid["jump_count"],
            "flagged_abnormal_ranges": valid["abnormal_range_count"],
            "rows_flagged": valid["rows_flagged"],
            "days_covered": valid["days_covered"],
        },
        "limitations": [
            "5,000,000 M5 rows cannot be obtained from genuine history: the instrument has only ~23.6 years of electronic 5-minute data (~1.7M bars).",
            "Single-provider series (Dukascopy BID). Other brokers quote different XAUUSD prices and volumes.",
            "Volume is Dukascopy provider-native, not exchange real volume.",
            "Early-era liquidity (2003-2005) is sparse; gaps are preserved and flagged, not filled.",
            "No synthetic, interpolated, forward-filled or duplicated candles are present.",
        ],
        "build": build,
    }
    if cross:
        meta["cross_validation"] = {
            "source": cross["mt5_source"],
            "role": "independent audit only; never merged",
            "offset_schedule": cross["offset_schedule"],
            "overlapping_bars": cross["overlapping_bars"],
            "close_correlation": cross["correlation_closes"],
            "median_diff_usd": cross["price_diff_usd"]["median"],
            "median_diff_bps": cross["price_diff_bps"]["median"],
            "p95_abs_diff_usd": cross["price_diff_usd"]["p95_abs"],
        }

    (C.METADATA_DIR / "dataset_metadata.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "dataset_id": meta["dataset_id"],
                "rows": meta["rows"],
                "coverage": meta["coverage"],
                "cross_validation": meta.get("cross_validation", {}).get(
                    "overlapping_bars", "n/a"
                ),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
