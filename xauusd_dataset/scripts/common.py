"""Shared configuration and Dukascopy freeserv client for the XAUUSD M5 pipeline.

Source: Dukascopy Bank SA public chart API (freeserv.dukascopy.com).
The API returns JSONP pages of at most 6,000 candles; pagination is forward-only
via `last_update` (milliseconds, UTC) and `time_direction=N`.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import random
import string
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = ROOT / "raw" / "dukascopy" / "xauusd_bid_5min"
PAGES_DIR = RAW_DIR / "pages"
MANIFEST_PATH = RAW_DIR / "manifest.jsonl"
CHECKPOINT_PATH = RAW_DIR / "checkpoint.json"

PROCESSED_DIR = ROOT / "processed"
VALIDATION_DIR = ROOT / "validation"
METADATA_DIR = ROOT / "metadata"
REPORTS_DIR = ROOT / "reports"

BASE_URL = "https://freeserv.dukascopy.com/2.0/index.php"
INSTRUMENT = "XAU/USD"
OFFER_SIDE = "B"          # BID series
INTERVAL = "5MIN"
PAGE_LIMIT = 6000          # server-side maximum per request
BAR_MS = 5 * 60 * 1000

# Earliest XAU/USD candle observed on the feed (2003-05-05T00:00Z).
# Start the scan a little earlier so the first available candle is captured.
SCAN_START = datetime(2003, 4, 1, tzinfo=timezone.utc)
SLICE_DAYS = 120

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/135.0.0.0 Safari/537.36"
    ),
    "Accept": "*/*",
    "Referer": (
        "https://freeserv.dukascopy.com/2.0/?path=chart/index&instrument=XAU/USD"
        "&period=5&offerSide=BID&timezone=0&presentationType=candle"
    ),
}

_manifest_lock = threading.Lock()


class FetchError(RuntimeError):
    pass


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def ms(dt: datetime) -> int:
    return int(dt.timestamp() * 1000)


def from_ms(value: int) -> datetime:
    return datetime.fromtimestamp(value / 1000, tz=timezone.utc)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def make_session() -> requests.Session:
    s = requests.Session()
    s.headers.update(HEADERS)
    return s


def _jsonp_callback() -> str:
    alphabet = string.ascii_letters + string.digits
    return "_callbacks____" + "".join(random.choices(alphabet, k=9))


def parse_jsonp(text: str) -> list:
    text = text.strip()
    start = text.find("(")
    end = text.rfind(")")
    if start < 0 or end <= start:
        raise FetchError(f"unexpected JSONP payload: {text[:120]!r}")
    payload = json.loads(text[start + 1 : end])
    if payload is None:
        return []
    if not isinstance(payload, list):
        raise FetchError(f"unexpected payload type: {type(payload).__name__}")
    return payload


def fetch_page(
    session: requests.Session,
    cursor_ms: int,
    *,
    retries: int = 8,
    timeout: int = 60,
) -> tuple[bytes, list]:
    """Fetch one page of up to 6,000 M5 candles starting at `cursor_ms`.

    Returns the exact response body bytes (for immutable raw storage) and the
    parsed rows. Retries on network errors, 429 and 5xx with exponential
    backoff and jitter.
    """
    params = {
        "path": "chart/json3",
        "splits": "true",
        "stocks": "true",
        "time_direction": "N",
        "jsonp": _jsonp_callback(),
        "last_update": str(int(cursor_ms)),
        "offer_side": OFFER_SIDE,
        "instrument": INSTRUMENT,
        "interval": INTERVAL,
        "limit": str(PAGE_LIMIT),
    }

    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            resp = session.get(BASE_URL, params=params, timeout=timeout)
            if resp.status_code in (429, 500, 502, 503, 504):
                raise FetchError(f"HTTP {resp.status_code}")
            resp.raise_for_status()
            rows = parse_jsonp(resp.text)
            return resp.content, rows
        except Exception as exc:  # noqa: BLE001 - retried below
            last_error = exc
            if attempt == retries - 1:
                break
            time.sleep(min(30.0, 1.5 * (2**attempt)) + random.uniform(0, 0.5))

    raise FetchError(f"failed to fetch cursor {cursor_ms}: {last_error}")


def append_manifest(record: dict) -> None:
    line = json.dumps(record, sort_keys=True, separators=(",", ":"))
    with _manifest_lock:
        with MANIFEST_PATH.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
            fh.flush()
            os.fsync(fh.fileno())


def read_manifest() -> list[dict]:
    if not MANIFEST_PATH.exists():
        return []
    records = []
    with MANIFEST_PATH.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def load_checkpoint() -> dict:
    if CHECKPOINT_PATH.exists():
        return json.loads(CHECKPOINT_PATH.read_text(encoding="utf-8"))
    return {"done_slices": {}}


def save_checkpoint(state: dict) -> None:
    tmp = CHECKPOINT_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, CHECKPOINT_PATH)


def write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def slice_id(start: datetime) -> str:
    return start.strftime("%Y%m%dT%H%MZ")


def build_slices(start: datetime, end: datetime) -> list[tuple[str, datetime, datetime]]:
    slices = []
    cursor = start
    while cursor < end:
        nxt = min(cursor + timedelta(days=SLICE_DAYS), end)
        slices.append((slice_id(cursor), cursor, nxt))
        cursor = nxt
    return slices


def now_floor(hours: int = 0) -> datetime:
    n = utcnow()
    if hours:
        n = n.replace(minute=0, second=0, microsecond=0) - timedelta(
            hours=n.hour % hours
        )
    return n
