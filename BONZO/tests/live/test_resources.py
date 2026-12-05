"""Resource monitoring tests (spec §10, §11).

The probe must work on a minimal image and report real RSS/peak-RSS readings
(no estimates).  We only assert the readings are physically plausible here; the
actual EC2 numbers are recorded in the benchmark report.
"""

from __future__ import annotations

from bonzo.live.resources import (
    ResourceSnapshot,
    peak_rss_mib,
    process_rss_mib,
    render,
    snapshot,
)


def test_process_rss_is_positive():
    assert process_rss_mib() > 0.0


def test_peak_rss_is_at_least_current_rss():
    assert peak_rss_mib() >= process_rss_mib() - 1e-6


def test_snapshot_reports_real_values():
    snap = snapshot()
    assert isinstance(snap, ResourceSnapshot)
    assert snap.rss_mib > 0.0
    assert snap.system_total_mib > 0.0
    assert snap.system_available_mib >= 0.0
    assert snap.swap_total_mib >= 0.0
    assert snap.cpu_count >= 1


def test_snapshot_serialises_and_renders():
    snap = snapshot()
    payload = snap.to_dict()
    for key in ("rss_mib", "system_total_mib", "system_available_mib", "swap_used_mib", "cpu_count"):
        assert key in payload
    text = render(snap)
    assert "RSS" in text
    assert "swap" in text
