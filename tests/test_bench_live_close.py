"""Smoke test of ``tools/bench_live_close.py``: a tiny weights book through the live close route on the stub broker.

It measures only; the test checks that the close events ran on the real path (activation, MOC orders sent at each
close, a half day included) and that every timing is reported, never a number's size.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("photon_rust_core")

ROOT = Path(__file__).resolve().parents[1]


def test_bench_live_close_runs_close_events_with_a_half_day(tmp_path):
    out = tmp_path / "bench.json"
    env = dict(os.environ, RAYON_NUM_THREADS="2", PYTHONPATH=str(ROOT))
    # 3 years: the look-ahead checks need about two warm-ups of history; the last two sessions are 2026-11-27 (a
    # half day) and 2026-11-30, after one setup session. An earlier close decision (15 minutes: 15:45, 12:45 on the
    # half day) moves the decision end D with the event, in the plan and in the forming row; F, M and X stay.
    subprocess.run([sys.executable, str(ROOT / "tools" / "bench_live_close.py"), "--symbols", "6", "--years", "3",
                    "--events", "2", "--last", "2026-11-30", "--pre-close-minutes", "15", "--json", str(out)],
                   check=True, cwd=tmp_path, env=env, timeout=600, capture_output=True, text=True)
    result = json.loads(out.read_text())
    rows = result["rows"]
    assert [row["day"] for row in rows] == ["2026-11-27", "2026-11-30"]
    assert [row["half_day"] for row in rows] == [True, False]
    for row in rows:
        assert row["outcome"] == "submitted" and row["close_legs"] > 0 and row["close_orders"] > 0, row
        assert not any(reason.startswith(("close_event_skipped", "close_entry_expired")) for reason in row["reasons"])
        assert row["step"] > 0 and row["rust"] > 0 and row["columns"] > 0 and row["total"] >= row["after_data"]
    assert set(result["summary"]) >= {"step", "plan", "send", "freeze", "total", "slack"}
    assert [row["times"] for row in rows] == [
        {"D": "2026-11-27T17:45:40+00:00", "F": "2026-11-27T17:48:10+00:00", "M": "2026-11-27T17:48:30+00:00",
         "X": "2026-11-27T17:57:00+00:00"},
        {"D": "2026-11-30T20:45:40+00:00", "F": "2026-11-30T20:48:10+00:00", "M": "2026-11-30T20:48:30+00:00",
         "X": "2026-11-30T20:57:00+00:00"}]
    assert [row["decision_end"] for row in rows] == ["2026-11-27T17:45:40+00:00", "2026-11-30T20:45:40+00:00"]
