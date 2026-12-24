"""Exact Rust-versus-Python compares of the coarse execution corpus (Daily-only symbols on a fine panel)."""
from __future__ import annotations

from dataclasses import replace

import pytest

from photontest.engine.core import corpus
from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import compare_results

pytest.importorskip("photon_rust_core")


def _items(result):
    return result if isinstance(result, list) else [result]


def _run(seed, family):
    strategies, frame, options, capital = corpus.coarse_case(seed, family)
    candidate = run_backtest(strategies, frame, capital, {**options, "core": "rust"})
    reference = run_backtest(strategies, frame, capital, {**options, "core": "python"})
    return reference, candidate


def test_tracker_open_at_end_skips_its_trade_pnl_identity():
    # Pin an open tracker and a flat account directly because gap-sensitive signals can change which book is open.
    strategies, frame, options, capital = corpus.coarse_case(2, "windows")
    strategies = [replace(strategies[0], symbols=["D00"], entry_setup="C > 0", exit_rule="0"),
                  replace(strategies[1], entry_setup="0")]
    reference = run_backtest(strategies, frame, capital, {**options, "core": "python"})
    candidate = run_backtest(strategies, frame, capital, {**options, "core": "rust_only"})
    tracker = next(row for row in _items(reference) if row.get("strategy_name", row.get("name")) == "c0")
    portfolio = next(row for row in _items(reference) if row.get("strategy_name", row.get("name")) == "PORTFOLIO")
    assert tracker.get("is_tracker") and tracker["gross_exposure_frac"][-1] != 0.0
    assert portfolio["gross_exposure_frac"][-1] == 0.0
    for left, right in ((reference, reference), (reference, candidate)):
        report = compare_results(left, right, kind="case", exact=True)
        assert report.passed, report.text()
        assert "c0: trade PnL identity unavailable with open positions" in report.accounting_skipped


# Hand values: the first trade that a ThisClose `BarsHeld >= 2` ends, and the day of its exit.
CLOSE_EXIT = {(0, "close"): ("c0", "2025-01-13"), (6, "mixed"): ("c1", "2025-01-10")}

@pytest.mark.parametrize("seed,family", [(1, "gaps"), (0, "close"), (6, "mixed"), (6, "windows")])
def test_coarse_close_entry_sizing_matches_python_exactly(seed, family):
    # Python sizes a ThisClose percent order on a Daily-only symbol at the pre-close published mark (the Daily open,
    # carried; kernel _cand_order/_anchor) and clips to cash at that price; the core sized at the Daily close.
    reference, candidate = _run(seed, family)
    assert all(row["core_path"] == "rust" for row in _items(candidate)), _items(candidate)[0].get("core_fallback")
    report = compare_results(reference, candidate, kind="case", exact=True)
    assert report.passed, report.text()
    if (seed, family) in CLOSE_EXIT:
        name, day = CLOSE_EXIT[seed, family]
        _, _, options, _ = corpus.coarse_case(seed, family)
        trade = next(row for row in _items(candidate) if row.get("strategy_name") == name)["trades"][0]
        close = options["tf_data"]["1d"].xs(trade["symbol"], level=1)["C"]
        assert (str(trade["exit_timestamp"])[:10], trade["bars_held"]) == (day, 2)
        day_close = float(close[close.index.strftime("%Y-%m-%d") == day].iloc[0])
        assert trade["raw_exit_price"] == pytest.approx(day_close, rel=1e-6)  # that day's Daily close (float32 bars)


def test_tracker_only_event_row_after_the_real_last_row_runs_on_rust():
    # gaps seed 23: Daily trackers beside a real fine strategy whose last fine slot is missing, so a tracker-only
    # Daily close event row trails the real strategies' last row. The core runs the real strategies' end-of-data
    # effects on their last row as Python (driver real_eod_row); more shapes in test_rust_core_real_eod_row.py.
    reference, candidate = _run(23, "gaps")
    assert all(row["core_path"] == "rust" for row in _items(candidate)), _items(candidate)[0].get("core_fallback")
    report = compare_results(reference, candidate, kind="case", exact=True)
    assert report.passed, report.text()


def test_coarse_close_entry_cash_clip_matches_python_exactly():
    # close seed 2 at 80% per position, up to three: the second entry is clipped to the cash left, at the same
    # pre-close mark Python's sizing tail uses (kernel _size_tail exec_px = PXC).
    import dataclasses

    strategies, frame, options, capital = corpus.coarse_case(2, "close")
    strategies = [dataclasses.replace(s, qty_type="percent", quantity=0.8, max_positions=3) for s in strategies]
    candidate = run_backtest(strategies, frame, capital, {**options, "core": "rust"})
    reference = run_backtest(strategies, frame, capital, {**options, "core": "python"})
    assert all(row["core_path"] == "rust" for row in _items(candidate)), _items(candidate)[0].get("core_fallback")
    fractions = [trade["fraction"] for row in _items(reference) for trade in row.get("trades") or []]
    assert any(f < 0.5 for f in fractions), fractions  # the cash clip binds
    report = compare_results(reference, candidate, kind="case", exact=True)
    assert report.passed, report.text()
