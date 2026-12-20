"""Plan 543 row 37(e) (P4-b2): test-clock strategies beside a Daily one on an hourly grid missing an hour (no symbol
has a bar there). [PY]'s test plan tiles each session with periods, so the missing hour is a NaN bar and lookbacks
across it read NaN; the core runs that plan as a native clock. Rust (core="rust") == Python loop, exact."""
from __future__ import annotations

import pandas as pd
import pytest

from photontest import AdvancedStrategy as A
from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import compare_results

pytest.importorskip("photon_rust_core")

from tests.test_rust_core_p7c import HOURLY, _hourly  # noqa: E402
from tests.rust_core_reference import daily_last_row_bars_held  # noqa: E402


def _daily():
    return A(name="D", side="long", entry_setup="C < MA(C, 5)", exit_rule="BarsHeld >= 2", decision_timeframe="1d",
             qty_type="percent", quantity=.2)


CASES = {
    "market_lags": lambda: [A(name="H", side="long", entry_setup="C > C[2] and MA(C, 4) > C[1]",
                              exit_rule="BarsHeld >= 3", qty_type="shares", quantity=20.), _daily()],
    "stop_exit": lambda: [A(name="H", side="long", entry_setup="ROC(C, 2) > 0", exit_rule="BarsHeld >= 5",
                            exit_stop="L[1] * 0.995", qty_type="shares", quantity=20.), _daily()],
    "limit_score": lambda: [A(name="H", side="long", entry_setup="C > O", exit_rule="BarsHeld >= 2", entry_limit="L",
                              setup_score="ROC(C, 3)", max_positions=1, qty_type="shares", quantity=20.), _daily()],
    "this_close": lambda: [A(name="H", side="long", entry_setup="C > C[1]", exit_rule="BarsHeld >= 2",
                             entry_time="this_close", qty_type="shares", quantity=20.), _daily()],
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_test_clock_beside_daily_on_a_grid_missing_hours(case):
    frame = _hourly(sessions=20).drop(index=[pd.Timestamp("2024-01-08 14:00"), pd.Timestamp("2024-01-12 11:00")],
                                      level=0)
    options = {**HOURLY, "bar_core": "off"}
    reference = run_backtest(CASES[case](), frame.copy(), 1e5, dict(options))
    candidate = run_backtest(CASES[case](), frame.copy(), 1e5, {**options, "core": "rust"})
    rows = candidate if isinstance(candidate, list) else [candidate]
    assert all(row["core_path"] == "rust" for row in rows), rows[0].get("core_fallback")
    assert len((reference[0] if isinstance(reference, list) else reference)["trades"]) > 0
    report = compare_results(reference, candidate, kind="case", exact=True,
                             expected=daily_last_row_bars_held(reference, candidate, frame, options))
    assert report.passed, report.text()
