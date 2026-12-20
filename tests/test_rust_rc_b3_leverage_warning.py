"""Leverage warning probe: a fully levered book on the Rust core against the Python loop (bar_core="off").

[PY] driver.py (the buying-power clip, P1-B1): when equity * max_leverage less the long book leaves no buying power,
the entry is blocked and the loop emits a one-shot `warnings.warn("enable_leverage: non-positive buying power ...")`.
It is a plain UserWarning on stderr: no result field, no engine warning detail, so the results cannot differ. Rust
blocks the same entries (equal results, warnings and refused entries) and emits no stderr warning: NOTE only.
"""
from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import compare_results

pytest.importorskip("photon_rust_core")

TEXT = "enable_leverage: non-positive buying power"
OPTIONS = dict(timeframe="1d", allocator_mode="realtest", selector_mode="realtest", liquidate_on_end=True,
               qty_round_step=0, fee_model="commission", enable_leverage=True, max_leverage=2.0,
               include_refused_entries=True)


def _rows(result):
    return [result] if isinstance(result, dict) else list(result)


def _details(result):
    return [[json.dumps(item, sort_keys=True, default=str) for key in ("engine_warning_details", "warning_events")
             for item in row.get(key) or ()] for row in _rows(result)]


def _frame(symbols=6, bars=10):
    dates = pd.bdate_range("2024-01-02", periods=bars)
    close = np.full(bars, 100.0)
    parts = [pd.DataFrame({"O": close, "H": close + 1.0, "L": close - 1.0, "C": close, "V": 1e6},
                          index=pd.MultiIndex.from_product([dates, [f"S{k}"]], names=["date", "symbol"]))
             for k in range(symbols)]
    return pd.concat(parts).sort_index()


def _run(options, core):
    build = [AdvancedStrategy(name="L", side="long", entry_setup="BarNum <= 3", entry_time="next_open",
                              exit_rule="BarsHeld >= 20", qty_type="percent", quantity=0.6, max_positions=6,
                              max_per_turn=2)]
    extra = {"core": "python", "bar_core": "off"} if core == "python" else {"core": "rust"}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = run_backtest(build, _frame(), 10_000., {**options, **extra})
    return result, [str(w.message) for w in caught if TEXT in str(w.message)]


@pytest.mark.parametrize("commission", [0.0, 1.0])
def test_fully_levered_book_blocks_the_same_entries_and_only_python_warns(commission):
    options = {**OPTIONS, "commission_fixed": commission}
    reference, python_warnings = _run(options, "python")
    candidate, rust_warnings = _run(options, "rust")
    assert all(row.get("core_path") == "rust" and not row.get("core_fallback") for row in _rows(candidate))
    report = compare_results(reference, candidate, kind="case", exact=True)
    assert report.passed, report.text() + " | " + "; ".join(report.accounting_errors)
    assert _details(reference) == _details(candidate)
    for expected, actual in zip(_rows(reference), _rows(candidate)):
        assert actual.get("refused_entries") == expected.get("refused_entries")
    # the buying power binds: 2 x 10,000 holds three 6,000 entries and a 2,000 remainder, not six
    held = sum(t["shares"] * t["entry_price"] for row in _rows(reference) if row.get("strategy_name") != "PORTFOLIO"
               for t in row.get("trades") or ())
    assert 12_000.0 < held <= 20_000.0 + 1e-6
    # NOTE: the Python loop's one-shot stderr UserWarning has no Rust counterpart (no result field carries it)
    assert len(python_warnings) == 1 and rust_warnings == []
