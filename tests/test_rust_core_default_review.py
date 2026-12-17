"""Regressions from the Codex review of the Rust-default change: result metadata equals the Python engine's."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest

pytest.importorskip("photon_rust_core")


def _frame(symbols=("A", "B"), periods=8, end_early=None):
    dates = pd.bdate_range("2024-01-02", periods=periods)
    rows = []
    for k, symbol in enumerate(symbols):
        for i, date in enumerate(dates):
            if end_early == symbol and i >= periods - 3:
                continue
            c = 100. + i + 10 * k
            rows.append((date, symbol, c, c + 1., c - 1., c, 1000.))
    frame = pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V"]).set_index(["date", "symbol"])
    return frame


def _both(strategies, frame, options):
    rows = {}
    for core in ("python", "rust"):
        result = run_backtest(strategies(), frame, 10_000.0, {**options, "core": core})
        rows[core] = result if isinstance(result, list) else [result]
        if core == "rust":
            assert all(not row.get("core_fallback") for row in rows[core])
    return rows


OPTIONS = dict(allocator_mode="realtest", selector_mode="realtest", liquidate_on_end=True, qty_round_step=0)


def _two():
    return [AdvancedStrategy(name=n, side="long", entry_setup="BarNum == 2", exit_rule="BarsHeld >= 2",
                             qty_type="percent", quantity=q, allocation=.5) for n, q in (("X", .1), ("Y", .2))]


def test_omitted_use_combined_equity_uses_the_validated_default():
    rows = _both(_two, _frame(), OPTIONS)
    for key in ("realtest_period_allocation", "equity_curve_alloc_net"):
        for py, rs in zip(rows["python"], rows["rust"]):
            if key in py:
                np.testing.assert_allclose(np.asarray(py[key], float), np.asarray(rs[key], float), rtol=1e-9)


def test_known_early_symbol_ending_is_reported_like_python():
    # Q5: only a known ending (a delisting record for its last date) settles at its last bar.
    metadata = {"B": {"delist_date": "2024-01-08", "delisting_source": "test"}}
    rows = _both(_two, _frame(end_early="B"),
                 {**OPTIONS, "liquidate_on_symbol_end": True, "instrument_metadata_by_symbol": metadata})
    assert rows["python"][-1].get("symbol_data_endings") == rows["rust"][-1].get("symbol_data_endings")
    assert rows["rust"][-1]["symbol_data_endings"][0]["known_delisting"] is True


def test_unknown_early_symbol_ending_runs_on_rust_like_python():
    # Q5: an unknown ending is held at its last close on both cores (no refusal, no fallback).
    rows = _both(_two, _frame(end_early="B"), OPTIONS)
    assert all(row["core_path"] == "rust" for row in rows["rust"])
    assert rows["python"][-1].get("symbol_data_endings") == rows["rust"][-1].get("symbol_data_endings")
    assert rows["rust"][-1]["symbol_data_endings"][0]["known_delisting"] is False


def test_temporal_contract_follows_entry_timing():
    one = lambda: [AdvancedStrategy(name="M", side="long", entry_setup="BarNum == 2", exit_rule="BarsHeld >= 1",
                                    qty_type="shares", quantity=1., entry_time="next_open")]
    rows = _both(one, _frame(("A",)), {**OPTIONS, "use_prev_bar_for_entries": False})
    contract = lambda row: row.get("temporal_contract") or {}
    assert contract(rows["python"][0]) == contract(rows["rust"][0])
    assert contract(rows["rust"][0])["phases"]["signal"] == "current_bar"
    assert rows["python"][0].get("execution_sources") == rows["rust"][0].get("execution_sources")


def test_explain_reruns_on_python():
    from photontest.engine.explain import explain_options

    assert explain_options({"core": "rust"}, strategy="X", date="2024-01-03")["core"] == "python"


def test_result_model_carries_the_actual_core():
    from photontest.app_services.domain.models import ResultModel

    model = ResultModel.from_dict({"run_id": "r", "portfolio_metrics": {}, "strategy_metrics": [], "equity_curves": {},
                                   "equity_dates": [], "drawdowns": {}, "trades": [], "core_path": "python",
                                   "core_fallback": {"requested": "rust", "reason": "x"}})
    assert model.core_path == "python" and model.core_fallback["reason"] == "x"
