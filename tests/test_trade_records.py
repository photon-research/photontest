"""The public trade records: every field, its exact type and its place, from both cores."""
from __future__ import annotations

from math import inf, nan

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.results import _trade_to_v1
from photontest.engine.run import run_backtest
from photontest.engine.rust.source_cache import level_unique


def _exact(record):
    return [(key, type(value).__name__, repr(value)) for key, value in record.items()]


RAW = {
    "entry_date": 3, "exit_date": 7, "symbol_idx": 1, "entry_price": 100.0, "exit_price": 110.0,
    "raw_entry_price": 99.5, "raw_exit_price": 110.5, "shares": 2.0, "side": -1, "qty_in": 4.0, "qty_out": 2.0,
    "entry_kind": "market", "exit_kind": "limit", "commission": 0.5, "entry_commission": 0.25, "exit_commission": 0.5,
    "pnl": -1000.75, "net_pct": -0.1, "bars": 4.0, "allocation_basis": 1e5, "partial": True, "point_value": 50.0,
}


def test_a_full_record_keeps_every_field_type_and_place():
    raw = {**RAW, "fraction": np.float64(0.1), "entry_timing_basis": "known_daily_open", "entry_timestamp": "t0",
           "exit_timestamp": "t1", "dividends": -0.0, "funding_accrual": -1.5, "roll_costs": 3, "tracker": True,
           "mae": -0.02, "mfe": 0.03, "value_in": 7, "value_out": None, "reason_code": 2}
    record = _trade_to_v1(raw, ["A", "B"], {"entry_contract": "Z4"})
    assert _exact(record) == _exact({
        "entry_date": 3, "exit_date": 7, "symbol": "B", "side": "short", "entry_price": 100.0, "exit_price": 110.0,
        "shares": 2.0, "gross_pnl": -1000.0, "direct_costs": 0.75, "pnl": -1000.75, "bars_held": 4,
        "slippage": 100.0, "entry_timestamp": "t0", "exit_timestamp": "t1",
        "mae_pnl": -(110.0 / 100.0 - 1.0),  # the exit is a point of the trade too
        "mfe_pnl": 0.03, "allocation_basis": 1e5, "fraction": 0.1, "raw_entry_price": 99.5, "raw_exit_price": 110.5,
        "roll_costs": 3.0, "entry_commission": 0.25, "exit_commission": 0.5, "entry_kind": "market",
        "exit_kind": "limit", "entry_timing_basis": "known_daily_open", "partial": True, "tracker": True,
        "qty_out": 2.0, "qty_in": 4.0, "point_value": 50.0, "dividends": -0.0, "funding_accrual": -1.5,
        "pnl_incl_funding": -1002.25, "entry_contract": "Z4", "value_in": 7, "value_out": None, "reason_code": 2})


@pytest.mark.parametrize("empty", [None, nan, inf])
def test_a_number_a_restored_history_could_not_keep(empty):
    record = _trade_to_v1({**RAW, "pnl": empty, "raw_exit_price": empty, "mae": empty, "fraction": empty}, ["A", "B"])
    assert record["pnl"] == record["gross_pnl"] - record["direct_costs"] == -1000.75
    assert record["slippage"] == 0.0 and "mae_pnl" not in record
    assert repr(record["raw_exit_price"]) == repr(record["fraction"]) == repr(nan if empty is None else empty)


def _run(core, **options):
    rng = np.random.default_rng(3)
    dates, symbols = pd.bdate_range("2024-01-02", periods=60), ["A", "B", "C"]
    close = 50.0 * np.exp(np.cumsum(rng.normal(0, 0.02, (60, 3)), axis=0)).ravel()
    frame = pd.DataFrame({"O": close, "H": close * 1.01, "L": close * 0.99, "C": close, "V": 1e6},
                         index=pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"]))
    strategy = AdvancedStrategy(name="S", side="long", entry_setup="C > MA(C, 5)", exit_rule="BarsHeld >= 3",
                                exit_qty="if(ExitNum == 0, 0.5, 1)", qty_type="shares", quantity=10.0)
    return run_backtest(strategy, frame, 100_000.0, {"core": core, "track_excursions": True, **options})


@pytest.mark.parametrize("core", ["python", "rust_only"])
def test_a_one_strategy_row_is_the_same_with_and_without_the_portfolio_row(core):
    if core == "rust_only":
        pytest.importorskip("photon_rust_core")
    alone, (row, portfolio) = _run(core), _run(core, return_portfolio=True)
    assert len(alone["trades"]) > 20
    assert _exact(alone) == _exact(row)
    assert [_exact(trade) for trade in portfolio["trades"]] == [
        _exact({**trade, "strategy": "S"}) for trade in alone["trades"]]


def test_labels_are_found_in_first_seen_order_also_when_one_starts_late():
    dates = pd.bdate_range("2024-01-02", periods=80)
    rows = [(date, symbol) for i, date in enumerate(dates) for symbol in ("Z", "B", *(("A",) if i > 60 else ()))]
    index = pd.MultiIndex.from_tuples(rows, names=["date", "symbol"])
    for part in (index, index[:30]):  # a slice keeps labels it does not use
        assert list(level_unique(part, "symbol")) == list(part.get_level_values("symbol").unique())
        assert list(level_unique(part, 0)) == list(part.get_level_values(0).unique())
