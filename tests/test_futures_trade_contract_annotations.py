from __future__ import annotations

import pandas as pd

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine import run_backtest as run_backtest_photon
from photontest.engine_advanced_fast import run_backtest_advanced_fast

ROLL_EVENT_IDS = ["", "", "roll-h-m", "", "roll-m-u", ""]


def _make_contract_df() -> tuple[pd.DataFrame, list[str]]:
    dates = pd.date_range("2024-01-01", periods=6, freq="D", name="date")
    contracts = ["ESH5", "ESH5", "ESM5", "ESM5", "ESU5", "ESU5"]
    df = pd.DataFrame(
        {
            "date": dates,
            "symbol": "ES",
            "O": [100.0, 101.0, 102.0, 103.0, 104.0, 105.0],
            "H": [101.0, 102.0, 103.0, 104.0, 105.0, 106.0],
            "L": [99.0, 100.0, 101.0, 102.0, 103.0, 104.0],
            "C": [100.5, 101.5, 102.5, 103.5, 104.5, 105.5],
            "V": [1000.0, 1001.0, 1002.0, 1003.0, 1004.0, 1005.0],
            "contract": contracts,
            "futures_roll_event_id": ROLL_EVENT_IDS,
        }
    ).set_index(["date", "symbol"])
    return df, contracts


def _make_strategy() -> AdvancedStrategy:
    return AdvancedStrategy(
        name="futures-trade-contracts",
        side="long",
        entry_setup="C > 0",
        exit_rule="BarsHeld >= 2",
        max_positions=1,
        qty_type="shares",
        quantity=1,
    )


def _assert_trade_contract_annotations(result: dict, contracts: list[str]) -> None:
    assert result["trades"], "expected at least one closed trade"
    trade = result["trades"][0]
    assert trade["entry_contract"] == contracts[int(trade["entry_date"])]
    assert trade["exit_contract"] == contracts[int(trade["exit_date"])]
    expected_rolls = [
        event_id
        for event_id in ("roll-h-m", "roll-m-u")
        if int(trade["entry_date"]) < ROLL_EVENT_IDS.index(event_id) <= int(trade["exit_date"])
    ]
    if expected_rolls:
        assert trade["roll_event_ids"] == expected_rolls


def test_photon_trade_records_include_futures_contract_annotations():
    df, contracts = _make_contract_df()
    result = run_backtest_photon(
        _make_strategy(),
        df,
        1000.0,
        {"engine": "photon", "roll_cost_policy": "none"},
    )

    _assert_trade_contract_annotations(result, contracts)
    assert result["roll_cost_policy"] == "none"
    assert result["roll_cost_source"] == "explicit_none"


def test_legacy_fast_trade_records_include_futures_contract_annotations():
    df, contracts = _make_contract_df()
    result = run_backtest_advanced_fast(_make_strategy(), df, 1000.0, {"roll_cost_policy": "none"})

    _assert_trade_contract_annotations(result, contracts)


def test_roll_at_current_open_is_not_attached_to_trade_entered_that_bar():
    df, _ = _make_contract_df()
    df["entry"] = [False, True, False, False, False, False]
    strategy = AdvancedStrategy(
        name="futures-roll-boundary",
        side="long",
        entry_setup="entry",
        exit_rule="BarsHeld >= 2",
        max_positions=1,
        qty_type="shares",
        quantity=1,
    )
    for result in (
        run_backtest_photon(
            strategy,
            df,
            1000.0,
            {"engine": "photon", "roll_cost_policy": "none"},
        ),
        run_backtest_advanced_fast(strategy, df, 1000.0, {"roll_cost_policy": "none"}),
    ):
        trade = result["trades"][0]
        assert int(trade["entry_date"]) == 2
        assert "roll-h-m" not in trade.get("roll_event_ids", [])
