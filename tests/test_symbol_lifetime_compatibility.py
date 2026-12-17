"""Symbol-end liquidation distinguishes terminal history from temporary gaps."""
import numpy as np
import pytest

from photontest import AdvancedStrategy
from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation


def test_symbol_end_does_not_liquidate_before_a_temporary_gap():
    values = np.array([[100.0], [110.0], [np.nan], [120.0], [130.0]])
    strategy = AdvancedStrategy(
        name="held", side="long", qty_type="shares", quantity=1,
        entry_setup="C == 100", entry_time="this_close", exit_rule="False",
    )
    options = {"timeframe": "1h", "liquidate_on_symbol_end": True,
               "liquidate_on_end": True, "qty_round_step": 0,
               "accounting_audit": True, "rt_source_lifecycle": True}
    matrices = {field: values.copy() for field in ("O", "H", "L", "C")}
    matrices["V"] = np.ones_like(values)
    portfolio = compile_portfolio([strategy], matrices, options=options,
                                  initial_capital=10000)
    state = run_simulation(portfolio, options=options)
    assert len(state.trades[0]) == 1
    assert state.trades[0][0]["exit_price"] == 130.0
    np.testing.assert_allclose(state.equity_curves[:, 0], [10000, 10010, 10010, 10020, 10030])


def _lifecycle_run(values, *, carry=True, options=None, exit_rule="False"):
    values = np.asarray(values, dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    strategy = AdvancedStrategy(
        name="held", side="long", qty_type="shares", quantity=1,
        entry_setup="C == 100", entry_time="this_close", exit_rule=exit_rule,
        allow_no_volume=True,
    )
    opts = {"timeframe": "1h", "liquidate_on_end": True,
            "rt_source_lifecycle": carry, "qty_round_step": 0,
            "accounting_audit": True, **(options or {})}
    matrices = {field: values.copy() for field in ("O", "H", "L", "C")}
    matrices["V"] = np.where(np.isfinite(values), 1000.0, np.nan)
    portfolio = compile_portfolio([strategy], matrices, options=opts,
                                  initial_capital=10000)
    return run_simulation(portfolio, options=opts)


def test_early_symbol_end_is_held_at_its_last_quote_until_the_test_ends():
    # Q5: was settled on its terminal source bar (exit_date 1, end_of_data); an unknown
    # ending is held at its last close and closes with the test's end.
    state = _lifecycle_run([100, 101, np.nan, np.nan, np.nan])
    trade = state.trades[0][0]
    assert trade["exit_price"] == 101.0
    assert trade["exit_date"] == 4
    assert trade["exit_kind"] == "eod"
    np.testing.assert_allclose(state.equity_curves[:, 0], [10000, 10001, 10001, 10001, 10001])
    assert not state.active.any()


def test_native_temporary_gap_carries_mark_without_terminal_liquidation():
    # RealTest 38b1cfec84b847ba9a9ab54c99956267: missing row 2 is no exit.
    state = _lifecycle_run([100, 101, np.nan, 102, 103])
    assert state.trades[0][0]["exit_price"] == 103.0
    assert state.trades[0][0]["exit_date"] == 4
    np.testing.assert_allclose(state.equity_curves[:, 0], [10000, 10001, 10001, 10002, 10003])


def test_carry_disabled_still_carries_a_gap_inside_the_data():
    # G4: without the lifecycle a wholly missing bar inside the data carries the last close as with it
    # (was: NonFiniteCloseViolation, while an ending carried, Q5)
    state = _lifecycle_run([100, 101, np.nan, 102, 103], carry=False)
    assert state.trades[0][0]["exit_price"] == 103.0
    np.testing.assert_allclose(state.equity_curves[:, 0], [10000, 10001, 10001, 10002, 10003])
    assert [w["handler"] for w in state.runtime_warnings] == ["symbol_data_gap"]


def test_carry_does_not_hide_an_observed_zero_price():
    from photontest.engine.driver import NonFiniteCloseViolation
    with pytest.raises(NonFiniteCloseViolation):
        _lifecycle_run([100, 101, 0, 103])


def test_imported_hourly_script_uses_carry_policy_through_managed_path(tmp_path):
    import pandas as pd
    from photontest.loader import load
    from photontest.app_services.services.run_spec_builder import build_run_spec_from_portfolio
    from photontest.app_services.adapters.photontest_adapter import run_backtest

    source = tmp_path / "lifetime.rts"
    source.write_text("""Settings:
    BarSize: Hourly
Strategy: Held
    BarSize: Hourly
    Side: Long
    QtyType: Shares
    Quantity: 1
    EntrySetup: C = 100
    EntryTime: ThisClose
    ExitRule: False
    QtyRound: 0
    PriceRound: 0
    AllowNoVolume: True
""")
    config = load(source)
    assert config.engine_options["rt_source_lifecycle"] is True
    rows = []
    for i, date in enumerate(pd.date_range("2025-01-06 09:00", periods=5, freq="h")):
        rows.append((date, "CTRL", 200, 205, 195, 200 + i, 1000))
        if i < 2:
            rows.append((date, "END", 100, 101, 99, 100 + i, 1000))
    data = pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V"]).set_index(["date", "symbol"]).sort_index()
    data.attrs["instrument_metadata_by_symbol"] = {
        symbol: {"price_currency": "USD", "point_value": 1.0}
        for symbol in ("END", "CTRL")
    }
    spec, warnings, errors = build_run_spec_from_portfolio(
        config, data_source_override="synthetic", initial_capital_override=10000,
        start_date_override="2025-01-06", end_date_override="2025-01-06",
        extra_options={"time_index_guard": "off", "bar_label": "end"},
    )
    assert not warnings and not errors
    result = run_backtest(spec, data, portfolio_config=config)
    assert len(result["trades"]) == 1
    assert result["trades"][0]["exit_price"] == 101
    assert result["account_summary"]["final_equity"] == 10001
    assert result["account_summary"]["closure_status"] == "closed"


def test_carried_mark_does_not_fill_pending_next_open_exit_on_missing_quote():
    state = _lifecycle_run([100, 101, np.nan, 110, 120], exit_rule="BarsHeld >= 2")
    assert len(state.trades[0]) == 1
    assert state.trades[0][0]["exit_date"] == 3
    assert state.trades[0][0]["exit_price"] == 110
    np.testing.assert_allclose(state.equity_curves[:, 0], [10000, 10001, 10001, 10010, 10010])


def test_mixed_daily_and_hourly_hold_an_unknown_ending_until_the_test_ends():
    import pandas as pd
    from photontest.engine.run import run_backtest

    dates = pd.date_range("2025-01-06 01:00", periods=96, freq="h")
    rows = []
    for i, date in enumerate(dates):
        rows.append((date, "CTRL", 200, 201, 199, 200, 1000))
        if i <= 52:
            price = float(100 + i)
            rows.append((date, "END", price, price, price, price, 1000))
    data = pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V"]).set_index(["date", "symbol"]).sort_index()
    data.attrs["timeframe"] = "1h"
    strategies = [AdvancedStrategy(
        name=name, side="long", qty_type="shares", quantity=1,
        symbols=["END"], entry_setup="C > 0", entry_time="this_close",
        exit_rule="False", max_positions=1, decision_timeframe=clock,
    ) for name, clock in [("Daily", "1d"), ("Hourly", "1h")]]
    result = run_backtest(strategies, data, initial_capital=10000, options={
        "timeframe": "1h", "market": "crypto", "bar_label": "end",
        "rt_source_lifecycle": True, "liquidate_on_end": True,
        "accounting_audit": True, "qty_round_step": 0,
    })
    by_name = {item["strategy_name"]: item for item in result}
    daily = by_name["Daily"]["trades"]
    hourly = by_name["Hourly"]["trades"]
    assert len(daily) == len(hourly) == 1
    # Q5: was settled at the last physical END bar (52, end_of_data); now both clocks hold
    # it at that close and close it at the test's last bar.
    assert daily[0]["exit_date"] == hourly[0]["exit_date"] == 95
    assert daily[0]["exit_kind"] == hourly[0]["exit_kind"] == "eod"
    assert daily[0]["exit_price"] == hourly[0]["exit_price"] == 152


def test_missing_mark_never_reads_a_future_returning_price():
    a = _lifecycle_run([100, 101, np.nan, 110])
    b = _lifecycle_run([100, 101, np.nan, 1000])
    np.testing.assert_array_equal(a.equity_curves[:3, 0], b.equity_curves[:3, 0])


def test_terminal_settlement_still_charges_authored_costs():
    state = _lifecycle_run([100, 101, np.nan, np.nan], options={"fee_bps": 10})
    assert state.trades[0][0]["exit_price"] == pytest.approx(100.899)
    assert state.equity_curves[-1, 0] == pytest.approx(10000.799)
