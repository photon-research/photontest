from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.order_timing import (
    build_next_close_source_rows,
    build_next_open_source_rows,
    build_scheduled_window_maps,
)


def _end_labeled_hourly_frame() -> pd.DataFrame:
    labels = pd.DatetimeIndex(
        [
            "2025-01-06 09:00",
            "2025-01-06 10:00",
            "2025-01-07 09:00",
            "2025-01-07 10:00",
            "2025-01-08 09:00",
            "2025-01-08 10:00",
        ]
    )
    opens = np.asarray([99.0, 100.0, 101.0, 102.0, 103.0, 104.0])
    closes = np.asarray([100.0, 100.0, 102.0, 103.0, 104.0, 105.0])
    frame = pd.DataFrame(
        {
            "O": opens,
            "H": np.maximum(opens, closes),
            "L": np.minimum(opens, closes),
            "C": closes,
            "V": np.full(len(labels), 1_000.0),
        },
        index=pd.MultiIndex.from_product([labels, ["SYNTH"]], names=["date", "symbol"]),
    )
    frame.attrs.update(timeframe="1h", bar_label="end")
    return frame


def _two_symbol_hourly_frame(
    closes_by_symbol: dict[str, tuple[float, float, float]],
) -> pd.DataFrame:
    labels = pd.DatetimeIndex(
        f"2025-01-{day:02d} {hour:02d}:00"
        for day in (6, 7, 8)
        for hour in (9, 10)
    )
    rows = []
    for label in labels:
        for symbol in ("A", "B"):
            close = closes_by_symbol[symbol][label.day - 6]
            rows.append((close, close, close, close, 1_000.0))
    frame = pd.DataFrame(
        rows,
        index=pd.MultiIndex.from_product(
            [labels, ["A", "B"]], names=["date", "symbol"]
        ),
        columns=list("OHLCV"),
    )
    frame.attrs.update(timeframe="1h", bar_label="end")
    return frame


def _minute_session_frame() -> pd.DataFrame:
    labels = pd.DatetimeIndex(
        timestamp
        for day in ("2025-01-06", "2025-01-07", "2025-01-08")
        for timestamp in pd.date_range(f"{day} 14:31Z", f"{day} 21:00Z", freq="min")
    )
    day_number = labels.normalize().factorize()[0]
    opens = np.choose(day_number, [100.0, 101.0, 103.0])
    closes = np.choose(day_number, [100.0, 102.0, 103.0])
    frame = pd.DataFrame(
        {
            "O": opens,
            "H": np.maximum(opens, closes),
            "L": np.minimum(opens, closes),
            "C": closes,
            "V": 1_000.0,
        },
        index=pd.MultiIndex.from_product([labels, ["SYNTH"]], names=["date", "symbol"]),
    )
    frame.attrs.update(timeframe="1m", bar_label="end")
    return frame


def _named_early_session_frame() -> pd.DataFrame:
    labels = pd.DatetimeIndex(
        f"2025-01-{day:02d} {hour:02d}:{minute:02d}Z"
        for day in (6, 7, 8)
        for hour, minute in ((8, 30), (9, 0), (9, 30), (10, 0), (10, 30), (11, 0))
    )
    frame = pd.DataFrame(
        {"O": 100.0, "H": 101.0, "L": 99.0, "C": 100.0, "V": 1_000.0},
        index=pd.MultiIndex.from_product(
            [labels, ["SYNTH"]], names=["date", "symbol"]
        ),
    )
    frame.attrs.update(timeframe="30m", bar_label="end")
    return frame


def _hourly_day_tif_entry_frame() -> pd.DataFrame:
    labels = pd.DatetimeIndex(
        [
            "2025-01-06 08:30",
            "2025-01-06 09:00",
            "2025-01-06 09:30",
            "2025-01-06 10:00",
            "2025-01-06 10:30",
            "2025-01-06 11:00",
            "2025-01-06 11:30",
            "2025-01-06 12:00",
        ]
    )
    frame = pd.DataFrame(
        {
            "O": [101.0, 100.0, 120.0, 120.0, 100.0, 110.0, 111.0, 112.0],
            "H": [102.0, 101.0, 121.0, 121.0, 111.0, 111.0, 112.0, 113.0],
            "L": [100.0, 99.0, 110.0, 110.0, 85.0, 109.0, 110.0, 111.0],
            "C": [101.0, 100.0, 120.0, 120.0, 110.0, 110.0, 111.0, 112.0],
            "V": 1_000.0,
        },
        index=pd.MultiIndex.from_product(
            [labels, ["SYNTH"]], names=["date", "symbol"]
        ),
    )
    frame.attrs.update(timeframe="30m", bar_label="end")
    return frame


def _hourly_day_tif_exit_frame() -> pd.DataFrame:
    labels = pd.DatetimeIndex(
        [
            "2025-01-06 11:30",
            "2025-01-06 12:00",
            "2025-01-07 08:30",
            "2025-01-07 09:00",
            "2025-01-07 09:30",
            "2025-01-07 10:00",
            "2025-01-07 10:30",
            "2025-01-07 11:00",
            "2025-01-07 11:30",
            "2025-01-07 12:00",
            "2025-01-08 09:00",
        ]
    )
    frame = pd.DataFrame(
        {
            "O": [101.0, 100.0, 100.0, 120.0, 115.0, 115.0, 100.0, 100.0, 95.0, 95.0, 120.0],
            "H": [102.0, 101.0, 101.0, 121.0, 116.0, 116.0, 101.0, 101.0, 96.0, 96.0, 121.0],
            "L": [100.0, 99.0, 99.0, 100.0, 105.0, 105.0, 99.0, 99.0, 85.0, 85.0, 105.0],
            "C": [101.0, 100.0, 100.0, 120.0, 115.0, 115.0, 100.0, 100.0, 95.0, 95.0, 120.0],
            "V": 1_000.0,
        },
        index=pd.MultiIndex.from_product(
            [labels, ["SYNTH"]], names=["date", "symbol"]
        ),
    )
    frame.attrs.update(timeframe="30m", bar_label="end")
    return frame


def _heterogeneous_session_frame(days: tuple[int, ...] = (6, 7, 8)) -> pd.DataFrame:
    labels = pd.DatetimeIndex(
        f"2025-01-{day:02d} {hour:02d}:{minute:02d}Z"
        for day in days
        for hour, minute in ((8, 30), (9, 0), (9, 30), (10, 0), (10, 30), (11, 0))
    )
    symbols = ["A", "B"]
    close = np.tile(np.asarray([100.0, 200.0]), len(labels))
    frame = pd.DataFrame(
        {
            "O": close,
            "H": close + 1.0,
            "L": close - 1.0,
            "C": close,
            "V": 1_000.0,
        },
        index=pd.MultiIndex.from_product([labels, symbols], names=["date", "symbol"]),
    )
    frame.attrs.update(timeframe="30m", bar_label="end")
    return frame


def _heterogeneous_session_options(**updates: object) -> dict[str, object]:
    options: dict[str, object] = {
        "timeframe": "30m",
        "sessions": {"mixed": "08:00 - 11:00, A 08:00 - 09:30"},
        "working_orders_mode": "creation_time",
    }
    options.update(updates)
    return options


def _scheduled_strategy(**updates: object) -> AdvancedStrategy:
    fields: dict[str, object] = {
        "name": "daily_next_open",
        "side": "long",
        "decision_timeframe": "1d",
        "entry_setup": "C == 100",
        "entry_time": "next_open",
        "exit_rule": "False",
        "qty_type": "shares",
        "quantity": 3,
        "max_positions": 1,
    }
    fields.update(updates)
    return AdvancedStrategy(**fields)


def _strategy_result(result: object, name: str) -> dict[str, object]:
    items = result if isinstance(result, list) else [result]
    return next(item for item in items if item.get("strategy_name") == name)


def test_next_open_source_map_uses_the_planned_successor_not_previous_row() -> None:
    source_rows = build_next_open_source_rows(
        np.asarray([False, True, False, False, False]),
        np.asarray([-1, 4, -1, -1, -1]),
    )

    assert source_rows.tolist() == [-1, -1, -1, -1, 1]


def test_next_close_source_map_does_not_skip_an_incomplete_owner_period() -> None:
    source_rows = build_next_close_source_rows(
        np.asarray([False, True, False, False, False, True]),
        np.asarray([0, 0, 1, 1, 2, 2]),
    )

    assert source_rows.tolist() == [-1, -1, -1, -1, -1, -1]


def test_day_expiry_uses_logical_session_end_across_split_windows() -> None:
    starts = pd.DatetimeIndex(
        [
            "2025-01-07 08:00Z",
            "2025-01-07 09:00Z",
            "2025-01-07 10:00Z",
            "2025-01-07 11:00Z",
            "2025-01-07 12:00Z",
            "2025-01-07 13:00Z",
            "2025-01-07 14:00Z",
        ]
    )
    windows = pd.DataFrame(
        {
            "start": pd.to_datetime(["2025-01-07 08:00Z", "2025-01-07 12:00Z"]),
            "end": pd.to_datetime(["2025-01-07 10:00Z", "2025-01-07 14:00Z"]),
            "session_id": [20250107, 20250107],
        }
    )

    session_owner, expiry = build_scheduled_window_maps(starts, windows)

    assert session_owner.tolist() == [0, 0, -1, -1, 0, 0, -1]
    assert expiry.tolist() == [6, 6, -1, -1, 6, 6, -1]


def test_scheduled_fixed_share_next_open_uses_one_chronological_ledger() -> None:
    result = run_backtest(
        _scheduled_strategy(name="metadata"),
        _end_labeled_hourly_frame(),
        options={
            "timeframe": "1h", "bars_per_session": 2,
            "liquidate_on_end": True,
            "accounting_audit": True,
            "account_ledger_audit": True,
        },
        initial_capital=100_000.0,
    )

    assert result["entry_signal_matches"] == 1
    assert len(result["trades"]) == 1
    trade = result["trades"][0]
    assert trade["entry_date"] == 2
    assert result["bar_dates"][trade["entry_date"]] == pd.Timestamp("2025-01-07 09:00")
    assert trade["entry_timestamp"] == pd.Timestamp("2025-01-07 08:00")
    assert trade["entry_price"] == 101.0
    assert trade["shares"] == 3.0
    assert trade["exit_price"] == 105.0
    assert trade["pnl"] == 12.0
    assert result["final_equity"] == 100_012.0
    assert result["account_summary"]["free_cash"] == 100_012.0


def test_clock_preparation_does_not_recompute_its_indicators_on_hourly_grid(monkeypatch) -> None:
    import photontest.engine.run as run_module

    original = run_module.compute_indicators
    requested = []

    def capture(*args, **kwargs):
        requested.append(kwargs["requests"])
        return original(*args, **kwargs)

    monkeypatch.setattr(run_module, "compute_indicators", capture)
    strategies = [
        _scheduled_strategy(
            name=name,
            decision_timeframe=timeframe,
            entry_setup="C > MA(C, 2)",
            exit_rule="C < MA(C, 2)",
        )
        for name, timeframe in (("hourly", "1h"), ("daily", "1d"))
    ]
    result = run_backtest(
        strategies,
        _end_labeled_hourly_frame(),
        options={"timeframe": "1h", "bars_per_session": 2, "liquidate_on_end": True},
    )

    assert requested == []
    assert all(item["engine"] == "photon" for item in result)

    run_backtest(
        strategies,
        _end_labeled_hourly_frame(),
        options={
            "timeframe": "1h", "bars_per_session": 2,
            "liquidate_on_end": True,
            "library": {"BaseClockMA": "MA(C, 2)"},
        },
    )
    assert requested and 2 in requested[0]["ma"]


def test_scheduled_next_open_drops_a_terminal_decision_without_a_successor() -> None:
    result = run_backtest(
        _scheduled_strategy(entry_setup="C == 105"),
        _end_labeled_hourly_frame(),
        options={"timeframe": "1h", "bars_per_session": 2, "liquidate_on_end": True},
        initial_capital=100_000.0,
    )

    assert result["entry_signal_matches"] == 0
    assert result["trades"] == []
    assert result["final_equity"] == 100_000.0


@pytest.mark.parametrize("winner", ["daily", "hourly"])
def test_mixed_scheduled_strategies_use_declaration_order_for_shared_slot(
    winner: str,
) -> None:
    daily = _scheduled_strategy(name="daily", quantity=1)
    hourly = _scheduled_strategy(
        name="hourly",
        decision_timeframe="1h",
        entry_setup="BarDate == 20250106 and BarTime == 1000",
        quantity=1,
    )
    strategies = [daily, hourly] if winner == "daily" else [hourly, daily]

    result = run_backtest(
        strategies,
        _end_labeled_hourly_frame(),
        options={
            "timeframe": "1h", "bars_per_session": 2,
            "liquidate_on_end": True,
            "accounting_audit": True,
            "account_ledger_audit": True,
            "allocator_mode": "realtest",
            "selector_mode": "realtest",
            "working_orders_mode": "creation_time",
            "allow_multi_strategy_same_symbol": True,
            "stats_groups": [
                {
                    "name": "Combined",
                    "members": ["daily", "hourly"],
                    "max_positions": 1,
                }
            ],
        },
        initial_capital=100_000.0,
    )

    winning = _strategy_result(result, winner)
    losing = _strategy_result(result, "hourly" if winner == "daily" else "daily")
    assert len(winning["trades"]) == 1
    assert winning["trades"][0]["entry_date"] == 2
    assert winning["trades"][0]["entry_timestamp"] == pd.Timestamp("2025-01-07 08:00")
    assert winning["trades"][0]["entry_price"] == 101.0
    assert losing["trades"] == []
    portfolio = _strategy_result(result, "PORTFOLIO")
    assert portfolio["final_equity"] == 100_004.0
    assert portfolio["account_summary"]["free_cash"] == 100_004.0


def test_scheduled_strategy_score_uses_the_owner_decision_market() -> None:
    dynamic = _scheduled_strategy(
        name="dynamic",
        quantity=1,
        strategy_score="If(C == 100, 10, 0)",
    )
    static = _scheduled_strategy(name="static", quantity=1, strategy_score=5)

    result = run_backtest(
        [dynamic, static],
        _end_labeled_hourly_frame(),
        options={
            "timeframe": "1h", "bars_per_session": 2,
            "liquidate_on_end": True,
            "allow_multi_strategy_same_symbol": False,
        },
        initial_capital=100_000.0,
    )

    assert len(_strategy_result(result, "dynamic")["trades"]) == 1
    assert _strategy_result(result, "static")["trades"] == []


def test_scheduled_strategy_score_uses_the_actual_candidate_symbol() -> None:
    dynamic = _scheduled_strategy(
        name="dynamic",
        symbols=["B"],
        quantity=1,
        strategy_score="If(C == 100, 10, 0)",
    )
    static = _scheduled_strategy(
        name="static", symbols=["B"], quantity=1, strategy_score=5
    )

    result = run_backtest(
        [dynamic, static],
        _two_symbol_hourly_frame({"A": (50, 50, 50), "B": (100, 102, 104)}),
        options={
            "timeframe": "1h", "bars_per_session": 2,
            "symbols_include": ["A", "B"],
            "liquidate_on_end": True,
            "allow_multi_strategy_same_symbol": False,
        },
        initial_capital=100_000.0,
    )

    assert len(_strategy_result(result, "dynamic")["trades"]) == 1
    assert _strategy_result(result, "static")["trades"] == []


def test_scheduled_qty_final_counts_only_the_current_strategy_positions() -> None:
    competitor = _scheduled_strategy(
        name="competitor",
        symbols=["A"],
        decision_timeframe="1h",
        entry_setup="BarDate == 20250106 and BarTime == 1000",
        entry_time="this_close",
        quantity=1,
    )
    candidate = _scheduled_strategy(
        name="candidate",
        symbols=["B"],
        quantity=1,
        qty_final="If(PosCount == 0, 2, 1)",
    )

    result = run_backtest(
        [competitor, candidate],
        _two_symbol_hourly_frame({"A": (90, 90, 90), "B": (100, 102, 104)}),
        options={
            "timeframe": "1h", "bars_per_session": 2,
            "symbols_include": ["A", "B"],
            "liquidate_on_end": True,
        },
        initial_capital=100_000.0,
    )

    assert _strategy_result(result, "competitor")["trades"]
    candidate_trade = _strategy_result(result, "candidate")["trades"][0]
    assert candidate_trade["shares"] == 2.0


def test_scheduled_max_setups_uses_the_owner_candidate_market() -> None:
    result = run_backtest(
        _scheduled_strategy(
            symbols=["A", "B"],
            entry_setup="BarDate == 20250106",
            quantity=1,
            max_positions=2,
            max_setups="If(C == 100, 1, 2)",
        ),
        _two_symbol_hourly_frame({"A": (100, 300, 300), "B": (200, 400, 400)}),
        options={"timeframe": "1h", "bars_per_session": 2, "liquidate_on_end": True},
        initial_capital=100_000.0,
    )

    assert len(result["trades"]) == 1
    assert result["trades"][0]["symbol"] == "A"


def test_scheduled_this_close_entry_survives_terminal_decision_then_liquidates() -> (
    None
):
    result = run_backtest(
        _scheduled_strategy(
            decision_timeframe="1h",
            entry_setup="C == 105",
            entry_time="this_close",
        ),
        _end_labeled_hourly_frame(),
        options={"timeframe": "1h", "bars_per_session": 2, "liquidate_on_end": True},
        initial_capital=100_000.0,
    )

    assert result["entry_signal_matches"] == 1
    assert len(result["trades"]) == 1
    trade = result["trades"][0]
    assert trade["entry_date"] == 5
    assert trade["exit_date"] == 5
    assert result["bar_dates"][trade["entry_date"]] == pd.Timestamp("2025-01-08 10:00")
    assert trade["entry_price"] == 105.0
    assert trade["exit_price"] == 105.0
    assert trade["entry_kind"] == "market"
    assert trade["exit_kind"] == "eod"
    assert trade["pnl"] == 0.0


def test_scheduled_coarser_this_close_entry_uses_completed_decision_end() -> None:
    result = run_backtest(
        _scheduled_strategy(entry_setup="C == 103", entry_time="this_close"),
        _end_labeled_hourly_frame(),
        options={"timeframe": "1h", "bars_per_session": 2, "liquidate_on_end": True},
        initial_capital=100_000.0,
    )

    trade = result["trades"][0]
    assert trade["entry_date"] == 3
    assert trade["entry_timestamp"] == pd.Timestamp("2025-01-07 10:00")
    assert trade["entry_price"] == 103.0


def test_scheduled_next_close_entry_uses_immediate_owner_close() -> None:
    """A Daily NextClose on hourly bars fills at the next day's close, the day's last bar
    (RealTest job 0ca286b3 fills at that price and labels the trade with the day's first bar)."""
    result = run_backtest(
        _scheduled_strategy(entry_time="next_close"),
        _end_labeled_hourly_frame(),
        options={"timeframe": "1h", "bars_per_session": 2, "liquidate_on_end": True},
        initial_capital=100_000.0,
    )

    assert result["entry_signal_matches"] == 1
    trade = result["trades"][0]
    assert trade["entry_date"] == 3
    assert trade["entry_timestamp"] == pd.Timestamp("2025-01-07 10:00")
    assert trade["entry_price"] == 103.0
    assert trade["shares"] == 3.0


def test_scheduled_next_close_does_not_skip_incomplete_immediate_period() -> None:
    frame = _minute_session_frame()
    timestamps = frame.index.get_level_values("date")
    incomplete_destination = (
        (timestamps.normalize() == pd.Timestamp("2025-01-07", tz="UTC"))
        & (timestamps > pd.Timestamp("2025-01-07 20:00Z"))
    )
    frame = frame.loc[~incomplete_destination].copy()
    frame.attrs.update(timeframe="1m", bar_label="end")

    result = run_backtest(
        _scheduled_strategy(entry_time="next_close"),
        frame,
        options={
            "timeframe": "1h",
            "calendar": "XNYS",
            "timezone": "UTC",
            "time_index_guard": "off",
            "liquidate_on_end": True,
        },
        initial_capital=100_000.0,
    )

    assert result["entry_signal_matches"] == 0
    assert result["trades"] == []


def test_scheduled_percent_this_close_sizes_at_same_owner_close() -> None:
    result = run_backtest(
        _scheduled_strategy(
            entry_time="this_close",
            qty_type="percent",
            quantity=0.1,
        ),
        _end_labeled_hourly_frame(),
        options={
            "timeframe": "1h", "bars_per_session": 2,
            "liquidate_on_end": True,
            "allocator_mode": "realtest",
            "selector_mode": "realtest",
            "working_orders_mode": "creation_time",
        },
        initial_capital=100_000.0,
    )

    trade = result["trades"][0]
    assert trade["entry_timestamp"] == pd.Timestamp("2025-01-06 10:00")
    assert trade["entry_price"] == 100.0
    assert trade["shares"] == 100.0


@pytest.mark.parametrize(
    (
        "entry_fields",
        "touch_label",
        "touch_bar",
        "expected_kind",
        "expected_price",
        "sizing_price",
    ),
    [
        ({"entry_time": "next_open"}, None, None, "market", 120.0, 100.0),
        (
            {"entry_time": "intraday", "entry_limit": "C - 10"},
            "2025-01-06 10:00",
            [100.0, 101.0, 85.0, 100.0],
            "limit",
            90.0,
            90.0,
        ),
        (
            {"entry_time": "intraday", "entry_stop": "C + 5"},
            None,
            None,
            "stop",
            120.0,
            105.0,
        ),
        (
            {
                "entry_time": "intraday",
                "entry_stop": "C + 5",
                "entry_limit": "C + 10",
            },
            "2025-01-06 09:30",
            [108.0, 109.0, 107.0, 108.0],
            "stop",
            108.0,
            110.0,
        ),
    ],
)
def test_scheduled_percent_orders_work_with_default_working_order_mode(
    entry_fields: dict[str, object],
    touch_label: str | None,
    touch_bar: list[float] | None,
    expected_kind: str,
    expected_price: float,
    sizing_price: float,
) -> None:
    frame = _hourly_day_tif_entry_frame()
    if touch_bar is not None:
        frame.loc[
            (pd.Timestamp(touch_label), "SYNTH"), ["O", "H", "L", "C"]
        ] = touch_bar

    result = run_backtest(
        _scheduled_strategy(
            decision_timeframe="1h",
            entry_setup="BarTime == 900",
            qty_type="percent",
            quantity=0.1,
            **entry_fields,
        ),
        frame,
        options={"timeframe": "30m", "liquidate_on_end": True},
        initial_capital=100_000.0,
    )

    trade = result["trades"][0]
    assert trade["entry_kind"] == expected_kind
    assert trade["entry_price"] == expected_price
    assert trade["shares"] == pytest.approx(100_000.0 * 0.1 / sizing_price)
    if expected_kind == "limit":
        assert trade["entry_timestamp"] == pd.Timestamp("2025-01-06 09:30")


def test_inactive_scheduled_peer_preserves_legacy_fill_time_price_order() -> None:
    frame = _hourly_day_tif_entry_frame()
    legacy = AdvancedStrategy(
        name="legacy",
        side="long",
        entry_setup="BarTime == 900",
        entry_time="intraday",
        entry_limit="C - 10",
        exit_rule="False",
        qty_type="shares",
        quantity=1,
        max_positions=1,
    )
    inactive_scheduled = AdvancedStrategy(
        name="inactive_scheduled",
        side="long",
        decision_timeframe="1h",
        entry_setup="False",
        entry_time="intraday",
        entry_limit="C - 10",
        exit_rule="False",
        qty_type="percent",
        quantity=0.1,
        max_positions=1,
    )
    options = {"timeframe": "30m", "liquidate_on_end": True}

    baseline = run_backtest(
        legacy, frame, options=options, initial_capital=100_000.0
    )
    mixed = run_backtest(
        [legacy, inactive_scheduled],
        frame,
        options=options,
        initial_capital=100_000.0,
    )

    assert baseline["trades"] == []
    assert _strategy_result(mixed, "legacy")["trades"] == baseline["trades"]
    assert _strategy_result(mixed, "inactive_scheduled")["trades"] == []


def test_scheduled_default_mode_percent_limit_uses_realtest_allocator() -> None:
    frame = _hourly_day_tif_entry_frame()
    frame.loc[
        (pd.Timestamp("2025-01-06 10:00"), "SYNTH"), ["O", "H", "L", "C"]
    ] = [100.0, 101.0, 85.0, 100.0]

    result = run_backtest(
        _scheduled_strategy(
            decision_timeframe="1h",
            entry_setup="BarTime == 900",
            entry_time="intraday",
            entry_limit="C - 10",
            qty_type="percent",
            quantity=0.1,
        ),
        frame,
        options={
            "timeframe": "30m",
            "allocator_mode": "realtest",
            "selector_mode": "realtest",
            "liquidate_on_end": True,
        },
        initial_capital=100_000.0,
    )

    trade = result["trades"][0]
    assert trade["entry_price"] == 90.0
    assert trade["entry_timestamp"] == pd.Timestamp("2025-01-06 09:30")
    assert trade["shares"] == pytest.approx(100_000.0 * 0.1 / 90.0)


@pytest.mark.parametrize(
    ("side", "entry_limit", "touch_field", "outside", "inside"),
    [
        ("long", "C - 10", "L", 89.81, 89.79),
        ("short", "C + 10", "H", 110.19, 110.21),
    ],
)
def test_scheduled_limit_extra_requires_later_fine_bar_excursion(
    side: str,
    entry_limit: str,
    touch_field: str,
    outside: float,
    inside: float,
) -> None:
    common = dict(
        name=f"{side}_limit_extra",
        side=side,
        decision_timeframe="1h",
        entry_setup="BarTime == 900",
        entry_time="intraday",
        entry_limit=entry_limit,
        limit_extra="0.2",
        exit_rule="False",
        qty_type="shares",
        quantity=1,
        max_positions=1,
    )

    def _run_with_touch(touch: float) -> dict[str, object]:
        frame = _hourly_day_tif_entry_frame()
        frame.loc[:, ["O", "H", "L", "C"]] = 100.0
        row = (pd.Timestamp("2025-01-06 10:00"), "SYNTH")
        frame.loc[row, touch_field] = touch
        return run_backtest(
            AdvancedStrategy(**common),
            frame,
            options={"timeframe": "30m", "liquidate_on_end": True},
            initial_capital=100_000.0,
        )

    assert _run_with_touch(outside)["trades"] == []
    filled = _run_with_touch(inside)["trades"]
    assert len(filled) == 1
    assert filled[0]["entry_kind"] == "limit"
    assert filled[0]["entry_timestamp"] == pd.Timestamp("2025-01-06 09:30")
    assert filled[0]["entry_price"] == (90.0 if side == "long" else 110.0)


def test_scheduled_day_limit_extra_is_frozen_at_order_creation() -> None:
    frame = _hourly_day_tif_entry_frame()
    frame.loc[
        (pd.Timestamp("2025-01-06 10:30"), "SYNTH"), ["O", "H", "L", "C"]
    ] = [100.0, 101.0, 89.0, 100.0]

    result = run_backtest(
        _scheduled_strategy(
            decision_timeframe="1h",
            entry_setup="BarTime == 900",
            entry_time="intraday",
            entry_limit="C - 10",
            limit_extra="C / 100",
            entry_order_tif="day",
        ),
        frame,
        options={"timeframe": "30m", "liquidate_on_end": True},
        initial_capital=100_000.0,
    )

    trade = result["trades"][0]
    assert trade["entry_kind"] == "limit"
    assert trade["entry_price"] == 90.0
    assert trade["entry_timestamp"] == pd.Timestamp("2025-01-06 10:00")


def test_scheduled_percent_next_close_keeps_decision_sizing_until_successor_close() -> None:
    result = run_backtest(
        _scheduled_strategy(
            entry_time="next_close",
            qty_type="percent",
            quantity=0.1,
        ),
        _end_labeled_hourly_frame(),
        options={
            "timeframe": "1h", "bars_per_session": 2,
            "liquidate_on_end": True,
            "allocator_mode": "realtest",
            "selector_mode": "realtest",
            "working_orders_mode": "creation_time",
        },
        initial_capital=100_000.0,
    )

    trade = result["trades"][0]
    assert trade["entry_timestamp"] == pd.Timestamp("2025-01-07 10:00")
    assert trade["entry_price"] == 103.0
    assert trade["shares"] == 100.0


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_scheduled_next_close_sizes_from_the_decision_bar_close_equity(bar_core, monkeypatch) -> None:
    """NC-5 (RealTest jobs 747b3ab3, bf60753c): a scheduled NextClose sizes from its decision
    bar's close equity. HOLD (100 sh from 1/7) closes the 1/8 12:00 bar at 200, so the
    account is 100,000 at the decision bar's open and 110,000 at its close; 1/9 opens at
    300 (120,000). 10% and Equity / 1000 both give 110 shares (Photon gave 100)."""
    rows = []
    for day in (6, 7, 8, 9, 10):
        for hour in (10, 11, 12):
            label = pd.Timestamp(f"2025-01-{day:02d} {hour}:00")
            for symbol in ("HOLD", "DNCP", "DNCE", "HNCP"):
                o = c = 100.0
                if symbol == "HOLD" and (day, hour) == (8, 12):
                    c = 200.0
                elif symbol == "HOLD" and day >= 9:
                    o = c = 300.0
                rows.append({"date": label, "symbol": symbol, "O": o, "H": max(o, c),
                             "L": min(o, c), "C": c, "V": 1_000_000.0})
    frame = pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()
    frame.attrs.update(timeframe="1h", bar_label="end")
    common = dict(side="long", exit_rule="False", max_positions=1)
    strategies = [
        AdvancedStrategy(name="seed", symbols=["HOLD"], decision_timeframe="1d",
                         entry_setup="BarDate == 20250106", entry_time="next_open",
                         qty_type="shares", quantity=100, **common),
        AdvancedStrategy(name="daily_pct", symbols=["DNCP"], decision_timeframe="1d",
                         entry_setup="BarDate == 20250108", entry_time="next_close",
                         qty_type="percent", quantity=0.1, **common),
        AdvancedStrategy(name="daily_eq", symbols=["DNCE"], decision_timeframe="1d",
                         entry_setup="BarDate == 20250108", entry_time="next_close",
                         qty_type="shares", quantity_expr="Equity / 1000", **common),
        AdvancedStrategy(name="hourly_pct", symbols=["HNCP"], decision_timeframe="1h",
                         entry_setup="BarDate == 20250108 and BarTime == 1200",
                         entry_time="next_close", qty_type="percent", quantity=0.1, **common),
    ]
    import photontest.engine.run as run_module

    real = run_module.run_simulation
    paths = []

    def forced(portfolio, **kwargs):
        kwargs["options"] = {**dict(kwargs.get("options") or {}), "bar_core": bar_core}
        state = real(portfolio, **kwargs)
        paths.append(state.core_path)
        return state

    monkeypatch.setattr(run_module, "run_simulation", forced)
    result = run_backtest(
        strategies,
        frame,
        options={"timeframe": "1h", "bars_per_session": 3, "working_orders_mode": "creation_time",
                 "allocator_mode": "realtest", "selector_mode": "realtest",
                 "rt_source_lifecycle": True, "liquidate_on_end": True, "qty_round_step": 1.0},
        initial_capital=100_000.0,
    )
    assert paths == (["core"] if bar_core == "auto" else [None])
    shares = {name: _strategy_result(result, name)["trades"][0]["shares"]
              for name in ("daily_pct", "daily_eq", "hourly_pct")}
    assert shares == {"daily_pct": 110.0, "daily_eq": 110.0, "hourly_pct": 110.0}


@pytest.mark.parametrize("sizing", [
    {"qty_type": "percent", "quantity": 0.1},
    {"qty_type": "shares", "quantity_expr": "Equity / C / 10"},
])
def test_scheduled_percent_next_close_freezes_decision_equity_before_marked_gain(sizing) -> None:
    labels = pd.DatetimeIndex(
        [
            "2025-01-06 08:30",
            "2025-01-06 09:00",
            "2025-01-06 09:30",
            "2025-01-06 10:00",
            "2025-01-06 10:30",
        ]
    )
    rows = []
    for label in labels:
        for symbol in ("HOLD", "PROBE"):
            price = 100.0
            if label >= pd.Timestamp("2025-01-06 09:30"):
                price = 200.0
            rows.append(
                {
                    "date": label,
                    "symbol": symbol,
                    "O": price,
                    "H": price,
                    "L": price,
                    "C": price,
                    "V": 1_000.0,
                }
            )
    frame = pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()
    frame.attrs.update(timeframe="30m", bar_label="end")
    seed = AdvancedStrategy(
        name="seed",
        side="long",
        symbols=["HOLD"],
        decision_timeframe="1h",
        entry_setup="BarTime == 900",
        entry_time="this_close",
        exit_rule="False",
        qty_type="shares",
        quantity=100,
        max_positions=1,
    )
    probe = AdvancedStrategy(
        name="probe",
        side="long",
        symbols=["PROBE"],
        decision_timeframe="1h",
        entry_setup="BarTime == 900",
        entry_time="next_close",
        exit_rule="False",
        **sizing,
        max_positions=1,
    )

    result = run_backtest(
        [seed, probe],
        frame,
        options={
            "timeframe": "30m",
            "working_orders_mode": "creation_time",
            "allocator_mode": "realtest",
            "selector_mode": "realtest",
            "liquidate_on_end": True,
        },
        initial_capital=100_000.0,
    )

    trade = _strategy_result(result, "probe")["trades"][0]
    assert trade["entry_price"] == 200.0
    assert trade["shares"] == 100.0


def test_scheduled_percent_limit_freezes_admitted_quantity_and_order_price() -> None:
    frame = _end_labeled_hourly_frame()
    frame.loc[
        (pd.Timestamp("2025-01-07 10:00"), "SYNTH"), ["O", "H", "L", "C"]
    ] = [102.0, 103.0, 94.0, 101.0]

    result = run_backtest(
        _scheduled_strategy(
            entry_time="intraday",
            entry_limit="C - 5",
            qty_type="percent",
            quantity=0.1,
        ),
        frame,
        options={
            "timeframe": "1h", "bars_per_session": 2,
            "liquidate_on_end": True,
            "allocator_mode": "realtest",
            "selector_mode": "realtest",
            "working_orders_mode": "creation_time",
        },
        initial_capital=100_000.0,
    )

    trade = result["trades"][0]
    assert trade["entry_timestamp"] == pd.Timestamp("2025-01-07 09:00")
    assert trade["entry_price"] == 95.0
    assert trade["shares"] == pytest.approx(100_000.0 * 0.1 / 95.0)


@pytest.mark.parametrize("is_tracker", [False, True])
def test_scheduled_target_next_open_uses_mapped_daily_decision_once(is_tracker) -> None:
    result = run_backtest(
        AdvancedStrategy(
            is_tracker=is_tracker,
            name="daily_target",
            position_mode="target",
            side="long",
            decision_timeframe="1d",
            entry_setup="",
            exit_rule="",
            quantity_expr="If(C == 100, 2, 0)",
            qty_type="shares",
            entry_time="next_open",
            exit_time="next_open",
        ),
        _end_labeled_hourly_frame(),
        options={"timeframe": "1h", "bars_per_session": 2, "liquidate_on_end": False},
        initial_capital=100_000.0,
    )

    target = result["target"]
    assert target["metrics"]["decision_count"] == 2
    assert [fill["bar_index"] for fill in target["fills"]] == [2, 4]
    assert [fill["signed_quantity"] for fill in target["fills"]] == [2.0, -2.0]
    episode = target["trade_episodes"][0]
    assert episode["opened_bar"] == 2
    assert episode["closed_bar"] == 4
    assert episode["quantity"] == 2.0
    assert result["final_equity"] == 100_004.0


@pytest.mark.parametrize(
    ("timing", "expected_fill_bars", "expected_quantities"),
    [
        ("this_close", [1, 3], [2.0, -2.0]),
        ("next_close", [3, 5], [2.0, -2.0]),
    ],
)
@pytest.mark.parametrize("is_tracker", [False, True])
def test_scheduled_target_close_timings_use_mapped_daily_decisions(
    is_tracker,
    timing: str,
    expected_fill_bars: list[int],
    expected_quantities: list[float],
) -> None:
    frame = _end_labeled_hourly_frame()
    if timing == "next_close":
        tail = frame.iloc[-2:].copy()
        tail.index = pd.MultiIndex.from_product(
            [
                pd.DatetimeIndex(["2025-01-09 09:00", "2025-01-09 10:00"]),
                ["SYNTH"],
            ],
            names=["date", "symbol"],
        )
        frame = pd.concat([frame, tail])
        frame.attrs.update(timeframe="1h", bar_label="end")
    result = run_backtest(
        AdvancedStrategy(
            is_tracker=is_tracker,
            name=f"daily_target_{timing}",
            position_mode="target",
            side="long",
            decision_timeframe="1d",
            entry_setup="",
            exit_rule="",
            quantity_expr="If(C == 100, 2, 0)",
            qty_type="shares",
            entry_time=timing,
            exit_time=timing,
        ),
        frame,
        options={"timeframe": "1h", "bars_per_session": 2, "liquidate_on_end": False},
        initial_capital=100_000.0,
    )

    assert [fill["bar_index"] for fill in result["target"]["fills"]] == (
        expected_fill_bars
    )
    assert [fill["signed_quantity"] for fill in result["target"]["fills"]] == (
        expected_quantities
    )


def test_heterogeneous_target_executes_each_symbol_at_its_own_close() -> None:
    result = run_backtest(
        AdvancedStrategy(
            name="heterogeneous_target",
            position_mode="target",
            side="long",
            symbols=["A", "B"],
            session="mixed",
            decision_timeframe="1d",
            entry_setup="",
            exit_rule="",
            quantity_expr="If(C > 0, 2, 0)",
            qty_type="shares",
            entry_time="this_close",
            exit_time="this_close",
        ),
        _heterogeneous_session_frame(days=(6, 7)),
        options=_heterogeneous_session_options(liquidate_on_end=False),
        initial_capital=100_000.0,
    )

    fills = result["target"]["fills"]
    assert [(fill["symbol"], fill["bar_index"]) for fill in fills] == [
        ("A", 2),
        ("B", 5),
    ]
    assert [fill["signed_quantity"] for fill in fills] == [2.0, 2.0]


@pytest.mark.parametrize("is_tracker", [False, True])
def test_heterogeneous_target_adds_trims_flattens_and_reverses_at_owner_closes(is_tracker) -> None:
    frame = _heterogeneous_session_frame()
    dates = frame.index.get_level_values("date")
    symbols = frame.index.get_level_values("symbol")
    for day, a_close, b_close in ((6, 100.0, 200.0), (7, 110.0, 210.0), (8, 120.0, 220.0)):
        day_mask = dates.normalize() == pd.Timestamp(f"2025-01-{day:02d}", tz="UTC")
        frame.loc[day_mask & (symbols == "A"), ["O", "H", "L", "C"]] = a_close
        frame.loc[day_mask & (symbols == "B"), ["O", "H", "L", "C"]] = b_close

    result = run_backtest(
        AdvancedStrategy(
            is_tracker=is_tracker,
            name="heterogeneous_target_lifecycle",
            position_mode="target",
            side="long",
            symbols=["A", "B"],
            session="mixed",
            decision_timeframe="1d",
            entry_setup="",
            exit_rule="",
            quantity_expr=(
                "If(C == 100 or C == 200, 2, "
                "If(C == 110, 4, If(C == 210, 1, If(C == 120, 0, -1))))"
            ),
            qty_type="shares",
            entry_time="this_close",
            exit_time="this_close",
        ),
        frame,
        options=_heterogeneous_session_options(liquidate_on_end=False),
        initial_capital=100_000.0,
    )

    fills = result["target"]["fills"]
    assert [
        (fill["symbol"], fill["bar_index"], fill["signed_quantity"])
        for fill in fills
    ] == [
        ("A", 2, 2.0),
        ("B", 5, 2.0),
        ("A", 8, 2.0),
        ("B", 11, -1.0),
        ("A", 14, -4.0),
        ("B", 17, -2.0),
    ]
    if is_tracker:
        assert set(result["portfolio_equity_curve"]) == {100_000.0}



@pytest.mark.parametrize(
    ("exit_time", "exit_date", "exit_timestamp", "pnl"),
    [
        ("this_close", 3, pd.Timestamp("2025-01-07 10:00"), 6.0),
        ("next_open", 4, pd.Timestamp("2025-01-08 08:00"), 6.0),
    ],
)
def test_scheduled_market_exit_rule_uses_its_strategy_boundary(
    exit_time: str,
    exit_date: int,
    exit_timestamp: pd.Timestamp,
    pnl: float,
) -> None:
    result = run_backtest(
        _scheduled_strategy(exit_rule="C == 103", exit_time=exit_time),
        _end_labeled_hourly_frame(),
        options={"timeframe": "1h", "bars_per_session": 2, "liquidate_on_end": True},
        initial_capital=100_000.0,
    )

    assert len(result["trades"]) == 1
    trade = result["trades"][0]
    assert trade["entry_date"] == 2
    assert trade["exit_date"] == exit_date
    assert trade["exit_timestamp"] == exit_timestamp
    assert trade["exit_kind"] == "market"
    assert trade["pnl"] == pnl


def test_scheduled_next_close_exit_uses_the_following_completed_strategy_close() -> None:
    frame = _end_labeled_hourly_frame()
    final_rows = frame.iloc[-2:].copy()
    final_rows.index = pd.MultiIndex.from_product(
        [pd.DatetimeIndex(["2025-01-09 09:00", "2025-01-09 10:00"]), ["SYNTH"]],
        names=["date", "symbol"],
    )
    final_rows.loc[:, ["O", "H", "L", "C"]] = 106.0
    frame = pd.concat([frame, final_rows])
    frame.attrs.update(timeframe="1h", bar_label="end")

    result = run_backtest(
        _scheduled_strategy(exit_rule="C == 103", exit_time="next_close"),
        frame,
        options={"timeframe": "1h", "bars_per_session": 2, "liquidate_on_end": True},
        initial_capital=100_000.0,
    )

    trade = result["trades"][0]
    assert trade["exit_date"] == 5
    assert trade["exit_timestamp"] == pd.Timestamp("2025-01-08 10:00")
    assert trade["exit_kind"] == "market"
    assert trade["pnl"] == 12.0


@pytest.mark.parametrize("is_tracker", [False, True])
def test_scheduled_next_close_exit_does_not_use_an_incomplete_successor(is_tracker) -> None:
    result = run_backtest(
        _scheduled_strategy(is_tracker=is_tracker, exit_rule="C == 103", exit_time="next_close"),
        # 1/8 holds one of its two declared bars, so it is incomplete (Q6: a session that
        # holds its declared bars completes on its own; a missing later day is not needed).
        _end_labeled_hourly_frame().iloc[:-1],
        options={"timeframe": "1h", "bars_per_session": 2, "liquidate_on_end": True},
        initial_capital=100_000.0,
    )

    trade = result["trades"][0]
    assert trade["exit_timestamp"] == pd.Timestamp("2025-01-08 09:00")
    assert trade["exit_kind"] == "eod"
    if is_tracker:
        assert set(result["portfolio_equity_curve"]) == {100_000.0}


@pytest.mark.parametrize("is_tracker", [False, True])
def test_scheduled_partial_market_exit_keeps_residual_position_and_accounting(is_tracker) -> None:
    result = run_backtest(
        _scheduled_strategy(
            is_tracker=is_tracker,
            quantity=10,
            exit_rule="C == 103",
            exit_time="this_close",
            exit_qty="0.5",
        ),
        _end_labeled_hourly_frame(),
        options={
            "timeframe": "1h", "bars_per_session": 2,
            "liquidate_on_end": True,
            "accounting_audit": True,
            "account_ledger_audit": True,
        },
        initial_capital=100_000.0,
    )

    assert len(result["trades"]) == 2
    partial, residual = result["trades"]
    assert partial["partial"] is True
    assert partial["shares"] == 5.0
    assert partial["exit_timestamp"] == pd.Timestamp("2025-01-07 10:00")
    assert partial["exit_kind"] == "market"
    assert residual["partial"] is False
    assert residual["shares"] == 5.0
    assert residual["exit_kind"] == "eod"
    assert result["final_equity"] == 100_030.0
    if is_tracker:
        assert set(result["portfolio_equity_curve"]) == {100_000.0}


@pytest.mark.parametrize("is_tracker", [False, True])
def test_scheduled_partial_stop_freezes_exit_qty_at_its_creation_decision(is_tracker) -> None:
    frame = _end_labeled_hourly_frame()
    frame.loc[(pd.Timestamp("2025-01-07 10:00"), "SYNTH"), "L"] = 95.0

    result = run_backtest(
        _scheduled_strategy(
            is_tracker=is_tracker,
            quantity=10,
            exit_stop="FillPrice - 5",
            exit_stop_qty="if(C == 100, 0.5, 1)",
        ),
        frame,
        options={"timeframe": "1h", "bars_per_session": 2, "liquidate_on_end": True},
        initial_capital=100_000.0,
    )

    assert len(result["trades"]) == 2
    partial, residual = result["trades"]
    assert partial["partial"] is True
    assert partial["shares"] == 5.0
    assert partial["exit_price"] == 96.0
    assert partial["exit_kind"] == "stop"
    assert residual["shares"] == 5.0
    assert residual["exit_kind"] == "eod"
    if is_tracker:
        assert set(result["portfolio_equity_curve"]) == {100_000.0}


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_scheduled_partial_stop_fires_once_per_owner_period(bar_core, monkeypatch) -> None:
    """RealTest job 67ab26ea: a daily partial ExitStop (4 of 10 shares, stop 95) on
    hourly bars fills once per day. Lows of 94 on 1/8 10:00, 1/8 11:00 and 1/9 10:00:
    RealTest exits 4 on 1/8 and 4 on 1/9, 2 left (Photon re-fired 2.4 at 1/8 11:00)."""
    rows = []
    for day in (6, 7, 8, 9, 10):
        for hour in (10, 11, 12):
            low = 94.0 if (day, hour) in {(8, 10), (8, 11), (9, 10)} else 100.0
            rows.append({"date": pd.Timestamp(f"2025-01-{day:02d} {hour}:00"), "symbol": "PX",
                         "O": 100.0, "H": 100.0, "L": low, "C": 100.0, "V": 1_000_000.0})
    frame = pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()
    frame.attrs.update(timeframe="1h", bar_label="end")
    import photontest.engine.run as run_module

    real = run_module.run_simulation
    paths = []

    def forced(portfolio, **kwargs):
        kwargs["options"] = {**dict(kwargs.get("options") or {}), "bar_core": bar_core}
        state = real(portfolio, **kwargs)
        paths.append(state.core_path)
        return state

    monkeypatch.setattr(run_module, "run_simulation", forced)
    result = run_backtest(
        _scheduled_strategy(entry_setup="BarDate == 20250106", quantity=10, exit_stop="95",
                            exit_stop_qty="min(1, max(0, (4) / position_shares))"),
        frame,
        options={"timeframe": "1h", "bars_per_session": 3, "liquidate_on_end": True},
        initial_capital=100_000.0,
    )
    assert paths == (["core"] if bar_core == "auto" else [None])
    exits = [(str(trade["exit_timestamp"]), trade["shares"], trade["exit_kind"])
             for trade in result["trades"]]
    assert exits == [("2025-01-08 10:00:00", 4.0, "stop"), ("2025-01-09 10:00:00", 4.0, "stop"),
                     ("2025-01-10 12:00:00", 2.0, "eod")]


def test_scheduled_partial_exit_keeps_the_last_position_slot_occupied() -> None:
    labels = pd.DatetimeIndex(
        f"2025-01-{day:02d} {hour:02d}:00"
        for day in (6, 7, 8, 9)
        for hour in (9, 10)
    )
    close_a = [99, 100, 102, 103, 104, 105, 106, 107]
    close_b = [60, 60, 60, 60, 60, 50, 60, 60]
    rows = []
    for row_index in range(len(labels)):
        for close in (close_a[row_index], close_b[row_index]):
            rows.append((close, close + 1, close - 1, close, 1_000.0))
    frame = pd.DataFrame(
        rows,
        index=pd.MultiIndex.from_product(
            [labels, ["A", "B"]], names=["date", "symbol"]
        ),
        columns=list("OHLCV"),
    )
    frame.attrs.update(timeframe="1h", bar_label="end")

    result = run_backtest(
        _scheduled_strategy(
            name="partial",
            entry_setup="(C == 100) or (C == 105) or (C == 50)",
            quantity=10,
            exit_rule="C == 103",
            exit_time="this_close",
            exit_qty="0.5",
            max_positions=1,
            allow_pyramid=True,
            max_pyramid=1,
        ),
        frame,
        options={
            "timeframe": "1h", "bars_per_session": 2,
            "liquidate_on_end": True,
            "accounting_audit": True,
            "account_ledger_audit": True,
        },
        initial_capital=100_000.0,
    )

    assert result["entry_signal_matches"] == 3
    assert {trade["symbol"] for trade in result["trades"]} == {"A"}
    assert [trade["shares"] for trade in result["trades"]] == [5.0, 15.0]
    assert result["trades"][0]["partial"] is True
    assert result["final_equity"] == 100_040.0


def test_scheduled_next_open_exit_on_minute_source_with_hourly_test_clock() -> None:
    result = run_backtest(
        _scheduled_strategy(exit_rule="C == 102", exit_time="next_open"),
        _minute_session_frame(),
        options={
            "timeframe": "1h",
            "calendar": "XNYS",
            "timezone": "UTC",
            "time_index_guard": "off",
            "liquidate_on_end": True,
        },
        initial_capital=100_000.0,
    )

    trade = result["trades"][0]
    assert trade["entry_timestamp"] == pd.Timestamp("2025-01-07 14:30Z")
    assert trade["exit_timestamp"] == pd.Timestamp("2025-01-08 14:30Z")
    assert trade["entry_price"] == 101.0
    assert trade["exit_price"] == 103.0


@pytest.mark.parametrize(
    ("exit_time", "exit_timestamp"),
    [
        ("this_close", pd.Timestamp("2025-01-08 21:00Z")),  # bought on 1/7, one day later
        ("next_open", pd.Timestamp("2025-01-08 14:30Z")),
    ],
)
def test_scheduled_bars_held_uses_strategy_decisions_for_exit_and_report(
    exit_time: str, exit_timestamp: pd.Timestamp
) -> None:
    result = run_backtest(
        _scheduled_strategy(exit_rule="BarsHeld == 1", exit_time=exit_time),
        _minute_session_frame(),
        options={
            "timeframe": "1h",
            "calendar": "XNYS",
            "timezone": "UTC",
            "time_index_guard": "off",
            "liquidate_on_end": True,
        },
        initial_capital=100_000.0,
    )

    trade = result["trades"][0]
    assert trade["entry_timestamp"] == pd.Timestamp("2025-01-07 14:30Z")
    assert trade["exit_timestamp"] == exit_timestamp
    assert trade["exit_kind"] == "market"
    assert trade["bars_held"] == 1


def test_scheduled_percent_next_open_sizes_at_decision_price_before_gap() -> None:
    frame = _end_labeled_hourly_frame()
    gap_row = (pd.Timestamp("2025-01-07 09:00"), "SYNTH")
    frame.loc[gap_row, ["O", "H", "L", "C"]] = [200.0, 200.0, 200.0, 200.0]

    result = run_backtest(
        _scheduled_strategy(qty_type="percent", quantity=0.1),
        frame,
        options={
            "timeframe": "1h", "bars_per_session": 2,
            "liquidate_on_end": True,
            "allocator_mode": "realtest",
            "selector_mode": "realtest",
            "working_orders_mode": "creation_time",
        },
        initial_capital=100_000.0,
    )

    trade = result["trades"][0]
    assert trade["entry_price"] == 200.0
    assert trade["shares"] == 100.0


def test_scheduled_runtime_quantity_uses_decision_price_and_current_equity() -> None:
    frame = _end_labeled_hourly_frame()
    frame.loc[
        (pd.Timestamp("2025-01-07 09:00"), "SYNTH"), ["O", "H", "L", "C"]
    ] = 200.0

    result = run_backtest(
        _scheduled_strategy(quantity_expr="Equity / C / 100"),
        frame,
        options={"timeframe": "1h", "bars_per_session": 2, "liquidate_on_end": True},
        initial_capital=100_000.0,
    )

    trade = result["trades"][0]
    assert trade["entry_price"] == 200.0
    assert trade["shares"] == 10.0


def test_scheduled_runtime_exit_rule_uses_open_trade_state_at_owner_decision() -> None:
    result = run_backtest(
        _scheduled_strategy(exit_rule="FillPrice > 0", exit_time="this_close"),
        _end_labeled_hourly_frame(),
        options={"timeframe": "1h", "bars_per_session": 2, "liquidate_on_end": True},
        initial_capital=100_000.0,
    )

    trade = result["trades"][0]
    assert trade["entry_timestamp"] == pd.Timestamp("2025-01-07 08:00")
    assert trade["exit_timestamp"] == pd.Timestamp("2025-01-07 10:00")
    assert trade["exit_kind"] == "market"
    assert trade["pnl"] == 6.0


@pytest.mark.parametrize(
    ("marked_price", "expected_shares"), [(100.0, 100.0), (200.0, 100.0)]
)
def test_scheduled_percent_next_open_sizes_from_the_decision_close_equity(
    marked_price: float, expected_shares: float
) -> None:
    """A Daily NextOpen sizes from the account at the decision day's close (RealTest
    S.Alloc, jobs 610f7bfb and 23b0e684), not the fill bar's open: HOLD's jump to
    ``marked_price`` at the next day's first bar does not change the 10% size."""
    labels = pd.DatetimeIndex(
        [
            "2025-01-06 09:00",
            "2025-01-06 10:00",
            "2025-01-07 09:00",
            "2025-01-07 10:00",
            "2025-01-08 09:00",
            "2025-01-08 10:00",
        ]
    )
    rows: list[dict[str, object]] = []
    for row_index, label in enumerate(labels):
        for symbol in ("HOLD", "SYNTH"):
            price = marked_price if symbol == "HOLD" and row_index >= 2 else 100.0
            rows.append(
                {
                    "date": label,
                    "symbol": symbol,
                    "O": price,
                    "H": price,
                    "L": price,
                    "C": price,
                    "V": 1_000.0,
                }
            )
    frame = pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()
    frame.attrs.update(timeframe="1h", bar_label="end")
    seed = _scheduled_strategy(
        name="seed",
        symbols=["HOLD"],
        decision_timeframe="1h",
        entry_setup="BarDate == 20250106 and BarTime == 900",
        entry_time="this_close",
        qty_type="shares",
        quantity=100,
    )
    target = _scheduled_strategy(
        name="target",
        symbols=["SYNTH"],
        qty_type="percent",
        quantity=0.1,
    )

    result = run_backtest(
        [seed, target],
        frame,
        options={
            "timeframe": "1h", "bars_per_session": 2,
            "liquidate_on_end": True,
            "allocator_mode": "realtest",
            "selector_mode": "realtest",
            "working_orders_mode": "creation_time",
        },
        initial_capital=100_000.0,
    )

    target_trade = _strategy_result(result, "target")["trades"][0]
    assert target_trade["entry_price"] == 100.0
    assert target_trade["shares"] == expected_shares


def test_daily_setup_gates_destination_session_without_disabling_carried_exit() -> None:
    labels = pd.DatetimeIndex(
        [
            "2025-01-06 09:00",
            "2025-01-06 10:00",
            "2025-01-07 09:00",
            "2025-01-07 10:00",
            "2025-01-08 09:00",
            "2025-01-08 10:00",
            "2025-01-09 09:00",
            "2025-01-09 10:00",
        ]
    )
    closes = {
        "HOLD": [90.0, 100.0, 90.0, 90.0, 80.0, 80.0, 80.0, 80.0],
        "REPLACE": [70.0, 70.0, 50.0, 50.0, 60.0, 60.0, 60.0, 60.0],
    }
    opens = {
        "HOLD": [90.0, 90.0, 110.0, 90.0, 80.0, 80.0, 80.0, 80.0],
        "REPLACE": [70.0, 70.0, 50.0, 50.0, 55.0, 60.0, 60.0, 60.0],
    }
    rows: list[dict[str, object]] = []
    for row_index, label in enumerate(labels):
        for symbol in ("HOLD", "REPLACE"):
            open_price = opens[symbol][row_index]
            close_price = closes[symbol][row_index]
            rows.append(
                {
                    "date": label,
                    "symbol": symbol,
                    "O": open_price,
                    "H": max(open_price, close_price),
                    "L": min(open_price, close_price),
                    "C": close_price,
                    "V": 2_000.0 if row_index < 2 else 20.0,
                }
            )
    frame = pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()
    frame.attrs.update(timeframe="1h", bar_label="end")
    strategy = _scheduled_strategy(
        name="daily_gate",
        symbols=["HOLD", "REPLACE"],
        entry_setup="C == 100 or C == 50",
        daily_setup="V > 1000",
        exit_rule="C == 80",
        exit_time="this_close",
        quantity=1,
        max_positions=2,
    )

    result = run_backtest(
        strategy,
        frame,
        options={"timeframe": "1h", "bars_per_session": 2, "liquidate_on_end": True},
        initial_capital=100_000.0,
    )

    assert result["entry_signal_matches"] == 2
    assert len(result["trades"]) == 1
    trade = result["trades"][0]
    assert trade["symbol"] == "HOLD"
    assert trade["entry_timestamp"] == pd.Timestamp("2025-01-07 08:00")
    assert trade["exit_timestamp"] == pd.Timestamp("2025-01-08 10:00")
    assert trade["exit_kind"] == "market"


@pytest.mark.parametrize(
    ("price_field", "price_expression", "later_ohlc", "expected_price", "expected_kind"),
    [
        ("entry_limit", "C - 5", (102.0, 103.0, 94.0, 101.0), 95.0, "limit"),
        ("entry_stop", "C + 5", (106.0, 107.0, 104.0, 106.0), 106.0, "stop"),
    ],
)
def test_scheduled_daily_price_order_rests_through_later_source_bar(
    price_field: str,
    price_expression: str,
    later_ohlc: tuple[float, float, float, float],
    expected_price: float,
    expected_kind: str,
) -> None:
    frame = _end_labeled_hourly_frame()
    later_row = (pd.Timestamp("2025-01-07 10:00"), "SYNTH")
    frame.loc[later_row, ["O", "H", "L", "C"]] = later_ohlc
    strategy = _scheduled_strategy(
        entry_time="intraday",
        **{price_field: price_expression},
    )

    result = run_backtest(
        strategy,
        frame,
        options={
            "timeframe": "1h", "bars_per_session": 2,
            "liquidate_on_end": True,
            "allocator_mode": "realtest",
            "selector_mode": "realtest",
            "working_orders_mode": "creation_time",
        },
        initial_capital=100_000.0,
    )

    assert result["entry_signal_matches"] == 1
    assert len(result["trades"]) == 1
    trade = result["trades"][0]
    assert trade["entry_date"] == 3
    assert trade["entry_timestamp"] == pd.Timestamp("2025-01-07 09:00")
    assert trade["entry_price"] == expected_price
    assert trade["entry_kind"] == expected_kind
    assert trade["shares"] == 3.0


@pytest.mark.parametrize("working_orders_mode", ["creation_time"])
def test_scheduled_day_entry_rests_beyond_one_hourly_strategy_bar(
    working_orders_mode: str,
) -> None:
    common = dict(
        name="hourly_day",
        side="long",
        decision_timeframe="1h",
        entry_setup="C == 100",
        entry_time="intraday",
        entry_limit="C - 10",
        exit_rule="False",
        qty_type="shares",
        quantity=1,
        max_positions=1,
    )
    options = {
        "timeframe": "30m",
        "working_orders_mode": working_orders_mode,
        "liquidate_on_end": True,
    }

    bar_result = run_backtest(
        AdvancedStrategy(**common),
        _hourly_day_tif_entry_frame(),
        options={**options, "working_orders_mode": "creation_time"},
        initial_capital=100_000.0,
    )
    day_result = run_backtest(
        AdvancedStrategy(**common, entry_order_tif="day"),
        _hourly_day_tif_entry_frame(),
        options=options,
        initial_capital=100_000.0,
    )

    assert bar_result["trades"] == []
    assert len(day_result["trades"]) == 1
    trade = day_result["trades"][0]
    assert trade["entry_timestamp"] == pd.Timestamp("2025-01-06 10:00")
    assert trade["entry_price"] == 90.0
    assert trade["shares"] == 1.0


def test_scheduled_day_exit_freezes_level_until_next_logical_session() -> None:
    common = dict(
        name="hourly_day_exit",
        side="long",
        decision_timeframe="1h",
        entry_setup="C == 100",
        entry_time="next_open",
        exit_rule="False",
        exit_stop="C - 10",
        qty_type="shares",
        quantity=1,
        max_positions=1,
    )
    options = {"timeframe": "30m", "liquidate_on_end": True}

    bar_result = run_backtest(
        AdvancedStrategy(**common),
        _hourly_day_tif_exit_frame(),
        options=options,
        initial_capital=100_000.0,
    )
    day_result = run_backtest(
        AdvancedStrategy(**common, exit_stop_tif="day"),
        _hourly_day_tif_exit_frame(),
        options=options,
        initial_capital=100_000.0,
    )

    bar_trade = bar_result["trades"][0]
    day_trade = day_result["trades"][0]
    assert bar_trade["exit_price"] == 110.0
    assert bar_trade["exit_timestamp"] == pd.Timestamp("2025-01-07 09:30")
    assert day_trade["exit_price"] == 90.0
    assert day_trade["exit_timestamp"] == pd.Timestamp("2025-01-07 11:30")


def test_scheduled_day_exit_renews_from_prior_close_before_next_session_range() -> None:
    frame = _hourly_day_tif_exit_frame()
    jan7 = (slice("2025-01-07", "2025-01-07"), slice(None))
    frame.loc[jan7, "L"] = 95.0
    frame.loc[jan7, "H"] = 121.0
    frame.loc[jan7, "C"] = 120.0
    frame.loc[(pd.Timestamp("2025-01-08 09:00"), "SYNTH"), ["O", "H", "L", "C"]] = [
        120.0,
        121.0,
        105.0,
        115.0,
    ]

    result = run_backtest(
        AdvancedStrategy(
            name="day_renewal",
            side="long",
            decision_timeframe="1h",
            entry_setup="C == 100",
            entry_time="next_open",
            exit_rule="False",
            exit_stop="C - 10",
            exit_stop_tif="day",
            qty_type="shares",
            quantity=1,
            max_positions=1,
        ),
        frame,
        options={"timeframe": "30m", "liquidate_on_end": True},
        initial_capital=100_000.0,
    )

    trade = result["trades"][0]
    assert trade["exit_kind"] == "stop"
    assert trade["exit_price"] == 110.0
    assert trade["exit_timestamp"] == pd.Timestamp("2025-01-08 09:00")


@pytest.mark.parametrize("is_tracker", [False, True])
def test_scheduled_day_entry_survives_split_session_but_cannot_fill_in_break(is_tracker) -> None:
    labels = pd.date_range("2025-01-06 08:30Z", "2025-01-06 14:00Z", freq="30min")
    frame = pd.DataFrame(
        {"O": 110.0, "H": 111.0, "L": 109.0, "C": 110.0, "V": 1_000.0},
        index=pd.MultiIndex.from_product(
            [labels, ["SYNTH"]], names=["date", "symbol"]
        ),
    )
    frame.loc[(pd.Timestamp("2025-01-06 09:00Z"), "SYNTH"), "C"] = 100.0
    frame.loc[(pd.Timestamp("2025-01-06 09:00Z"), "SYNTH"), "L"] = 99.0
    frame.loc[(pd.Timestamp("2025-01-06 10:30Z"), "SYNTH"), "L"] = 80.0
    frame.loc[(pd.Timestamp("2025-01-06 14:00Z"), "SYNTH"), "L"] = 85.0
    frame.attrs.update(timeframe="30m", bar_label="end")
    common = dict(is_tracker=is_tracker,
        name="split_day",
        side="long",
        decision_timeframe="1h",
        session="split",
        entry_setup="C == 100",
        entry_time="intraday",
        entry_limit="C - 10",
        exit_rule="False",
        qty_type="shares",
        quantity=1,
        max_positions=1,
    )
    options = {
        "timeframe": "30m",
        "sessions": {"split": "08:00 - 10:00, 12:00 - 14:00"},
        "working_orders_mode": "creation_time",
        "liquidate_on_end": True,
    }

    bar_result = run_backtest(
        AdvancedStrategy(**common), frame, options=options, initial_capital=100_000.0
    )
    day_result = run_backtest(
        AdvancedStrategy(**common, entry_order_tif="day"),
        frame,
        options=options,
        initial_capital=100_000.0,
    )

    assert bar_result["trades"] == []
    assert len(day_result["trades"]) == 1
    trade = day_result["trades"][0]
    assert trade["entry_price"] == 90.0
    assert trade["entry_timestamp"] == pd.Timestamp("2025-01-06 13:30Z")
    if is_tracker:
        assert set(day_result["portfolio_equity_curve"]) == {100_000.0}


@pytest.mark.parametrize("is_tracker", [False, True])
def test_scheduled_daily_price_order_expires_at_missing_owner_endpoint(is_tracker) -> None:
    frame = _minute_session_frame()
    timestamps = frame.index.get_level_values("date")
    incomplete_destination = (
        (timestamps.normalize() == pd.Timestamp("2025-01-07", tz="UTC"))
        & (timestamps > pd.Timestamp("2025-01-07 20:00Z"))
    )
    frame = frame.loc[~incomplete_destination].copy()
    jan8 = frame.index.get_level_values("date").normalize() == pd.Timestamp(
        "2025-01-08", tz="UTC"
    )
    frame.loc[jan8, ["O", "H", "L", "C"]] = [90.0, 91.0, 89.0, 90.0]
    frame.attrs.update(timeframe="1m", bar_label="end")

    result = run_backtest(
        _scheduled_strategy(is_tracker=is_tracker, entry_time="intraday", entry_limit="C - 5"),
        frame,
        options={
            "timeframe": "1h",
            "calendar": "XNYS",
            "timezone": "UTC",
            "time_index_guard": "off",
            "liquidate_on_end": True,
            "allocator_mode": "realtest",
            "selector_mode": "realtest",
            "working_orders_mode": "creation_time",
        },
        initial_capital=100_000.0,
    )

    assert result["entry_signal_matches"] == 1
    assert result["trades"] == []
    if is_tracker:
        assert set(result["portfolio_equity_curve"]) == {100_000.0}


def test_scheduled_daily_limit_fills_on_fine_source_below_test_clock() -> None:
    frame = _minute_session_frame()
    touch = (pd.Timestamp("2025-01-07 16:31Z"), "SYNTH")
    frame.loc[touch, ["O", "H", "L", "C"]] = [97.0, 98.0, 94.0, 96.0]

    result = run_backtest(
        _scheduled_strategy(entry_time="intraday", entry_limit="C - 5"),
        frame,
        options={
            "timeframe": "1h",
            "calendar": "XNYS",
            "timezone": "UTC",
            "time_index_guard": "off",
            "liquidate_on_end": True,
            "allocator_mode": "realtest",
            "selector_mode": "realtest",
            "working_orders_mode": "creation_time",
        },
        initial_capital=100_000.0,
    )

    assert len(result["trades"]) == 1
    trade = result["trades"][0]
    assert trade["entry_timestamp"] == pd.Timestamp("2025-01-07 16:30Z")
    assert trade["entry_price"] == 95.0
    assert trade["entry_kind"] == "limit"
    assert trade["shares"] == 3.0


def test_scheduled_protective_stop_survives_false_daily_setup_session() -> None:
    frame = _end_labeled_hourly_frame()
    frame.loc[(slice("2025-01-06", "2025-01-06"), slice(None)), "V"] = 2_000.0
    frame.loc[(slice("2025-01-07", "2025-01-08"), slice(None)), "V"] = 20.0
    frame.loc[
        (pd.Timestamp("2025-01-07 10:00"), "SYNTH"), ["O", "H", "L", "C"]
    ] = [102.0, 103.0, 99.0, 100.0]
    frame.loc[
        (pd.Timestamp("2025-01-08 09:00"), "SYNTH"), ["O", "H", "L", "C"]
    ] = [100.0, 101.0, 94.0, 96.0]
    strategy = _scheduled_strategy(
        entry_setup="C == 100",
        daily_setup="V > 1000",
        exit_stop="95",
        quantity=1,
    )

    result = run_backtest(
        strategy,
        frame,
        options={
            "timeframe": "1h", "bars_per_session": 2,
            "liquidate_on_end": True,
            "working_orders_mode": "creation_time",
        },
        initial_capital=100_000.0,
    )

    assert result["entry_signal_matches"] == 2
    assert len(result["trades"]) == 1
    trade = result["trades"][0]
    assert trade["entry_timestamp"] == pd.Timestamp("2025-01-07 08:00")
    assert trade["exit_timestamp"] == pd.Timestamp("2025-01-08 09:00")
    assert trade["exit_price"] == 95.0
    assert trade["exit_kind"] == "stop"


@pytest.mark.parametrize(
    ("field", "later_ohlc", "expected_price", "expected_kind"),
    [
        ("exit_stop", (102.0, 103.0, 95.0, 102.0), 96.0, "stop"),
        ("exit_limit", (102.0, 107.0, 101.0, 106.0), 106.0, "limit"),
    ],
)
def test_scheduled_dynamic_protection_freezes_fill_based_level_for_owner_period(
    field: str,
    later_ohlc: tuple[float, float, float, float],
    expected_price: float,
    expected_kind: str,
) -> None:
    frame = _end_labeled_hourly_frame()
    frame.loc[
        (pd.Timestamp("2025-01-07 10:00"), "SYNTH"), ["O", "H", "L", "C"]
    ] = later_ohlc
    expression = "FillPrice - 5" if field == "exit_stop" else "FillPrice + 5"

    result = run_backtest(
        _scheduled_strategy(**{field: expression}),
        frame,
        options={"timeframe": "1h", "bars_per_session": 2, "liquidate_on_end": True},
        initial_capital=100_000.0,
    )

    trade = result["trades"][0]
    assert trade["entry_price"] == 101.0
    assert trade["exit_timestamp"] == pd.Timestamp("2025-01-07 10:00")
    assert trade["exit_price"] == expected_price
    assert trade["exit_kind"] == expected_kind


def test_scheduled_dynamic_protection_refreshes_at_next_owner_period() -> None:
    frame = _end_labeled_hourly_frame()
    frame.loc[
        (pd.Timestamp("2025-01-07 10:00"), "SYNTH"), ["O", "H", "L", "C"]
    ] = [102.0, 111.0, 99.0, 110.0]
    frame.loc[
        (pd.Timestamp("2025-01-08 09:00"), "SYNTH"), ["O", "H", "L", "C"]
    ] = [108.0, 109.0, 104.0, 108.0]

    result = run_backtest(
        _scheduled_strategy(exit_stop="C - 5"),
        frame,
        options={"timeframe": "1h", "bars_per_session": 2, "liquidate_on_end": True},
        initial_capital=100_000.0,
    )

    trade = result["trades"][0]
    assert trade["exit_timestamp"] == pd.Timestamp("2025-01-08 09:00")
    assert trade["exit_price"] == 105.0
    assert trade["exit_kind"] == "stop"


def test_scheduled_gap_protection_uses_actual_fillprice_not_decision_price() -> None:
    frame = _end_labeled_hourly_frame()
    frame.loc[
        (pd.Timestamp("2025-01-07 09:00"), "SYNTH"), ["O", "H", "L", "C"]
    ] = [110.0, 110.0, 109.0, 110.0]
    frame.loc[
        (pd.Timestamp("2025-01-07 10:00"), "SYNTH"), ["O", "H", "L", "C"]
    ] = [105.0, 106.0, 100.0, 102.0]

    result = run_backtest(
        _scheduled_strategy(exit_stop="FillPrice * 0.95"),
        frame,
        options={"timeframe": "1h", "bars_per_session": 2, "liquidate_on_end": True},
        initial_capital=100_000.0,
    )

    trade = result["trades"][0]
    assert trade["entry_price"] == 110.0
    assert trade["exit_timestamp"] == pd.Timestamp("2025-01-07 10:00")
    assert trade["exit_price"] == 104.5
    assert trade["exit_kind"] == "stop"


def test_scheduled_creation_time_spill_fills_within_owner_then_expires() -> None:
    frame = _end_labeled_hourly_frame()
    frame.loc[:, "V"] = 10.0
    frame.loc[
        (pd.Timestamp("2025-01-07 09:00"), "SYNTH"), ["O", "H", "L", "C"]
    ] = [96.0, 97.0, 94.0, 96.0]
    frame.loc[
        (pd.Timestamp("2025-01-07 10:00"), "SYNTH"), ["O", "H", "L", "C"]
    ] = [96.0, 97.0, 94.0, 96.0]
    frame.loc[
        (pd.Timestamp("2025-01-08 09:00"), "SYNTH"), ["O", "H", "L", "C"]
    ] = [90.0, 91.0, 89.0, 90.0]

    result = run_backtest(
        _scheduled_strategy(
            entry_time="intraday",
            entry_limit="C - 5",
            quantity=15,
        ),
        frame,
        options={
            "timeframe": "1h", "bars_per_session": 2,
            "liquidate_on_end": True,
            "allocator_mode": "realtest",
            "selector_mode": "realtest",
            "working_orders_mode": "creation_time",
            "max_volume_participation": 0.5,
            "volume_overflow": "spill",
        },
        initial_capital=100_000.0,
    )

    trade = result["trades"][0]
    assert trade["entry_timestamp"] == pd.Timestamp("2025-01-07 08:00")
    assert trade["entry_price"] == 95.0
    assert trade["shares"] == 10.0


def test_scheduled_pending_entry_cannot_fill_outside_named_owner_window() -> None:
    frame = _named_early_session_frame()
    frame.loc[
        (pd.Timestamp("2025-01-07 10:00Z"), "SYNTH"), ["O", "H", "L", "C"]
    ] = [94.0, 96.0, 90.0, 94.0]

    result = run_backtest(
        _scheduled_strategy(
            session="early",
            entry_setup="BarDate == 20250106",
            entry_time="intraday",
            entry_limit="C - 5",
            quantity=1,
        ),
        frame,
        options={
            "timeframe": "30m",
            "sessions": {"early": "08:00 - 09:30"},
            "working_orders_mode": "creation_time",
            "liquidate_on_end": True,
        },
        initial_capital=100_000.0,
    )

    assert result["entry_signal_matches"] == 1
    assert result["trades"] == []


def test_scheduled_protection_skips_outside_named_window_then_fills_inside() -> None:
    frame = _named_early_session_frame()
    frame.loc[
        (pd.Timestamp("2025-01-07 10:00Z"), "SYNTH"), ["O", "H", "L", "C"]
    ] = [94.0, 96.0, 90.0, 94.0]
    frame.loc[
        (pd.Timestamp("2025-01-08 08:30Z"), "SYNTH"), ["O", "H", "L", "C"]
    ] = [100.0, 101.0, 94.0, 96.0]

    result = run_backtest(
        _scheduled_strategy(
            session="early",
            entry_setup="BarDate == 20250106",
            exit_stop="95",
            quantity=1,
        ),
        frame,
        options={
            "timeframe": "30m",
            "sessions": {"early": "08:00 - 09:30"},
            "working_orders_mode": "creation_time",
            "liquidate_on_end": True,
        },
        initial_capital=100_000.0,
    )

    trade = result["trades"][0]
    assert trade["entry_timestamp"] == pd.Timestamp("2025-01-07 08:00Z")
    assert trade["exit_timestamp"] == pd.Timestamp("2025-01-08 08:30Z")
    assert trade["exit_price"] == 95.0
    assert trade["exit_kind"] == "stop"


def test_heterogeneous_this_close_uses_one_shared_max_positions_budget() -> None:
    result = run_backtest(
        _scheduled_strategy(
            name="mixed",
            session="mixed",
            entry_setup="BarDate == 20250106",
            entry_time="this_close",
            quantity=1,
            max_positions=1,
        ),
        _heterogeneous_session_frame(),
        options=_heterogeneous_session_options(
            liquidate_on_end=True,
            accounting_audit=True,
            account_ledger_audit=True,
        ),
        initial_capital=100_000.0,
    )

    assert result["entry_signal_matches"] == 2
    assert len(result["trades"]) == 1
    trade = result["trades"][0]
    assert trade["symbol"] == "A"
    assert trade["entry_timestamp"] == pd.Timestamp("2025-01-06 09:30Z")
    assert trade["entry_price"] == 100.0


def test_heterogeneous_runtime_entry_setup_uses_each_symbols_source_row() -> None:
    result = run_backtest(
        _scheduled_strategy(
            name="mixed_runtime",
            session="mixed",
            entry_setup="Extern(@combined, PositionSum(1)) >= 0",
            entry_time="this_close",
            quantity=1,
            max_positions=2,
        ),
        _heterogeneous_session_frame(days=(6, 7)),
        options=_heterogeneous_session_options(liquidate_on_end=True),
        initial_capital=100_000.0,
    )

    assert {(trade["symbol"], trade["entry_timestamp"]) for trade in result["trades"]} == {
        ("A", pd.Timestamp("2025-01-06 09:30Z")),
        ("B", pd.Timestamp("2025-01-06 11:00Z")),
    }


def test_heterogeneous_runtime_static_gate_uses_each_symbols_source_row() -> None:
    result = run_backtest(
        _scheduled_strategy(
            name="mixed_runtime_gate",
            session="mixed",
            entry_setup="Eligible and Extern(@combined, PositionSum(1)) >= 0",
            entry_time="this_close",
            quantity=1,
            max_positions=2,
        ),
        _heterogeneous_session_frame(days=(6, 7)),
        options=_heterogeneous_session_options(
            liquidate_on_end=True,
            data_definitions={
                "Eligible": {"expression": "C > 0 and BarDate == 20250106", "bar_size": "1d"}
            },
        ),
        initial_capital=100_000.0,
    )

    assert {(trade["symbol"], trade["entry_timestamp"]) for trade in result["trades"]} == {
        ("A", pd.Timestamp("2025-01-06 09:30Z")),
        ("B", pd.Timestamp("2025-01-06 11:00Z")),
    }


def test_heterogeneous_runtime_numeric_static_gate_uses_truth_values() -> None:
    result = run_backtest(
        _scheduled_strategy(
            name="numeric_runtime_gate",
            session="mixed",
            entry_setup="Numeric and Extern(@combined, PositionSum(1)) >= 0",
            entry_time="this_close",
            quantity=1,
            max_positions=2,
        ),
        _heterogeneous_session_frame(days=(6, 7)),
        options=_heterogeneous_session_options(
            liquidate_on_end=True,
            data_definitions={
                "Numeric": {"expression": "if(C > 150, 1, 0)", "bar_size": "1d"}
            },
        ),
        initial_capital=100_000.0,
    )

    assert {(trade["symbol"], trade["entry_timestamp"]) for trade in result["trades"]} == {
        ("B", pd.Timestamp("2025-01-06 11:00Z")),
    }


def test_heterogeneous_uniform_true_scope_or_keeps_each_symbols_source_row() -> None:
    result = run_backtest(
        _scheduled_strategy(
            name="mixed_true_scope_or",
            session="mixed",
            entry_setup="Eligible and (Extern(@combined, Shares == 0) or AllowOpposite)",
            entry_time="this_close",
            quantity=1,
            max_positions=2,
        ),
        _heterogeneous_session_frame(days=(6, 7)),
        options=_heterogeneous_session_options(
            liquidate_on_end=True,
            data_definitions={
                "Eligible": {"expression": "C > 0 and BarDate == 20250106", "bar_size": "1d"},
                "AllowOpposite": {"expression": "1", "bar_size": "1d"},
            },
        ),
        initial_capital=100_000.0,
    )
    assert {(trade["symbol"], trade["entry_timestamp"]) for trade in result["trades"]} == {
        ("A", pd.Timestamp("2025-01-06 09:30Z")),
        ("B", pd.Timestamp("2025-01-06 11:00Z")),
    }


def test_runtime_entry_static_gate_selects_existing_selective_conjunct() -> None:
    from photontest.engine.compiler import _entry_setup_static_gate
    from photontest.engine.strategy_clock import ClockRows
    from photontest.expr_parser import parse_expression

    eligible = np.array([[False, False], [False, True]])
    numeric = np.array([[1.0, float("nan")], [0.0, 1.0]])
    matrices = {"Eligible": eligible, "Numeric": numeric,
                "C": np.array([[9.0, 12.0], [11.0, 8.0]]),
                "__strategy_clock_decision_1d": np.array([[False, False], [True, False]])}
    runtime = "Extern(@combined, PositionSum(1)) >= 0"

    assert _entry_setup_static_gate(
        parse_expression(f"Eligible and {runtime}"), matrices
    ) is eligible
    assert _entry_setup_static_gate(
        parse_expression(f"Eligible or {runtime}"), matrices
    ) is None
    # a numeric gate is boolified: NaN is no signal (RES-11)
    np.testing.assert_array_equal(_entry_setup_static_gate(
        parse_expression(f"Numeric and {runtime}"), matrices
    ), [[True, False], [False, True]])
    assert _entry_setup_static_gate(
        parse_expression(f"Numeric and Eligible and {runtime}"), matrices
    ) is eligible
    assert _entry_setup_static_gate(
        parse_expression(f"__strategy_clock_decision_1d and Eligible and {runtime}"), matrices
    ) is eligible
    assert _entry_setup_static_gate(
        parse_expression(f"C > 10 and {runtime}"), matrices
    ) is None
    assert _entry_setup_static_gate(
        parse_expression(f"(C > 10 or {runtime})"), matrices
    ) is None

    compact = ClockRows(
        np.array([[0.0, 0.0], [0.0, 1.0], [0.0, 0.0]]),
        np.array([0, 0, 0, 1, 1], dtype=np.int32),
    )
    gate = _entry_setup_static_gate(
        parse_expression(f"Numeric and Compact and {runtime}"),
        {"Numeric": np.ones((5, 2)), "Compact": compact},
    )
    assert isinstance(gate, ClockRows) and gate.bar_to_row is compact.bar_to_row
    np.testing.assert_array_equal(gate[3], [False, True])


def test_uniform_true_entry_or_reduces_flat_scope_check_only_when_proven() -> None:
    from photontest.engine.compiler import _reduce_uniform_true_entry_or
    from photontest.engine.strategy_clock import ClockRows
    from photontest.expr_ast import walk
    from photontest.expr_parser import parse_expression

    source = parse_expression(
        "Eligible and (Extern(@shorts, Shares == 0) or AllowOpposite)"
    )
    matrices = {
        "Eligible": np.array([[True, False], [True, True]]),
        "AllowOpposite": np.array([[1.0, 5.0], [2.0, -1.0]]),
    }
    reduced = _reduce_uniform_true_entry_or(source, matrices)
    assert reduced != source
    assert not any(
        getattr(node, "name", "").lower() == "extern"
        for node in walk(reduced)
    )

    matrices["AllowOpposite"][0, 0] = 0.0
    assert _reduce_uniform_true_entry_or(source, matrices) == source
    matrices["AllowOpposite"][0, 0] = np.nan   # a missing cell is not true (CMP-05)
    assert _reduce_uniform_true_entry_or(source, matrices) == source

    matrices["AllowOpposite"] = ClockRows(
        np.array([[1.0, 4.0], [0.0, 1.0], [1.0, 1.0]]),
        np.array([0, 0, 2, 2], dtype=np.int32),
    )
    assert _reduce_uniform_true_entry_or(source, matrices) != source
    matrices["AllowOpposite"] = ClockRows(
        np.array([[1.0, 4.0], [0.0, 1.0], [1.0, 1.0]]),
        np.array([0, 0, 1, 2], dtype=np.int32),
    )
    assert _reduce_uniform_true_entry_or(source, matrices) == source


def test_heterogeneous_exit_rule_uses_each_symbols_own_close() -> None:
    result = run_backtest(
        _scheduled_strategy(
            name="mixed",
            session="mixed",
            entry_setup="BarDate == 20250106",
            exit_rule="BarDate == 20250107",
            exit_time="this_close",
            quantity=1,
            max_positions=2,
        ),
        _heterogeneous_session_frame(),
        options=_heterogeneous_session_options(
            accounting_audit=True,
            account_ledger_audit=True,
        ),
        initial_capital=100_000.0,
    )

    trades = {trade["symbol"]: trade for trade in result["trades"]}
    assert set(trades) == {"A", "B"}
    assert trades["A"]["entry_timestamp"] == pd.Timestamp("2025-01-07 08:00Z")
    assert trades["B"]["entry_timestamp"] == pd.Timestamp("2025-01-07 08:00Z")
    assert trades["A"]["exit_timestamp"] == pd.Timestamp("2025-01-07 09:30Z")
    assert trades["B"]["exit_timestamp"] == pd.Timestamp("2025-01-07 11:00Z")
    assert trades["A"]["bars_held"] == 0
    assert trades["B"]["bars_held"] == 0


def test_heterogeneous_next_open_exit_uses_each_symbols_source_close() -> None:
    result = run_backtest(
        _scheduled_strategy(
            name="mixed",
            session="mixed",
            entry_setup="BarDate == 20250106",
            exit_rule="BarTime == 930",
            exit_time="next_open",
            quantity=1,
            max_positions=2,
        ),
        _heterogeneous_session_frame(),
        options=_heterogeneous_session_options(liquidate_on_end=True),
        initial_capital=100_000.0,
    )

    trades = {trade["symbol"]: trade for trade in result["trades"]}
    assert trades["A"]["exit_kind"] == "market"
    assert trades["A"]["exit_timestamp"] == pd.Timestamp("2025-01-08 08:00Z")
    assert trades["B"]["exit_kind"] == "eod"
    assert trades["B"]["exit_timestamp"] == pd.Timestamp("2025-01-08 11:00Z")


def test_heterogeneous_next_close_exit_uses_each_symbols_following_close() -> None:
    result = run_backtest(
        _scheduled_strategy(
            name="mixed",
            session="mixed",
            entry_setup="BarDate == 20250106",
            exit_rule="BarDate == 20250107",
            exit_time="next_close",
            quantity=1,
            max_positions=2,
        ),
        _heterogeneous_session_frame((6, 7, 8, 9)),
        options=_heterogeneous_session_options(liquidate_on_end=True),
        initial_capital=100_000.0,
    )

    trades = {trade["symbol"]: trade for trade in result["trades"]}
    assert trades["A"]["exit_kind"] == "market"
    assert trades["B"]["exit_kind"] == "market"
    assert trades["A"]["exit_timestamp"] == pd.Timestamp("2025-01-08 09:30Z")
    assert trades["B"]["exit_timestamp"] == pd.Timestamp("2025-01-08 11:00Z")


def test_heterogeneous_quantity_uses_each_symbols_own_decision_value() -> None:
    result = run_backtest(
        _scheduled_strategy(
            name="mixed",
            session="mixed",
            entry_setup="BarDate == 20250106",
            quantity_expr="C / 100",
            quantity=1,
            max_positions=2,
        ),
        _heterogeneous_session_frame(),
        options=_heterogeneous_session_options(liquidate_on_end=True),
        initial_capital=100_000.0,
    )

    trades = {trade["symbol"]: trade for trade in result["trades"]}
    assert trades["A"]["shares"] == 1.0
    assert trades["B"]["shares"] == 2.0


def test_heterogeneous_pending_order_uses_each_symbols_owner_window_and_expiry() -> None:
    frame = _heterogeneous_session_frame()
    frame.loc[(pd.Timestamp("2025-01-07 10:00Z"), "A"), "L"] = 94.0
    frame.loc[(pd.Timestamp("2025-01-07 10:00Z"), "B"), "L"] = 194.0
    frame.loc[(pd.Timestamp("2025-01-08 08:30Z"), "A"), "L"] = 94.0

    result = run_backtest(
        _scheduled_strategy(
            name="mixed",
            session="mixed",
            entry_setup="BarDate == 20250106",
            entry_time="intraday",
            entry_limit="C - 5",
            quantity=1,
            max_positions=2,
        ),
        frame,
        options=_heterogeneous_session_options(liquidate_on_end=True),
        initial_capital=100_000.0,
    )

    assert len(result["trades"]) == 1
    trade = result["trades"][0]
    assert trade["symbol"] == "B"
    assert trade["entry_timestamp"] == pd.Timestamp("2025-01-07 09:30Z")
    assert trade["entry_price"] == 195.0


def test_heterogeneous_protection_remains_active_only_inside_each_owner_window() -> None:
    frame = _heterogeneous_session_frame()
    frame.loc[(pd.Timestamp("2025-01-07 10:00Z"), "A"), "L"] = 90.0
    frame.loc[(pd.Timestamp("2025-01-08 08:30Z"), "A"), "L"] = 90.0

    result = run_backtest(
        _scheduled_strategy(
            name="mixed",
            session="mixed",
            entry_setup="BarDate == 20250106",
            exit_stop="95",
            quantity=1,
            max_positions=2,
        ),
        frame,
        options=_heterogeneous_session_options(liquidate_on_end=True),
        initial_capital=100_000.0,
    )

    trades = {trade["symbol"]: trade for trade in result["trades"]}
    assert trades["A"]["exit_timestamp"] == pd.Timestamp("2025-01-08 08:30Z")
    assert trades["A"]["exit_price"] == 95.0
    assert trades["A"]["exit_kind"] == "stop"


def test_strategy_entry_budget_does_not_reset_on_finer_source_rows() -> None:
    frame = _heterogeneous_session_frame()
    frame.loc[(pd.Timestamp("2025-01-07 08:30Z"), "A"), "L"] = 94.0
    frame.loc[(pd.Timestamp("2025-01-07 10:00Z"), "B"), "L"] = 194.0

    result = run_backtest(
        _scheduled_strategy(
            name="mixed",
            session="mixed",
            entry_setup="BarDate == 20250106",
            entry_time="intraday",
            entry_limit="C - 5",
            quantity=1,
            max_positions=2,
        ),
        frame,
        options=_heterogeneous_session_options(
            timeframe="1h",
            max_new_entries_per_strategy=1,
            liquidate_on_end=True,
        ),
        initial_capital=100_000.0,
    )

    assert [(trade["symbol"], trade["entry_timestamp"]) for trade in result["trades"]] == [
        ("A", pd.Timestamp("2025-01-07 08:00Z"))
    ]


def test_global_entry_budget_resets_on_test_bars_not_source_rows() -> None:
    frame = _heterogeneous_session_frame()
    frame.loc[(pd.Timestamp("2025-01-07 08:30Z"), "A"), "L"] = 94.0
    frame.loc[(pd.Timestamp("2025-01-07 10:00Z"), "B"), "L"] = 194.0

    result = run_backtest(
        _scheduled_strategy(
            name="mixed",
            session="mixed",
            entry_setup="BarDate == 20250106",
            entry_time="intraday",
            entry_limit="C - 5",
            quantity=1,
            max_positions=2,
        ),
        frame,
        options=_heterogeneous_session_options(
            timeframe="1h",
            max_new_entries=1,
            liquidate_on_end=True,
        ),
        initial_capital=100_000.0,
    )

    entries = {trade["symbol"]: trade["entry_timestamp"] for trade in result["trades"]}
    assert entries == {
        "A": pd.Timestamp("2025-01-07 08:00Z"),
        "B": pd.Timestamp("2025-01-07 09:30Z"),
    }


def test_financing_interest_charges_test_bars_not_minute_source_rows() -> None:
    frame = _minute_session_frame()
    frame.loc[:, ["O", "H", "L", "C"]] = 100.0
    strategy = _scheduled_strategy(
        decision_timeframe="1h",
        entry_time="this_close",
        quantity=1,
    )
    common = {
        "timeframe": "1h",
        "calendar": "XNYS",
        "timezone": "UTC",
        "time_index_guard": "off",
        "liquidate_on_end": True,
        "accrue_financing_interest": True,
        "long_financing_rate_annual": 0.252,
    }

    default = run_backtest(
        strategy,
        frame,
        options=common,
        initial_capital=100_000.0,
    )
    explicit = run_backtest(
        strategy,
        frame,
        options={**common, "financing_periods_per_year": 504.0},
        initial_capital=100_000.0,
    )

    # FUND-5: the default spreads the annual rate over the 1h test clock's bars per year
    # (7 bars x 252 days), not 252 (21 test bars x 100 x 0.252 / 1764).
    assert default["final_equity"] == pytest.approx(100_000.0 - 0.3)
    assert explicit["final_equity"] == pytest.approx(100_000.0 - 1.05)


def test_cash_interest_posts_once_per_calendar_date_on_minute_source_rows() -> None:
    frame = _minute_session_frame()
    frame.loc[:, ["O", "H", "L", "C"]] = 100.0
    strategy = _scheduled_strategy(
        decision_timeframe="1h",
        entry_setup="False",
        entry_time="this_close",
    )

    result = run_backtest(
        strategy,
        frame,
        options={
            "timeframe": "1h",
            "calendar": "XNYS",
            "timezone": "UTC",
            "time_index_guard": "off",
            "account_interest_model": "balances_v1",
            "cash_interest_rate_annual": 0.252,
        },
        initial_capital=100_000.0,
    )

    assert result["final_equity"] == pytest.approx(100_000.0 * (1 + .252 / 365.25)**2)


def test_legacy_unclocked_entry_keeps_existing_result_shape() -> None:
    labels = pd.date_range("2025-01-06", periods=3, freq="D")
    frame = pd.DataFrame(
        {"O": [100.0, 101.0, 102.0], "H": 103.0, "L": 99.0, "C": 102.0, "V": 1_000.0},
        index=pd.MultiIndex.from_product([labels, ["SYNTH"]], names=["date", "symbol"]),
    )
    strategy = AdvancedStrategy(
        name="legacy",
        side="long",
        entry_setup="BarNum == 1",
        entry_time="next_open",
        exit_rule="False",
        qty_type="shares",
        quantity=1,
    )

    result = run_backtest(
        strategy,
        frame,
        options={"liquidate_on_end": True},
        initial_capital=100_000.0,
    )

    assert len(result["trades"]) == 1
    assert "entry_timestamp" not in result["trades"][0]
    assert "exit_timestamp" not in result["trades"][0]


def test_run_result_summarizes_supplied_timeframe_data_provenance() -> None:
    frame = _end_labeled_hourly_frame()
    supplied = frame.iloc[[1, 3, 5]].copy()
    supplied.attrs.update(
        timeframe="1d",
        source="fixture",
        provider="native-export",
        adjustment="split-adjusted",
        session_identity="rth",
    )

    result = run_backtest(
        AdvancedStrategy(
            name="legacy",
            side="long",
            entry_setup="BarNum == 1",
            entry_time="next_open",
            exit_rule="False",
            qty_type="shares",
            quantity=1,
        ),
        frame,
        options={
            "timeframe": "1h", "bars_per_session": 2,
            "tf_data": {"1d": supplied},
            "liquidate_on_end": True,
        },
        initial_capital=100_000.0,
    )

    metadata = result["tf_data_sources"]["1d"]
    assert metadata["timeframe"] == "1d"
    assert metadata["symbols"] == ["SYNTH"]
    assert metadata["date_count"] == 3
    assert metadata["date_start"] == "2025-01-06T10:00:00"
    assert metadata["date_end"] == "2025-01-08T10:00:00"
    assert metadata["attrs"] == {
        "timeframe": "1d",
        "source": "fixture",
        "provider": "native-export",
        "adjustment": "split-adjusted",
        "session_identity": "rth",
        "bar_label": "end",
    }


def test_scheduled_next_open_stop_excludes_entry_open_then_fills_next_owner_open() -> None:
    frame = _end_labeled_hourly_frame()
    frame.loc[
        (pd.Timestamp("2025-01-07 09:00"), "SYNTH"), ["O", "H", "L", "C"]
    ] = [101.0, 121.0, 101.0, 120.0]
    frame.loc[
        (pd.Timestamp("2025-01-07 10:00"), "SYNTH"), ["O", "H", "L", "C"]
    ] = [120.0, 120.0, 95.0, 95.0]
    result = run_backtest(
        _scheduled_strategy(exit_stop="110", exit_stop_time="next_open"),
        frame,
        options={"timeframe": "1h", "bars_per_session": 2, "liquidate_on_end": True},
        initial_capital=100_000.0,
    )

    trade = result["trades"][0]
    assert trade["entry_timestamp"] == pd.Timestamp("2025-01-07 08:00")
    assert trade["exit_timestamp"] == pd.Timestamp("2025-01-08 08:00")
    assert trade["exit_price"] == 103.0
    assert trade["exit_kind"] == "stop"


@pytest.mark.parametrize(
    ("timing", "expected_kind", "expected_timestamp", "expected_price"),
    [
        ("this_close", "eod", pd.Timestamp("2025-01-08 10:00"), 105.0),
        ("next_close", "limit", pd.Timestamp("2025-01-07 10:00"), 120.0),
    ],
)
def test_scheduled_close_limit_uses_its_declared_formula_phase(
    timing: str,
    expected_kind: str,
    expected_timestamp: pd.Timestamp,
    expected_price: float,
) -> None:
    # The next_close limit is judged at the daily clock's next close (the day's last
    # hourly row, 10:00), not the first hourly close after the decision (09:00)
    frame = _end_labeled_hourly_frame()
    frame.loc[
        (pd.Timestamp("2025-01-07 09:00"), "SYNTH"), ["O", "H", "L", "C"]
    ] = [101.0, 120.0, 101.0, 120.0]
    frame.loc[
        (pd.Timestamp("2025-01-07 10:00"), "SYNTH"), ["O", "H", "L", "C"]
    ] = [102.0, 120.0, 102.0, 120.0]

    result = run_backtest(
        _scheduled_strategy(exit_limit="C + 10", exit_limit_time=timing),
        frame,
        options={"timeframe": "1h", "bars_per_session": 2, "liquidate_on_end": True},
        initial_capital=100_000.0,
    )

    trade = result["trades"][0]
    assert trade["exit_kind"] == expected_kind
    assert trade["exit_timestamp"] == expected_timestamp
    assert trade["exit_price"] == expected_price


@pytest.mark.parametrize("allocator_impl", ["python", "sparse_fast"])
def test_scheduled_max_setups_limits_each_owner_decision_then_resets(
    allocator_impl: str,
) -> None:
    strategy = _scheduled_strategy(
        name="daily_ranked",
        symbols=["A", "B"],
        entry_setup="True",
        entry_time="this_close",
        exit_rule="True",
        exit_time="next_open",
        max_positions=2,
        max_setups=1,
        quantity=1,
    )

    result = run_backtest(
        strategy,
        _heterogeneous_session_frame(),
        options={
            "timeframe": "30m", "bars_per_session": 6,
            "liquidate_on_end": True,
            "allocator_mode": "realtest",
            "selector_mode": "realtest",

        },
        initial_capital=100_000.0,
    )

    # The final day holds its six declared bars, so it completes and decides too (Q6).
    assert len(result["trades"]) == 3
    assert {trade["symbol"] for trade in result["trades"]} == {"A"}
    assert [trade["entry_timestamp"] for trade in result["trades"]] == [
        pd.Timestamp("2025-01-06 11:00Z"),
        pd.Timestamp("2025-01-07 11:00Z"),
        pd.Timestamp("2025-01-08 11:00Z"),
    ]


@pytest.mark.parametrize("is_tracker", [False, True])
def test_scheduled_pyramid_adds_once_on_the_next_owner_decision(is_tracker) -> None:
    result = run_backtest(
        _scheduled_strategy(
            is_tracker=is_tracker,
            entry_setup="True",
            entry_time="this_close",
            exit_rule="False",
            quantity=1,
            allow_pyramid=True,
            max_pyramid=1,
        ),
        _end_labeled_hourly_frame(),
        options={"timeframe": "1h", "bars_per_session": 2, "liquidate_on_end": True},
        initial_capital=100_000.0,
    )

    trade = result["trades"][0]
    assert trade["shares"] == 2.0
    assert trade["entry_price"] == 101.5
    assert trade["exit_price"] == 105.0
    assert trade["pnl"] == 7.0
    if is_tracker:
        assert set(result["portfolio_equity_curve"]) == {100_000.0}


def test_scheduled_runtime_qty_final_freezes_at_owner_admission() -> None:
    result = run_backtest(
        _scheduled_strategy(quantity=1, qty_final="If(Equity > 0, 2, 0)"),
        _end_labeled_hourly_frame(),
        options={"timeframe": "1h", "bars_per_session": 2, "liquidate_on_end": True},
        initial_capital=100_000.0,
    )

    assert result["trades"][0]["shares"] == 2.0


def test_scheduled_runtime_qty_final_reads_the_owner_decision_market() -> None:
    result = run_backtest(
        _scheduled_strategy(quantity=1, qty_final="If(C == 100, 2, 0)"),
        _end_labeled_hourly_frame(),
        options={"timeframe": "1h", "bars_per_session": 2, "liquidate_on_end": True},
        initial_capital=100_000.0,
    )

    assert result["trades"][0]["shares"] == 2.0


@pytest.mark.parametrize("field", ["setup_skip", "entry_skip"])
def test_scheduled_runtime_skip_reads_the_owner_decision_market(field: str) -> None:
    result = run_backtest(
        _scheduled_strategy(**{field: "C != 100"}),
        _end_labeled_hourly_frame(),
        options={"timeframe": "1h", "bars_per_session": 2, "liquidate_on_end": True},
        initial_capital=100_000.0,
    )

    assert len(result["trades"]) == 1
    assert result["trades"][0]["entry_timestamp"] == pd.Timestamp(
        "2025-01-07 08:00"
    )


def test_scheduled_runtime_entry_score_orders_from_the_owner_decision_market() -> None:
    labels = pd.DatetimeIndex(
        f"2025-01-{day:02d} {hour:02d}:00"
        for day in (6, 7, 8)
        for hour in (9, 10)
    )
    rows: list[tuple[float, float, float, float, float]] = []
    for label in labels:
        for symbol in ("A", "B"):
            if label.day == 6:
                close = 100.0 if symbol == "A" else 200.0
            else:
                close = 300.0 if symbol == "A" else 100.0
            rows.append((close, close, close, close, 1_000.0))
    frame = pd.DataFrame(
        rows,
        index=pd.MultiIndex.from_product(
            [labels, ["A", "B"]], names=["date", "symbol"]
        ),
        columns=list("OHLCV"),
    )
    frame.attrs.update(timeframe="1h", bar_label="end")

    result = run_backtest(
        _scheduled_strategy(
            symbols=["A", "B"],
            entry_setup="BarDate == 20250106",
            entry_score="If(Equity > 0, C, 0)",
            quantity=600,
            max_positions=2,
        ),
        frame,
        options={"timeframe": "1h", "bars_per_session": 2, "liquidate_on_end": True},
        initial_capital=100_000.0,
    )

    by_symbol = {trade["symbol"]: trade for trade in result["trades"]}
    assert by_symbol["B"]["shares"] == 600.0
    assert by_symbol["A"]["shares"] == pytest.approx(400.0 / 3.0)


def test_scheduled_market_entry_omitted_time_matches_explicit_next_open():
    options = {"timeframe": "1h", "bars_per_session": 2, "liquidate_on_end": True}
    implicit = run_backtest(
        _scheduled_strategy(entry_time=None), _end_labeled_hourly_frame(),
        options=options, initial_capital=100_000.,
    )
    explicit = run_backtest(
        _scheduled_strategy(entry_time="next_open"), _end_labeled_hourly_frame(),
        options=options, initial_capital=100_000.,
    )
    assert implicit["trades"] == explicit["trades"]
    assert len(implicit["trades"]) == 1


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("timing", ["next_open", "next_close"])
def test_scheduled_exit_stop_reads_the_strategy_clock_not_the_physical_row(timing, bar_core) -> None:
    # On a daily clock over hourly rows a next_open / next_close ExitStop read the
    # physical previous row, so the entry day's first hourly close (95, below the 110 stop)
    # stopped the position out mid-day. Levels now read the clock maps the ExitRule uses:
    # the day's closes (120) never reach the stop and the position is closed at the end.
    import photontest.engine.run as run_module

    frame = _end_labeled_hourly_frame()
    frame.loc[(pd.Timestamp("2025-01-07 09:00"), "SYNTH"), ["O", "H", "L", "C"]] = [101.0, 101.0, 95.0, 95.0]
    frame.loc[(pd.Timestamp("2025-01-07 10:00"), "SYNTH"), ["O", "H", "L", "C"]] = [100.0, 120.0, 100.0, 120.0]
    real = run_module.run_simulation
    paths = []

    def forced(portfolio, **kwargs):
        kwargs["options"] = {**dict(kwargs.get("options") or {}), "bar_core": bar_core}
        state = real(portfolio, **kwargs)
        paths.append(state.core_path)
        return state

    run_module.run_simulation = forced
    try:
        result = run_backtest(
            _scheduled_strategy(exit_stop="110", exit_stop_time=timing),
            frame,
            options={"timeframe": "1h", "bars_per_session": 2, "liquidate_on_end": True},
            initial_capital=100_000.0,
        )
    finally:
        run_module.run_simulation = real
    assert paths == (["core"] if bar_core == "auto" else [None])
    trade = result["trades"][0]
    # 1/8 holds its two declared bars, so it completes on its own and the NextClose stop
    # checks its close (105 < 110); it used to wait for a later day that never came (Q6).
    assert trade["exit_kind"] == ("stop" if timing == "next_close" else "eod")
    assert trade["exit_price"] == 105.0
