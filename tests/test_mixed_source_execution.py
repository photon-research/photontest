from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest


def _fine_frame() -> pd.DataFrame:
    labels = pd.DatetimeIndex(
        f"2025-01-{day:02d} {hour:02d}:{minute:02d}Z"
        for day in (6, 7, 8)
        for hour, minute in ((8, 30), (9, 0), (9, 30), (10, 0))
    )
    frame = pd.DataFrame(
        {
            "O": 100.0,
            "H": 101.0,
            "L": 99.0,
            "C": 100.0,
            "V": 1_000.0,
        },
        index=pd.MultiIndex.from_product(
            [labels, ["FINE"]], names=["date", "symbol"]
        ),
    )
    frame.attrs.update(timeframe="30m", bar_label="end", session="short")
    return frame


def _daily_frame() -> pd.DataFrame:
    labels = pd.DatetimeIndex(["2025-01-06", "2025-01-07", "2025-01-08"])
    frame = pd.DataFrame(
        {
            "O": [99.0, 101.0, 103.0],
            "H": [101.0, 106.0, 109.0],
            "L": [98.0, 100.0, 102.0],
            "C": [100.0, 105.0, 108.0],
            "V": 10_000.0,
        },
        index=pd.MultiIndex.from_product(
            [labels, ["COARSE"]], names=["date", "symbol"]
        ),
    )
    frame.attrs.update(timeframe="1d", bar_label="end", session="short")
    return frame


def _options() -> dict[str, object]:
    return {
        "timeframe": "30m",
        "sessions": {"short": "08:00 - 10:00"},
        "tf_data": {"1d": _daily_frame()},
        "liquidate_on_end": True,
        "accounting_audit": True,
        "account_ledger_audit": True,
    }


def _coarse_strategy(**updates: object) -> AdvancedStrategy:
    fields: dict[str, object] = {
        "name": "coarse",
        "side": "long",
        "symbols": ["COARSE"],
        "session": "short",
        "decision_timeframe": "1d",
        "entry_setup": "BarDate == 20250106",
        "entry_time": "next_open",
        "exit_rule": "BarDate == 20250107",
        "exit_time": "next_open",
        "qty_type": "shares",
        "quantity": 100,
        "max_positions": 1,
    }
    fields.update(updates)
    return AdvancedStrategy(**fields)


def _strategy_result(result: object, name: str) -> dict[str, object]:
    assert isinstance(result, list)
    return next(item for item in result if item["name"] == name)


def test_flexdata_timeframe_source_is_loaded_once_and_hashed(monkeypatch) -> None:
    daily = _daily_frame().copy()
    daily.index = pd.MultiIndex.from_arrays(
        [daily.index.get_level_values("date"), ["FINE"] * len(daily)],
        names=["date", "symbol"],
    )
    calls: list[dict[str, object]] = []

    def fake_load_flexdata(**kwargs: object) -> pd.DataFrame:
        calls.append(kwargs)
        return daily.copy()

    monkeypatch.setattr("photontest.data.load_flexdata", fake_load_flexdata)
    strategy = AdvancedStrategy(
        name="inactive",
        side="long",
        entry_setup="False",
        exit_rule="False",
        qty_type="shares",
        quantity=1,
        decision_timeframe="30m",
        entry_time="next_open",
    )

    result = run_backtest(
        strategy,
        _fine_frame(),
        options={
            "timeframe": "30m",
            "sessions": {"short": "08:00 - 10:00"},
            "time_index_guard": "off",
            "tf_data": {"1d": "flexdata"},
        },
    )

    assert len(calls) == 1
    assert calls[0]["symbols"] == ["FINE"]
    assert result["tf_data_sources"]["1d"]["data_identity"]["content_sha256"]
    assert (
        result["input_manifest"]["metadata"]["tf_data_sources"]
        == result["tf_data_sources"]
    )


def test_daily_only_symbol_uses_known_session_opens_in_shared_ledger() -> None:
    result = run_backtest(
        _coarse_strategy(),
        _fine_frame(),
        options=_options(),
        initial_capital=100_000.0,
    )

    assert len(result["trades"]) == 1
    trade = result["trades"][0]
    assert trade["symbol"] == "COARSE"
    assert trade["entry_timestamp"] == pd.Timestamp("2025-01-07 08:00Z")
    assert trade["exit_timestamp"] == pd.Timestamp("2025-01-08 08:00Z")
    assert trade["entry_price"] == 101.0
    assert trade["exit_price"] == 103.0
    assert trade["entry_timing_basis"] == "known_daily_open"
    assert trade["exit_timing_basis"] == "known_daily_open"
    assert trade["shares"] == 100.0
    assert trade["pnl"] == 200.0


@pytest.mark.parametrize(
    ("options", "strategy"),
    [({"rt_skip_zero_volume_fills": True}, {}), ({}, {"allow_no_volume": False})],
)
def test_daily_only_symbol_fills_under_a_volume_gate(options, strategy) -> None:
    # COARSE-2: the volume gate reads the Daily bar's volume for a Daily-only symbol (its fine
    # volume column is empty), so a gate does not silently block every coarse fill.
    result = run_backtest(
        _coarse_strategy(**strategy),
        _fine_frame(),
        options={**_options(), **options},
        initial_capital=100_000.0,
    )

    assert [(t["entry_price"], t["exit_price"]) for t in result["trades"]] == [(101.0, 103.0)]

    daily = _daily_frame()
    daily.loc[(pd.Timestamp("2025-01-07"), "COARSE"), "V"] = 0.0
    blocked = run_backtest(
        _coarse_strategy(**strategy),
        _fine_frame(),
        options={**_options(), **options, "tf_data": {"1d": daily}},
        initial_capital=100_000.0,
    )
    assert all(t["entry_timestamp"] != pd.Timestamp("2025-01-07 08:00Z") for t in blocked["trades"])


@pytest.mark.parametrize(
    ("field", "level"), [("exit_stop", "FillPrice * 1.05"), ("exit_limit", "FillPrice * 1.02")]
)
def test_daily_only_next_open_exit_level_qualifies_on_the_daily_close(field, level) -> None:
    # COARSE-3: a next-open ExitStop/ExitLimit on a Daily-only symbol qualifies against the
    # published Daily close (its fine close is empty), so the level fires at the next open.
    result = run_backtest(
        _coarse_strategy(exit_rule="False", **{field: level, f"{field}_time": "next_open"}),
        _fine_frame(),
        options=_options(),
        initial_capital=100_000.0,
    )

    trade = result["trades"][0]
    assert trade["entry_price"] == 101.0
    assert trade["exit_timestamp"] == pd.Timestamp("2025-01-08 08:00Z")
    assert trade["exit_price"] == 103.0


def test_daily_only_open_and_close_events_are_inserted_only_in_source_gaps() -> None:
    fine = _fine_frame()
    labels = fine.index.get_level_values("date")
    fine = fine[(labels.hour != 8) & (labels.hour != 10)]
    fine.attrs.update(timeframe="30m", bar_label="end", session="short")

    result = run_backtest(
        _coarse_strategy(),
        fine,
        options=_options(),
        initial_capital=100_000.0,
    )

    trade = result["trades"][0]
    assert trade["entry_timestamp"] == pd.Timestamp("2025-01-07 08:00Z")
    assert trade["exit_timestamp"] == pd.Timestamp("2025-01-08 08:00Z")
    assert trade["entry_price"] == 101.0
    assert trade["exit_price"] == 103.0


def test_daily_only_symbol_uses_known_session_closes() -> None:
    result = run_backtest(
        _coarse_strategy(
            entry_time="this_close",
            exit_time="this_close",
        ),
        _fine_frame(),
        options=_options(),
        initial_capital=100_000.0,
    )

    trade = result["trades"][0]
    assert trade["entry_timestamp"] == pd.Timestamp("2025-01-06 10:00Z")
    assert trade["exit_timestamp"] == pd.Timestamp("2025-01-07 10:00Z")
    assert trade["entry_price"] == 100.0
    assert trade["exit_price"] == 105.0
    assert trade["pnl"] == 500.0


def test_inactive_fine_strategy_does_not_change_daily_only_trade() -> None:
    coarse = _coarse_strategy(
        qty_type="percent",
        quantity=0.1,
        allocation=1.0,
    )
    fine = AdvancedStrategy(
        name="inactive_fine",
        side="long",
        symbols=["FINE"],
        decision_timeframe="30m",
        session="short",
        entry_setup="False",
        exit_rule="False",
        qty_type="shares",
        quantity=1,
        allocation=0.0,
    )

    baseline = run_backtest(
        coarse,
        _fine_frame(),
        options=_options(),
        initial_capital=100_000.0,
    )
    mixed = run_backtest(
        [coarse, fine],
        _fine_frame(),
        options=_options(),
        initial_capital=100_000.0,
    )

    baseline_trade = baseline["trades"][0]
    mixed_trade = _strategy_result(mixed, "coarse")["trades"][0]
    for field in (
        "symbol",
        "entry_timestamp",
        "exit_timestamp",
        "entry_price",
        "exit_price",
        "shares",
        "pnl",
    ):
        assert mixed_trade[field] == baseline_trade[field]
    assert _strategy_result(mixed, "PORTFOLIO")["final_equity"] == baseline[
        "final_equity"
    ]
    assert _strategy_result(mixed, "inactive_fine")["trades"] == []


def test_unscoped_strategy_keeps_primary_execution_universe() -> None:
    expose_coarse_column = _coarse_strategy(
        name="inactive_coarse",
        entry_setup="False",
        exit_rule="False",
    )
    unscoped = AdvancedStrategy(
        name="unscoped",
        side="long",
        decision_timeframe="30m",
        session="short",
        entry_setup="BarDate == 20250106 and BarTime == 900",
        entry_time="this_close",
        exit_rule="False",
        qty_type="shares",
        quantity=1,
        max_positions=2,
    )

    result = run_backtest(
        [expose_coarse_column, unscoped],
        _fine_frame(),
        options=_options(),
        initial_capital=100_000.0,
    )

    trades = _strategy_result(result, "unscoped")["trades"]
    assert len(trades) == 1
    assert trades[0]["symbol"] == "FINE"


def test_explicit_global_execution_scope_can_add_daily_only_symbol() -> None:
    strategy = _coarse_strategy(symbols=None)
    options = _options()
    options["symbols_include"] = ["COARSE"]

    result = run_backtest(
        strategy,
        _fine_frame(),
        options=options,
        initial_capital=100_000.0,
    )

    assert [trade["symbol"] for trade in result["trades"]] == ["COARSE"]


def test_known_fine_source_symbol_does_not_fall_back_to_daily_when_window_empty() -> None:
    fine = _fine_frame()
    fine.attrs["source_symbols"] = ["FINE", "COARSE"]

    result = run_backtest(
        _coarse_strategy(),
        fine,
        options=_options(),
        initial_capital=100_000.0,
    )

    assert result["trades"] == []


def test_global_daily_union_does_not_create_intraday_decisions_for_coarse_symbol() -> None:
    expose_coarse = _coarse_strategy(
        name="inactive_daily", symbols=None, entry_setup="False", exit_rule="False"
    )
    hourly = AdvancedStrategy(
        name="hourly",
        side="long",
        decision_timeframe="30m",
        session="short",
        entry_setup="True",
        entry_time="this_close",
        exit_rule="False",
        qty_type="shares",
        quantity=1,
        max_positions=1,
    )
    options = _options()
    options["symbols_include"] = ["FINE", "COARSE"]

    result = run_backtest(
        [expose_coarse, hourly],
        _fine_frame(),
        options=options,
        initial_capital=100_000.0,
    )

    assert {
        trade["symbol"] for trade in _strategy_result(result, "hourly")["trades"]
    } == {"FINE"}


def test_explicit_intraday_scope_rejects_daily_only_symbol() -> None:
    hourly = AdvancedStrategy(
        name="hourly",
        side="long",
        symbols=["COARSE"],
        decision_timeframe="30m",
        session="short",
        entry_setup="True",
        entry_time="this_close",
        exit_rule="False",
        qty_type="shares",
        quantity=1,
    )

    with pytest.raises(ValueError, match="intraday strategy.*Daily-only.*COARSE"):
        run_backtest(
            hourly,
            _fine_frame(),
            options=_options(),
            initial_capital=100_000.0,
        )


def test_daily_close_is_not_used_as_an_intraday_mark_before_publication() -> None:
    coarse = _coarse_strategy(exit_rule="False")
    fine = AdvancedStrategy(
        name="fine_sized_from_equity",
        side="long",
        symbols=["FINE"],
        decision_timeframe="30m",
        session="short",
        entry_setup="BarDate == 20250107 and BarTime == 900",
        entry_time="this_close",
        exit_rule="False",
        qty_type="shares",
        quantity=1,
        quantity_expr="Equity / 1000",
        max_positions=1,
    )

    result = run_backtest(
        [coarse, fine],
        _fine_frame(),
        options=_options(),
        initial_capital=100_000.0,
    )

    trade = _strategy_result(result, "fine_sized_from_equity")["trades"][0]
    assert trade["entry_timestamp"] == pd.Timestamp("2025-01-07 09:00Z")
    assert trade["shares"] == 100.0


def test_daily_only_maintenance_exit_waits_for_next_executable_open() -> None:
    options = _options()
    options.update(
        liquidate_on_end=False,
        futures_margin=500.0,
        maintenance_margin_frac=0.5,
        maintenance_action_mode="schedule_conservative",
        maintenance_max_attempts=1,
    )

    result = run_backtest(
        _coarse_strategy(quantity=10, exit_rule="False"),
        _fine_frame(),
        options=options,
        initial_capital=1_000.0,
    )

    trade = result["trades"][0]
    assert trade["exit_kind"] == "maintenance_liquidation"
    assert trade["exit_timestamp"] == pd.Timestamp("2025-01-08 08:00Z")
    assert trade["exit_price"] == 103.0


def test_daily_only_dividend_is_applied_once_at_session_open() -> None:
    baseline_options = _options()
    action_options = _options()
    daily = _daily_frame()
    daily["dividend"] = [0.0, 1.0, 0.0]
    action_options.update(
        tf_data={"1d": daily},
        corporate_action_policy="separate_actions",
    )
    strategy = _coarse_strategy(entry_time="this_close")

    baseline = run_backtest(
        strategy, _fine_frame(), options=baseline_options, initial_capital=100_000.0
    )
    with_action = run_backtest(
        strategy, _fine_frame(), options=action_options, initial_capital=100_000.0
    )

    assert with_action["final_equity"] == pytest.approx(
        baseline["final_equity"] + 100.0
    )


def test_daily_only_split_is_applied_once_at_session_open() -> None:
    options = _options()
    daily = _daily_frame()
    daily.loc[(pd.Timestamp("2025-01-06"), "COARSE"), ["O", "H", "L", "C"]] = [
        99.0,
        101.0,
        98.0,
        100.0,
    ]
    daily.loc[(pd.Timestamp("2025-01-07"), "COARSE"), ["O", "H", "L", "C"]] = [
        50.0,
        55.0,
        49.0,
        52.0,
    ]
    daily.loc[(pd.Timestamp("2025-01-08"), "COARSE"), ["O", "H", "L", "C"]] = [
        55.0,
        56.0,
        54.0,
        55.0,
    ]
    daily["split_ratio"] = [1.0, 2.0, 1.0]
    options.update(
        tf_data={"1d": daily},
        corporate_action_policy="separate_actions",
        adjustment_policy="raw_with_separate_actions",
    )

    result = run_backtest(
        _coarse_strategy(entry_time="this_close"),
        _fine_frame(),
        options=options,
        initial_capital=100_000.0,
    )

    trade = result["trades"][0]
    assert trade["shares"] == 200.0
    assert trade["entry_price"] == 50.0
    assert trade["exit_price"] == 55.0
    assert trade["pnl"] == 1_000.0


def test_daily_only_modeled_range_exit_frees_capacity_before_fine_close() -> None:
    coarse = _coarse_strategy(
        exit_rule="False",
        exit_limit="105",
        exit_limit_time="intraday",
    )
    fine = AdvancedStrategy(
        name="fine_candidate",
        side="long",
        symbols=["FINE"],
        decision_timeframe="30m",
        session="short",
        entry_setup="BarDate == 20250108 and BarTime == 830",
        entry_time="this_close",
        exit_rule="False",
        qty_type="shares",
        quantity=1,
        max_positions=1,
    )
    options = _options()
    daily = _daily_frame()
    daily.loc[
        (pd.Timestamp("2025-01-07"), "COARSE"), ["H", "C"]
    ] = [104.0, 104.0]
    options.update(
        tf_data={"1d": daily},
        stats_groups=[
            {
                "name": "Combined",
                "members": ["coarse", "fine_candidate"],
                "max_positions": 1,
            }
        ]
    )

    result = run_backtest(
        [coarse, fine],
        _fine_frame(),
        options=options,
        initial_capital=100_000.0,
    )

    coarse_trade = _strategy_result(result, "coarse")["trades"][0]
    fine_trade = _strategy_result(result, "fine_candidate")["trades"][0]
    assert coarse_trade["exit_price"] == 105.0
    assert coarse_trade["exit_timestamp"] == pd.Timestamp("2025-01-08 08:30Z")
    assert coarse_trade["entry_timing_basis"] == "known_daily_open"
    assert (
        coarse_trade["exit_timing_basis"]
        == "modeled_daily_range_first_fine_event"
    )
    assert fine_trade["entry_timestamp"] == pd.Timestamp("2025-01-08 08:30Z")
    assert fine_trade["entry_price"] == 100.0
    portfolio = _strategy_result(result, "PORTFOLIO")
    assert portfolio["execution_sources"]["symbols"]["COARSE"] == {
        "timeframe": "1d",
        "source": "tf_data.1d",
        "open_close_timing": "known_session_boundary",
        "range_timing": "modeled_first_eligible_fine_event",
    }
    assert (
        portfolio["input_manifest"]["metadata"]["execution_sources"]
        == portfolio["execution_sources"]
    )
    temporal = portfolio["temporal_contract"]
    assert temporal["source_clock"]["source_timeframe"] == "30m"
    assert temporal["test_clock"]["bar_size"] == "30m"
    assert temporal["strategy_clocks"]["coarse"]["bar_size"] == "1d"
    assert temporal["execution_sources"] == portfolio["execution_sources"]


def test_daily_only_session_without_fine_observation_has_no_modeled_range() -> None:
    """No limit-fill range is fabricated; Q5 holds the unknown source ending at its last
    close until the test's end (was: settled at source end with end_of_data, E5 094ea761)."""
    fine = _fine_frame()
    labels = fine.index.get_level_values("date")
    fine = fine[labels.day != 8]
    jan9 = _fine_frame()
    jan9_labels = jan9.index.get_level_values("date")
    jan9 = jan9[jan9_labels.day == 8].copy()
    jan9.index = pd.MultiIndex.from_arrays(
        [jan9.index.get_level_values("date") + pd.Timedelta(days=1), ["FINE"] * len(jan9)],
        names=["date", "symbol"],
    )
    fine = pd.concat([fine, jan9]).sort_index()
    fine.attrs.update(timeframe="30m", bar_label="end", session="short")
    daily = _daily_frame()
    daily.loc[
        (pd.Timestamp("2025-01-07"), "COARSE"), ["H", "C"]
    ] = [104.0, 104.0]
    options = _options()
    options.update(tf_data={"1d": daily}, liquidate_on_end=True)

    result = run_backtest(
        _coarse_strategy(
            exit_rule="False", exit_limit="105", exit_limit_time="intraday"
        ),
        fine,
        options=options,
        initial_capital=100_000.0,
    )

    trade, = result["trades"]
    assert trade["exit_kind"] == "eod"
    assert trade["exit_price"] == pytest.approx(108.0)
    assert any(event.get("handler") == "symbol_data_end"
               for event in result.get("warning_events", []))


def test_daily_only_execution_rejects_mismatched_session_view() -> None:
    options = _options()
    daily = _daily_frame()
    daily.attrs["session"] = "other"
    options["tf_data"] = {"1d": daily}

    with pytest.raises(ValueError, match="does not match.*strategy session"):
        run_backtest(
            _coarse_strategy(),
            _fine_frame(),
            options=options,
            initial_capital=100_000.0,
        )


def test_daily_only_symbols_use_their_named_symbol_windows() -> None:
    labels = pd.DatetimeIndex(
        f"2025-01-{day:02d} {hour:02d}:{minute:02d}Z"
        for day in (6, 7, 8)
        for hour, minute in (
            (8, 30),
            (9, 0),
            (9, 30),
            (10, 0),
            (10, 30),
            (11, 0),
        )
    )
    fine = pd.DataFrame(
        {"O": 50.0, "H": 51.0, "L": 49.0, "C": 50.0, "V": 1_000.0},
        index=pd.MultiIndex.from_product(
            [labels, ["FINE"]], names=["date", "symbol"]
        ),
    )
    fine.attrs.update(timeframe="30m", bar_label="end")
    daily_labels = pd.DatetimeIndex(["2025-01-06", "2025-01-07", "2025-01-08"])
    daily = pd.DataFrame(
        {
            "O": [99.0, 101.0, 103.0, 199.0, 202.0, 204.0],
            "H": [101.0, 103.0, 105.0, 201.0, 204.0, 206.0],
            "L": [98.0, 100.0, 102.0, 198.0, 201.0, 203.0],
            "C": [100.0, 102.0, 104.0, 200.0, 203.0, 205.0],
            "V": 10_000.0,
        },
        index=pd.MultiIndex.from_product(
            [daily_labels, ["A", "B"]], names=["date", "symbol"]
        ),
    ).sort_index()
    daily.attrs.update(timeframe="1d", bar_label="end", session="mixed")
    strategy = AdvancedStrategy(
        name="heterogeneous_daily",
        side="long",
        symbols=["A", "B"],
        session="mixed",
        decision_timeframe="1d",
        entry_setup="BarDate == 20250106",
        entry_time="this_close",
        exit_rule="BarDate == 20250107",
        exit_time="this_close",
        qty_type="shares",
        quantity=1,
        max_positions=2,
    )

    result = run_backtest(
        strategy,
        fine,
        options={
            "timeframe": "30m",
            "sessions": {"mixed": "08:00 - 11:00, A 08:00 - 09:30"},
            "tf_data": {"1d": daily},
            "liquidate_on_end": False,
        },
        initial_capital=100_000.0,
    )

    by_symbol = {trade["symbol"]: trade for trade in result["trades"]}
    assert by_symbol["A"]["entry_timestamp"] == pd.Timestamp("2025-01-06 09:30Z")
    assert by_symbol["A"]["exit_timestamp"] == pd.Timestamp("2025-01-07 09:30Z")
    assert by_symbol["B"]["entry_timestamp"] == pd.Timestamp("2025-01-06 11:00Z")
    assert by_symbol["B"]["exit_timestamp"] == pd.Timestamp("2025-01-07 11:00Z")


def test_named_daily_source_rejects_undeclared_full_session_strategy() -> None:
    fine = _fine_frame()
    fine.attrs.pop("session", None)
    with pytest.raises(ValueError, match="session 'short'.*does not match"):
        run_backtest(
            _coarse_strategy(session=None),
            fine,
            options=_options(),
            initial_capital=100_000.0,
        )


def test_inserted_coarse_event_carries_fine_mark_without_becoming_a_quote() -> None:
    labels = pd.DatetimeIndex(
        [
            "2025-01-06 08:00Z",
            "2025-01-06 08:30Z",
            "2025-01-06 10:00Z",
            "2025-01-07 08:00Z",
            "2025-01-07 08:30Z",
            "2025-01-07 10:00Z",
        ]
    )
    fine = pd.DataFrame(
        {"O": 100.0, "H": 101.0, "L": 99.0, "C": 100.0, "V": 1_000.0},
        index=pd.MultiIndex.from_product(
            [labels, ["FINE"]], names=["date", "symbol"]
        ),
    )
    fine["dividend"] = 0.0
    fine["split_ratio"] = 1.0
    fine.loc[(pd.Timestamp("2025-01-07 08:00Z"), "FINE"), "dividend"] = 1.0
    fine.attrs.update(timeframe="30m", bar_label="end")
    daily = _daily_frame().loc[(slice("2025-01-06", "2025-01-07"), slice(None))]
    daily.attrs.update(timeframe="1d", bar_label="end", session="late")
    expose_coarse = _coarse_strategy(
        name="inactive_coarse",
        session="late",
        entry_setup="False",
        exit_rule="False",
    )
    fine_strategy = AdvancedStrategy(
        name="held_fine",
        side="long",
        symbols=["FINE"],
        decision_timeframe="30m",
        entry_setup="BarDate == 20250106 and BarTime == 830 and C[1] > 0",
        entry_time="this_close",
        exit_rule="BarDate == 20250107 and BarTime == 830",
        exit_time="this_close",
        qty_type="shares",
        quantity=1,
    )

    result = run_backtest(
        [expose_coarse, fine_strategy],
        fine,
        options={
            "timeframe": "30m",
            "sessions": {"late": "09:00 - 11:00"},
            "tf_data": {"1d": daily},
            "liquidate_on_end": False,
            "corporate_action_policy": "separate_actions",
            "adjustment_policy": "raw_with_separate_actions",
            "accounting_audit": True,
            "account_ledger_audit": True,
        },
        initial_capital=100_000.0,
    )

    trade = _strategy_result(result, "held_fine")["trades"][0]
    assert trade["entry_timestamp"] == pd.Timestamp("2025-01-06 08:30Z")
    assert trade["exit_timestamp"] == pd.Timestamp("2025-01-07 08:30Z")
    assert trade["pnl"] == trade["dividends"] == 1.0
    assert trade["entry_price"] == trade["exit_price"] == 100.0
    assert _strategy_result(result, "PORTFOLIO")["final_equity"] == 100_001.0


def test_daily_only_limit_filled_at_the_daily_open_is_labelled_an_open_fill() -> None:
    # COARSE-1: the limit gaps through at the known Daily open (108 >= 107)
    coarse = _coarse_strategy(exit_rule="False", exit_limit="107", exit_limit_time="intraday")
    options = _options()
    daily = _daily_frame()
    daily.loc[(pd.Timestamp("2025-01-08"), "COARSE"), ["O", "H"]] = [108.0, 109.0]
    options.update(tf_data={"1d": daily})
    result = run_backtest([coarse], _fine_frame(), options=options, initial_capital=100_000.0)
    trade = result["trades"][0]
    assert trade["exit_price"] == 108.0
    assert trade["exit_timing_basis"] == "known_daily_open"


def test_daily_only_fill_obeys_explicit_price_round_step() -> None:
    # COARSE-6: an explicit 0.01 fill increment rounds the slipped NextClose
    # fill 105.35525 to 105.36.
    coarse = _coarse_strategy(entry_time="next_close")
    options = _options()
    daily = _daily_frame()
    daily.loc[(pd.Timestamp("2025-01-07"), "COARSE"), ["C"]] = [105.25]
    fine = _fine_frame()
    fine["tick"] = np.nan
    options.update(tf_data={"1d": daily}, slippage_bps=10.0, rt_price_round_field="tick",
                   fill_price_round_step=0.01)
    result = run_backtest([coarse], fine, options=options, initial_capital=100_000.0)
    assert result["trades"][0]["entry_price"] == 105.36


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize(
    ("entry_time", "exit_time", "entry_price", "exit_price", "label"),
    [
        ("next_close", "this_close", 105.0, 105.0, "known_daily_close"),
        ("this_close", "this_close", 100.0, 105.0, "known_daily_close"),
        ("next_open", "next_open", 101.0, 103.0, "known_daily_open"),
    ],
)
def test_single_row_session_labels_follow_the_fill_class(
    bar_core, entry_time, exit_time, entry_price, exit_price, label
) -> None:
    # NC-10: on a one-row session the row is eligible for the Daily open and close; a close
    # fill read "known_daily_open".
    labels = pd.DatetimeIndex(f"2025-01-{day:02d} 08:30Z" for day in (6, 7, 8))
    fine = pd.DataFrame(
        {"O": 100.0, "H": 101.0, "L": 99.0, "C": 100.0, "V": 1_000.0},
        index=pd.MultiIndex.from_product([labels, ["FINE"]], names=["date", "symbol"]),
    )
    fine.attrs.update(timeframe="30m", bar_label="end", session="short")
    result = run_backtest(
        _coarse_strategy(entry_time=entry_time, exit_time=exit_time),
        fine,
        options={**_options(), "sessions": {"short": "08:00 - 08:30"}, "bar_core": bar_core},
        initial_capital=100_000.0,
    )

    trade = result["trades"][0]
    assert (trade["entry_price"], trade["exit_price"]) == (entry_price, exit_price)
    assert trade["entry_timing_basis"] == label
    assert trade["exit_timing_basis"] == label
