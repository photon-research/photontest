from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from photontest.engine.options import validate_photon_options
from photontest.engine.run import run_backtest
from photontest.advanced_strategy import AdvancedStrategy


def _frame(dates: pd.DatetimeIndex) -> pd.DataFrame:
    index = pd.MultiIndex.from_product([dates, ["AAA"]], names=["date", "symbol"])
    close = np.arange(len(index), dtype=float) + 100.0
    return pd.DataFrame(
        {
            "O": close,
            "H": close + 1.0,
            "L": close - 1.0,
            "C": close,
            "V": np.full(len(index), 1_000.0),
        },
        index=index,
    )


def _strategy(*, name: str = "contract", entry_setup: str = "0") -> AdvancedStrategy:
    return AdvancedStrategy(
        name=name,
        side="long",
        entry_setup=entry_setup,
        exit_rule="bars_held >= 1",
        qty_type="percent",
        quantity=0.5,
        max_positions=1,
    )


def _assert_contract(
    result: dict[str, object],
    *,
    timeframe: str,
    bars_per_session: int,
    trading_days_per_year: int,
) -> None:
    assert result["timeframe"] == timeframe
    assert result["is_intraday"] is (bars_per_session > 1)
    assert result["bars_per_session"] == bars_per_session
    assert result["trading_days_per_year"] == trading_days_per_year
    assert len(result["bar_dates"]) == len(result["equity_curve"])


def test_daily_default_contract_does_not_change_financial_output() -> None:
    df = _frame(pd.date_range("2024-01-02", periods=6, freq="B"))

    baseline = run_backtest(_strategy(), df, initial_capital=10_000.0)
    explicit = run_backtest(
        _strategy(),
        df,
        initial_capital=10_000.0,
        options={
            "timeframe": "1d",
            "market": "equity",
            "bars_per_session": 1,
            "trading_days_per_year": 252,
        },
    )

    _assert_contract(
        baseline, timeframe="1d", bars_per_session=1, trading_days_per_year=252
    )
    for key in ("equity_curve", "final_equity", "trades", "order_history"):
        assert explicit[key] == baseline[key]


def test_direct_engine_result_carries_exact_run_input_manifest() -> None:
    df = _frame(pd.date_range("2024-01-02", periods=6, freq="B"))

    first = run_backtest(_strategy(), df, initial_capital=10_000.0)
    second = run_backtest(_strategy(), df.copy(), initial_capital=10_000.0)
    changed = df.copy()
    changed.loc[(pd.Timestamp("2024-01-03"), "AAA"), "C"] += 0.25
    third = run_backtest(_strategy(), changed, initial_capital=10_000.0)

    manifest = first["input_manifest"]
    assert manifest["schema_version"] == "photontest.run-input-manifest.v2"
    assert manifest["engine"] == "photon"
    assert manifest["data_identity"]["provider"] == "in_memory"
    assert manifest["symbols"] == ["AAA"]
    assert manifest["start_date"].startswith("2024-01-02")
    assert manifest["end_date"].startswith("2024-01-09")
    assert manifest["manifest_sha256"] == second["input_manifest"]["manifest_sha256"]
    assert (
        manifest["data_identity"]["content_sha256"]
        != third["input_manifest"]["data_identity"]["content_sha256"]
    )


def test_intraday_contract_applies_to_strategy_and_portfolio_results() -> None:
    dates = pd.date_range("2024-01-02 09:30", periods=78, freq="5min")
    results = run_backtest(
        [_strategy(name="contract_a"), _strategy(name="contract_b")],
        _frame(dates),
        options={
            "timeframe": "5m",
            "market": "equity",
            "bars_per_session": 78,
        },
    )

    assert len(results) == 3
    for result in results:
        _assert_contract(
            result, timeframe="5m", bars_per_session=78, trading_days_per_year=252
        )
        assert result["result_schema_version"] == "photontest.result.v3"
        assert result["temporal_contract"]["bar_count"] == 78
    assert [result["equity_curve_role"] for result in results] == [
        "strategy_attribution", "strategy_attribution", "account"
    ]
    assert results[-1]["account_summary"]["closure_residual"] == 0.0


def test_intraday_contract_carries_economic_session_labels_and_provenance() -> None:
    dates = pd.DatetimeIndex(
        [
            "2024-01-02 18:00", "2024-01-02 23:00", "2024-01-03 01:00",
            "2024-01-03 18:00", "2024-01-03 23:00", "2024-01-04 01:00",
        ],
        tz="America/Chicago",
    )

    result = run_backtest(
        _strategy(),
        _frame(dates),
        options={
            "timeframe": "1h",
            "market": "futures",
            "bars_per_session": 3,
            "session_boundary_time": "18:00",
            "time_index_guard": "off",
        },
    )

    assert result["session_labels"] == [
        20240102, 20240102, 20240102, 20240103, 20240103, 20240103
    ]
    assert result["session_policy"] == {
        "kind": "economic_session",
        "market": "futures",
        "timezone": "America/Chicago",
        "boundary_time": "18:00",
    }
    assert result["equity_curve_role"] == "account"
    assert result["account_summary"]["closure_residual"] == 0.0
    assert result["temporal_contract"]["session_label_count"] == len(dates)


def test_data_attributes_supply_session_boundary_when_option_is_omitted() -> None:
    dates = pd.DatetimeIndex(
        [
            "2024-01-02 18:00", "2024-01-02 23:00", "2024-01-03 01:00",
            "2024-01-03 18:00", "2024-01-03 23:00", "2024-01-04 01:00",
        ],
        tz="America/Chicago",
    )
    frame = _frame(dates)
    frame.attrs.update(
        timeframe="1h",
        market="futures",
        bars_per_session=3,
        session_boundary_time="18:00",
    )

    result = run_backtest(
        _strategy(), frame, options={"time_index_guard": "off"}
    )

    assert result["session_labels"] == [
        20240102, 20240102, 20240102, 20240103, 20240103, 20240103
    ]
    assert result["session_policy"]["boundary_time"] == "18:00"


def test_crypto_intraday_contract_declares_utc_calendar_sessions() -> None:
    dates = pd.date_range("2024-01-01", periods=48, freq="h", tz="UTC")

    result = run_backtest(
        _strategy(),
        _frame(dates),
        options={"timeframe": "1h", "market": "crypto", "bars_per_session": 24},
    )

    assert result["session_labels"][0] == 20240101
    assert result["session_labels"][-1] == 20240102
    assert result["session_policy"] == {
        "kind": "calendar_day",
        "market": "crypto",
        "timezone": "UTC",
        "boundary_time": "00:00",
    }


def test_data_attributes_supply_metadata_but_explicit_options_win() -> None:
    df = _frame(pd.date_range("2024-01-01", periods=24, freq="h"))
    df.attrs.update(
        timeframe="1h", market="crypto", bars_per_session=24, trading_days_per_year=365
    )

    from_attrs = run_backtest(_strategy(), df)
    _assert_contract(
        from_attrs, timeframe="1h", bars_per_session=24, trading_days_per_year=365
    )

    explicit = run_backtest(
        _strategy(),
        df,
        options={
            "timeframe": "1h",
            "market": "equity",
            "bars_per_session": 7,
            "trading_days_per_year": 252,
            "time_index_guard": "off",
        },
    )
    _assert_contract(
        explicit, timeframe="1h", bars_per_session=7, trading_days_per_year=252
    )


def test_strict_validation_rejects_bad_contract_values() -> None:
    for key, value in (
        ("bars_per_session", 0),
        ("trading_days_per_year", -1),
        ("time_index_guard", "sometimes"),
    ):
        with pytest.raises(ValueError):
            validate_photon_options({key: value}, strict=True)

    with pytest.raises(ValueError, match="Unknown timeframe"):
        validate_photon_options(
            {"timeframe": "17m", "market": "equity"}, strict=True
        )

    validated = validate_photon_options(
        {
            "timeframe": "17m",
            "market": "custom",
            "bars_per_session": 9,
            "trading_days_per_year": 250,
        },
        strict=True,
    )
    assert validated["bars_per_session"] == 9


def test_photon_time_index_guard_detects_irregular_sessions() -> None:
    dates = pd.DatetimeIndex(
        [
            "2024-01-02 09:30",
            "2024-01-02 10:30",
            "2024-01-03 09:30",
        ]
    )

    with pytest.raises(ValueError, match="bar count"):
        run_backtest(
            _strategy(),
            _frame(dates),
            options={
                "timeframe": "1h",
                "bars_per_session": 2,
                "time_index_guard": "strict",
            },
        )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = run_backtest(
            _strategy(),
            _frame(dates),
            options={
                "timeframe": "1h",
                "bars_per_session": 2,
                "time_index_guard": "warn",
            },
        )
    assert sum("bar count" in str(item.message) for item in caught) == 1
    _assert_contract(
        result, timeframe="1h", bars_per_session=2, trading_days_per_year=252
    )


def test_analysis_start_aligns_bar_outputs_and_blocks_earlier_trades() -> None:
    dates = pd.date_range("2024-01-02 09:30", periods=8, freq="h")
    analysis_start = pd.Timestamp("2024-01-02 12:00")

    result = run_backtest(
        _strategy(entry_setup="C > 0"),
        _frame(dates),
        options={
            "timeframe": "1h",
            "bars_per_session": 8,
            "analysis_start": analysis_start,
        },
    )

    result_dates = pd.DatetimeIndex(result["bar_dates"])
    assert result_dates[0] == pd.Timestamp("2024-01-02 12:30")
    assert len(result_dates) == len(result["equity_curve"])
    assert result["source_bar_offset"] == 3
    assert all(
        result_dates[int(trade["entry_date"])] >= result_dates[0]
        for trade in result["trades"]
    )
