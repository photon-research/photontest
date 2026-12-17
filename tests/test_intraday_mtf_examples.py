from __future__ import annotations

from pathlib import Path

import importlib.util
import pandas as pd
import pytest

from photontest.rts_import import import_rts


ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_PATH = ROOT / "examples" / "intraday_mtf" / "daily_daily_hourly.py"
MINUTE_EXAMPLE_PATH = ROOT / "examples" / "intraday_mtf" / "minute_source_hourly.py"
SESSION_PATH = ROOT / "examples" / "intraday_mtf" / "named_session_day.rts"


def _example_module():
    spec = importlib.util.spec_from_file_location("p5_daily_daily_hourly", EXAMPLE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _minute_example_module():
    spec = importlib.util.spec_from_file_location(
        "p5_minute_source_hourly", MINUTE_EXAMPLE_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _strategy_results(results: list[dict[str, object]]) -> dict[str, dict[str, object]]:
    return {
        str(row["strategy_name"]): row
        for row in results
        if row.get("strategy_name") not in {"PORTFOLIO", "UNALLOCATED_CASH"}
    }


def _trade_signature(results: list[dict[str, object]]) -> list[tuple[object, ...]]:
    rows: list[tuple[object, ...]] = []
    for name, result in _strategy_results(results).items():
        for trade in result.get("trades", []):
            rows.append(
                (
                    name,
                    trade["entry_timestamp"],
                    trade["entry_price"],
                    trade["exit_timestamp"],
                    trade["exit_price"],
                    trade["entry_kind"],
                    trade["pnl"],
                )
            )
    return sorted(rows, key=lambda row: (row[1], row[0]))


def test_example_source_recipe_and_python_trade_timeline() -> None:
    example = _example_module()
    frame = example.synthetic_hourly_data()

    assert frame.attrs == {"timeframe": "1h", "bar_label": "end"}
    assert frame.index.names == ["date", "symbol"]
    assert len(frame) == 9
    assert frame.index.get_level_values("symbol").unique().tolist() == ["SYNTH"]

    results = example.run_python_example()
    assert _trade_signature(results) == [
        (
            "Hourly",
            pd.Timestamp("2025-01-06 09:00"),
            100.0,
            pd.Timestamp("2025-01-06 10:00"),
            101.0,
            "market",
            0.0,
        ),
        (
            "DailyLimit",
            pd.Timestamp("2025-01-07 09:00"),
            98.0,
            pd.Timestamp("2025-01-07 11:00"),
            106.0,
            "limit",
            7.0,
        ),
        (
            "DailyNextOpen",
            pd.Timestamp("2025-01-08 08:00"),
            106.0,
            pd.Timestamp("2025-01-08 11:00"),
            109.0,
            "market",
            2.0,
        ),
    ]
    portfolio = next(row for row in results if row.get("strategy_name") == "PORTFOLIO")
    assert portfolio["final_equity"] == pytest.approx(100_009.0)


def test_imported_rts_config_matches_python_intent_and_trades() -> None:
    example = _example_module()
    imported, rts_results, notes = example.run_rts_example()

    assert not [note for note in notes if note.level == "error"]
    assert [row["name"] for row in imported["strategies"]] == [
        "DailyLimit",
        "DailyNextOpen",
        "Hourly",
    ]
    assert [row["decision_timeframe"] for row in imported["strategies"]] == [
        "1d",
        "1d",
        "1h",
    ]
    assert all(row["qty_type"] == "shares" for row in imported["strategies"])
    assert all(row["quantity"] == 1.0 for row in imported["strategies"])
    assert all(row["commission_fixed"] == 0.5 for row in imported["strategies"])
    assert imported["engine_options"]["stats_groups"] == {
        "Combined": {
            "strategies": ["DailyLimit", "DailyNextOpen", "Hourly"],
            "max_same_symbol": 2,
        }
    }

    python_results = example.run_python_example()
    assert _trade_signature(rts_results) == _trade_signature(python_results)
    python_portfolio = next(
        row for row in python_results if row.get("strategy_name") == "PORTFOLIO"
    )
    rts_portfolio = next(
        row for row in rts_results if row.get("strategy_name") == "PORTFOLIO"
    )
    assert rts_portfolio["final_equity"] == pytest.approx(
        python_portfolio["final_equity"]
    )
    assert rts_portfolio["final_equity"] == pytest.approx(100_009.0)


def test_minute_source_preserves_hourly_decision_intent() -> None:
    example = _example_module()
    minute = _minute_example_module()
    frame = minute.synthetic_minute_data()

    assert frame.attrs == {"timeframe": "1m", "bar_label": "end"}
    assert frame.index.names == ["date", "symbol"]
    assert len(frame) == 540
    assert frame.index.get_level_values("symbol").unique().tolist() == ["SYNTH"]

    results = minute.run_minute_example()
    assert _trade_signature(results) == [
        (
            "Hourly",
            pd.Timestamp("2025-01-06 10:00"),
            100.0,
            pd.Timestamp("2025-01-06 11:00"),
            101.0,
            "market",
            0.0,
        ),
        (
            "DailyLimit",
            pd.Timestamp("2025-01-07 10:30"),
            98.0,
            pd.Timestamp("2025-01-07 12:00"),
            106.0,
            "limit",
            7.0,
        ),
        (
            "DailyNextOpen",
            pd.Timestamp("2025-01-08 09:00"),
            106.0,
            pd.Timestamp("2025-01-08 12:00"),
            109.0,
            "market",
            2.0,
        ),
    ]

    core_portfolio = next(
        row for row in example.run_python_example() if row.get("strategy_name") == "PORTFOLIO"
    )
    minute_portfolio = next(
        row for row in results if row.get("strategy_name") == "PORTFOLIO"
    )
    assert minute_portfolio["final_equity"] == pytest.approx(
        core_portfolio["final_equity"]
    )


def test_named_session_day_fixture_preserves_authoring_fields() -> None:
    imported, _notes = import_rts(SESSION_PATH)

    assert imported["sessions"] == {"split": "08:00 - 10:00, 12:00 - 14:00"}
    assert imported["strategies"][0]["session"] == "split"
    assert imported["strategies"][0]["decision_timeframe"] == "1h"
    assert imported["strategies"][0]["entry_limit"] == "C - 10"
    assert imported["strategies"][0]["entry_order_tif"] == "day"


def test_named_session_day_example_ignores_break_touch_and_survives_bar_expiry():
    path = ROOT / "examples" / "intraday_mtf" / "named_session_day.py"
    spec = importlib.util.spec_from_file_location("named_session_day_example", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.run_example("bar")["trades"] == []
    trades = module.run_example("day")["trades"]
    assert len(trades) == 1
    assert trades[0]["entry_timestamp"] == pd.Timestamp("2025-01-06 13:30Z")
    assert trades[0]["entry_price"] == 90.0


def test_mixed_tracker_example_preserves_account_and_reports_analytic_profit() -> None:
    from examples.intraday_mtf.mixed_trackers import run_example

    results = {row["strategy_name"]: row for row in run_example()}
    assert results["PORTFOLIO"]["final_equity"] - results["PORTFOLIO"]["initial_capital"] == 2.
    tracker = results["DailyBuyHold"]
    assert tracker["is_tracker"]
    assert tracker["final_equity"] - tracker["initial_capital"] == 5.
