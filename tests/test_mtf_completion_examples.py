"""Runnable R5 examples cover mixed-source and session-function completion paths."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]


def _load_example(filename: str, module_name: str):
    path = ROOT / "examples" / "intraday_mtf" / filename
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _strategy_result(results: list[dict[str, object]], name: str) -> dict[str, object]:
    return next(result for result in results if result.get("strategy_name") == name)


def test_mixed_source_example_covers_known_open_and_modeled_range() -> None:
    example = _load_example("mixed_source.py", "r5_mixed_source")

    known = example.run_known_open_example()
    coarse = _strategy_result(known, "coarse")["trades"][0]
    fine = _strategy_result(known, "fine_candidate")["trades"][0]
    portfolio = _strategy_result(known, "PORTFOLIO")

    assert coarse["entry_timestamp"] == pd.Timestamp("2025-01-07 08:00Z")
    assert coarse["exit_timestamp"] == pd.Timestamp("2025-01-08 08:00Z")
    assert coarse["entry_price"] == 101.0
    assert coarse["exit_price"] == 103.0
    assert coarse["entry_timing_basis"] == "known_daily_open"
    assert coarse["exit_timing_basis"] == "known_daily_open"
    assert fine["entry_timestamp"] == pd.Timestamp("2025-01-08 08:30Z")
    assert fine["entry_price"] == 100.0
    assert portfolio["final_equity"] == pytest.approx(100_200.0)

    sources = portfolio["execution_sources"]["symbols"]
    assert sources["FINE"] == {
        "timeframe": "30m",
        "source": "primary",
        "timing": "observed_interval",
    }
    assert sources["COARSE"]["timeframe"] == "1d"
    assert sources["COARSE"]["source"] == "tf_data.1d"
    assert sources["COARSE"]["open_close_timing"] == "known_session_boundary"

    modeled = example.run_modeled_range_example()
    modeled_coarse = _strategy_result(modeled, "coarse")["trades"][0]
    modeled_portfolio = _strategy_result(modeled, "PORTFOLIO")

    assert modeled_coarse["entry_timestamp"] == pd.Timestamp("2025-01-07 08:00Z")
    assert modeled_coarse["entry_price"] == 101.0
    assert modeled_coarse["exit_timestamp"] == pd.Timestamp("2025-01-08 08:30Z")
    assert modeled_coarse["exit_price"] == 105.0
    assert modeled_coarse["exit_timing_basis"] == (
        "modeled_daily_range_first_fine_event"
    )
    # an exit inside a bar frees the group's one place for the next bar, not for this bar's close
    assert not _strategy_result(modeled, "fine_candidate")["trades"]
    assert modeled_portfolio["final_equity"] == pytest.approx(100_400.0)
    assert (
        modeled_portfolio["execution_sources"]["symbols"]["COARSE"]["range_timing"]
        == "modeled_first_eligible_fine_event"
    )


def test_session_data_example_waits_for_history_and_uses_session_functions() -> None:
    example = _load_example("session_data.py", "r5_session_data")

    frame = example.synthetic_session_data()
    assert len(frame) == 12
    assert example.ENGINE_OPTIONS["data_definitions"]["SessionClose"] == {
        "expression": "C",
        "bar_size": "1h",
        "session": "rth",
    }

    result = example.run_example()

    assert result["entry_signal_matches"] == 6
    assert len(result["trades"]) == 1
    trade = result["trades"][0]
    assert trade["entry_timestamp"] == pd.Timestamp("2025-01-08 09:00Z")
    assert trade["entry_price"] == 301.0
    assert trade["exit_timestamp"] == pd.Timestamp("2025-01-09 11:00Z")
    assert trade["exit_price"] == 403.0
    assert trade["pnl"] == pytest.approx(102.0)
    assert result["final_equity"] == pytest.approx(100_102.0)
