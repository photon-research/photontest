"""Hermetic smoke coverage for a strategy-library module entrypoint."""

from __future__ import annotations

import re
import runpy
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def _synthetic_data() -> pd.DataFrame:
    dates = pd.date_range("2025-01-01", periods=3, freq="D")
    frame = pd.DataFrame(
        {
            "O": [100.0, 101.0, 102.0],
            "H": [101.0, 102.0, 103.0],
            "L": [99.0, 100.0, 101.0],
            "C": [100.0, 101.5, 103.0],
            "V": [1_000_000.0, 1_000_000.0, 1_000_000.0],
            "symbol": ["SPY", "SPY", "SPY"],
        },
        index=dates,
    )
    frame.index.name = "date"
    return frame.reset_index().set_index(["date", "symbol"])


def test_library_main_prints_calculated_metrics(monkeypatch, capsys):
    import photontest.engine_advanced_fast as engine_module
    import examples.strategy_library._common as common

    def fake_run(*args, **kwargs):
        return {
            "initial_capital": 100_000.0,
            "final_equity": 101_000.0,
            "equity_curve": [100_000.0, 100_100.0, 100_400.0, 100_300.0, 101_000.0],
            "trades": [{"pnl": 100.0}, {"pnl": 900.0}],
        }

    monkeypatch.setattr(common, "load_yfinance_data", lambda *args, **kwargs: _synthetic_data())
    monkeypatch.setattr(engine_module, "run_backtest_advanced_fast", fake_run)

    runpy.run_path(
        str(ROOT / "examples" / "strategy_library" / "mean_reversion" / "rsi_oversold_long.py"),
        run_name="__main__",
    )

    output = capsys.readouterr().out
    return_match = re.search(r"Total Return:\s*([-+]?\d+(?:\.\d+)?)%", output)
    sharpe_match = re.search(r"Sharpe Ratio:\s*([-+]?\d+(?:\.\d+)?)", output)
    assert return_match is not None
    assert sharpe_match is not None
    assert float(return_match.group(1)) != 0.0
    assert float(sharpe_match.group(1)) != 0.0
