"""Modern indicator/expression coverage on the Photon-first strategy surface.

These tests intentionally exercise indicator-heavy expressions via
``AdvancedStrategy`` and ``run_backtest_advanced_fast`` so current-surface
coverage does not depend on legacy portfolio-runtime buckets.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from photontest import AdvancedStrategy, run_backtest_advanced_fast


def _synthetic_multi_symbol_ohlcv(symbols: tuple[str, ...] = ("AAA", "BBB", "CCC"), periods: int = 120) -> pd.DataFrame:
    dates = pd.date_range("2022-01-01", periods=periods, freq="D")
    frames: list[pd.DataFrame] = []
    for idx, symbol in enumerate(symbols):
        rng = np.random.default_rng(700 + idx)
        trend = np.linspace(0.0, 8.0, periods)
        wave = np.sin(np.linspace(0.0, 10.0, periods)) * (2.0 + idx)
        close = (100.0 + (idx * 10.0) + trend + wave + rng.normal(0.0, 0.8, periods)).astype(float)
        open_ = (close + rng.normal(0.0, 0.4, periods)).astype(float)
        high = np.maximum(open_, close) + np.abs(rng.normal(0.6, 0.2, periods))
        low = np.minimum(open_, close) - np.abs(rng.normal(0.6, 0.2, periods))
        volume = rng.integers(5_000, 50_000, periods).astype(float)

        frame = pd.DataFrame(
            {
                "date": dates,
                "symbol": symbol,
                "O": open_,
                "H": high,
                "L": low,
                "C": close,
                "V": volume,
            }
        )
        frames.append(frame)

    return pd.concat(frames, ignore_index=True).set_index(["date", "symbol"]).sort_index()


def test_modern_path_runs_cci_expression() -> None:
    df = _synthetic_multi_symbol_ohlcv()
    strategy = AdvancedStrategy(
        name="modern_cci_expr",
        side="long",
        entry_setup="cci_14 < -100",
        exit_rule="cci_14 > 0",
        max_positions=2,
        qty_type="percent",
        quantity=0.2,
        indicators=["cci"],
    )

    result = run_backtest_advanced_fast(
        strategy,
        df,
        initial_capital=100_000.0,
        options={"engine": "photon"},
    )

    assert isinstance(result, dict)
    assert "equity_curve" in result
    assert len(result["equity_curve"]) > 0
    assert "final_equity" in result


def test_modern_path_runs_multi_indicator_expression() -> None:
    df = _synthetic_multi_symbol_ohlcv()
    strategy = AdvancedStrategy(
        name="modern_multi_indicator_expr",
        side="long",
        entry_setup="(roc_5 > 0) & (C > ma_20)",
        exit_rule="(roc_5 < 0) | (C < ma_20)",
        max_positions=2,
        qty_type="percent",
        quantity=0.2,
        indicators=["roc", "ma"],
    )

    result = run_backtest_advanced_fast(
        strategy,
        df,
        initial_capital=100_000.0,
        options={"engine": "photon"},
    )

    assert isinstance(result, dict)
    assert "equity_curve" in result
    assert len(result["equity_curve"]) > 0
    assert "final_equity" in result