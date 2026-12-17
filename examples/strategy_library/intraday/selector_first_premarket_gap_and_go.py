"""Selector-first premarket gap-and-go on compact 5-minute extended-hours data.

This example demonstrates the intended `M2` workflow shape:
- build a pre-open shortlist with premarket helpers at a `09:29` freeze
- resolve the pre-open freeze on 5-minute data to the last observed premarket bar
- enter the frozen `SelectedToday` name at the regular-session open

Important gotchas:
- this is bounded backtest-only support on the Photon engine
- the helper names used here remain outside the public DSL reference for now
- the demo data is generated in-process because the repo does not ship a bounded premarket fixture yet
"""

from __future__ import annotations

from copy import deepcopy
from typing import TYPE_CHECKING, Sequence

import pandas as pd

from photontest.config_schema import PORTFOLIO_SCHEMA_VERSION
from photontest.selectors import build_strategy_selector_scope_id, normalize_selector_spec

if TYPE_CHECKING:
    from photontest.advanced_strategy import AdvancedStrategy


SYMBOLS = ["ALPHA", "BETA"]
ENGINE_OPTIONS = {"engine": "photon", "timeframe": "5m", "bars_per_session": 6}

_SELECTOR_SPEC = {
    "freeze_time": "09:29",
    "universe": "is_in_universe",
    "eligible": "PremarketGap() == PremarketGap() & PremarketDollarVolVsADV() == PremarketDollarVolVsADV()",
    "score": "PremarketGap() + PremarketDollarVolVsADV() + PremarketRangeATR()",
    "top_n": 1,
    "partial_input_policy": "exclude_symbol_with_artifact",
}


def _normalized_selector_contract() -> dict[str, object]:
    return normalize_selector_spec(
        deepcopy(_SELECTOR_SPEC),
        scope_id=build_strategy_selector_scope_id("SelectorFirstPremarketGapAndGo", 0),
        scope_kind="strategy",
        path="strategies[0].selector",
    ).to_dict()


def build_demo_data(*, sessions: int = 25, symbols: Sequence[str] | None = None) -> pd.DataFrame:
    active_symbols = tuple(symbols or SYMBOLS)
    days = pd.bdate_range("2026-01-05", periods=sessions, freq="B")
    premarket_times = ["09:15", "09:20", "09:25"]
    rth_times = ["09:30", "09:35", "09:40"]
    rows: list[dict[str, object]] = []
    prev_close_by_symbol = {symbol: 40.0 + (15.0 * idx) for idx, symbol in enumerate(active_symbols)}
    for day_idx, day in enumerate(days):
        for symbol_idx, symbol in enumerate(active_symbols):
            prev_close = prev_close_by_symbol[symbol]
            premarket_gap = 0.02 + (0.0005 * day_idx) + (0.002 * symbol_idx)
            premarket_open = prev_close * (1.0 + (premarket_gap * 0.4))
            last_close = prev_close
            for bar_idx, time_text in enumerate(premarket_times):
                ts = pd.Timestamp(f"{day.date()} {time_text}")
                close = prev_close * (1.0 + premarket_gap + (0.0004 * bar_idx))
                open_price = premarket_open if bar_idx == 0 else last_close
                rows.append(
                    {
                        "date": ts,
                        "symbol": symbol,
                        "O": open_price,
                        "H": max(open_price, close) * 1.002,
                        "L": min(open_price, close) * 0.998,
                        "C": close,
                        "V": 150_000 + (20_000 * day_idx) + (50_000 * bar_idx) + (40_000 * symbol_idx),
                        "is_in_universe": 1.0,
                    }
                )
                last_close = close
            for bar_idx, time_text in enumerate(rth_times):
                ts = pd.Timestamp(f"{day.date()} {time_text}")
                close = last_close * (1.0 + 0.001 + (0.0003 * bar_idx) + (0.0002 * symbol_idx))
                open_price = last_close if bar_idx == 0 else last_close * (1.0 + (0.0001 * bar_idx))
                rows.append(
                    {
                        "date": ts,
                        "symbol": symbol,
                        "O": open_price,
                        "H": max(open_price, close) * 1.001,
                        "L": min(open_price, close) * 0.999,
                        "C": close,
                        "V": 300_000 + (25_000 * day_idx) + (60_000 * bar_idx) + (25_000 * symbol_idx),
                        "is_in_universe": 1.0,
                    }
                )
                last_close = close
            prev_close_by_symbol[symbol] = last_close
    return pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()


def create_strategy(symbols: Sequence[str] | None = None) -> "AdvancedStrategy":
    """Create a selector-first premarket gap-and-go strategy."""
    from photontest.advanced_strategy import AdvancedStrategy

    strategy = AdvancedStrategy(
        name="SelectorFirstPremarketGapAndGo",
        side="long",
        entry_setup="SelectedToday & BarTime == 930",
        exit_rule="BarTime >= 940",
        setup_score="SelectionScore",
        setup_skip="~EligibleToday",
        max_positions=1,
        qty_type="percent",
        quantity=0.95,
        _selector_contract=_normalized_selector_contract(),
    )
    strategy.symbols = list(symbols or SYMBOLS)
    return strategy


def build_portfolio_config(symbols: Sequence[str] | None = None) -> dict[str, object]:
    active_symbols = list(symbols or SYMBOLS)
    return {
        "schema_version": PORTFOLIO_SCHEMA_VERSION,
        "name": "SelectorFirstPremarketGapAndGo",
        "description": (
            "Freeze a top-1 premarket shortlist at 09:29-equivalent using premarket helpers, "
            "then enter only the frozen `SelectedToday` name at the regular-session open."
        ),
        "strategies": [
            {
                "name": "SelectorFirstPremarketGapAndGo",
                "side": "long",
                "entry_setup": "SelectedToday & BarTime == 930",
                "exit_rule": "BarTime >= 940",
                "setup_score": "SelectionScore",
                "setup_skip": "~EligibleToday",
                "max_positions": 1,
                "qty_type": "percent",
                "quantity": 0.95,
                "symbols": active_symbols,
                "selector": deepcopy(_SELECTOR_SPEC),
            }
        ],
        "data_source": "self_generated_premarket_demo",
        "initial_capital": 100000.0,
        "engine_options": ENGINE_OPTIONS,
    }


PORTFOLIO_CONFIG = build_portfolio_config()


if __name__ == "__main__":
    from photontest.engine.run import run_backtest

    data = build_demo_data(symbols=SYMBOLS)
    result = run_backtest(
        create_strategy(SYMBOLS),
        data,
        initial_capital=float(PORTFOLIO_CONFIG["initial_capital"]),
        options=PORTFOLIO_CONFIG["engine_options"],
    )
    print(f"Trades: {len(result.get('trades', []))}")
    print(f"Final equity: {result.get('final_equity')}")
