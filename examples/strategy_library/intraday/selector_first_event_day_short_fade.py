"""Selector-first event-day short fade with opt-in realism controls.

This example keeps the established stocks-in-play workflow shape:
- freeze one shortlist at a documented opening-session boundary
- execute only the frozen `SelectedToday` name
- provide borrow, SSR, halt/LULD, and spread inputs as aligned matrices
- enable conservative event-day realism explicitly through Photon engine options

Important boundaries:
- this is bounded backtest-only support on the default Photon engine
- the realism surface is matrix-and-option based, not a new helper family
- the demo data is generated in-process so the example stays deterministic
"""

from __future__ import annotations

from copy import deepcopy
from typing import TYPE_CHECKING, Sequence

import pandas as pd

from photontest.selectors import build_strategy_selector_scope_id, normalize_selector_spec

if TYPE_CHECKING:
    from photontest.advanced_strategy import AdvancedStrategy


SYMBOLS = ["ALPHA", "BETA"]
ENGINE_OPTIONS = {
    "engine": "photon",
    "timeframe": "5m",
    "bars_per_session": 6,
    "event_realism": True,
    "event_realism_ambiguity_mode": "stop",
    "event_realism_spread_slippage_factor": 0.5,
    "event_realism_participation_bps": 25.0,
}

_SELECTOR_SPEC = {
    "freeze_time": "09:45",
    "universe": "is_in_universe",
    "eligible": (
        "CanShort & (SsrActive == 0) & (HaltState == 0) & (LuldState == 0) & "
        "(OpeningReturn(15) == OpeningReturn(15))"
    ),
    "score": "OpeningReturn(15) - (BorrowFee / 1000)",
    "top_n": 1,
    "partial_input_policy": "exclude_symbol_with_artifact",
}


def _normalized_selector_contract() -> dict[str, object]:
    return normalize_selector_spec(
        deepcopy(_SELECTOR_SPEC),
        scope_id=build_strategy_selector_scope_id("SelectorFirstEventDayShortFade", 0),
        scope_kind="strategy",
        path="strategies[0].selector",
    ).to_dict()


def build_demo_data(*, sessions: int = 25, symbols: Sequence[str] | None = None) -> pd.DataFrame:
    active_symbols = tuple(symbols or SYMBOLS)
    days = pd.bdate_range("2026-02-02", periods=sessions, freq="B")
    times = ["09:30", "09:35", "09:40", "09:45", "09:50", "09:55"]
    alpha_shape = [1.018, 1.028, 1.037, 1.045, 1.048, 1.037]
    beta_shape = [1.006, 1.011, 1.015, 1.018, 1.020, 1.021]
    rows: list[dict[str, object]] = []
    prev_close_by_symbol = {symbol: 35.0 + (10.0 * idx) for idx, symbol in enumerate(active_symbols)}

    for day_idx, day in enumerate(days):
        for symbol_idx, symbol in enumerate(active_symbols):
            prev_close = prev_close_by_symbol[symbol]
            shape = alpha_shape if symbol_idx == 0 else beta_shape
            spread_bps = 30.0 + float(day_idx % 3) if symbol_idx == 0 else 55.0
            can_short = 1.0 if symbol_idx == 0 else 0.0
            borrow_fee = 18.0 + float(day_idx % 4) if symbol_idx == 0 else 35.0
            ssr_active = 0.0 if symbol_idx == 0 else 1.0
            halt_state = 0.0
            luld_state = 0.0
            last_close = prev_close

            for bar_idx, time_text in enumerate(times):
                ts = pd.Timestamp(f"{day.date()} {time_text}")
                close = prev_close * shape[bar_idx] * (1.0 + (0.0002 * day_idx))
                open_price = last_close if bar_idx > 0 else prev_close * (1.0 + (0.004 * (symbol_idx + 1)))
                high = max(open_price, close) * (1.0015 + (0.0001 * symbol_idx))
                low = min(open_price, close) * (0.9985 - (0.00005 * symbol_idx))
                rows.append(
                    {
                        "date": ts,
                        "symbol": symbol,
                        "O": open_price,
                        "H": high,
                        "L": low,
                        "C": close,
                        "V": 260_000 + (15_000 * day_idx) + (30_000 * bar_idx) + (20_000 * symbol_idx),
                        "is_in_universe": 1.0,
                        "CanShort": can_short,
                        "BorrowFee": borrow_fee,
                        "SsrActive": ssr_active,
                        "HaltState": halt_state,
                        "LuldState": luld_state,
                        "SpreadBps": spread_bps,
                    }
                )
                last_close = close

            prev_close_by_symbol[symbol] = last_close

    return pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()


def create_strategy(symbols: Sequence[str] | None = None) -> "AdvancedStrategy":
    from photontest.advanced_strategy import AdvancedStrategy

    strategy = AdvancedStrategy(
        name="SelectorFirstEventDayShortFade",
        side="short",
        entry_setup=(
            "SelectedToday & (BarTime == 950) & CanShort & (SsrActive == 0) & "
            "(HaltState == 0) & (LuldState == 0)"
        ),
        exit_rule="BarTime >= 955",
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
        "name": "SelectorFirstEventDayShortFade",
        "description": (
            "Freeze one shortable event-day name at 09:45, then execute a conservative "
            "short fade with aligned borrow, SSR, halt/LULD, and spread realism inputs."
        ),
        "strategies": [
            {
                "name": "SelectorFirstEventDayShortFade",
                "side": "short",
                "entry_setup": (
                    "SelectedToday & (BarTime == 950) & CanShort & (SsrActive == 0) & "
                    "(HaltState == 0) & (LuldState == 0)"
                ),
                "exit_rule": "BarTime >= 955",
                "setup_score": "SelectionScore",
                "setup_skip": "~EligibleToday",
                "max_positions": 1,
                "qty_type": "percent",
                "quantity": 0.95,
                "symbols": active_symbols,
                "selector": deepcopy(_SELECTOR_SPEC),
            }
        ],
        "data_source": "self_generated_event_realism_demo",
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