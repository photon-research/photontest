"""Selector-first opening-shock continuation on 5-minute bars.

This example demonstrates the intended `M1` workflow shape:
- build an opening-session shortlist with selector wrappers at a fixed freeze time
- freeze the shortlist once per session
- trade only the frozen `SelectedToday` name through normal strategy fields

Important gotchas:
- this remains RTH-only and intentionally avoids premarket semantics
- the preview helper names used in the selector score are not promoted public DSL docs yet

Costs: 1 bp per side via adverse fill-price slippage, a discovery assumption.
This fixture teaching cost does not establish order-specific execution realism.
"""

from __future__ import annotations

from copy import deepcopy
from typing import TYPE_CHECKING, Sequence

from photontest.config_schema import PORTFOLIO_SCHEMA_VERSION
from photontest.selectors import build_strategy_selector_scope_id, normalize_selector_spec

if TYPE_CHECKING:
    from photontest.advanced_strategy import AdvancedStrategy


SYMBOLS = ["SPY", "QQQ"]
ENGINE_OPTIONS = {"engine": "photon", "timeframe": "5m", "bars_per_session": 78}

_SELECTOR_SPEC = {
    "freeze_time": "09:45",
    "universe": "is_in_universe",
    "eligible": "OpeningReturn(5) == OpeningReturn(5) & SameClockRVOL(5) == SameClockRVOL(5)",
    "score": "OpeningReturn(5) + SameClockRVOL(5) + OpeningRangeATR(5)",
    "top_n": 1,
    "partial_input_policy": "exclude_symbol_with_artifact",
}


def _normalized_selector_contract() -> dict[str, object]:
    return normalize_selector_spec(
        deepcopy(_SELECTOR_SPEC),
        scope_id=build_strategy_selector_scope_id("SelectorFirstOpeningShockContinuation", 0),
        scope_kind="strategy",
        path="strategies[0].selector",
    ).to_dict()


def create_strategy(symbols: Sequence[str] | None = None) -> "AdvancedStrategy":
    """Create a selector-first opening-shock continuation strategy."""
    from photontest.advanced_strategy import AdvancedStrategy

    strategy = AdvancedStrategy(
        slippage="0.0001 * fill_price",  # 1 bp per fill, discovery assumption
        name="SelectorFirstOpeningShockContinuation",
        side="long",
        entry_setup="SelectedToday & BarTime == 945",
        exit_rule="EndOfDay == 1",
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
        "name": "SelectorFirstOpeningShockContinuation",
        "description": (
            "Freeze a top-1 opening-shock shortlist at 09:45 using selector wrappers, "
            "then enter only the frozen `SelectedToday` name on the same session."
        ),
        "strategies": [
            {
                "slippage": "0.0001 * fill_price",
                "name": "SelectorFirstOpeningShockContinuation",
                "side": "long",
                "entry_setup": "SelectedToday & BarTime == 945",
                "exit_rule": "EndOfDay == 1",
                "setup_score": "SelectionScore",
                "setup_skip": "~EligibleToday",
                "max_positions": 1,
                "qty_type": "percent",
                "quantity": 0.95,
                "symbols": active_symbols,
                "selector": deepcopy(_SELECTOR_SPEC),
            }
        ],
        "data_source": "tests/fixtures/data/etfs_5m.parquet",
        "start_date": "2024-06-01",
        "end_date": "2024-08-31",
        "initial_capital": 100000.0,
        "engine_options": ENGINE_OPTIONS,
    }


PORTFOLIO_CONFIG = build_portfolio_config()


if __name__ == "__main__":
    from examples.strategy_library._common import ensure_repo_root_on_path, load_data_source, print_results

    ensure_repo_root_on_path()

    from photontest.engine_advanced_fast import run_backtest_advanced_fast

    print("Loading bounded 5-minute ETF fixture...")
    data = load_data_source(
        PORTFOLIO_CONFIG["data_source"],
        start=PORTFOLIO_CONFIG["start_date"],
        end=PORTFOLIO_CONFIG["end_date"],
        symbols=SYMBOLS,
    )
    result = run_backtest_advanced_fast(
        create_strategy(SYMBOLS),
        data,
        initial_capital=float(PORTFOLIO_CONFIG["initial_capital"]),
        options=PORTFOLIO_CONFIG["engine_options"],
    )
    print_results(result, str(PORTFOLIO_CONFIG["name"]))
