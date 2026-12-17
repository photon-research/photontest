"""ETF pairs reversion via library-preprocessed relative-value signals.

Idea: Re-enter the temporarily weaker leg of an SPY/IWM pair.
Mechanism: Build ratio and ratio-average fields in the portfolio library, buy a
leg below its relative mean, and exit at recovery or after eight bars.
Knobs: Pair symbols, ratio lookback, deviation threshold, time stop, and sleeve
weights.
Not: A market-neutral spread, a cointegration test, or a claim that ratios
revert reliably.

Costs: 1 bp per side via adverse fill-price slippage, a discovery assumption.
This fixture teaching cost does not establish order-specific execution realism.
"""

from __future__ import annotations

from photontest.app_services.domain.portfolio_config import PortfolioConfig, StrategyConfig


def build_portfolio_config() -> PortfolioConfig:
    """Build the ETF pairs reversion portfolio config."""
    return PortfolioConfig(
        name="ETFPairsReversion",
        description=(
            "Relative-value ETF pair reversion between SPY and IWM using library-preprocessed "
            "ratio signals and long-only re-entry into the temporarily weaker leg."
        ),
        library={
            "iwm_rel": "C / Extern(SPY, C)",
            "iwm_rel_ma": "MA(C / Extern(SPY, C), 20)",
            "spy_rel": "C / Extern(IWM, C)",
            "spy_rel_ma": "MA(C / Extern(IWM, C), 20)",
        },
        strategies=[
            StrategyConfig(
                slippage="0.0001 * fill_price",  # 1 bp per fill, discovery assumption
                name="IWMRelativeWeakness",
                side="long",
                symbols=["IWM"],
                entry_setup="iwm_rel < iwm_rel_ma * 0.985",
                exit_rule="(iwm_rel >= iwm_rel_ma) | (bars_held >= 8)",
                setup_score="(iwm_rel_ma - iwm_rel) / iwm_rel_ma",
                max_positions=1,
                qty_type="percent",
                quantity=0.45,
            ),
            StrategyConfig(
                slippage="0.0001 * fill_price",  # 1 bp per fill, discovery assumption
                name="SPYRelativeWeakness",
                side="long",
                symbols=["SPY"],
                entry_setup="spy_rel < spy_rel_ma * 0.985",
                exit_rule="(spy_rel >= spy_rel_ma) | (bars_held >= 8)",
                setup_score="(spy_rel_ma - spy_rel) / spy_rel_ma",
                max_positions=1,
                qty_type="percent",
                quantity=0.45,
            ),
        ],
        data_source="yfinance:SPY,IWM",
        start_date="2015-01-01",
        end_date="2024-01-01",
        initial_capital=100000.0,
        engine_options={
            "engine": "photon",
            "allocator_mode": "fast",
            "shared_cash": True,
            "return_portfolio": True,
            "use_library_data_block": True,
        },
        tags=["relative_value", "pairs", "library"],
    )


PORTFOLIO_CONFIG = build_portfolio_config().to_dict()


if __name__ == "__main__":
    from examples.strategy_library._common import (
        ensure_repo_root_on_path,
        load_data_source,
        print_portfolio_results,
    )

    ensure_repo_root_on_path()

    from photontest.engine_advanced_fast import run_backtest_advanced_fast
    from photontest.app_services.adapters.photontest_adapter import build_advanced_strategies_from_config

    portfolio = build_portfolio_config()
    data = load_data_source(
        portfolio.data_source,
        start=portfolio.start_date,
        end=portfolio.end_date,
    )
    strategies = build_advanced_strategies_from_config(portfolio)
    results = run_backtest_advanced_fast(
        strategies,
        data,
        initial_capital=portfolio.initial_capital,
        options={**portfolio.engine_options, "library": dict(portfolio.library)},
    )
    if isinstance(results, list):
        print_portfolio_results(results, portfolio.name)
    else:
        raise RuntimeError("Expected shared-cash portfolio results for ETF pairs example")
