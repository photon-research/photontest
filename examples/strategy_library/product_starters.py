"""Canonical configs and presentation metadata for the PhotonDesk starter list."""

from __future__ import annotations

from .mean_reversion.rsi_oversold_long import PORTFOLIO_CONFIG as RSI_OVERSOLD
from .trend.breakout_trailing_stop import PORTFOLIO_CONFIG as BREAKOUT_TRAILING


def _demo_metadata(title: str, description: str, category: str, tags: list[str], scope: str, complexity: str,
                   recommended: bool = False) -> dict[str, object]:
    return {
        "title": title,
        "description": description,
        "category": category,
        "tags": tags,
        "instrument_scope": scope,
        "complexity": complexity,
        "recommended": recommended,
    }


PRODUCT_STARTERS: dict[str, dict[str, object]] = {
    "momentum-demo": {
        "source_example": "examples/strategy_library/product_starters.py",
        "portfolio_config": {
            "name": "MomentumDemo",
            "description": "Synthetic first-run example: buy when price is above its 20-day average and 5-day ROC is positive.",
            "strategies": [{
                "name": "MomentumDemo",
                "side": "long",
                "entry_setup": "(C > ma_20) & (roc_5 > 1)",
                "exit_rule": "(C < ma_20) | (bars_held >= 10)",
                "setup_score": "roc_5",
                "max_positions": 3,
                "qty_type": "percent",
                "quantity": 0.25,
                "slippage": "0.001 * fill_price",
                "indicators": ["ma", "roc"],
            }],
            "data_source": "demo_etf",
            "engine_options": {},
        },
        "frontend": _demo_metadata(
            "Momentum Demo",
            "First-launch example using a synthetic, steadily rising ETF fixture.",
            "teaching", ["demo", "momentum", "starter"], "multi", "starter", True,
        ),
    },
    "intraday-rth-demo": {
        "source_example": "examples/strategy_library/product_starters.py",
        "portfolio_config": {
            "name": "IntradayRTHSessionDemo",
            "description": "Offline synthetic 5-minute equities with New York regular-session bars.",
            "strategies": [{
                "name": "Opening continuation",
                "side": "long",
                "entry_setup": "SessionBarNum <= 3 & C > O",
                "exit_rule": "EndOfDay == 1",
                "qty_type": "percent",
                "quantity": 0.25,
            }],
            "data_source": "demo_intraday",
            "start_date": "2024-01-02",
            "end_date": "2024-01-31",
            "engine_options": {
                "engine": "photon",
                "asset_class": "equity",
                "timeframe": "5m",
                "market": "us_equities",
                "timezone": "America/New_York",
                "bars_per_session": 78,
            },
        },
        "frontend": _demo_metadata(
            "Intraday RTH Session Demo",
            "Offline synthetic 5-minute equities with explicit New York regular-session timing.",
            "teaching", ["intraday", "sessions", "offline", "synthetic"], "multi", "intermediate",
        ),
    },
    "always-in-single-instrument": {
        "source_example": "examples/strategy_library/product_starters.py",
        "portfolio_config": {
            "name": "MA10TrendFilter",
            "description": "A 10-day moving-average trend filter applied independently to each demo ETF symbol.",
            "strategies": [{
                "name": "MA10TrendFilter",
                "side": "long",
                "entry_setup": "C > ma_10",
                "exit_rule": "C < ma_10",
                "qty_type": "percent",
                "quantity": 0.2,
                "indicators": ["ma"],
            }],
            "data_source": "demo_etf",
        },
        "frontend": _demo_metadata(
            "MA10 Trend Filter",
            "A 10-day moving-average filter applied independently to each demo ETF symbol.",
            "diagnostic", ["moving-average", "trend", "diagnostic"], "multi", "starter",
        ),
    },
    "multi-etf-rotation": {
        "source_example": "examples/strategy_library/product_starters.py",
        "portfolio_config": {
            "name": "TwoMovingAverageSleeves",
            "description": "Two independent moving-average strategies on the demo ETF fixture; this is not a rotation rule.",
            "strategies": [
                {"name": "MA50 Sleeve", "side": "long", "entry_setup": "C > ma_50", "exit_rule": "C < ma_50", "qty_type": "percent", "quantity": 0.2},
                {"name": "MA100 Sleeve", "side": "long", "entry_setup": "C > ma_100", "exit_rule": "C < ma_100", "qty_type": "percent", "quantity": 0.1},
            ],
            "data_source": "demo_etf",
        },
        "frontend": _demo_metadata(
            "Two Moving-Average Sleeves",
            "Two independent moving-average strategies on the demo ETF fixture.",
            "teaching", ["moving-average", "portfolio", "multi-strategy"], "multi", "intermediate",
        ),
    },
    "rsi-mean-reversion": {
        "source_example": "examples/strategy_library/mean_reversion/rsi_oversold_long.py",
        "portfolio_config": RSI_OVERSOLD,
        "frontend": _demo_metadata(
            "RSI Mean Reversion",
            "Buy when RSI(14) is below 30 and price is below its 20-day average; exit above RSI 50 or after 10 bars.",
            "teaching", ["mean-reversion", "rsi", "oscillator", "intermediate"], "multi", "intermediate",
        ),
    },
    "atr-breakout": {
        "source_example": "examples/strategy_library/trend/breakout_trailing_stop.py",
        "portfolio_config": BREAKOUT_TRAILING,
        "frontend": _demo_metadata(
            "Breakout With Trailing Stop",
            "Enter above the prior 20-day high and exit below the 2x ATR close-high trailing stop or after 60 bars.",
            "teaching", ["breakout", "trend", "atr", "volatility", "advanced"], "multi", "advanced",
        ),
    },
}

# Offline application demos are packaged from the same source module but stay
# outside the PhotonDesk strategy starter gallery.
DOMAIN_DEMOS: dict[str, dict[str, object]] = {
    "MomentumDemo": {
        **PRODUCT_STARTERS["momentum-demo"]["portfolio_config"],
        "engine_options": {
            "instrument_metadata_by_symbol": {
                symbol: {"price_currency": "USD", "point_value": 1}
                for symbol in ("SPY", "QQQ", "IWM")
            }
        },
    },
    "MeanReversionDemo": {
        "name": "MeanReversionDemo",
        "description": "Synthetic demo: buy oversold (RSI < 30), sell when RSI recovers above 60 or after five bars.",
        "strategies": [{
            "name": "MeanReversionDemo",
            "side": "long",
            "entry_setup": "(rsi_14 < 30) & (C < ma_20)",
            "exit_rule": "(rsi_14 > 60) | (bars_held >= 5)",
            "setup_score": "-rsi_14",
            "max_positions": 3,
            "qty_type": "percent",
            "quantity": 0.25,
            "slippage": "0.001 * fill_price",
            "indicators": ["rsi", "ma"],
        }],
        "data_source": "demo_etf",
        "engine_options": {
            "instrument_metadata_by_symbol": {
                symbol: {"price_currency": "USD", "point_value": 1}
                for symbol in ("SPY", "QQQ", "IWM")
            }
        },
    },
}
