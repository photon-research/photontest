"""Source-checkout research presets derived from the frozen native factories.

Load caller-prepared parquet; these are not synthetic PhotonDesk starters.
Run each source module's prepare_data on the full warmup panel and retain it
in the load window; analysis_start/end select evaluation. Supply instrument
metadata for every caller symbol.
Stock presets use the caller's PIT panel, never a frozen stock list.
"""
from dataclasses import fields

import pandas as pd

from photontest.app_services.domain.portfolio_config import StrategyConfig
from .stocks import stock_mean_reversion, stock_monthly_momentum, stock_high_breakout
from .single_asset import ibs_mean_reversion, trend_filter
from .rotation import equity_momentum_switch, global_trend_allocation
from .rotation import qqq_tlt_ratio_switch, spy_tlt_momentum_tilt
from .allocation import risk_parity
from .mean_reversion import bond_rsi2
from .intraday import orb_qqq_nq, noise_band_spy_es, last_half_hour_momentum
from .crypto import trend_vol_target
from .showcase import starter_book


RESEARCH_PRESETS = {}
RESEARCH_SOURCE_PATHS = {}


def _register(name, module, strategies, options, *, initial_capital=1_000_000):
    source = module.__name__.replace(".", "/") + ".py"
    preparation = (f" Run {module.__name__}.prepare_data() before saving parquet."
                   if hasattr(module, "prepare_data") else " Supply pit_member with daily union bars.")
    RESEARCH_PRESETS[name] = {
        "name": name,
        "description": f"Research only; users supply data.{preparation} See {source} and docs/examples/RESULTS.md.",
        "strategies": [
            {field.name: getattr(strategy, field.name)
             for field in fields(StrategyConfig)
             if not field.name.startswith("_") and hasattr(strategy, field.name)}
            for strategy in strategies
        ],
        "data_source": "prepared_research.parquet",
        "account_model": options.get("account_model", "usd_margin_equities"
            if options.get("enable_leverage") and options.get("max_leverage", 1.0) > 1
            else "usd_cash_equities"),
        "initial_capital": initial_capital,
        "start_date": "2006-01-01", "end_date": "2017-12-31",
        # The account model is a portfolio field; PhotonDesk refuses it as an engine option.
        "engine_options": {**{k: v for k, v in options.items() if k != "account_model"},
                           "analysis_start": "2008-01-01", "analysis_end": "2017-12-31"},
        "tags": ["research", "user-supplied-data", "live-explicit-reject"],
    }
    RESEARCH_SOURCE_PATHS[name] = source


for module in (stock_mean_reversion, stock_monthly_momentum, stock_high_breakout):
    strategy = module.create_strategy()
    _register(strategy.name, module, [strategy], module.ENGINE_OPTIONS, initial_capital=100_000)

for module in (ibs_mean_reversion, trend_filter, qqq_tlt_ratio_switch,
               spy_tlt_momentum_tilt, bond_rsi2):
    strategy = module.create_strategy()
    _register(strategy.name, module, [strategy], module.ENGINE_OPTIONS)

for module in (equity_momentum_switch, global_trend_allocation, risk_parity):
    strategies = module.create_strategies()
    options = module.engine_options() if module is global_trend_allocation else module.ENGINE_OPTIONS
    _register(strategies[0].name, module, strategies, options)

for module, symbol in ((orb_qqq_nq, "QQQ"), (noise_band_spy_es, "SPY"),
                       (last_half_hour_momentum, "SPY")):
    options = module.engine_options(symbol, **({"leverage": 4.0} if module is noise_band_spy_es else {}))
    # Match each frozen run_example's small-order cost basis exactly.
    for key in ("open_slip_bps", "close_slip_bps", "stop_slip_bps", "limit_slip_bps"):
        options[key] = 0.0 if module is noise_band_spy_es else 0.25
    _register({orb_qqq_nq: "OpeningRangeQQQ", noise_band_spy_es: "NoiseBandSPY",
               last_half_hour_momentum: "LastHalfHourSPY"}[module],
              module, module.create_strategies(symbol), options)

_register("CryptoTrendVolTarget", trend_vol_target, [trend_vol_target.create_strategy()],
          trend_vol_target.engine_options(trend_vol_target.DEFAULT_SYMBOLS), initial_capital=100_000)
RESEARCH_PRESETS["CryptoTrendVolTarget"].update(start_date="2019-09-13", end_date="2022-12-31")
RESEARCH_PRESETS["CryptoTrendVolTarget"]["engine_options"].update(
    analysis_start="2020-01-01", analysis_end="2022-12-31")

_metadata_panel = pd.DataFrame(index=pd.MultiIndex.from_product(
    [[pd.Timestamp("2008-01-01")], starter_book.ETF_SYMBOLS], names=["date", "symbol"]))
_register("StarterBook", starter_book, starter_book.create_strategies(), starter_book.engine_options(_metadata_panel))

# The crypto momentum example stays outside these presets: synthetic success does not settle the reproduced
# scale-in arithmetic failure on its unchanged historical development panel.
