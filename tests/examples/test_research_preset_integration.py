"""Research presets preserve frozen factories through the existing config adapter."""
from dataclasses import fields
import importlib
from pathlib import Path

import pytest
import numpy as np
import pandas as pd

from examples.strategy_library import RESEARCH_PRESETS, STRATEGY_LIBRARY_PRESETS
from examples.strategy_library.research_presets import RESEARCH_SOURCE_PATHS
from photontest.app_services.adapters.photontest_adapter import build_advanced_strategies_from_config, load_data
from photontest.app_services.domain.portfolio_config import get_all_builtin_portfolios
from photontest.app_services.domain.models import RunSpec
from photontest.app_services.services.run_resolution import resolve_run_portfolio


@pytest.mark.parametrize("name", sorted(RESEARCH_PRESETS))
def test_builtin_research_preset_preserves_native_factory(name):
    module = importlib.import_module(RESEARCH_SOURCE_PATHS[name][:-3].replace("/", "."))
    if hasattr(module, "create_strategies"):
        native = module.create_strategies()
    else:
        native = [module.create_strategy()]
    config = get_all_builtin_portfolios()[name]
    rebuilt = build_advanced_strategies_from_config(config)
    assert len(rebuilt) == len(native)
    for actual, expected in zip(rebuilt, native):
        for field in fields(expected):
            if not field.name.startswith("_"):
                assert getattr(actual, field.name) == getattr(expected, field.name), field.name
    assert config.engine_options == RESEARCH_PRESETS[name]["engine_options"]
    assert config.data_source == "prepared_research.parquet"
    spec = RunSpec(name, config.data_source, config.start_date, config.end_date,
                   engine_options=config.engine_options)
    assert resolve_run_portfolio(spec, explicit=config).config.account_model == RESEARCH_PRESETS[name]["account_model"]


def test_dropped_and_pending_examples_are_not_catalog_presets():
    assert len(RESEARCH_PRESETS) == 16
    assert "CryptoXSMomentumTop5" not in STRATEGY_LIBRARY_PRESETS
    assert not any("TurnOfMonth" in name for name in STRATEGY_LIBRARY_PRESETS)
    root = Path(__file__).resolve().parents[2]
    assert not (root / "examples/strategy_library/single_asset/turn_of_month.py").exists()
    pending = importlib.import_module("examples.strategy_library.crypto.xs_momentum_top5")
    assert "excluded from the preset catalog" in pending.__doc__


def test_stock_preset_keeps_native_indicator_warmup_through_managed_load(tmp_path):
    from photontest.engine.run import run_backtest

    config = get_all_builtin_portfolios()["StockMeanReversion"]
    dates = pd.bdate_range(config.start_date, periods=280)
    close = 100 + np.arange(len(dates)) * .1
    close[260] -= 3  # First evaluation close: dip with a fully warmed uptrend.
    index = pd.MultiIndex.from_product([dates, ["AAA"]], names=["date", "symbol"])
    data = pd.DataFrame({"O": close, "H": close + 1, "L": close - 1,
                         "C": close, "V": 1e6, "pit_member": True}, index=index)
    path = tmp_path / "prepared.parquet"
    data.to_parquet(path)
    options = {**config.engine_options, "bar_core": "off",
               "analysis_start": str(dates[260].date()),
               "analysis_end": str(dates[-1].date()),
               "instrument_metadata_by_symbol": {"AAA": {"price_currency": "USD", "point_value": 1}}}
    spec = RunSpec(config.name, str(path), config.start_date, config.end_date,
                   engine_options=options)
    loaded = load_data(spec)
    assert loaded.index.get_level_values("date").min() == dates[0]
    strategies = build_advanced_strategies_from_config(config)
    results = run_backtest(strategies, loaded, initial_capital=100_000, options=options)
    row = results[0] if isinstance(results, list) else results
    assert row["trades"], "First evaluation dip needs the preceding 200 native SMA bars"
    cold = loaded.loc[loaded.index.get_level_values("date") >= dates[260]]
    results = run_backtest(build_advanced_strategies_from_config(config), cold,
                           initial_capital=100_000, options=options)
    row = results[0] if isinstance(results, list) else results
    assert not row["trades"], "Discarding warmup must not manufacture a native SMA200"


@pytest.mark.parametrize("name", sorted(RESEARCH_PRESETS))
def test_research_preset_engine_options_pass_the_photondesk_schema(name):
    from photontest.app_services.services.engine_options_schema import sanitize_engine_options

    options = RESEARCH_PRESETS[name]["engine_options"]
    assert "account_model" not in options  # a portfolio field, not an engine option
    _clean, _warnings, errors = sanitize_engine_options(options)
    assert errors == []
