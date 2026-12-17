"""Regressions for importer/data preparation defects from the E4 review."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from photontest.engine.run import coerce_to_cache


def test_configured_price_step_retains_float64():
    index = pd.MultiIndex.from_product(
        [pd.date_range("2024-01-02", periods=2), ["AAA"]], names=["date", "symbol"]
    )
    step = 0.00000123
    frame = pd.DataFrame({"O": 10., "H": 11., "L": 9., "C": 10., "V": 100.,
                          "custom_grid": step, "ordinary_extra": 3.}, index=index)
    cache = coerce_to_cache(frame, {"rt_price_round_field": "CUSTOM_GRID"})
    assert cache.extra_matrices["custom_grid"].dtype == np.float64
    np.testing.assert_array_equal(cache.extra_matrices["custom_grid"], [[step], [step]])
    assert cache.extra_matrices["ordinary_extra"].dtype == np.float32
    from photontest.shared_cache import SharedDataCache
    actual_bytes = sum(getattr(cache, name).nbytes for name in "OHLCV")
    actual_bytes += sum(matrix.nbytes for matrix in cache.extra_matrices.values())
    assert SharedDataCache._estimate_cache_bytes(frame, 2, 1, "float32", "CUSTOM_GRID") == actual_bytes


@pytest.mark.parametrize("mode", ["off", "auto", "rust"])
def test_dvf_keeps_unsorted_first_seen_extra_symbol_axis(tmp_path, mode, monkeypatch):
    from photontest.app_services.adapters.photontest_adapter import run_full_backtest
    from photontest.app_services.domain.portfolio_config import PortfolioConfig
    from photontest.app_services.services.run_spec_builder import build_run_spec_from_portfolio
    from photontest.rts_import import import_rts
    import photontest.engine.core.bridge as bridge

    (tmp_path / "prices.csv").write_text(
        "Date,Symbol,Open,High,Low,Close,Volume,Extra\n"
        "2024-01-02,BBB,200,201,199,200,100000,202\n"
        "2024-01-03,BBB,200,201,199,200,100000,203\n"
        "2024-01-04,AAA,50,51,49,50,100000,104\n"
        "2024-01-04,BBB,200,201,199,200,100000,204\n"
        "2024-01-05,AAA,50,51,49,50,100000,105\n"
        "2024-01-05,BBB,200,201,199,200,100000,205\n"
        "2024-01-08,AAA,50,51,49,50,100000,108\n"
        "2024-01-08,BBB,200,201,199,200,100000,208\n"
    )
    (tmp_path / "specs.csv").write_text("Date,Symbol,Tick\n2024-01-02,BBB,0.01\n2024-01-04,AAA,0.01\n")
    source = tmp_path / "script.rts"
    source.write_text("""Import:
    DataSource: CSV
    CSVFields: Date,Symbol,Open,High,Low,Close,Volume,Extra
    CSVFile: prices.csv
    BarSize: Daily
    StartDate: Earliest
    EndDate: Latest

Settings:
    BarSize: Daily
    StartDate: 2024-01-02
    EndDate: 2024-01-08
    AccountSize: 100000
    EndOfTestExits: True

Data:
    DataValueFile: specs.csv
    Tick: #DataValueFile #DVFFill

Strategy: S
    Side: Long
    EntrySetup: Extra = 104
    ExitRule: 0
    Quantity: 1
    QtyType: Shares
    Commission: 0
    Slippage: 0
    Compounded: False
    EntryTime: NextOpen
""")
    cfg, notes = import_rts(source)
    assert not [n for n in notes if n.level == "error"]
    spec, _warnings, errors = build_run_spec_from_portfolio(
        PortfolioConfig.from_dict(json.loads(json.dumps(cfg))),
        extra_options={"core": "rust" if mode == "rust" else "python",
                       "bar_core": "auto" if mode == "rust" else mode, "instrument_metadata_by_symbol": {
            s: {"price_currency": "USD", "point_value": 1.} for s in ["AAA", "BBB"]}},
    )
    assert not errors
    core_paths = []
    original = bridge.run_core
    def observed(*args, **kwargs):
        result = original(*args, **kwargs)
        core_paths.append(result[1])
        return result
    monkeypatch.setattr(bridge, "run_core", observed)
    result = run_full_backtest("e4-unsorted-" + mode, spec)
    trades = [t if isinstance(t, dict) else t.model_dump() for t in result.trades]
    assert [(t["symbol"], t["entry_price"]) for t in trades] == [("AAA", 50.)]
    if mode == "auto":
        assert core_paths and all(path == "core" for path in core_paths)
    if mode == "rust":
        assert result.core_path == "rust" and not core_paths
