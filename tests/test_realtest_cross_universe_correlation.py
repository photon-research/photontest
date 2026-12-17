from __future__ import annotations

import pandas as pd
import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.realtest_execution import _strategy_from_dict
from photontest.rts_import import import_rts


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_imported_strategy_executes_cross_universe_correlation_data_item(tmp_path, bar_core):
    source = tmp_path / "correlation.rts"
    source.write_text(
        "Data:\n"
        "    diversification: CorrelAvg(True, C, 3)\n"
        "\n"
        "Strategy: Diversified\n"
        "    Side: Long\n"
        "    EntrySetup: diversification >= -1\n"
        "    ExitRule: BarsHeld >= 1\n"
        "    EntryTime: ThisClose\n"
        "    ExitTime: ThisClose\n"
        "    QtyType: Shares\n"
        "    Quantity: 1\n"
        "    MaxPositions: 1\n",
        encoding="utf-8",
    )
    config, notes = import_rts(source)
    assert not [note for note in notes if note.level == "error"]
    assert config["library"]["diversification"] == "CorrelAvg(True, C, 3)"

    dates = pd.date_range("2024-01-02", periods=5, freq="B")
    rows = []
    for day, date in enumerate(dates):
        for symbol_index, symbol in enumerate(("AAA", "BBB", "CCC")):
            close = 100.0 + day * (symbol_index + 1)
            rows.append((date, symbol, close, close, close, close, 1_000_000.0))
    frame = pd.DataFrame(
        rows, columns=["date", "symbol", "O", "H", "L", "C", "V"]
    ).set_index(["date", "symbol"])
    strategy = _strategy_from_dict(config["strategies"][0], parameters={})
    result = run_backtest(
        [strategy],
        frame,
        100_000.0,
        {
            "library": config["library"],
            "allocator_mode": "realtest",
            "selector_mode": "realtest",
            "bar_core": bar_core,
        },
    )
    assert isinstance(result, dict)
    assert result["trades"]


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("mask", ["IsOrder", "Shares > 0", "IsOrder or Shares > 0"])
def test_runtime_correlation_mask_refuses_with_named_support_boundary(bar_core, mask):
    index = pd.MultiIndex.from_product(
        [pd.date_range("2025-01-06", periods=5, freq="B"), ["AAA", "BBB"]],
        names=["date", "symbol"],
    )
    frame = pd.DataFrame(
        {name: [100., 110.] * 5 for name in ("O", "H", "L", "C")}, index=index,
    )
    frame["V"] = 1000.
    strategy = AdvancedStrategy(
        name="Diversified", side="long", entry_setup="C > 0", exit_rule="false",
        setup_score=f"-CorrelAvg({mask}, ROC(C, 1), 3)",
        quantity=1, qty_type="shares", max_positions=1,
    )
    with pytest.raises(ValueError, match="(?i)correlavg.*runtime.*filter.*not supported"):
        run_backtest(
            [strategy], frame, 10000.,
            {"selector_mode": "realtest", "bar_core": bar_core, "time_index_guard": "off"},
        )
